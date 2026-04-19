/*
 * policy_inference.c — MLP inference runtime.
 *
 * Runs a 22->64->64->6 MLP with int8-quantized weights at 20 Hz.
 * Expected runtime: 1-2 ms on MSPM0G3507 @ 80 MHz (plain C).
 *
 * SIGN + UNIT CONVENTIONS:
 * g_luna_r_raw_mm / g_luna_l_raw_mm are the RAW reading in mm from
 * the TF-Luna sensors (already filtered on the sensor board, NOT
 * projected — we do projection here for the policy's view). The
 * sensors themselves sit at ±30° from the forward axis.
 * g_ir_front_mm is Sharp IR distance in mm.
 * g_lidar_runway_mm is the min forward distance seen by Lunas in mm.
 * g_lidar_curv_{mag,sign}: motor-computed curvature magnitude (0..255)
 * and sign (0=none, 1=left, 2=right).
 * g_bump_fl, g_bump_fr: debounced bump flags.
 * g_fsm_t_st, g_fsm_turn_dir: current FSM state per RTOS_Lab6_Motor.c.
 */

#include "policy_inference.h"
#include "policy_weights.h"
#include <math.h>
#include <string.h>
#include <stdbool.h>
#include <stdint.h>

/* ===========================================================================
 * Extern sensor + FSM globals. Must match the declarations in
 * RTOS_Lab6_Motor.c
 * ======================================================================== */
extern volatile uint32_t g_luna_r_raw_mm;
extern volatile uint32_t g_luna_l_raw_mm;
extern volatile uint32_t g_ir_front_mm;
extern volatile uint32_t g_lidar_runway_mm;
extern volatile uint32_t g_lidar_curv_mag;
extern volatile uint32_t g_lidar_curv_sign;
extern volatile uint32_t t_st;
extern volatile uint32_t turn_dir;

/* We define the global struct that the FSM will read */
volatile PolicyMods g_policy_mods = {0};

static bool s_bypass_enabled = false;
static PolicyMods s_bypass_mods = {0};
static uint32_t s_last_elapsed_us = 0;

static PolicyObsFrame s_prev_frame = {0};
static bool s_has_prev_frame = false;

/* Ping-pong buffers for hidden layer activations */
#define MAX_HIDDEN 64
static float s_layer_in[MAX_HIDDEN];
static float s_layer_out[MAX_HIDDEN];

/* Dummy timing function, swap with your actual RTOS microsecond timer if profiling */
extern uint32_t OS_Time(void);
static uint32_t Timing_GetMicros(void) {
    return OS_Time() * 1000; 
}

void PolicyInference_Init(void) {
    s_has_prev_frame = false;
    memset(&s_prev_frame, 0, sizeof(PolicyObsFrame));
    
    // Safe default outputs
    g_policy_mods.line_offset = 0.0f;
    g_policy_mods.speed_scale = 1.0f;
    g_policy_mods.brake_aggression = 0.5f;
    g_policy_mods.apex_speed_frac = 0.5f;
    g_policy_mods.steer_bias = 0.0f;
    g_policy_mods.mode_override = 0.0f;
}

/* Helper: Int8 dot product + bias + dequantize + optional ReLU */
static void mlp_layer(const int8_t* w, const float* b, float scale,
                      int in_dim, int out_dim,
                      const float* input, float* output, bool relu) {
    for (int i = 0; i < out_dim; i++) {
        float sum = 0.0f;
        for (int j = 0; j < in_dim; j++) {
            sum += input[j] * (float)w[i * in_dim + j];
        }
        sum = (sum * scale) + b[i];
        if (relu && sum < 0.0f) {
            sum = 0.0f;
        }
        output[i] = sum;
    }
}

static void build_current_frame(PolicyObsFrame* f) {
    // Normalize Lunas (cap at 4000mm)
    f->luna_r = (g_luna_r_raw_mm < 4000) ? (float)g_luna_r_raw_mm / 4000.0f : 1.0f;
    f->luna_l = (g_luna_l_raw_mm < 4000) ? (float)g_luna_l_raw_mm / 4000.0f : 1.0f;
    
    // IR Front (cap at 800mm)
    f->ir_front = (g_ir_front_mm < 800) ? (float)g_ir_front_mm / 800.0f : 1.0f;
    
    // Runway (cap at 4000mm)
    f->lidar_runway = (g_lidar_runway_mm < 4000) ? (float)g_lidar_runway_mm / 4000.0f : 1.0f;
    
    // Curvature (-1 to +1)
    float curve = (float)g_lidar_curv_mag / 255.0f;
    if (g_lidar_curv_sign == 1) { 
        f->lidar_curv_signed = curve; // Left
    } else if (g_lidar_curv_sign == 2) { 
        f->lidar_curv_signed = -curve; // Right
    } else {
        f->lidar_curv_signed = 0.0f;
    }
    
    // FSM One-Hot
    f->fsm_state_straight = (t_st == 0) ? 1.0f : 0.0f;
    f->fsm_state_entry    = (t_st == 1) ? 1.0f : 0.0f;
    f->fsm_state_apex     = (t_st == 2) ? 1.0f : 0.0f;
    f->fsm_state_exit     = (t_st == 3) ? 1.0f : 0.0f;
    
    // Turn direction
    f->turn_direction = (turn_dir == 1) ? 1.0f : ((turn_dir == 2) ? -1.0f : 0.0f);
    
    // Bump
    f->bump_any = 0.0f; // Pass 1.0f if bumper globals are active
}

static void fill_input_buffer(float* buf, const PolicyObsFrame* prev, const PolicyObsFrame* curr) {
    // Previous frame (11 features)
    buf[0] = prev->luna_r; buf[1] = prev->luna_l; buf[2] = prev->ir_front;
    buf[3] = prev->lidar_runway; buf[4] = prev->lidar_curv_signed;
    buf[5] = prev->fsm_state_straight; buf[6] = prev->fsm_state_entry;
    buf[7] = prev->fsm_state_apex; buf[8] = prev->fsm_state_exit;
    buf[9] = prev->turn_direction; buf[10] = prev->bump_any;
    
    // Current frame (11 features)
    buf[11] = curr->luna_r; buf[12] = curr->luna_l; buf[13] = curr->ir_front;
    buf[14] = curr->lidar_runway; buf[15] = curr->lidar_curv_signed;
    buf[16] = curr->fsm_state_straight; buf[17] = curr->fsm_state_entry;
    buf[18] = curr->fsm_state_apex; buf[19] = curr->fsm_state_exit;
    buf[20] = curr->turn_direction; buf[21] = curr->bump_any;
}

void PolicyInference_Step(void) {
    uint32_t t_start = Timing_GetMicros();
    if (s_bypass_enabled) {
        g_policy_mods = s_bypass_mods;
        s_last_elapsed_us = Timing_GetMicros() - t_start;
        return;
    }

    PolicyObsFrame curr;
    build_current_frame(&curr);
    if (!s_has_prev_frame) {
        s_prev_frame = curr;
        s_has_prev_frame = true;
    }

    float input[POLICY_INPUT_DIM];
    fill_input_buffer(input, &s_prev_frame, &curr);

    /* L1: 22 -> 64 ReLU */
    mlp_layer(policy_w1, policy_b1, policy_s1,
              POLICY_INPUT_DIM, POLICY_HIDDEN1,
              input, s_layer_out, true);
    memcpy(s_layer_in, s_layer_out, POLICY_HIDDEN1 * sizeof(float));

    /* L2: 64 -> 64 ReLU */
    mlp_layer(policy_w2, policy_b2, policy_s2,
              POLICY_HIDDEN1, POLICY_HIDDEN2,
              s_layer_in, s_layer_out, true);
    memcpy(s_layer_in, s_layer_out, POLICY_HIDDEN2 * sizeof(float));

    /* L3: 64 -> 6 (No ReLU, we apply Tanh below) */
    mlp_layer(policy_w3, policy_b3, policy_s3,
              POLICY_HIDDEN2, POLICY_OUTPUT_DIM,
              s_layer_in, s_layer_out, false);

    /* Squash outputs through Tanh to get [-1, 1] range */
    for (int i = 0; i < POLICY_OUTPUT_DIM; i++) {
        s_layer_out[i] = tanhf(s_layer_out[i]);
    }

    /* Unpack Action to g_policy_mods */
    // ACTION RANGES (from env.py _unpack_action):
    g_policy_mods.line_offset      = s_layer_out[0];                          // [-1.0, 1.0]
    g_policy_mods.speed_scale      = 0.9f + 0.4f * s_layer_out[1];            // [0.5, 1.3]
    g_policy_mods.brake_aggression = 0.5f + 0.5f * s_layer_out[2];            // [0.0, 1.0]
    g_policy_mods.apex_speed_frac  = 0.65f + 0.35f * s_layer_out[3];          // [0.3, 1.0]
    g_policy_mods.steer_bias       = 0.3f * s_layer_out[4];                   // [-0.3, 0.3]
    g_policy_mods.mode_override    = 0.5f + 0.5f * s_layer_out[5];            // [0.0, 1.0]

    s_prev_frame = curr;
    s_last_elapsed_us = Timing_GetMicros() - t_start;
}

void PolicyInferenceTask(void) {
    PolicyInference_Init();
    while(1) {
        // Run at 20 Hz (50 ms loop)
        extern void OS_Sleep(uint32_t);
        OS_Sleep(50);
        PolicyInference_Step();
    }
}