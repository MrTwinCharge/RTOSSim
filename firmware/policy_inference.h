/*
 * policy_inference.h — MLP inference for the trained RL policy.
 *
 * Runs a 22-input, 6-output MLP at 20 Hz. Reads sensor globals populated
 * by the CAN RX loop in RTOS_Lab6_Motor.c, builds a frame-stacked
 * observation, runs the MLP, and writes g_policy_mods for the FSM.
 *
 * Network: input(22) -> ReLU(64) -> ReLU(32) -> ReLU(32) -> tanh(6)
 * Weights: int8-quantized in policy_weights.h (auto-generated).
 *
 * Sensor conventions match firmware Sensor v5 (Lunas at ±30°, FWD_PROJ
 * and LAT_PROJ applied on the sensor side before sending over CAN).
 * NOTE: Luna physical mount is 30°, NOT 45°. YAML calibration sheet
 * had a typo; firmware v5 uses FWD_PROJ=887/1024=cos30°,
 * LAT_PROJ=512/1024=sin30°. Sim config.py verified 2026-04-18.
 *
 * All 6 outputs are squashed through tanh to [-1, +1] then mapped to
 * PolicyMods ranges that MUST match racesim's env.py _unpack_action().
 *
 * ACTION RANGES (keep in sync with env.py _unpack_action):
 *   a[0] line_offset:      tanh → [-1, +1]         (direct pass-through)
 *   a[1] speed_scale:      tanh → 0.9 + 0.2*(a+1)  → [0.9, 1.3]
 *   a[2] brake_aggression: tanh → 0.5*(a+1)         → [0, 1]
 *   a[3] apex_speed_frac:  tanh → 0.3 + 0.35*(a+1) → [0.3, 1.0]  ← FIXED (was 0.65..1.0)
 *   a[4] steer_bias:       tanh → 0.3*a             → [-0.3, 0.3] ← FIXED (was ±0.15)
 *   a[5] mode_override:    tanh → 0.5*(a+1)         → [0, 1]
 */

#ifndef POLICY_INFERENCE_H
#define POLICY_INFERENCE_H

#include <stdint.h>
#include <stdbool.h>

/* ===========================================================================
 * PolicyMods — 6-dim policy output. Ranges MUST match sim's env.py
 * _unpack_action(). FSM reads these every tick.
 * ======================================================================== */
typedef struct {
    float line_offset;        /* [-1, +1]   racing line shift */
    float speed_scale;        /* [0.9, 1.3] velocity multiplier */
    float brake_aggression;   /* [0, 1]     corner brake aggression */
    float apex_speed_frac;    /* [0.3, 1.0] apex speed fraction      FIXED */
    float steer_bias;         /* [-0.3, 0.3] direct servo bias       FIXED */
    float mode_override;      /* [0, 1]     reserved */
} PolicyMods;

/* FSM reads this. Declared in policy_inference.c. */
extern volatile PolicyMods g_policy_mods;

/* ===========================================================================
 * 11-feature observation frame. Must match sim env.py _build_obs():
 *   [0]  luna_r   (normalized from raw mm)
 *   [1]  luna_l
 *   [2]  ir_front
 *   [3]  lidar_runway
 *   [4]  lidar_curv_signed
 *   [5..8] fsm_state one-hot (straight, entry, apex, exit)
 *   [9]  turn_direction (-1 / 0 / +1)
 *   [10] bump_any
 * With 2-frame stacking, MLP input is 22 floats.
 * ======================================================================== */
typedef struct {
    float luna_r;
    float luna_l;
    float ir_front;
    float lidar_runway;
    float lidar_curv_signed;
    float fsm_state_straight;
    float fsm_state_entry;
    float fsm_state_apex;
    float fsm_state_exit;
    float turn_direction;
    float bump_any;
} PolicyObsFrame;

/* ===========================================================================
 * API
 * ======================================================================== */
void PolicyInference_Init(void);
void PolicyInference_Step(void);
void PolicyInference_GetDefaults(PolicyMods *out);
void PolicyInference_SetBypass(bool enable, const PolicyMods *forced_mods);
uint32_t PolicyInference_LastElapsedUs(void);

#endif /* POLICY_INFERENCE_H */