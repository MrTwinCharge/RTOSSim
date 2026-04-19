"""
config.py — All physical, sensor, track, and training parameters.

When you calibrate against the real car, edit ONLY this file.
"""
from dataclasses import dataclass, field
from typing import Tuple, Optional
import numpy as np


# ============================================================================
# CAR
# ============================================================================
@dataclass
class CarParams:
    # ---- Geometry (meters) — measured on real car 2026-04-17 ----
    length: float = 0.350           # overall_length_m
    width: float = 0.205            # overall_width_m
    wheelbase: float = 0.159
    track: float = 0.178            # track_width_rear_m (use wider of front/rear)
    # Front foam wheels are slightly larger than rear rubber wheels
    wheel_radius_front: float = 0.0365
    wheel_radius_rear: float = 0.0335
    wheel_radius: float = 0.0350    # average, for backward-compat code paths
    cg_from_rear: float = 0.080     # TODO: measure actual l_r (CoM balance test)

    # ---- Mass / inertia ----
    # All pending measurement — values here are placeholders that give
    # reasonable dynamics. MEASURE THESE before any real training.
    mass: float = 1.2               # placeholder
    yaw_inertia: float = 0.009      # placeholder ≈ 1/12 * m * (L² + W²)

    # ---- Drivetrain — calibrated to real car measurements ----
    # Real top speed: 1.89 m/s at 100% duty (steady_state_table)
    # dynamics.py auto-calibrates motor to hit target_top = 1.89 m/s
    battery_voltage: float = 11.1
    motor_kv: float = 2200.0
    motor_resistance: float = 0.35
    gear_ratio: float = 1.0
    drivetrain_efficiency: float = 0.75
    motor_time_constant: float = 0.25    # tau_accel from config (0.250s)

    # ---- Tire / friction — measured ----
    mu_long: float = 0.39           # mu_measured
    mu_lat: float = 0.39
    rolling_resistance: float = 0.012
    drag_coefficient: float = 0.35
    frontal_area: float = 0.02

    # ---- Steering servo — measured limits ----
    steer_max_rad: float = np.deg2rad(60.0)    # ±60° real range
    steer_time_constant: float = 0.06
    ackermann: bool = True

    # ---- Timing — measured latencies (split) ----
    controller_dt: float = 0.02        # 50 Hz
    steer_latency: float = 0.040       # steer_command_ms
    throttle_latency: float = 0.020    # throttle_command_ms
    action_latency: float = 0.030      # legacy combined value, avg'd
    sim_dt: float = 0.005              # 200 Hz physics
    max_speed_cap: float = 2.5         # cap at ~1.3× measured top speed


# ============================================================================
# SENSORS
# ============================================================================
@dataclass
class SensorParams:
    # ---- TF-Luna (30° off-center, shoulder-mounted) ----
    # Real car: x=0.095, y=±0.097, yaw=±30° (firmware uses FWD_PROJ=cos30°,
    # LAT_PROJ=sin30° — verified 2026-04-18 against sensor firmware v5)
    luna_angle_rad: float = np.deg2rad(30.0)
    luna_x_offset: float = 0.095    # forward of car origin
    luna_y_offset: float = 0.097    # lateral from centerline (±)
    luna_max_range: float = 8.0
    luna_min_range: float = 0.005
    luna_noise_std: float = 0.015
    luna_dropout_prob: float = 0.02
    luna_rate_hz: float = 100.0

    # ---- LD19 2D Lidar — mounted x=0.213 forward, yaw=-90° ----
    # LD19 native "ray 0" is +X body, but the physical mount is rotated 90° CW,
    # so firmware applies: angle_corrected = -90 + (360 - raw_deg).
    # In sim we place the Lidar at the measured extrinsic and use the same
    # ray-index convention the firmware sees AFTER its rotation:
    #   ray 135 = forward (+x body)
    #   ray 270 = left    (+y body)
    #   ray 405 = rear    (-x body)
    #   ray 0   = right   (-y body)
    lidar_x_offset: float = 0.213
    lidar_num_rays: int = 540
    lidar_fov_rad: float = 2 * np.pi
    lidar_max_range: float = 4.0
    lidar_noise_std: float = 0.020
    lidar_dropout_prob: float = 0.015
    lidar_rate_hz: float = 10.0
    lidar_process_rate_hz: float = 25.0

    lidar_fwd_center: int = 135
    lidar_fwd_span_runway: int = 10
    lidar_fwd_span_curv: int = 30
    lidar_left_lo: int = 248
    lidar_left_hi: int = 292
    lidar_right_lo: int = 510
    lidar_right_hi: int = 30

    # ---- Sharp IR (front bumper, x=0.264) ----
    ir_x_offset: float = 0.264
    ir_min_range: float = 0.03
    ir_max_range: float = 0.30
    ir_noise_std: float = 0.008
    ir_rate_hz: float = 1000.0

    # ---- Bump switches ----
    bump_debounce_ticks: int = 3


# ============================================================================
# TRACK
# ============================================================================
FEET_TO_M = 0.3048
TWO_FT = 2 * FEET_TO_M      # 0.610 m
THREE_FT = 3 * FEET_TO_M    # 0.914 m
FOUR_FT = 4 * FEET_TO_M     # 1.219 m


@dataclass
class TrackParams:
    """
    Track geometry. Width is CONSTANT per episode.

    track_style:
      'closed' (default) — f1tenth-style smooth closed loop. Policy must
                           complete a full lap to finish. Best for RL.
      'open'             — legacy racesim corridor with launch ramp and
                           fixed endpoint. Useful for basic debugging.

    jagged_walls:
      If True, post-process walls into block-length straight segments with
      random angular kinks at joints and occasional gaps. This emulates the
      real-world 4"×4" wood-block tracks used for deployment.

    If corridor_width is set, every track uses that width.
    Otherwise sample from [corridor_width_min, corridor_width_max] at reset.

    Difficulty (easy/medium/hard) controls segment count, curve sharpness,
    and straight length distribution.
    """
    track_style: str = 'closed'      # 'closed' or 'open'

    corridor_width: Optional[float] = None   # e.g. THREE_FT for a fixed 3ft track
    corridor_width_min: float = TWO_FT
    corridor_width_max: float = FOUR_FT

    difficulty: str = 'medium'

    # ---- Jagged wall domain randomization ----
    # Set True for training/eval against real wood-block track geometry.
    jagged_walls: bool = False
    # Block dimensions (4 ft long × 4 in cross-section real-world)
    block_length_m: float = 0.80              # 31.5" wood blocks (real car)
    block_length_jitter: float = 0.08         # ±8% length variation
    joint_angle_jitter_rad: float = np.deg2rad(1.5)   # ±1.5° angular misalignment
    gap_probability: float = 0.15             # 15% of joints have a gap
    gap_size_range_m: Tuple[float, float] = (0.010, 0.050)   # 10-50mm
    gap_back_wall_prob: float = 0.5           # chance that gap reveals back wall
    gap_back_wall_offset_m: Tuple[float, float] = (0.050, 0.200)

    # Open-track only: launch ramp length (ignored for closed tracks)
    launch_length_m: float = 1.5

    samples_per_m: int = 20

    @property
    def segment_length_range(self) -> Tuple[float, float]:
        return {
            'easy':   (2.0, 4.0),
            'medium': (1.0, 3.0),
            'hard':   (0.6, 2.0),
        }[self.difficulty]

    @property
    def curve_radius_range(self) -> Tuple[float, float]:
        return {
            'easy':   (1.2, 2.5),
            'medium': (0.7, 2.0),
            'hard':   (0.5, 1.4),
        }[self.difficulty]

    @property
    def curve_arc_deg_range(self) -> Tuple[float, float]:
        return {
            'easy':   (20.0, 60.0),
            'medium': (25.0, 90.0),
            'hard':   (30.0, 120.0),
        }[self.difficulty]

    @property
    def num_segments_range(self) -> Tuple[int, int]:
        return {
            'easy':   (6, 10),
            'medium': (8, 15),
            'hard':   (10, 20),
        }[self.difficulty]

    @property
    def curve_probability(self) -> float:
        return {'easy': 0.4, 'medium': 0.55, 'hard': 0.65}[self.difficulty]


# ============================================================================
# REWARD
# ============================================================================
@dataclass
class RewardWeights:
    progress: float = 1.0
    time_penalty: float = -0.005
    crash: float = -100.0
    wall_proximity: float = -0.1
    wall_proximity_threshold: float = 0.10
    overtake_bonus: float = 5.0
    opponent_collision: float = -50.0
    slip_penalty: float = -0.05
    aggression_speed_bonus: float = 0.3
    aggression_wall_relax: float = 0.3
    lap_complete_bonus_base: float = 100.0
    lap_complete_time_coef: float = -1.0


# ============================================================================
# DOMAIN RANDOMIZATION
# ============================================================================
@dataclass
class DomainRandomization:
    mu_range: Tuple[float, float] = (0.55, 0.95)
    battery_range: Tuple[float, float] = (9.6, 12.6)
    mass_range: Tuple[float, float] = (1.1, 1.7)
    motor_kv_range: Tuple[float, float] = (1900.0, 2500.0)
    steer_max_range_rad: Tuple[float, float] = (np.deg2rad(22.0),
                                                  np.deg2rad(28.0))
    sensor_noise_scale_range: Tuple[float, float] = (0.5, 1.8)
    action_latency_range: Tuple[float, float] = (0.020, 0.050)
    luna_bias_range: Tuple[float, float] = (-0.01, 0.01)
    ir_bias_range: Tuple[float, float] = (-0.008, 0.008)


# ============================================================================
# TRAINING
# ============================================================================
@dataclass
class TrainingConfig:
    total_timesteps: int = 10_000_000
    num_envs: int = 32
    rollout_steps: int = 2048
    n_epochs: int = 4
    batch_size: int = 256
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    hidden_sizes: Tuple[int, ...] = (64, 64)
    selfplay_pool_size: int = 8
    selfplay_sample_recent_prob: float = 0.5
    checkpoint_every: int = 200_000
