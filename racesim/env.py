"""
env.py — Gymnasium environment for hybrid FSM+RL training.

Observation (22 dims with frame stacking):
    11 features × 2 frames

Action (6 dims ∈ [-1, +1]):
    0: line_offset      — shifts racing line target
    1: speed_scale      — modulates base velocity
    2: brake_aggression — earlier/harder brakes
    3: apex_speed_frac  — how fast to hold through apex
    4: steer_bias       — direct servo trim
    5: mode_override    — reserved for overtake/defense logic

This matches the PolicyMods dataclass in fsm.py.

ACTION RANGE FIXES (2026-04-18):
  apex_speed_frac: was [0.65, 1.0], now [0.3, 1.0] — matches policy_inference.h
  steer_bias:      was [-0.15, 0.15], now [-0.3, 0.3] — matches firmware * 600 scaling
"""
from dataclasses import dataclass
from typing import Optional, Dict, Any
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .config import (CarParams, SensorParams, TrackParams,
                     RewardWeights, DomainRandomization)
from .dynamics import BicycleDynamics, CarState
from .sensors import SensorModel
from .track import generate_track, progress_along
from .fsm import (FSMController, PolicyMods,
                  T_STRAIGHT, T_ENTRY, T_APEX, T_EXIT)


FEAT_DIM = 11
FRAME_STACK = 2
OBS_DIM = FEAT_DIM * FRAME_STACK
ACTION_DIM = 6


class RaceEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        car_params: Optional[CarParams] = None,
        sensor_params: Optional[SensorParams] = None,
        track_params: Optional[TrackParams] = None,
        reward_weights: Optional[RewardWeights] = None,
        domain_rand: Optional[DomainRandomization] = None,
        max_episode_steps: int = 3000,
        seed: int = 0,
    ):
        super().__init__()
        self.cp = car_params or CarParams()
        self.sp = sensor_params or SensorParams()
        self.tp = track_params or TrackParams()
        self.rw = reward_weights or RewardWeights()
        self.dr = domain_rand
        self.max_episode_steps = max_episode_steps

        self.rng = np.random.default_rng(seed)
        self.dynamics = BicycleDynamics(self.cp)
        self.sensor_model = SensorModel(self.cp, self.sp, self.rng)
        self.fsm = FSMController()

        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(ACTION_DIM,), dtype=np.float32
        )

        self._obs_history = []
        self._state = None
        self._track = None
        self._step_count = 0
        self._prev_progress = 0.0
        self._prev_idx = 0
        self._action_buffer = []
        self._steer_buffer = []
        self._throttle_buffer = []
        self._delayed_steer = 0.0
        self._delayed_throttle = 0.0
        self._last_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self._episode_return = 0.0
        self._lap_complete = False
        self._base_cp = CarParams()  # keep baseline for DR reset

    # ------------------------------------------------------------------
    def _apply_domain_randomization(self):
        if self.dr is None:
            return
        dr = self.dr
        # Reset to baseline then perturb
        self.cp = CarParams(
            **{k: getattr(self._base_cp, k) for k in self._base_cp.__dict__}
        )
        self.cp.mu_long = self.rng.uniform(*dr.mu_range)
        self.cp.mu_lat = self.cp.mu_long
        self.cp.battery_voltage = self.rng.uniform(*dr.battery_range)
        self.cp.mass = self.rng.uniform(*dr.mass_range)
        self.cp.motor_kv = self.rng.uniform(*dr.motor_kv_range)
        self.cp.steer_max_rad = self.rng.uniform(*dr.steer_max_range_rad)
        self.cp.action_latency = self.rng.uniform(*dr.action_latency_range)
        self.dynamics = BicycleDynamics(self.cp)
        self.sensor_model.cp = self.cp

    def _unpack_action(self, action: np.ndarray) -> PolicyMods:
        a = np.clip(action, -1.0, 1.0)
        return PolicyMods(
            line_offset=      float(a[0]),                      # ∈ [-1, +1]
            speed_scale=      float(0.9 + 0.2 * (a[1] + 1)),   # ∈ [0.9, 1.3]
            brake_aggression= float(0.5 * (a[2] + 1)),          # ∈ [0, 1]
            # FIX: was 0.65 + 0.175*(a+1) → [0.65, 1.0]. Now matches header [0.3, 1.0]
            apex_speed_frac=  float(0.3 + 0.35 * (a[3] + 1)),  # ∈ [0.3, 1.0]
            # FIX: was 0.15*a → [-0.15, 0.15]. Now matches header [-0.3, 0.3]
            steer_bias=       float(0.3 * a[4]),                # ∈ [-0.3, 0.3]
            mode_override=    float(0.5 * (a[5] + 1)),          # ∈ [0, 1]
        )

    def _build_obs(self, sensors) -> np.ndarray:
        feats = np.zeros(FEAT_DIM, dtype=np.float32)
        # 0-1: Luna right/left raw, normalized
        feats[0] = (np.clip(sensors.luna_r_raw / 2000.0, 0, 1) * 2 - 1
                    if sensors.luna_r_raw < 0xFFFF else 1.0)
        feats[1] = (np.clip(sensors.luna_l_raw / 2000.0, 0, 1) * 2 - 1
                    if sensors.luna_l_raw < 0xFFFF else 1.0)
        # 2: IR front
        feats[2] = (np.clip(sensors.ir_front / 300.0, 0, 1) * 2 - 1
                    if sensors.ir_front < 0xFFFF else 1.0)
        # 3: Lidar runway
        feats[3] = np.clip(sensors.lidar_runway / 4000.0, 0, 1) * 2 - 1
        # 4: Curvature (signed)
        sign_map = {0: 0, 1: -1, 2: 1}
        feats[4] = np.clip(sign_map[sensors.lidar_curv_sign] *
                            sensors.lidar_curv_mag / 255.0, -1, 1)
        # 5-8: FSM state one-hot
        for i, st in enumerate([T_STRAIGHT, T_ENTRY, T_APEX, T_EXIT]):
            feats[5 + i] = 1.0 if self.fsm.s.t_st == st else 0.0
        # 9: turn direction
        turn_map = {0: 0.0, 1: -1.0, 2: 1.0}
        feats[9] = turn_map.get(self.fsm.s.turn_dir, 0.0)
        # 10: normalized bump state (0 or 1 indicator)
        feats[10] = 1.0 if (sensors.bump_fl or sensors.bump_fr) else 0.0

        self._obs_history.append(feats)
        while len(self._obs_history) < FRAME_STACK:
            self._obs_history.append(feats.copy())
        if len(self._obs_history) > FRAME_STACK:
            self._obs_history = self._obs_history[-FRAME_STACK:]
        return np.concatenate(self._obs_history).astype(np.float32)

    # ------------------------------------------------------------------
    def reset(self, *, seed: Optional[int] = None,
              options: Optional[Dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.sensor_model.rng = self.rng

        self._apply_domain_randomization()
        self.sensor_model.reset_episode(self.dr)

        self._track = generate_track(self.rng, self.tp)

        # Start pose: use averaged tangent over a window so heading isn't
        # polluted by discretization. Open tracks start at the launch ramp
        # entrance (index 5), closed tracks start at index 0 (spline start).
        if self._track.closed:
            start_idx = 0
        else:
            start_idx = 5
        start_pos = self._track.centerline[start_idx]
        n = len(self._track.centerline)
        if self._track.closed:
            # Wrap-around tangent window
            back = self._track.centerline[(start_idx - 4) % n]
            fwd = self._track.centerline[(start_idx + 4) % n]
        else:
            back = self._track.centerline[max(0, start_idx - 4)]
            fwd = self._track.centerline[min(n - 1, start_idx + 4)]
        start_yaw = float(np.arctan2(fwd[1] - back[1], fwd[0] - back[0]))
        self._state = CarState(
            x=float(start_pos[0]), y=float(start_pos[1]),
            yaw=start_yaw, vx=0.0, vy=0.0, yaw_rate=0.0,
            steer_angle=0.0, throttle_state=0.0,
        )

        self.fsm.reset()
        self._obs_history = []
        self._step_count = 0
        self._prev_progress = 0.0
        self._prev_idx = start_idx
        self._start_idx = start_idx
        self._start_pos = start_pos.copy()
        self._left_start = False   # set True once car has moved away
        self._action_buffer = []
        self._steer_buffer = []
        self._throttle_buffer = []
        self._delayed_steer = 0.0
        self._delayed_throttle = 0.0
        self._last_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self._episode_return = 0.0
        self._lap_complete = False

        sensors = self.sensor_model.read(self._state, self._track)
        obs = self._build_obs(sensors)
        return obs, {}

    # ------------------------------------------------------------------
    def step(self, action: np.ndarray):
        self._step_count += 1

        # Policy-level latency (stale PolicyMods: represents inference + CAN delay)
        self._action_buffer.append(action.copy())
        latency_steps = max(1, int(self.cp.action_latency / self.cp.controller_dt))
        while len(self._action_buffer) > latency_steps:
            self._last_action = self._action_buffer.pop(0)

        mods = self._unpack_action(self._last_action)

        sensors = self.sensor_model.read(self._state, self._track)
        now_ms = int(self._step_count * self.cp.controller_dt * 1000)
        throttle_cmd, steer_cmd = self.fsm.step(sensors, mods, now_ms)

        # Actuator-level latency — steer and throttle have different
        # pipeline delays on the real car. Measured: steer 40ms, throttle 20ms.
        self._steer_buffer.append(steer_cmd)
        self._throttle_buffer.append(throttle_cmd)
        steer_lat_steps = max(1, int(self.cp.steer_latency / self.cp.controller_dt))
        throttle_lat_steps = max(1, int(self.cp.throttle_latency / self.cp.controller_dt))
        while len(self._steer_buffer) > steer_lat_steps:
            self._delayed_steer = self._steer_buffer.pop(0)
        while len(self._throttle_buffer) > throttle_lat_steps:
            self._delayed_throttle = self._throttle_buffer.pop(0)

        steer_cmd = self._delayed_steer
        throttle_cmd = self._delayed_throttle

        # Substep physics
        steps_per_ctrl = max(1, int(self.cp.controller_dt / self.cp.sim_dt))
        for _ in range(steps_per_ctrl):
            self._state = self.dynamics.step(self._state, steer_cmd, throttle_cmd)

        # Progress
        pos = np.array([self._state.x, self._state.y])
        new_progress, new_idx = progress_along(self._track, pos, self._prev_idx)
        # d_progress: handle wraparound for closed tracks.
        if self._track.closed:
            # If we wrapped (new_progress tiny, prev_progress near total), treat
            # the wrap as positive progress
            if new_progress < self._prev_progress - self._track.total_length / 2:
                d_progress = (self._track.total_length - self._prev_progress
                              + new_progress)
            else:
                d_progress = new_progress - self._prev_progress
        else:
            d_progress = new_progress - self._prev_progress
        self._prev_progress = new_progress
        self._prev_idx = new_idx

        terminated = False
        truncated = False
        crashed = bool(sensors.bump_fl or sensors.bump_fr)
        if crashed:
            terminated = True
        if self._step_count >= self.max_episode_steps:
            truncated = True

        # Lap completion differs by track style.
        if self._track.closed:
            # Mark that we've left start area (need to move at least
            # 1 corridor-width away from start before lap can complete)
            d_from_start = np.linalg.norm(pos - self._start_pos)
            if not self._left_start and d_from_start > self._track.width * 1.5:
                self._left_start = True
            # Lap complete when we return to near start after having left
            if (self._left_start and d_from_start < self._track.width * 0.8
                and self._step_count > 30):
                self._lap_complete = True
                terminated = True
        else:
            # Open track: reach end of centerline
            if new_idx >= len(self._track.centerline) - 3:
                self._lap_complete = True
                terminated = True

        # Reward
        aggression = mods.brake_aggression  # we repurpose this as rl aggression knob
        reward = 0.0
        reward += self.rw.progress * d_progress
        reward += self.rw.time_penalty
        # Speed reward (scaled by aggression)
        reward += (self.rw.aggression_speed_bonus *
                   (0.5 + 0.5 * aggression) * self._state.speed / 3.0)
        if crashed:
            reward += self.rw.crash
        # Wall proximity
        min_wall = min(
            sensors.luna_r_raw if sensors.luna_r_raw < 0xFFFF else 9999,
            sensors.luna_l_raw if sensors.luna_l_raw < 0xFFFF else 9999,
        ) / 1000.0
        threshold = self.rw.wall_proximity_threshold * (
            1.0 + self.rw.aggression_wall_relax * aggression
        )
        if min_wall < threshold:
            reward += self.rw.wall_proximity * (threshold - min_wall) / threshold
        # Slip
        slip = self.dynamics.slip_indicator(self._state)
        if slip > 0.8:
            reward += self.rw.slip_penalty * (slip - 0.8) * 5
        # Lap bonus
        if self._lap_complete:
            time_taken = self._step_count * self.cp.controller_dt
            reward += max(0.0, self.rw.lap_complete_bonus_base +
                          self.rw.lap_complete_time_coef * time_taken)

        self._episode_return += reward

        obs = self._build_obs(sensors)
        info = {
            'progress': new_progress,
            'progress_frac': new_progress / max(self._track.total_length, 1e-6),
            'speed': self._state.speed,
            'slip': slip,
            'crashed': crashed,
            'lap_complete': self._lap_complete,
            'fsm_state': self.fsm.s.t_st,
            'aggression': aggression,
            'episode_return': self._episode_return,
            'step': self._step_count,
        }
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    def render(self):
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            from matplotlib.patches import Rectangle
            import matplotlib.transforms as mtrans
        except ImportError:
            return None

        fig, ax = plt.subplots(figsize=(8, 8), dpi=80)
        ax.plot(self._track.left_wall[:, 0], self._track.left_wall[:, 1],
                'k-', linewidth=1)
        ax.plot(self._track.right_wall[:, 0], self._track.right_wall[:, 1],
                'k-', linewidth=1)
        ax.plot(self._track.centerline[:, 0], self._track.centerline[:, 1],
                'b--', linewidth=0.5, alpha=0.4)
        s = self._state
        car = Rectangle((-self.cp.length / 2, -self.cp.width / 2),
                         self.cp.length, self.cp.width,
                         facecolor='red', alpha=0.7)
        t = mtrans.Affine2D().rotate(s.yaw).translate(s.x, s.y) + ax.transData
        car.set_transform(t)
        ax.add_patch(car)
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
        ax.set_title(f'Speed={s.speed:.2f}m/s  FSM={self.fsm.s.t_st}')
        fig.canvas.draw()
        img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        plt.close(fig)
        return img