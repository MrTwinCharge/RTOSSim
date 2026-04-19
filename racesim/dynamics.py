"""
dynamics.py — Single-track bicycle model with friction ellipse.

Model choices:
- Combined slip via friction ellipse. Tire generates force proportional to
  slip (linear regime) up to μ*Fz, then saturates.
- At very low speeds (<0.3 m/s) blend to kinematic bicycle to avoid the
  1/vx singularity in slip-angle computation.
- Motor modeled as: F_drive = k_motor * throttle * V_batt * (1 - v/v_roll)
  where k_motor is auto-calibrated to give a target top speed.
"""
from dataclasses import dataclass
import numpy as np
from .config import CarParams


G = 9.81


@dataclass
class CarState:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    yaw_rate: float = 0.0
    steer_angle: float = 0.0
    throttle_state: float = 0.0

    def to_vec(self) -> np.ndarray:
        return np.array([self.x, self.y, self.yaw, self.vx, self.vy,
                         self.yaw_rate, self.steer_angle, self.throttle_state],
                        dtype=np.float64)

    @classmethod
    def from_vec(cls, v: np.ndarray) -> "CarState":
        return cls(*v.tolist())

    @property
    def speed(self) -> float:
        return float(np.hypot(self.vx, self.vy))


class BicycleDynamics:
    def __init__(self, params: CarParams):
        self.p = params
        self.a = params.wheelbase - params.cg_from_rear
        self.b = params.cg_from_rear
        # Cornering stiffness per axle (N/rad), tuned for RC car scale
        self.C_f = 25.0
        self.C_r = 30.0
        W = params.mass * G
        self.Fz_f = W * self.b / params.wheelbase
        self.Fz_r = W * self.a / params.wheelbase

        # Calibrate motor force constant to hit a target top speed at full throttle.
        # At v_top, F_drive = F_resist.  F_drive = k_motor * V_batt * (1 - v_top/v_roll)
        # We pick v_roll = 1.1 * v_top so F_drive(v_top) is small but nonzero.
        target_top = 1.89     # m/s — real car measured top speed at 100% duty
        self.v_roll = target_top * 1.1
        eff_at_top = 1.0 - target_top / self.v_roll    # = 1/11
        F_resist_top = (0.5 * 1.2 * params.drag_coefficient *
                         params.frontal_area * target_top**2 +
                         params.rolling_resistance * params.mass * G)
        self.k_motor = F_resist_top / (params.battery_voltage * eff_at_top)

    def _motor_force(self, throttle: float, vx: float) -> float:
        p = self.p
        # Driving: force rolls off with speed (back-EMF proxy)
        # Braking (throttle opposite to velocity): no rolloff — full braking force
        if throttle * vx >= 0:
            eff = max(0.0, 1.0 - abs(vx) / self.v_roll)
            return throttle * p.battery_voltage * self.k_motor * eff
        else:
            return throttle * p.battery_voltage * self.k_motor

    def _resistance_force(self, vx: float) -> float:
        p = self.p
        F_aero = 0.5 * 1.2 * p.drag_coefficient * p.frontal_area * vx * abs(vx)
        if vx > 0:
            F_roll = p.rolling_resistance * p.mass * G
        elif vx < 0:
            F_roll = -p.rolling_resistance * p.mass * G
        else:
            F_roll = 0.0
        return F_aero + F_roll

    def _tire_forces(self, vx: float, vy: float, yaw_rate: float,
                     delta: float, Fx_demand: float):
        p = self.p
        if abs(vx) < 0.1:
            Fx_max = p.mu_long * self.Fz_r
            return float(np.clip(Fx_demand, -Fx_max, Fx_max)), 0.0, 0.0

        alpha_f = np.arctan2(vy + self.a * yaw_rate, vx) - delta
        alpha_r = np.arctan2(vy - self.b * yaw_rate, vx)
        alpha_f = np.clip(alpha_f, -0.5, 0.5)
        alpha_r = np.clip(alpha_r, -0.5, 0.5)

        Fy_f_lin = -self.C_f * alpha_f
        Fy_r_lin = -self.C_r * alpha_r

        Fy_f_max = p.mu_lat * self.Fz_f
        Fy_f = np.clip(Fy_f_lin, -Fy_f_max, Fy_f_max)

        Fx_max_rear = p.mu_long * self.Fz_r
        Fx_r = np.clip(Fx_demand, -Fx_max_rear, Fx_max_rear)
        long_frac = (Fx_r / Fx_max_rear) ** 2
        lat_avail_rear = p.mu_lat * self.Fz_r * np.sqrt(max(0.0, 1.0 - long_frac))
        Fy_r = np.clip(Fy_r_lin, -lat_avail_rear, lat_avail_rear)
        return Fx_r, Fy_f, Fy_r

    def _deriv(self, state: CarState, steer_cmd: float,
               throttle_cmd: float) -> np.ndarray:
        p = self.p
        # Lag on servo and motor commands
        steer_target = np.clip(steer_cmd, -1.0, 1.0) * p.steer_max_rad
        dsteer = (steer_target - state.steer_angle) / p.steer_time_constant
        thr_target = np.clip(throttle_cmd, -1.0, 1.0)
        dthrottle = (thr_target - state.throttle_state) / p.motor_time_constant

        delta = state.steer_angle
        thr = state.throttle_state

        Fx_motor = self._motor_force(thr, state.vx)
        F_resist = self._resistance_force(state.vx)
        Fx_demand = Fx_motor - F_resist

        v_total = state.speed
        kin_weight = np.clip((0.3 - v_total) / 0.3, 0.0, 1.0)

        if kin_weight > 0.99:
            dx = state.vx * np.cos(state.yaw) - state.vy * np.sin(state.yaw)
            dy = state.vx * np.sin(state.yaw) + state.vy * np.cos(state.yaw)
            dvx = Fx_demand / p.mass
            dvy = -state.vy / 0.05
            yaw_target = state.vx * np.tan(delta) / p.wheelbase
            domega = (yaw_target - state.yaw_rate) / 0.05
            dyaw = state.yaw_rate
        else:
            Fx_r, Fy_f, Fy_r = self._tire_forces(
                state.vx, state.vy, state.yaw_rate, delta, Fx_demand
            )
            m = p.mass
            Iz = p.yaw_inertia
            dx = state.vx * np.cos(state.yaw) - state.vy * np.sin(state.yaw)
            dy = state.vx * np.sin(state.yaw) + state.vy * np.cos(state.yaw)
            dyaw = state.yaw_rate
            dvx = (Fx_r - Fy_f * np.sin(delta)) / m + state.vy * state.yaw_rate
            dvy = (Fy_f * np.cos(delta) + Fy_r) / m - state.vx * state.yaw_rate
            domega = (self.a * Fy_f * np.cos(delta) - self.b * Fy_r) / Iz

            if kin_weight > 0.0:
                yaw_target = state.vx * np.tan(delta) / p.wheelbase
                domega_kin = (yaw_target - state.yaw_rate) / 0.05
                dvy_kin = -state.vy / 0.05
                domega = (1 - kin_weight) * domega + kin_weight * domega_kin
                dvy = (1 - kin_weight) * dvy + kin_weight * dvy_kin

        return np.array([dx, dy, dyaw, dvx, dvy, domega, dsteer, dthrottle])

    def step(self, state: CarState, steer_cmd: float,
             throttle_cmd: float, dt: float | None = None) -> CarState:
        if dt is None:
            dt = self.p.sim_dt
        v = state.to_vec()

        def f(vv):
            return self._deriv(CarState.from_vec(vv), steer_cmd, throttle_cmd)

        k1 = f(v)
        k2 = f(v + 0.5 * dt * k1)
        k3 = f(v + 0.5 * dt * k2)
        k4 = f(v + dt * k3)
        v_new = v + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        s_new = CarState.from_vec(v_new)
        # Cap against integrator blowup
        s_new.yaw_rate = float(np.clip(s_new.yaw_rate, -10.0, 10.0))
        s_new.vy = float(np.clip(s_new.vy, -3.0, 3.0))
        spd = s_new.speed
        if spd > self.p.max_speed_cap:
            scale = self.p.max_speed_cap / spd
            s_new.vx *= scale
            s_new.vy *= scale
        return s_new

    def slip_indicator(self, state: CarState) -> float:
        p = self.p
        if abs(state.vx) < 0.1:
            return 0.0
        alpha_r = np.arctan2(state.vy - self.b * state.yaw_rate, state.vx)
        alpha_f = np.arctan2(state.vy + self.a * state.yaw_rate, state.vx) - state.steer_angle
        crit_f = p.mu_lat * self.Fz_f / self.C_f
        crit_r = p.mu_lat * self.Fz_r / self.C_r
        return float(min(1.0, max(abs(alpha_f) / crit_f, abs(alpha_r) / crit_r)))
