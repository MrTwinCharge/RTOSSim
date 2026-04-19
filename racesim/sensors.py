"""
sensors.py — Synthetic sensor models matching the real car's hardware.

Ray index convention (matches sensor board firmware):
  ray 135 = forward (+x body)
  ray 270 = left    (+y body)
  ray 405 = rear    (-x body)
  ray 0   = right   (-y body)

Sectors processed by the sensor board, mirrored here:
  Forward cone:     135 ± FWD_SPAN
  Left wall:        LEFT_LO..LEFT_HI   (≈ ray 270)
  Right wall:       [RIGHT_LO..539] ∪ [0..RIGHT_HI]  (wraps around 0)
"""
from dataclasses import dataclass
import numpy as np
from .config import SensorParams, CarParams, DomainRandomization
from .dynamics import CarState
from .track import Track, wall_segments


def _ray_segments_intersect(origin, direction, max_range, segs):
    p = segs[:, 0, :]
    q = segs[:, 1, :]
    r = q - p
    det = -direction[0] * r[:, 1] + direction[1] * r[:, 0]
    mask = np.abs(det) > 1e-9
    out = np.full(len(segs), np.inf)
    if not mask.any():
        return max_range
    b = (p - origin)[mask]
    det_m = det[mask]
    t = (-b[:, 0] * r[mask, 1] + r[mask, 0] * b[:, 1]) / det_m
    u = (direction[0] * b[:, 1] - direction[1] * b[:, 0]) / det_m
    valid = (t >= 0) & (u >= 0) & (u <= 1) & (t <= max_range)
    out[np.where(mask)[0][valid]] = t[valid]
    hit = out.min()
    return float(hit) if hit < max_range else max_range


def _ray_segments_intersect_batch(origins, directions, max_range, segs):
    R = len(origins)
    M = len(segs)
    if M == 0:
        return np.full(R, max_range)
    p = segs[:, 0, :]
    q = segs[:, 1, :]
    r = q - p
    d = directions[:, None, :]
    o = origins[:, None, :]
    det = -d[..., 0] * r[None, :, 1] + d[..., 1] * r[None, :, 0]
    valid_det = np.abs(det) > 1e-9
    b = p[None, :, :] - o
    t = (-b[..., 0] * r[None, :, 1] + r[None, :, 0] * b[..., 1])
    u = (d[..., 0] * b[..., 1] - d[..., 1] * b[..., 0])
    safe_det = np.where(valid_det, det, 1.0)
    t = t / safe_det
    u = u / safe_det
    valid = valid_det & (t >= 0) & (u >= 0) & (u <= 1) & (t <= max_range)
    t_masked = np.where(valid, t, np.inf)
    nearest = t_masked.min(axis=1)
    return np.where(nearest < max_range, nearest, max_range)


@dataclass
class SensorReadings:
    luna_r_raw: int       # mm, 0xFFFF = no return
    luna_l_raw: int
    ir_front: int         # mm
    lidar_rays: np.ndarray
    lidar_runway: int     # mm (forward cone min)
    lidar_curv_mag: int   # 0..255
    lidar_curv_sign: int  # 0=straight, 1=left turn, 2=right turn
    lidar_left: int       # mm
    lidar_right: int      # mm
    bump_fl: int
    bump_fr: int


class SensorModel:
    def __init__(self, car_params: CarParams, sensor_params: SensorParams,
                 rng: np.random.Generator):
        self.cp = car_params
        self.sp = sensor_params
        self.rng = rng
        self._seg_cache = None
        self._seg_cache_id = None
        self.luna_bias_r = 0.0
        self.luna_bias_l = 0.0
        self.ir_bias = 0.0
        self.noise_scale = 1.0

    def reset_episode(self, rand: DomainRandomization = None):
        if rand is None:
            self.luna_bias_r = 0.0
            self.luna_bias_l = 0.0
            self.ir_bias = 0.0
            self.noise_scale = 1.0
            return
        self.luna_bias_r = self.rng.uniform(*rand.luna_bias_range)
        self.luna_bias_l = self.rng.uniform(*rand.luna_bias_range)
        self.ir_bias = self.rng.uniform(*rand.ir_bias_range)
        self.noise_scale = self.rng.uniform(*rand.sensor_noise_scale_range)

    def _get_segs(self, track: Track):
        if id(track) != self._seg_cache_id:
            self._seg_cache = wall_segments(track)
            self._seg_cache_id = id(track)
        return self._seg_cache

    def _luna_reading(self, state: CarState, track: Track, side: str) -> int:
        sp = self.sp
        # side_sign: +1 = left pod, -1 = right pod
        side_sign = +1.0 if side == 'left' else -1.0
        # Luna angle: left pod aims to the LEFT of heading, right pod to the RIGHT
        angle_off = side_sign * sp.luna_angle_rad
        ray_angle = state.yaw + angle_off

        fwd = np.array([np.cos(state.yaw), np.sin(state.yaw)])
        perp = np.array([-np.sin(state.yaw), np.cos(state.yaw)])  # left perp
        # Real car: x=0.095, y=±0.097 (measured)
        origin = (np.array([state.x, state.y])
                  + sp.luna_x_offset * fwd
                  + side_sign * sp.luna_y_offset * perp)
        direction = np.array([np.cos(ray_angle), np.sin(ray_angle)])
        segs = self._get_segs(track)
        d = _ray_segments_intersect(origin, direction, sp.luna_max_range, segs)

        if self.rng.random() < sp.luna_dropout_prob:
            return 0xFFFF
        d += self.rng.normal(0, sp.luna_noise_std * self.noise_scale)
        bias = self.luna_bias_l if side == 'left' else self.luna_bias_r
        d += bias
        d = max(sp.luna_min_range, min(sp.luna_max_range, d))
        return int(d * 1000.0)

    def _ir_reading(self, state: CarState, track: Track) -> int:
        sp = self.sp
        fwd = np.array([np.cos(state.yaw), np.sin(state.yaw)])
        # Real car: IR at x=0.264 (measured)
        origin = np.array([state.x, state.y]) + sp.ir_x_offset * fwd
        segs = self._get_segs(track)
        d = _ray_segments_intersect(origin, fwd, sp.ir_max_range * 2, segs)
        if d < sp.ir_min_range or d > sp.ir_max_range:
            return 0xFFFF
        d += self.rng.normal(0, sp.ir_noise_std * self.noise_scale) + self.ir_bias
        return int(max(sp.ir_min_range, min(sp.ir_max_range, d)) * 1000.0)

    def _lidar_rays(self, state: CarState, track: Track) -> np.ndarray:
        sp = self.sp
        fwd = np.array([np.cos(state.yaw), np.sin(state.yaw)])
        # Real car: Lidar at x=0.213 (measured)
        origin = np.array([state.x, state.y]) + sp.lidar_x_offset * fwd
        origins = np.tile(origin, (sp.lidar_num_rays, 1))
        # Construct angles so that ray 135 points along body +x (forward).
        # In world frame: ray_angle_world = state.yaw + local_angle
        # With 540 rays spanning 2π, per-ray = 2π/540.
        # We want local_angle[135] = 0, local_angle[270] = +π/2 (left),
        # local_angle[0] = -π/2 (right), local_angle[405] = π (rear).
        # So local_angle[i] = (i - 135) * (2π / 540).
        i = np.arange(sp.lidar_num_rays)
        local_angles = (i - sp.lidar_fwd_center) * (2 * np.pi / sp.lidar_num_rays)
        global_angles = state.yaw + local_angles
        directions = np.stack([np.cos(global_angles),
                                np.sin(global_angles)], axis=1)
        segs = self._get_segs(track)
        d = _ray_segments_intersect_batch(origins, directions,
                                           sp.lidar_max_range, segs)
        d = d + self.rng.normal(0, sp.lidar_noise_std * self.noise_scale,
                                 size=d.shape)
        drops = self.rng.random(size=d.shape) < sp.lidar_dropout_prob
        d[drops] = sp.lidar_max_range
        return d

    def _process_lidar(self, rays: np.ndarray) -> tuple:
        """Match sensor board AnalyzeLidarGeometry exactly."""
        sp = self.sp
        MIN_VALID = 0.020
        MAX_VALID = 4.000
        FWD = sp.lidar_fwd_center

        def sector_min2nd(lo, hi):
            m1, m2 = np.inf, np.inf
            for i in range(lo, hi + 1):
                v = rays[i]
                if MIN_VALID <= v <= MAX_VALID:
                    if v < m1:
                        m2 = m1; m1 = v
                    elif v < m2:
                        m2 = v
            if m2 == np.inf:
                return m1 if m1 != np.inf else sp.lidar_max_range
            return m2

        def sector_min2nd_wrap(lo1, hi1, lo2, hi2):
            m1, m2 = np.inf, np.inf
            for rng_ in (range(lo1, hi1 + 1), range(lo2, hi2 + 1)):
                for i in rng_:
                    v = rays[i]
                    if MIN_VALID <= v <= MAX_VALID:
                        if v < m1:
                            m2 = m1; m1 = v
                        elif v < m2:
                            m2 = v
            if m2 == np.inf:
                return m1 if m1 != np.inf else sp.lidar_max_range
            return m2

        runway = sector_min2nd(FWD - sp.lidar_fwd_span_runway,
                                FWD + sp.lidar_fwd_span_runway)

        # Curvature: weighted forward-arc asymmetry.
        # Firmware: sum l/r rays for i=1..30 with weight=(31-i), using
        # indices FWD_CENTER ± i. Sign convention: asym = rightAvg - leftAvg
        # positive => right-turn ahead.
        # In our mapping: FWD+i points right of forward (since increasing
        # index goes CCW... wait, let's verify.
        # local_angle[FWD+i] = +i * (2π/540)  (small positive)
        # positive local angle rotates CCW from +x, so local +y, which is LEFT.
        # So FWD+i points LEFT-of-forward, not right!
        # Therefore to match firmware convention we compute:
        #   leftAvg  = avg of rays[FWD+i]   (left side)
        #   rightAvg = avg of rays[FWD-i]   (right side)
        # and asym = rightAvg - leftAvg => positive => right side more open
        #                                   => right turn ahead
        left_sum = right_sum = 0.0
        left_cnt = right_cnt = 0
        for ii in range(1, sp.lidar_fwd_span_curv + 1):
            vL = rays[FWD + ii]   # left side
            vR = rays[FWD - ii]   # right side
            w = sp.lidar_fwd_span_curv + 1 - ii
            if MIN_VALID <= vL <= MAX_VALID:
                left_sum += vL * w
                left_cnt += w
            if MIN_VALID <= vR <= MAX_VALID:
                right_sum += vR * w
                right_cnt += w
        if left_cnt > 0 and right_cnt > 0:
            left_avg = left_sum / left_cnt
            right_avg = right_sum / right_cnt
            asym = right_avg - left_avg   # + => right turn ahead
            curv_scaled = asym * 1000.0 / 6.0
            curv = int(np.clip(curv_scaled, -255, 255))
        else:
            curv = 0
        mag = abs(curv)
        if mag < 20:
            sign = 0
        elif curv < 0:
            sign = 1  # left turn ahead
        else:
            sign = 2  # right turn ahead

        left_mm = sector_min2nd(sp.lidar_left_lo, sp.lidar_left_hi)
        # Right sector wraps 0
        right_mm = sector_min2nd_wrap(
            sp.lidar_right_lo, sp.lidar_num_rays - 1,
            0, sp.lidar_right_hi
        )

        return (int(runway * 1000.0), int(mag), int(sign),
                int(left_mm * 1000.0), int(right_mm * 1000.0))

    def _bump_switches(self, state: CarState, track: Track) -> tuple:
        sp = self.sp
        fwd = np.array([np.cos(state.yaw), np.sin(state.yaw)])
        perp = np.array([-np.sin(state.yaw), np.cos(state.yaw)])
        front = np.array([state.x, state.y]) + (sp.ir_x_offset + 0.015) * fwd
        fl = front + 0.4 * self.cp.width * perp
        fr = front - 0.4 * self.cp.width * perp
        segs = self._get_segs(track)

        def near_wall(pt):
            p1 = segs[:, 0, :]
            p2 = segs[:, 1, :]
            v = p2 - p1
            w = pt - p1
            c1 = (w * v).sum(axis=1)
            c2 = (v * v).sum(axis=1)
            c2 = np.where(c2 < 1e-9, 1.0, c2)
            t = np.clip(c1 / c2, 0.0, 1.0)
            closest = p1 + t[:, None] * v
            d = np.linalg.norm(pt - closest, axis=1)
            return d.min() < 0.02
        return int(near_wall(fl)), int(near_wall(fr))

    def read(self, state: CarState, track: Track) -> SensorReadings:
        luna_r = self._luna_reading(state, track, 'right')
        luna_l = self._luna_reading(state, track, 'left')
        ir = self._ir_reading(state, track)
        rays = self._lidar_rays(state, track)
        runway, cmag, csign, l_mm, r_mm = self._process_lidar(rays)
        bfl, bfr = self._bump_switches(state, track)
        return SensorReadings(
            luna_r_raw=luna_r, luna_l_raw=luna_l, ir_front=ir,
            lidar_rays=rays,
            lidar_runway=runway, lidar_curv_mag=cmag,
            lidar_curv_sign=csign, lidar_left=l_mm, lidar_right=r_mm,
            bump_fl=bfl, bump_fr=bfr,
        )
