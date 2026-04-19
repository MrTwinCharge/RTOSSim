"""
track.py — Procedural corridor tracks.

Two generation styles:

  * 'open'   — legacy racesim style. Open corridor with 1.5m straight launch
               ramp, random straight/arc segments. Car starts at the launch
               and completes when it reaches the end. Good for simple
               wall-following verification.

  * 'closed' — f1tenth-style smooth closed loop. Random control points on
               a circle, radially perturbed, connected by a periodic cubic
               spline. Car starts anywhere on the loop and "completes" on
               returning to start. Much more realistic racing geometry.

Both produce the same `Track` dataclass (line-segment walls + centerline),
so sensors/FSM/env don't care which was used.

Both:
  * CONSTANT corridor width per episode
  * width fixed via TrackParams.corridor_width, or sampled [min, max]
  * difficulty controls shape variety
  * guaranteed non-self-intersecting
"""
from dataclasses import dataclass
from typing import Tuple, Optional
import numpy as np
from .config import TrackParams


@dataclass
class Track:
    left_wall: np.ndarray           # (N, 2)
    right_wall: np.ndarray          # (N, 2)
    centerline: np.ndarray          # (N, 2)
    widths: np.ndarray              # (N,) — constant per episode
    width: float                    # scalar corridor width
    total_length: float
    closed: bool = False            # True for closed-loop tracks


def _offset_point(p: np.ndarray, heading: float, perp_dist: float) -> np.ndarray:
    return p + perp_dist * np.array([-np.sin(heading), np.cos(heading)])


def _segments_intersect(p1, p2, p3, p4, eps=1e-9):
    d = (p2[0] - p1[0]) * (p4[1] - p3[1]) - (p2[1] - p1[1]) * (p4[0] - p3[0])
    if abs(d) < eps:
        return False
    t = ((p3[0] - p1[0]) * (p4[1] - p3[1]) -
         (p3[1] - p1[1]) * (p4[0] - p3[0])) / d
    u = ((p3[0] - p1[0]) * (p2[1] - p1[1]) -
         (p3[1] - p1[1]) * (p2[0] - p1[0])) / d
    return 0 < t < 1 and 0 < u < 1


# ============================================================================
# CLOSED-LOOP TRACK GENERATION (f1tenth style)
# ============================================================================
# Derived from f1tenth_gym's random_trackgen.py which is itself derived
# from OpenAI CarRacing. Algorithm:
#   1. Place N control points evenly around a circle
#   2. Perturb each control point's radius randomly
#   3. Fit a periodic cubic spline through them
#   4. Sample densely along the spline to get the centerline
#   5. Offset by ±half-corridor to get walls
#   6. Reject if self-intersects; retry with new seed
# ============================================================================

def _periodic_cubic_spline(control_pts: np.ndarray,
                           samples_per_segment: int = 25) -> np.ndarray:
    """
    Periodic cubic spline through control_pts (N, 2). Returns dense samples.
    Uses Catmull-Rom parameterization for periodic behavior.

    Catmull-Rom gives C1 continuity through the control points, and being
    local (each segment uses 4 neighbors) it's simpler than solving a full
    tridiagonal system for a natural periodic cubic spline. Good enough
    for track shape; the critical thing is closure and smoothness.
    """
    n = len(control_pts)
    result = []
    # For each segment i -> i+1, use control points i-1, i, i+1, i+2
    # all with wraparound indexing
    for i in range(n):
        p0 = control_pts[(i - 1) % n]
        p1 = control_pts[i]
        p2 = control_pts[(i + 1) % n]
        p3 = control_pts[(i + 2) % n]
        # Uniform Catmull-Rom
        for t_step in range(samples_per_segment):
            t = t_step / samples_per_segment
            t2 = t * t
            t3 = t2 * t
            # Standard Catmull-Rom basis
            pt = 0.5 * (
                (2 * p1) +
                (-p0 + p2) * t +
                (2*p0 - 5*p1 + 4*p2 - p3) * t2 +
                (-p0 + 3*p1 - 3*p2 + p3) * t3
            )
            result.append(pt)
    return np.array(result)


def _polyline_self_intersects(pts: np.ndarray,
                              min_gap: int = 5) -> bool:
    """
    Check if the closed polyline self-intersects.
    min_gap skips adjacent segments (they always share endpoints).
    """
    n = len(pts)
    for i in range(n):
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        # Only check non-adjacent segments
        for j in range(i + min_gap, n - (1 if i == 0 else 0)):
            p3 = pts[j]
            p4 = pts[(j + 1) % n]
            if _segments_intersect(p1, p2, p3, p4):
                return True
    return False


def _min_self_distance(pts: np.ndarray, skip: int = 10) -> float:
    """
    Minimum distance between any two non-adjacent points on the polyline.
    Used to ensure walls don't overlap across the corridor width.
    """
    n = len(pts)
    if n == 0: return np.inf
    
    # Subsample for speed
    sub_pts = pts[::2]
    n_sub = len(sub_pts)
    
    if n_sub == 0: return np.inf

    # Compute pairwise distances using broadcasting (numpy cdist approach)
    diffs = sub_pts[:, np.newaxis, :] - sub_pts[np.newaxis, :, :]
    dists = np.linalg.norm(diffs, axis=-1)

    # Compute pairwise index distances factoring in wrap-around
    i_idx, j_idx = np.indices((n_sub, n_sub))
    idx_dist = np.abs(2 * i_idx - 2 * j_idx)
    wrap_dist = np.minimum(idx_dist, n - idx_dist)

    # Mask out pairs that are within the `skip` threshold
    mask = wrap_dist >= skip
    if not np.any(mask):
        return np.inf

    return float(np.min(dists[mask]))


def generate_closed_track(rng: np.random.Generator,
                           params: TrackParams,
                           max_attempts: int = 50) -> Track:
    """
    Generate a smooth closed-loop track, f1tenth-style.

    Difficulty maps to:
      num_control_points: more = more twisty
      radial_variation:   bigger = more extreme curves
      base_radius:        track scale
    """
    # Pick corridor width
    if params.corridor_width is not None:
        width = float(params.corridor_width)
    else:
        width = float(rng.uniform(params.corridor_width_min,
                                    params.corridor_width_max))

    difficulty_config = {
        'easy':   dict(n_ctrl=(8, 10),  radial_var=0.25, base_radius=(5, 8)),
        'medium': dict(n_ctrl=(10, 14), radial_var=0.40, base_radius=(4, 7)),
        'hard':   dict(n_ctrl=(12, 18), radial_var=0.55, base_radius=(3, 6)),
    }
    cfg = difficulty_config[params.difficulty]

    for attempt in range(max_attempts):
        n_ctrl = int(rng.integers(cfg['n_ctrl'][0], cfg['n_ctrl'][1] + 1))
        base_r = rng.uniform(*cfg['base_radius'])

        # Evenly spaced base angles
        base_spacing = 2 * np.pi / n_ctrl
        angles = np.linspace(0, 2 * np.pi, n_ctrl, endpoint=False)
        
        # Jitter reduction: ±20% of base spacing
        angles = angles + rng.uniform(-0.2 * base_spacing,
                                        +0.2 * base_spacing,
                                        size=n_ctrl)
        
        # Post-jitter angle enforcement
        angles = np.sort(angles) % (2 * np.pi)
        min_angle_gap = 0.4 * base_spacing
        cumulative_push = 0.0

        for i in range(1, n_ctrl):
            gap = angles[i] - angles[i-1]
            if gap < min_angle_gap:
                push = min_angle_gap - gap
                angles[i] += push
                cumulative_push += push

        # Wrap around gap check (last to first)
        gap = (angles[0] + 2 * np.pi) - angles[-1]
        if gap < min_angle_gap:
            push = min_angle_gap - gap
            cumulative_push += push

        # Fallback to uniform if excessive pushing occurred
        if cumulative_push > 2 * np.pi:
            angles = np.linspace(0, 2 * np.pi, n_ctrl, endpoint=False)
        else:
            angles = angles % (2 * np.pi)

        radii = base_r * (1.0 + cfg['radial_var']
                           * rng.uniform(-1, 1, size=n_ctrl))
        # Ensure min radius > corridor width (otherwise guaranteed self-overlap)
        min_radius = max(width * 1.2, base_r * 0.5)
        radii = np.maximum(radii, min_radius)

        control_pts = np.stack([radii * np.cos(angles),
                                 radii * np.sin(angles)], axis=1)

        # Dense centerline from spline
        centerline = _periodic_cubic_spline(control_pts,
                                              samples_per_segment=25)

        # Reject if centerline comes too close to itself (would make walls overlap)
        min_d = _min_self_distance(centerline, skip=25)
        if min_d < width * 1.1:
            continue

        # Reject if centerline self-intersects, with stricter min_gap
        if _polyline_self_intersects(centerline, min_gap=5):
            continue

        # Compute headings (tangent to centerline)
        headings = []
        for i in range(len(centerline)):
            nxt = centerline[(i + 1) % len(centerline)]
            prv = centerline[(i - 1) % len(centerline)]
            tangent = nxt - prv
            headings.append(np.arctan2(tangent[1], tangent[0]))
        headings = np.array(headings)

        # Build walls
        half = width / 2.0
        left_wall = np.zeros_like(centerline)
        right_wall = np.zeros_like(centerline)
        for i, (p, h) in enumerate(zip(centerline, headings)):
            left_wall[i] = _offset_point(p, h, half)
            right_wall[i] = _offset_point(p, h, -half)

        diffs = np.diff(centerline, axis=0, append=centerline[:1])
        total_len = float(np.linalg.norm(diffs, axis=1).sum())
        widths_arr = np.full(len(centerline), width)

        return Track(
            left_wall=left_wall, right_wall=right_wall,
            centerline=centerline, widths=widths_arr,
            width=width, total_length=total_len, closed=True,
        )

    # Fell through — all attempts failed. Return a simple circle as fallback.
    return _fallback_circle(width, base_r, 80)


def _fallback_circle(width: float, radius: float, n: int) -> Track:
    """Emergency fallback: simple circle of given radius."""
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    centerline = np.stack([radius * np.cos(angles),
                            radius * np.sin(angles)], axis=1)
    headings = angles + np.pi / 2   # tangent direction
    half = width / 2
    left_wall = np.zeros_like(centerline)
    right_wall = np.zeros_like(centerline)
    for i, (p, h) in enumerate(zip(centerline, headings)):
        left_wall[i] = _offset_point(p, h, half)
        right_wall[i] = _offset_point(p, h, -half)
    widths_arr = np.full(n, width)
    total_len = 2 * np.pi * radius
    return Track(left_wall=left_wall, right_wall=right_wall,
                 centerline=centerline, widths=widths_arr,
                 width=width, total_length=total_len, closed=True)


# ============================================================================
# OPEN CORRIDOR TRACK (legacy racesim style)
# ============================================================================

def _candidate_collides(new_pts, new_headings, width,
                         all_pts, all_headings, skip_last=10) -> bool:
    if len(all_pts) < skip_last + 2:
        return False
    half = width / 2.0
    new_left = np.array([_offset_point(p, h, half)
                          for p, h in zip(new_pts, new_headings)])
    new_right = np.array([_offset_point(p, h, -half)
                           for p, h in zip(new_pts, new_headings)])
    exist_cut = max(0, len(all_pts) - skip_last)
    if exist_cut < 2:
        return False
    ex_left = np.array([_offset_point(all_pts[i], all_headings[i], half)
                         for i in range(exist_cut)])
    ex_right = np.array([_offset_point(all_pts[i], all_headings[i], -half)
                          for i in range(exist_cut)])

    def walls_cross(w_new, w_exist):
        for i in range(len(w_new) - 1):
            for j in range(len(w_exist) - 1):
                if _segments_intersect(w_new[i], w_new[i+1],
                                        w_exist[j], w_exist[j+1]):
                    return True
        return False

    if len(all_pts) > skip_last + 20:
        far_cut = len(all_pts) - skip_last - 15
        old_pts = np.array(all_pts[:far_cut])
        min_allowed = width * 1.0
        for np_ in new_pts:
            d = np.linalg.norm(old_pts - np_, axis=1)
            if d.min() < min_allowed:
                return True

    return (walls_cross(new_left, ex_left) or
            walls_cross(new_left, ex_right) or
            walls_cross(new_right, ex_left) or
            walls_cross(new_right, ex_right))


def _curve_points(cur_pt, cur_h, radius, arc_rad, direction, n_samples):
    pts, headings = [], []
    center = cur_pt + radius * np.array([-np.sin(cur_h) * direction,
                                           np.cos(cur_h) * direction])
    for i in range(1, n_samples + 1):
        t = i / n_samples * arc_rad
        local_h = cur_h + t
        new_pt = center + radius * np.array(
            [np.sin(local_h) * direction, -np.cos(local_h) * direction]
        )
        pts.append(new_pt)
        headings.append(local_h)
    return pts, headings


def _straight_points(cur_pt, cur_h, length, n_samples):
    pts, headings = [], []
    step = length / n_samples
    dir_vec = np.array([np.cos(cur_h), np.sin(cur_h)])
    for i in range(1, n_samples + 1):
        pts.append(cur_pt + i * step * dir_vec)
        headings.append(cur_h)
    return pts, headings


def generate_open_track(rng: np.random.Generator,
                         params: TrackParams,
                         max_attempts_per_seg: int = 30) -> Track:
    if params.corridor_width is not None:
        width = float(params.corridor_width)
    else:
        width = float(rng.uniform(params.corridor_width_min,
                                    params.corridor_width_max))

    launch_width = max(width, params.corridor_width_max)
    SPM = params.samples_per_m
    LAUNCH = params.launch_length_m

    pts = [np.array([0.0, 0.0])]
    headings = [0.0]
    per_pt_width = [launch_width]

    n_launch = int(LAUNCH * SPM)
    step = LAUNCH / n_launch
    for i in range(1, n_launch + 1):
        pts.append(np.array([i * step, 0.0]))
        headings.append(0.0)
        per_pt_width.append(launch_width)

    seg_min, seg_max = params.num_segments_range
    num_segs = int(rng.integers(seg_min, seg_max + 1))

    slen_min, slen_max = params.segment_length_range
    rad_min, rad_max = params.curve_radius_range
    arc_min, arc_max = params.curve_arc_deg_range
    curve_p = params.curve_probability
    rad_min = max(rad_min, width * 0.8)

    segs_added = 0
    attempts = 0
    max_total_attempts = num_segs * max_attempts_per_seg

    while segs_added < num_segs and attempts < max_total_attempts:
        attempts += 1
        is_curve = rng.random() < curve_p
        cur_pt = pts[-1].copy()
        cur_h = headings[-1]

        if is_curve:
            radius = rng.uniform(rad_min, rad_max)
            arc_deg = rng.uniform(arc_min, arc_max)
            direction = 1.0 if rng.random() < 0.5 else -1.0
            arc_rad = np.deg2rad(arc_deg) * direction
            n_samples = max(4, int(radius * abs(arc_rad) * SPM))
            new_pts, new_hs = _curve_points(cur_pt, cur_h, radius,
                                              arc_rad, direction, n_samples)
        else:
            length = rng.uniform(slen_min, slen_max)
            n_samples = max(2, int(length * SPM))
            new_pts, new_hs = _straight_points(cur_pt, cur_h, length, n_samples)

        if _candidate_collides(new_pts, new_hs, width,
                                np.array(pts), headings):
            continue

        pts.extend(new_pts)
        headings.extend(new_hs)
        per_pt_width.extend([width] * len(new_pts))
        segs_added += 1

    centerline = np.array(pts)
    widths_arr = np.array(per_pt_width)
    left_wall = np.zeros_like(centerline)
    right_wall = np.zeros_like(centerline)
    for i, p in enumerate(centerline):
        h = headings[i]
        half = widths_arr[i] / 2.0
        left_wall[i] = _offset_point(p, h, half)
        right_wall[i] = _offset_point(p, h, -half)

    diffs = np.diff(centerline, axis=0)
    total_len = float(np.linalg.norm(diffs, axis=1).sum())

    return Track(left_wall=left_wall, right_wall=right_wall,
                 centerline=centerline, widths=widths_arr,
                 width=width, total_length=total_len, closed=False)


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def _discretize_wall_into_blocks(wall: np.ndarray,
                                   centerline: np.ndarray,
                                   width: float,
                                   side_sign: int,
                                   rng: np.random.Generator,
                                   block_length: float,
                                   length_jitter: float,
                                   angle_jitter: float,
                                   gap_prob: float,
                                   gap_range: Tuple[float, float],
                                   back_wall_prob: float,
                                   back_wall_offset_range: Tuple[float, float],
                                   closed: bool) -> np.ndarray:
    """
    Take a smooth wall polyline and replace with a jagged piecewise-linear
    approximation: straight block-length segments with random angular
    misalignment at joints, and random gaps.

    Construction:
      1. Sample block boundaries along arc length.
      2. Compute anchor points ONCE at those boundaries.
      3. Apply small perpendicular jitter to each anchor (shared between
         adjacent blocks — prevents visible steps at joints).
      4. Draw segments between consecutive anchors.
      5. Insert gaps by *shrinking* both affected blocks slightly at the
         shared joint, rather than creating new disconnected endpoints.

    Returns (N, 2, 2) — variable-length list of segments.
    """
    # Cumulative arc length along the smooth wall
    diffs = np.diff(wall, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    total_len = float(seg_lens.sum())
    if closed:
        closing = np.linalg.norm(wall[0] - wall[-1])
        total_len += closing

    # Sample block boundaries along arc length
    s = 0.0
    boundaries = [0.0]
    while s < total_len:
        L = block_length * rng.uniform(1 - length_jitter, 1 + length_jitter)
        s += L
        if s < total_len - 0.5 * block_length:   # prevent tiny last block
            boundaries.append(s)
    boundaries.append(total_len)

    # Convert arc-length boundaries back to (x, y) points on the smooth wall
    def pt_at(arc_s: float) -> np.ndarray:
        if arc_s <= 0:
            return wall[0].copy()
        if arc_s >= total_len:
            return wall[-1].copy() if not closed else wall[0].copy()
        cum = 0.0
        for i, sl in enumerate(seg_lens):
            if cum + sl >= arc_s:
                t = (arc_s - cum) / sl if sl > 0 else 0.0
                return wall[i] + t * (wall[i + 1] - wall[i])
            cum += sl
        return wall[-1].copy()

    anchor_pts = np.array([pt_at(b) for b in boundaries])
    n_anchors = len(anchor_pts)

    # Jitter each interior anchor ONCE — perpendicular to the local tangent.
    # Both adjacent segments share this jittered anchor, so joints stay
    # clean (no visible steps).
    # Max jitter scales with block length and angle_jitter setting.
    max_perp = block_length * np.tan(angle_jitter) * 0.5
    max_perp = min(max_perp, width * 0.15)

    jittered = anchor_pts.copy()
    for i in range(1, n_anchors - (0 if closed else 1)):
        # Use neighboring anchors to compute local tangent
        p_prev = anchor_pts[i - 1]
        p_next = anchor_pts[(i + 1) % n_anchors] if closed else \
                  anchor_pts[min(i + 1, n_anchors - 1)]
        tangent = p_next - p_prev
        L = np.linalg.norm(tangent)
        if L < 1e-6:
            continue
        perp = np.array([-tangent[1], tangent[0]]) / L
        # Bias slightly inward (side_sign) only sometimes — makes the
        # track look like real blocks set by hand, not perfectly smooth
        jitter = rng.normal(0, max_perp * 0.5)
        jitter = np.clip(jitter, -max_perp, max_perp)
        jittered[i] = anchor_pts[i] + perp * jitter

    # For closed: also jitter the wrap anchor
    if closed and n_anchors > 2:
        jittered[0] = jittered[-1] = anchor_pts[0]   # keep seam clean

    # Build segments between consecutive jittered anchors. Insert gaps at
    # joints with probability gap_prob — we shrink both adjacent blocks
    # toward the anchor (symmetric gap, no extra endpoints).
    segments = []
    n_segs = n_anchors - 1
    # Per-joint gap flag. Joint i is between segment i-1 and i (for i=1..n_segs-1).
    joint_has_gap = np.zeros(n_segs + 1, dtype=bool)
    for j in range(1, n_segs):
        if rng.random() < gap_prob:
            joint_has_gap[j] = True

    for i in range(n_segs):
        p_start = jittered[i].copy()
        p_end = jittered[i + 1].copy()
        tangent = p_end - p_start
        L = np.linalg.norm(tangent)
        if L < 1e-6:
            continue
        t_dir = tangent / L

        # Shrink start if there's a gap at the preceding joint
        if joint_has_gap[i]:
            gap_size = rng.uniform(*gap_range)
            if L > 2 * gap_size:
                p_start = p_start + t_dir * (gap_size / 2)
                L = np.linalg.norm(p_end - p_start)

        # Shrink end if there's a gap at the following joint
        if i + 1 < n_segs and joint_has_gap[i + 1]:
            gap_size = rng.uniform(*gap_range)
            if L > 2 * gap_size:
                p_end = p_end - t_dir * (gap_size / 2)

        # Final sanity check on segment length
        if np.linalg.norm(p_end - p_start) < block_length * 0.1:
            continue
        segments.append(np.stack([p_start, p_end]))

        # Back-wall behind gap at the end of this block
        if i + 1 < n_segs and joint_has_gap[i + 1] and \
                rng.random() < back_wall_prob:
            back_offset = rng.uniform(*back_wall_offset_range)
            perp = np.array([-t_dir[1], t_dir[0]]) * side_sign
            gap_size = rng.uniform(*gap_range)
            # Position back wall perpendicular-inward from the gap
            back_mid = (jittered[i + 1] - perp * back_offset)
            back_p1 = back_mid - t_dir * (gap_size * 0.75)
            back_p2 = back_mid + t_dir * (gap_size * 0.75)
            segments.append(np.stack([back_p1, back_p2]))

    if not segments:
        return np.zeros((0, 2, 2))
    return np.array(segments)


def apply_jagged_walls(track: Track,
                        params: TrackParams,
                        rng: np.random.Generator) -> Track:
    """
    Post-process a smooth Track to produce jagged block-wall geometry.
    Returns a new Track with the left_wall/right_wall REPLACED by
    discretized block segments. Note: after this, the walls have irregular
    point counts and are NOT 1:1 with the centerline — wall_segments() must
    be used to get the actual wall geometry.
    """
    left_segs = _discretize_wall_into_blocks(
        track.left_wall, track.centerline, track.width, side_sign=+1,
        rng=rng,
        block_length=params.block_length_m,
        length_jitter=params.block_length_jitter,
        angle_jitter=params.joint_angle_jitter_rad,
        gap_prob=params.gap_probability,
        gap_range=params.gap_size_range_m,
        back_wall_prob=params.gap_back_wall_prob,
        back_wall_offset_range=params.gap_back_wall_offset_m,
        closed=track.closed,
    )
    right_segs = _discretize_wall_into_blocks(
        track.right_wall, track.centerline, track.width, side_sign=-1,
        rng=rng,
        block_length=params.block_length_m,
        length_jitter=params.block_length_jitter,
        angle_jitter=params.joint_angle_jitter_rad,
        gap_prob=params.gap_probability,
        gap_range=params.gap_size_range_m,
        back_wall_prob=params.gap_back_wall_prob,
        back_wall_offset_range=params.gap_back_wall_offset_m,
        closed=track.closed,
    )

    # Store as attributes on Track. We use _jagged_segs as a sentinel:
    # wall_segments() checks for it first and uses it if present.
    new_track = Track(
        left_wall=track.left_wall,    # keep smooth for reference/rendering
        right_wall=track.right_wall,
        centerline=track.centerline,
        widths=track.widths,
        width=track.width,
        total_length=track.total_length,
        closed=track.closed,
    )
    new_track._jagged_left_segs = left_segs    # type: ignore
    new_track._jagged_right_segs = right_segs  # type: ignore
    return new_track


def generate_track(rng: np.random.Generator,
                   params: TrackParams) -> Track:
    """Dispatch to the right generator based on track_style."""
    style = getattr(params, 'track_style', 'closed')
    if style == 'open':
        track = generate_open_track(rng, params)
    elif style == 'closed':
        track = generate_closed_track(rng, params)
    else:
        raise ValueError(f"Unknown track_style: {style}. "
                          "Use 'closed' (default) or 'open'.")

    # Apply jagged-wall post-processing if requested
    if getattr(params, 'jagged_walls', False):
        track = apply_jagged_walls(track, params, rng)

    return track


def wall_segments(track: Track) -> np.ndarray:
    """
    All wall segments as (M, 2, 2).
    If track has jagged-wall segments attached, uses those instead of
    connecting the smooth left/right_wall polylines.
    """
    # Use jagged segments if present
    left_jag = getattr(track, '_jagged_left_segs', None)
    right_jag = getattr(track, '_jagged_right_segs', None)
    if left_jag is not None and right_jag is not None:
        return np.concatenate([left_jag, right_jag], axis=0)

    segs = []
    for wall in (track.left_wall, track.right_wall):
        n = len(wall)
        for i in range(n - 1):
            segs.append([wall[i], wall[i + 1]])
        if track.closed:
            segs.append([wall[n - 1], wall[0]])
    return np.array(segs)


def nearest_centerline_idx(track: Track, pos: np.ndarray) -> int:
    d = np.linalg.norm(track.centerline - pos, axis=1)
    return int(np.argmin(d))


def progress_along(track: Track, pos: np.ndarray,
                   from_idx: int = 0) -> Tuple[float, int]:
    """
    For open tracks: returns (arc length 0..total_length, nearest idx).
    For closed tracks: also returns arc length but wraps around.
    """
    if track.closed:
        # For closed track, search globally (starting position is arbitrary)
        # and return arc length from index 0
        d = np.linalg.norm(track.centerline - pos, axis=1)
        idx = int(np.argmin(d))
        if idx == 0:
            return 0.0, 0
        diffs = np.diff(track.centerline[:idx + 1], axis=0)
        return float(np.linalg.norm(diffs, axis=1).sum()), idx
    else:
        c = track.centerline[from_idx:]
        idx_rel = int(np.argmin(np.linalg.norm(c - pos, axis=1)))
        idx_abs = from_idx + idx_rel
        if idx_abs == 0:
            return 0.0, idx_abs
        diffs = np.diff(track.centerline[:idx_abs + 1], axis=0)
        return float(np.linalg.norm(diffs, axis=1).sum()), idx_abs