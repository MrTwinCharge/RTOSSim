"""
test_smoke.py — basic sanity checks that everything runs and produces
physically reasonable numbers.
"""
import sys
import numpy as np
sys.path.insert(0, '.')

from racesim.config import CarParams, SensorParams, TrackParams
from racesim.dynamics import BicycleDynamics, CarState
from racesim.track import generate_track
from racesim.sensors import SensorModel
from racesim.fsm import FSMController
from racesim.env import RaceEnv


def test_dynamics_straight_line():
    """Full-throttle from rest should accelerate to a reasonable top speed."""
    print("\n[1] Dynamics: straight-line full throttle")
    p = CarParams()
    dyn = BicycleDynamics(p)
    s = CarState()
    T = 5.0
    steps = int(T / p.sim_dt)
    speeds = []
    for _ in range(steps):
        s = dyn.step(s, steer_cmd=0.0, throttle_cmd=1.0)
        speeds.append(s.speed)
    top = max(speeds)
    final = speeds[-1]
    print(f"    peak speed     : {top:.2f} m/s")
    print(f"    final speed    : {final:.2f} m/s")
    print(f"    final position : ({s.x:.2f}, {s.y:.2f})")
    assert 1.5 < top < 5.0, f"Top speed {top} m/s out of plausible range"
    assert abs(s.y) < 0.05, f"Should travel straight, y={s.y}"
    print("    PASS")


def test_dynamics_circle():
    """Constant steer + throttle should reach a stable circular trajectory.
    We check steady-state by verifying (a) no blowup, (b) consistent yaw rate,
    and (c) Ackermann relationship holds approximately: omega*R ~= vx."""
    print("\n[2] Dynamics: constant steer -> circular motion")
    p = CarParams()
    dyn = BicycleDynamics(p)
    s = CarState()
    # Warm up longer so motor reaches terminal velocity
    for _ in range(int(5.0 / p.sim_dt)):
        s = dyn.step(s, 0.0, 0.6)
    v_before = s.vx
    # Now fixed steering — long enough to settle
    yaw_rates = []
    speeds = []
    for step in range(int(10.0 / p.sim_dt)):
        s = dyn.step(s, 0.4, 0.6)
        yaw_rates.append(s.yaw_rate)
        speeds.append(s.speed)
    # Last 2 seconds should be steady-state
    steady_yr = np.array(yaw_rates[-int(2.0 / p.sim_dt):])
    steady_sp = np.array(speeds[-int(2.0 / p.sim_dt):])
    yr_mean = steady_yr.mean()
    yr_std = steady_yr.std()
    sp_mean = steady_sp.mean()
    sp_std = steady_sp.std()
    R_implied = sp_mean / abs(yr_mean) if abs(yr_mean) > 0.01 else float('inf')
    print(f"    warmup speed   : {v_before:.2f} m/s")
    print(f"    steady vx      : {sp_mean:.2f} ± {sp_std:.3f} m/s")
    print(f"    steady yaw rate: {yr_mean:.3f} ± {yr_std:.3f} rad/s")
    print(f"    implied radius : {R_implied:.2f} m")
    # Real tests: no divergence, reasonable radius, reasonable speed
    assert sp_std / sp_mean < 0.05, f"Speed not steady (std={sp_std:.3f})"
    assert yr_std / abs(yr_mean) < 0.05, f"Yaw rate not steady (std={yr_std:.3f})"
    assert 0.3 < R_implied < 5.0, f"Turn radius {R_implied:.2f}m unphysical"
    print("    PASS")


def test_friction_limits():
    """Demanding too much cornering force at high speed should slip."""
    print("\n[3] Dynamics: friction limit test")
    p = CarParams()
    dyn = BicycleDynamics(p)
    s = CarState(vx=3.0)  # already at speed
    # Hard turn + full throttle
    slips = []
    for _ in range(100):
        s = dyn.step(s, 1.0, 1.0)
        slips.append(dyn.slip_indicator(s))
    print(f"    max slip ind   : {max(slips):.3f} (should reach toward 1)")
    # Should saturate eventually
    assert max(slips) > 0.5, "Tire model not saturating — check friction ellipse"
    print("    PASS")


def test_track_gen():
    print("\n[4] Track generation")
    rng = np.random.default_rng(42)
    tp = TrackParams()
    t = generate_track(rng, tp)
    print(f"    centerline pts : {len(t.centerline)}")
    print(f"    total length   : {t.total_length:.2f} m")
    print(f"    width range    : {t.widths.min():.2f} - {t.widths.max():.2f} m")
    assert 5.0 < t.total_length < 80.0
    assert tp.corridor_width_min - 0.1 <= t.widths.min()
    assert t.widths.max() <= tp.corridor_width_max + 0.1
    print("    PASS")


def test_sensors():
    print("\n[5] Sensors read from car in track")
    rng = np.random.default_rng(42)
    t = generate_track(rng, TrackParams())
    sm = SensorModel(CarParams(), SensorParams(), rng)
    start_pos = t.centerline[2]
    next_pos = t.centerline[3]
    yaw = float(np.arctan2(next_pos[1] - start_pos[1],
                            next_pos[0] - start_pos[0]))
    s = CarState(x=start_pos[0], y=start_pos[1], yaw=yaw)
    r = sm.read(s, t)
    print(f"    luna_r, luna_l : {r.luna_r_raw:.0f}mm, {r.luna_l_raw:.0f}mm")
    print(f"    IR front       : {r.ir_front:.0f}mm")
    print(f"    lidar runway   : {r.lidar_runway:.0f}mm")
    print(f"    lidar curv     : mag={r.lidar_curv_mag} sign={r.lidar_curv_sign}")
    print(f"    bumps          : FL={r.bump_fl} FR={r.bump_fr}")
    assert r.luna_r_raw < 9000
    assert r.lidar_runway > 100
    print("    PASS")


def test_env_rollout():
    print("\n[6] End-to-end env rollout (100 steps, random policy)")
    env = RaceEnv(seed=42, max_episode_steps=100)
    obs, info = env.reset()
    assert obs.shape == (22,), f"Obs shape {obs.shape} != (22,)"
    total_reward = 0.0
    max_speed = 0.0
    for step in range(100):
        # Neutral action: zero on everything
        action = np.zeros(6, dtype=np.float32)
        action[1] = 0.3   # some speed
        obs, r, term, trunc, info = env.step(action)
        total_reward += r
        max_speed = max(max_speed, info['speed'])
        if term or trunc:
            print(f"    terminated at step {step}: {info}")
            break
    print(f"    total reward   : {total_reward:.2f}")
    print(f"    max speed      : {max_speed:.2f} m/s")
    print(f"    final progress : {info['progress_frac']:.1%}")
    print(f"    final FSM state: {info['fsm_state']}")
    print("    PASS")


def test_env_with_full_throttle():
    """With speed_scale=1.2 (max), can we actually move fast?"""
    print("\n[7] Env rollout with max speed command")
    env = RaceEnv(seed=1, max_episode_steps=500)
    obs, info = env.reset()
    speeds = []
    for _ in range(500):
        # Max speed + max aggression
        action = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        obs, r, term, trunc, info = env.step(action)
        speeds.append(info['speed'])
        if term or trunc:
            break
    print(f"    peak speed     : {max(speeds):.2f} m/s")
    print(f"    avg speed      : {np.mean(speeds):.2f} m/s")
    print(f"    final progress : {info['progress_frac']:.1%}")
    print("    PASS")


if __name__ == "__main__":
    test_dynamics_straight_line()
    test_dynamics_circle()
    test_friction_limits()
    test_track_gen()
    test_sensors()
    test_env_rollout()
    test_env_with_full_throttle()
    print("\n✓ All smoke tests passed")
