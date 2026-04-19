"""
Verify FSM baseline can complete laps across difficulty levels.
This is the sanity gate before training.
"""
import sys
sys.path.insert(0, '.')
import numpy as np
from racesim.config import TrackParams, THREE_FT
from racesim.env import RaceEnv


def run_fsm_baseline(seed, difficulty='easy', corridor_width=None,
                      max_steps=3000, aggression=0.5):
    tp = TrackParams(difficulty=difficulty, corridor_width=corridor_width)
    env = RaceEnv(seed=seed, max_episode_steps=max_steps, track_params=tp)
    obs, info = env.reset()
    # Neutral action with moderate aggression
    # [line_offset, speed_scale, brake_aggr, apex_speed, steer_bias, mode]
    action = np.array([
        0.0,                    # center line
        0.5,                    # speed_scale=1.15 (mid)
        aggression * 2 - 1,     # brake_aggr mapped to RL space
        0.2,                    # apex_speed 0.82 (moderate)
        0.0,                    # no steer bias
        0.0,                    # no mode override
    ], dtype=np.float32)
    speeds = []
    for step in range(max_steps):
        obs, r, term, trunc, info = env.step(action)
        speeds.append(info['speed'])
        if term or trunc:
            break
    return {
        'steps': step + 1,
        'progress_frac': info['progress_frac'],
        'lap_complete': info['lap_complete'],
        'crashed': info['crashed'],
        'peak_speed': max(speeds),
        'mean_speed': np.mean(speeds),
        'time_s': (step + 1) * env.cp.controller_dt,
        'track_length_m': env._track.total_length,
    }


print("=" * 70)
print("FSM BASELINE CHECK — fixed 3ft corridor")
print("=" * 70)
for diff in ['easy', 'medium', 'hard']:
    print(f"\nDifficulty = {diff}")
    results = []
    for seed in range(8):
        r = run_fsm_baseline(seed, difficulty=diff, corridor_width=THREE_FT,
                              aggression=0.7)
        results.append(r)
        status = ('LAP' if r['lap_complete']
                  else 'CRASH' if r['crashed']
                  else 'TIMEOUT')
        print(f"  seed {seed}: prog={r['progress_frac']:5.1%}  "
              f"peak={r['peak_speed']:.2f}m/s  avg={r['mean_speed']:.2f}m/s  "
              f"t={r['time_s']:4.1f}s  {status}")
    laps = sum(1 for r in results if r['lap_complete'])
    crashes = sum(1 for r in results if r['crashed'])
    avg_prog = np.mean([r['progress_frac'] for r in results])
    print(f"  → {laps}/8 laps, {crashes}/8 crashes, mean progress {avg_prog:.1%}")
