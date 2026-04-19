"""
eval.py — Run a trained PPO policy in the env and render.

Usage:
  python eval.py runs/sanity/final.zip --episodes 3 --render
  python eval.py runs/run1/checkpoints/ppo_1000000_steps.zip --difficulty hard
"""
import argparse
from pathlib import Path
import numpy as np

from racesim.config import TrackParams, FEET_TO_M
from racesim.env import RaceEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model_path', type=str)
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--corridor-ft', type=float, default=3.0)
    parser.add_argument('--difficulty', type=str, default='medium',
                         choices=['easy', 'medium', 'hard'])
    parser.add_argument('--track-style', type=str, default='closed',
                         choices=['closed', 'open'])
    parser.add_argument('--jagged', action='store_true')
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--save-video', type=str, default=None)
    parser.add_argument('--seed-start', type=int, default=1000)
    args = parser.parse_args()

    from stable_baselines3 import PPO
    model = PPO.load(args.model_path)

    tp = TrackParams(corridor_width=args.corridor_ft * FEET_TO_M,
                      difficulty=args.difficulty,
                      track_style=args.track_style,
                      jagged_walls=args.jagged)

    if args.render or args.save_video:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        import matplotlib.transforms as mtrans

    frames_all = []
    lap_times = []
    crashes = 0
    for ep in range(args.episodes):
        env = RaceEnv(track_params=tp, seed=args.seed_start + ep,
                       max_episode_steps=3000)
        obs, info = env.reset()
        done = False
        ep_frames = []
        ep_xs, ep_ys = [], []
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            done = term or trunc
            ep_xs.append(env._state.x)
            ep_ys.append(env._state.y)
        t = info['step'] * env.cp.controller_dt
        status = ('LAP' if info['lap_complete']
                  else 'CRASH' if info['crashed'] else 'TIMEOUT')
        print(f"ep {ep}: {status}  prog={info['progress_frac']:.1%}  "
              f"t={t:.1f}s  return={info['episode_return']:.1f}")
        if info['lap_complete']:
            lap_times.append(t)
        elif info['crashed']:
            crashes += 1

        if args.render:
            fig, ax = plt.subplots(figsize=(10, 10))
            ax.plot(env._track.left_wall[:, 0], env._track.left_wall[:, 1],
                    'k-', lw=1)
            ax.plot(env._track.right_wall[:, 0], env._track.right_wall[:, 1],
                    'k-', lw=1)
            ax.plot(env._track.centerline[:, 0], env._track.centerline[:, 1],
                    'b--', lw=0.4, alpha=0.4)
            ax.plot(ep_xs, ep_ys, 'r-', lw=1.2, alpha=0.7)
            ax.set_aspect('equal')
            ax.grid(alpha=0.3)
            ax.set_title(f"ep {ep}: {status}  "
                         f"prog={info['progress_frac']:.1%}  t={t:.1f}s")
            out = Path(f'./eval_ep{ep}.png')
            plt.savefig(out, dpi=100)
            plt.close()
            print(f"  saved {out}")

    if lap_times:
        print(f"\nMean lap time: {np.mean(lap_times):.2f}s "
              f"({len(lap_times)}/{args.episodes} completed)")
    print(f"Crashes: {crashes}/{args.episodes}")


if __name__ == "__main__":
    main()
