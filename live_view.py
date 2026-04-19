"""
live_view.py — Real-time matplotlib viewer for a trained (or FSM-only) policy.

Usage:
  # Watch a trained policy
  python live_view.py runs/sanity/final.zip

  # Watch the FSM alone (no trained model needed)
  python live_view.py --fsm-only

  # Different track settings
  python live_view.py runs/sanity/final.zip --corridor-ft 2 --difficulty hard

  # Save a video alongside viewing
  python live_view.py runs/sanity/final.zip --save race.mp4

Controls:
  - Close the window to stop
  - On episode end, auto-resets with the next seed
  - Ctrl+C in terminal to fully quit

Note: this uses matplotlib's interactive mode. On most systems the window
pops up automatically when you run the script. On Linux over SSH you'll
need X forwarding (ssh -X) or just use --save to dump a video.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.transforms as mtrans

from racesim.config import TrackParams, FEET_TO_M
from racesim.env import RaceEnv
from racesim.fsm import PolicyMods


class LiveViewer:
    """Incremental renderer — reuses artists instead of rebuilding each frame."""

    def __init__(self, env, follow_car=False, zoom=2.5):
        self.env = env
        self.follow_car = follow_car
        self.zoom = zoom
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(10, 10))
        self.ax.set_aspect('equal')
        self.ax.grid(alpha=0.25, zorder=0)

        # Draw the static track once
        tr = env._track
        jag_l = getattr(tr, '_jagged_left_segs', None)
        jag_r = getattr(tr, '_jagged_right_segs', None)
        self._has_jagged = jag_l is not None and jag_r is not None
        if self._has_jagged:
            # Draw each segment independently (walls aren't continuous)
            self._jag_lines = []
            for segs in (jag_l, jag_r):
                for s in segs:
                    ln, = self.ax.plot(s[:, 0], s[:, 1], 'k-', lw=1.4, zorder=1)
                    self._jag_lines.append(ln)
            self.left_line = None
            self.right_line = None
        else:
            self.left_line, = self.ax.plot(tr.left_wall[:, 0], tr.left_wall[:, 1],
                                            'k-', lw=1.2, zorder=1)
            self.right_line, = self.ax.plot(tr.right_wall[:, 0], tr.right_wall[:, 1],
                                             'k-', lw=1.2, zorder=1)
        self.center_line, = self.ax.plot(tr.centerline[:, 0],
                                           tr.centerline[:, 1],
                                           'b--', lw=0.4, alpha=0.35, zorder=1)

        # Trajectory breadcrumb — updated incrementally
        self._traj_xs = []
        self._traj_ys = []
        self.traj_line, = self.ax.plot([], [], 'r-', lw=1, alpha=0.7, zorder=2)

        # Car as rectangle — reuse the same patch every frame
        cp = env.cp
        self.car = Rectangle((-cp.length / 2, -cp.width / 2),
                              cp.length, cp.width,
                              facecolor='red', edgecolor='darkred',
                              alpha=0.85, zorder=3)
        self.ax.add_patch(self.car)

        # Small heading arrow
        self.heading_arrow = None

        # Text overlay
        self.info_text = self.ax.text(
            0.02, 0.98, '', transform=self.ax.transAxes,
            fontsize=11, va='top', family='monospace',
            bbox=dict(facecolor='white', alpha=0.85, pad=4)
        )

        if not follow_car:
            # Show entire track
            all_x = np.concatenate([tr.left_wall[:, 0], tr.right_wall[:, 0]])
            all_y = np.concatenate([tr.left_wall[:, 1], tr.right_wall[:, 1]])
            pad = 0.5
            self.ax.set_xlim(all_x.min() - pad, all_x.max() + pad)
            self.ax.set_ylim(all_y.min() - pad, all_y.max() + pad)

        self.fig.tight_layout()

    def update(self, info: dict):
        s = self.env._state
        cp = self.env.cp
        # Move car patch via transform
        t = (mtrans.Affine2D().rotate(s.yaw).translate(s.x, s.y)
             + self.ax.transData)
        self.car.set_transform(t)

        # Append to breadcrumb
        self._traj_xs.append(s.x)
        self._traj_ys.append(s.y)
        self.traj_line.set_data(self._traj_xs, self._traj_ys)

        # Info overlay
        fsm_names = ['STRAIGHT', 'ENTRY', 'APEX', 'EXIT']
        txt = (f"speed: {s.speed:4.2f} m/s\n"
               f"fsm:   {fsm_names[info['fsm_state']]}\n"
               f"prog:  {info['progress_frac']:5.1%}\n"
               f"slip:  {info['slip']:.2f}\n"
               f"step:  {info['step']}")
        self.info_text.set_text(txt)

        if self.follow_car:
            self.ax.set_xlim(s.x - self.zoom, s.x + self.zoom)
            self.ax.set_ylim(s.y - self.zoom, s.y + self.zoom)

    def draw(self):
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def reset_track(self):
        """Redraw static elements after env.reset() picks a new track."""
        tr = self.env._track
        # Remove old jagged lines if any, then redraw whatever style the new track uses
        if hasattr(self, '_jag_lines'):
            for ln in self._jag_lines:
                ln.remove()
            self._jag_lines = []
        jag_l = getattr(tr, '_jagged_left_segs', None)
        jag_r = getattr(tr, '_jagged_right_segs', None)
        self._has_jagged = jag_l is not None and jag_r is not None
        if self._has_jagged:
            self._jag_lines = []
            for segs in (jag_l, jag_r):
                for s in segs:
                    ln, = self.ax.plot(s[:, 0], s[:, 1], 'k-', lw=1.4, zorder=1)
                    self._jag_lines.append(ln)
            if self.left_line is not None:
                self.left_line.set_data([], [])
                self.right_line.set_data([], [])
        else:
            if self.left_line is None:
                self.left_line, = self.ax.plot([], [], 'k-', lw=1.2, zorder=1)
                self.right_line, = self.ax.plot([], [], 'k-', lw=1.2, zorder=1)
            self.left_line.set_data(tr.left_wall[:, 0], tr.left_wall[:, 1])
            self.right_line.set_data(tr.right_wall[:, 0], tr.right_wall[:, 1])
        self.center_line.set_data(tr.centerline[:, 0], tr.centerline[:, 1])
        self._traj_xs = []
        self._traj_ys = []
        self.traj_line.set_data([], [])
        if not self.follow_car:
            all_x = np.concatenate([tr.left_wall[:, 0], tr.right_wall[:, 0]])
            all_y = np.concatenate([tr.left_wall[:, 1], tr.right_wall[:, 1]])
            pad = 0.5
            self.ax.set_xlim(all_x.min() - pad, all_x.max() + pad)
            self.ax.set_ylim(all_y.min() - pad, all_y.max() + pad)

    def still_open(self) -> bool:
        return plt.fignum_exists(self.fig.number)


def get_action(model, fsm_only: bool, obs: np.ndarray) -> np.ndarray:
    if fsm_only:
        # All-zeros action: line_offset=0, speed_scale=1.1 (mid),
        # brake_aggr=0.5 (mid), apex_speed=0.82 (mid), steer_bias=0
        return np.zeros(6, dtype=np.float32)
    action, _ = model.predict(obs, deterministic=True)
    return action


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model_path', nargs='?', default=None,
                         help='Path to trained .zip (omit if using --fsm-only)')
    parser.add_argument('--fsm-only', action='store_true',
                         help='Drive with FSM alone, no RL policy')
    parser.add_argument('--corridor-ft', type=float, default=3.0)
    parser.add_argument('--difficulty', type=str, default='medium',
                         choices=['easy', 'medium', 'hard'])
    parser.add_argument('--track-style', type=str, default='closed',
                         choices=['closed', 'open'],
                         help="'closed' (default) = f1tenth loop, "
                              "'open' = legacy corridor")
    parser.add_argument('--jagged', action='store_true',
                         help='Enable jagged 4ft-block walls with gaps')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--follow', action='store_true',
                         help='Camera follows the car (zoomed-in view)')
    parser.add_argument('--zoom', type=float, default=2.5,
                         help='Follow-camera window radius (meters)')
    parser.add_argument('--speed', type=float, default=1.0,
                         help='Playback speed multiplier (1.0=real-time)')
    parser.add_argument('--save', type=str, default=None,
                         help='Save an mp4 video to this path (requires imageio-ffmpeg)')
    parser.add_argument('--loop', action='store_true',
                         help='Keep running with next seed on episode end')
    parser.add_argument('--max-episodes', type=int, default=10)
    args = parser.parse_args()

    if not args.fsm_only and args.model_path is None:
        parser.error('Provide model_path OR use --fsm-only')

    # Use a GUI backend that pops up a window
    if args.save is None:
        try:
            matplotlib.use('TkAgg')
        except Exception:
            pass    # fall back to default

    model = None
    if not args.fsm_only:
        from stable_baselines3 import PPO
        model = PPO.load(args.model_path)
        print(f"Loaded {args.model_path}")

    writer = None
    if args.save:
        import imageio
        writer = imageio.get_writer(args.save, fps=50, codec='libx264')
        print(f"Recording to {args.save}")

    tp = TrackParams(corridor_width=args.corridor_ft * FEET_TO_M,
                      difficulty=args.difficulty,
                      track_style=args.track_style,
                      jagged_walls=args.jagged)

    env = RaceEnv(track_params=tp, seed=args.seed,
                   max_episode_steps=3000)
    obs, info = env.reset()

    viewer = LiveViewer(env, follow_car=args.follow, zoom=args.zoom)

    # Target frame pacing
    target_dt = env.cp.controller_dt / max(args.speed, 0.05)

    ep = 0
    try:
        while ep < args.max_episodes and viewer.still_open():
            step_start = time.perf_counter()
            action = get_action(model, args.fsm_only, obs)
            obs, r, term, trunc, info = env.step(action)

            viewer.update(info)
            if writer is not None:
                # Rasterize current canvas
                viewer.fig.canvas.draw()
                w, h = viewer.fig.canvas.get_width_height()
                buf = np.frombuffer(viewer.fig.canvas.tostring_rgb(),
                                     dtype=np.uint8).reshape(h, w, 3)
                writer.append_data(buf)
            viewer.draw()

            # Pace playback
            elapsed = time.perf_counter() - step_start
            sleep_for = target_dt - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

            if term or trunc:
                status = ('LAP' if info['lap_complete']
                          else 'CRASH' if info['crashed']
                          else 'TIMEOUT')
                t_s = info['step'] * env.cp.controller_dt
                print(f"[ep {ep}] {status}  "
                      f"prog={info['progress_frac']:.1%}  "
                      f"t={t_s:.1f}s  return={info['episode_return']:.1f}")
                ep += 1
                if args.loop and ep < args.max_episodes and viewer.still_open():
                    obs, info = env.reset(seed=args.seed + ep)
                    viewer.reset_track()
                else:
                    break
    except KeyboardInterrupt:
        print("\nStopped by user")
    finally:
        if writer is not None:
            writer.close()
            print(f"Saved video to {args.save}")

    if viewer.still_open():
        print("Episode done. Close window to exit.")
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    main()
