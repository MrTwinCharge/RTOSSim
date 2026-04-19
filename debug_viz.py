"""Debug: run env and plot trajectory + actuator + sensors to see crash cause."""
import sys
sys.path.insert(0, '/home/claude/racesim')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.transforms as mtrans
from racesim.env import RaceEnv
from racesim.config import TrackParams, THREE_FT


def run_and_plot(seed, fname, difficulty='medium'):
    tp = TrackParams(difficulty=difficulty, corridor_width=THREE_FT)
    env = RaceEnv(seed=seed, max_episode_steps=1500, track_params=tp)
    obs, info = env.reset()
    xs, ys, yaws = [], [], []
    fsm_states, throttles, steers = [], [], []
    luna_rs, luna_ls, runways = [], [], []
    action = np.array([0.0, 0.5, -0.3, 0.0, 0.0, 0.0], dtype=np.float32)
    for step in range(1500):
        obs, r, term, trunc, info = env.step(action)
        xs.append(env._state.x); ys.append(env._state.y); yaws.append(env._state.yaw)
        fsm_states.append(info['fsm_state'])
        throttles.append(env._state.throttle_state)
        steers.append(env._state.steer_angle)
        sensors = env.sensor_model.read(env._state, env._track)
        luna_rs.append(sensors.luna_r_raw)
        luna_ls.append(sensors.luna_l_raw)
        runways.append(sensors.lidar_runway)
        if term or trunc: break

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    ax = axes[0, 0]
    ax.plot(env._track.left_wall[:, 0], env._track.left_wall[:, 1], 'k-', lw=1)
    ax.plot(env._track.right_wall[:, 0], env._track.right_wall[:, 1], 'k-', lw=1)
    ax.plot(env._track.centerline[:, 0], env._track.centerline[:, 1], 'b--', lw=0.5, alpha=0.3)
    ax.plot(xs, ys, 'r-', lw=1, alpha=0.7)
    x0, y0, yaw0 = xs[0], ys[0], yaws[0]
    xf, yf, yawf = xs[-1], ys[-1], yaws[-1]
    for pt, color in [((x0, y0, yaw0), 'green'), ((xf, yf, yawf), 'red')]:
        rect = Rectangle((-env.cp.length/2, -env.cp.width/2), env.cp.length, env.cp.width,
                         facecolor=color, alpha=0.6, edgecolor='black')
        rect.set_transform(mtrans.Affine2D().rotate(pt[2]).translate(pt[0], pt[1]) + ax.transData)
        ax.add_patch(rect)
    ax.set_aspect('equal'); ax.grid(alpha=0.3)
    ax.set_title(f"seed={seed} diff={difficulty} {len(xs)}steps prog={info['progress_frac']:.1%} "
                 f"{'CRASH' if info['crashed'] else 'OK'}")

    ax = axes[0, 1]
    ax.plot(env._track.left_wall[:, 0], env._track.left_wall[:, 1], 'k-', lw=1)
    ax.plot(env._track.right_wall[:, 0], env._track.right_wall[:, 1], 'k-', lw=1)
    ax.plot(xs, ys, 'r-', lw=0.5, alpha=0.5)
    colors_fsm = {0: 'gray', 1: 'blue', 2: 'red', 3: 'green'}
    stride = max(1, len(xs) // 150)
    for i in range(0, len(xs), stride):
        ax.plot(xs[i], ys[i], 'o', ms=3, color=colors_fsm[fsm_states[i]])
    rect = Rectangle((-env.cp.length/2, -env.cp.width/2), env.cp.length, env.cp.width,
                     facecolor='red', alpha=0.6, edgecolor='black')
    rect.set_transform(mtrans.Affine2D().rotate(yawf).translate(xf, yf) + ax.transData)
    ax.add_patch(rect)
    ax.set_xlim(xf - 1.5, xf + 1.5); ax.set_ylim(yf - 1.5, yf + 1.5)
    ax.set_aspect('equal'); ax.grid(alpha=0.3)
    ax.set_title("crash zoom")

    ax = axes[1, 0]
    t = np.arange(len(xs)) * env.cp.controller_dt
    ax.plot(t, throttles, label='throttle', color='orange')
    ax.plot(t, steers, label='steer rad', color='purple')
    ax.axhline(0, color='k', lw=0.5); ax.set_xlabel('s'); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title('Actuators')

    ax = axes[1, 1]
    luna_r_clean = [v if v < 9000 else np.nan for v in luna_rs]
    luna_l_clean = [v if v < 9000 else np.nan for v in luna_ls]
    ax.plot(t, luna_r_clean, label='Luna R', color='red')
    ax.plot(t, luna_l_clean, label='Luna L', color='blue')
    ax.plot(t, runways, label='Runway', color='green')
    ax.axhline(150, color='k', lw=0.5, ls='--')
    ax.set_xlabel('s'); ax.set_ylabel('mm'); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title('Sensors')

    plt.tight_layout(); plt.savefig(fname, dpi=100); plt.close()
    print(f"saved {fname} prog={info['progress_frac']:.1%} "
          f"{'CRASH' if info['crashed'] else 'OK'}")


for seed in [1, 3, 5]:
    run_and_plot(seed, f"/home/claude/racesim/debug_seed{seed}.png", 'medium')
