"""
PD stability test — verifies the FSM can center the car on a straight
corridor at various speeds without oscillating or drifting off.

This is an isolation test: no RL policy, no curves, just pure
PD-wall-following. If this fails, the whole stack fails on real hardware.

Uses the FSM's actual throttle command (no override) so actuator/sensor
coupling is authentic.
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from racesim.config import CarParams, SensorParams, THREE_FT
from racesim.dynamics import BicycleDynamics, CarState
from racesim.sensors import SensorModel
from racesim.track import Track
from racesim.fsm import FSMController, PolicyMods

# 40m straight corridor at 3ft width
L = 40.0
pts = np.array([[x, 0.0] for x in np.linspace(0, L, 800)])
widths = np.full(800, THREE_FT)
left = pts + np.array([0.0, THREE_FT/2])
right = pts - np.array([0.0, THREE_FT/2])
track = Track(left_wall=left, right_wall=right, centerline=pts,
              widths=widths, width=THREE_FT, total_length=L)

cp = CarParams()
sp = SensorParams()
# Noise-free for clean PD analysis
sp.luna_noise_std = 0.0
sp.luna_dropout_prob = 0.0
sp.lidar_noise_std = 0.0
sp.lidar_dropout_prob = 0.0

results = {}
for speed_scale in [0.5, 0.8, 1.0, 1.2]:
    dyn = BicycleDynamics(cp)
    sm = SensorModel(cp, sp, np.random.default_rng(0))
    fsm = FSMController()
    state = CarState(x=1.0, y=0.08, yaw=0.0)  # nonzero offset to excite PD
    mods = PolicyMods(speed_scale=speed_scale)
    ys, xs, yaws, steers, speeds = [], [], [], [], []
    for step in range(800):
        sensors = sm.read(state, track)
        t_cmd, s_cmd = fsm.step(sensors, mods, step * 20)
        for _ in range(4):
            state = dyn.step(state, s_cmd, t_cmd)
        ys.append(state.y)
        xs.append(state.x)
        yaws.append(state.yaw)
        steers.append(state.steer_angle)
        speeds.append(state.vx)
        if abs(state.y) > THREE_FT / 2 * 0.95:
            break
        if state.x > L - 1.0:
            break
    ys = np.array(ys)
    if len(ys) > 150:
        settled = ys[150:]
        signs = np.sign(settled - np.mean(settled))
        zc = int(np.sum(np.abs(np.diff(signs)) > 0))
        results[speed_scale] = dict(
            steps=len(ys), final_y=ys[-1],
            max_abs_y=float(np.max(np.abs(ys))),
            std_y=float(np.std(settled)),
            mean_y=float(np.mean(settled)),
            zc=zc,
            avg_v=float(np.mean(speeds[-100:])) if len(speeds) > 100 else 0.0,
            finished=(state.x > L - 1.0),
        )
    else:
        results[speed_scale] = dict(steps=len(ys), crashed=True,
                                     finished=False)

    # Plot
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 7))
    t = np.arange(len(ys)) * 0.02
    ax1.plot(t, ys, label='y'); ax1.axhline(0, color='k', lw=0.3)
    ax1.axhline(THREE_FT/2, color='r', lw=0.3, ls='--')
    ax1.axhline(-THREE_FT/2, color='r', lw=0.3, ls='--')
    ax1.set_ylim(-THREE_FT/2*1.05, THREE_FT/2*1.05)
    ax1.set_ylabel('y (m)'); ax1.grid(alpha=0.3); ax1.legend()
    ax1.set_title(f'PD test speed_scale={speed_scale}')
    ax2.plot(t, np.degrees(steers), color='purple', label='steer°')
    ax2.plot(t, np.degrees(yaws), color='orange', alpha=0.6, label='yaw°')
    ax2.set_ylabel('deg'); ax2.grid(alpha=0.3); ax2.legend()
    ax3.plot(t, speeds, color='green')
    ax3.set_ylabel('v (m/s)'); ax3.set_xlabel('s'); ax3.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'/tmp/pd_test_ss{int(speed_scale*10)}.png', dpi=80)
    plt.close()

print(f'{"speed":>6} | {"steps":>6} | {"final_y":>8} | {"max|y|":>7} | '
      f'{"std_y":>7} | {"mean_y":>7} | {"zc":>4} | {"avg_v":>6} | done')
print('-' * 82)
for ss, r in results.items():
    if r.get('crashed'):
        print(f'{ss:>6.2f} | {r["steps"]:>6} | CRASHED')
    else:
        print(f'{ss:>6.2f} | {r["steps"]:>6} | {r["final_y"]:>+8.3f} | '
              f'{r["max_abs_y"]:>7.3f} | {r["std_y"]:>7.4f} | '
              f'{r["mean_y"]:>+7.3f} | {r["zc"]:>4} | {r["avg_v"]:>6.2f} | '
              f'{"YES" if r["finished"] else "no"}')

# Pass criteria
all_pass = True
for ss, r in results.items():
    if r.get('crashed'):
        print(f'FAIL: speed_scale={ss} crashed')
        all_pass = False
    elif r['max_abs_y'] > 0.20:
        print(f'FAIL: speed_scale={ss} went beyond 20cm from centerline')
        all_pass = False
    elif r['std_y'] > 0.05:
        print(f'FAIL: speed_scale={ss} std_y={r["std_y"]:.3f} > 0.05 (wobble)')
        all_pass = False
    elif not r['finished']:
        print(f'FAIL: speed_scale={ss} did not finish corridor')
        all_pass = False
print()
print('PD STABILITY:', 'PASS' if all_pass else 'FAIL')
