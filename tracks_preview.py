import sys
sys.path.insert(0, '/home/claude/racesim')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from racesim.config import TrackParams, THREE_FT
from racesim.track import generate_track

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
for row, style in enumerate(['closed', 'open']):
    for col, diff in enumerate(['easy', 'medium', 'hard']):
        ax = axes[row, col]
        tp = TrackParams(track_style=style, difficulty=diff,
                          corridor_width=THREE_FT)
        rng = np.random.default_rng(col * 7 + row * 11 + 3)
        t = generate_track(rng, tp)
        ax.plot(t.left_wall[:, 0], t.left_wall[:, 1], 'k-', lw=1)
        ax.plot(t.right_wall[:, 0], t.right_wall[:, 1], 'k-', lw=1)
        if t.closed:
            # Close the loop visually
            ax.plot([t.left_wall[-1, 0], t.left_wall[0, 0]],
                    [t.left_wall[-1, 1], t.left_wall[0, 1]], 'k-', lw=1)
            ax.plot([t.right_wall[-1, 0], t.right_wall[0, 0]],
                    [t.right_wall[-1, 1], t.right_wall[0, 1]], 'k-', lw=1)
        ax.plot(t.centerline[:, 0], t.centerline[:, 1], 'b--', lw=0.5, alpha=0.5)
        ax.plot(t.centerline[0, 0], t.centerline[0, 1], 'go', ms=10, label='start')
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
        ax.set_title(f"{style} / {diff}\n{len(t.centerline)} pts, {t.total_length:.1f}m")
        ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig('/home/claude/racesim/tracks_preview.png', dpi=90)
print("saved tracks_preview.png")
