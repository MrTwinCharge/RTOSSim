# racesim v2 — RL-enhanced race car simulator

Sim + training + deployment pipeline for the UT Austin ECE 445M autonomous
race car (MSPM0G3507 + CAN + LD19 lidar + TF-Luna + Sharp IR + bump switches).

## What changed in v2

1. **Luna angle corrected to 30°** (was incorrectly 45° in v1 sim).
   Matches firmware Sensor v5's FWD_PROJ=cos30°, LAT_PROJ=sin30°.
2. **Block length 0.80m** (real 31.5" blocks), was 1.22m (4ft).
3. **Jagged wall generation fix** — anchor points shared between
   consecutive blocks, eliminating visible step artifacts at joints.
4. **PD sign bug fixed** — the sim's servo→steer_cmd mapping had an
   inverted sign, causing the car to drift into the closer wall instead
   of away. **This was the root cause of the wobble problem you've been
   fighting.**
5. **Obstacle FF threshold tightened** — was firing spuriously on
   straight corridors because normal L/R asymmetry looked like an
   obstacle to avoid.
6. **PD stability verified** — `pd_test.py` shows car centers within
   2mm of centerline at all speeds tested.
7. **`train.py` resume support** — `--resume`, `--extra-timesteps`,
   `--lr`, `--ent-coef`, `--difficulty mix`.
8. **Firmware v9** — drop-in replacement for RTOS_Lab6_Motor.c with
   PolicyMods integration. `POLICY_ENABLED=0` falls back to v8 behavior.

## Files

```
racesim/
├── racesim/              # sim package (core)
│   ├── config.py
│   ├── dynamics.py
│   ├── sensors.py
│   ├── track.py
│   ├── fsm.py
│   ├── env.py
│   └── __init__.py
├── train.py              # PPO training with --resume
├── eval.py               # Numeric eval
├── live_view.py          # Matplotlib live viewer
├── test_smoke.py         # 7-step sanity check
├── pd_test.py            # PD stability isolation test
├── baseline_check.py
├── debug_viz.py
├── tracks_preview.py
├── export_policy.py      # SB3 final.zip → policy_weights.h
├── firmware/             # C code for MSPM0
│   ├── RTOS_Lab6_Motor.c # v9 — drop-in for v8
│   ├── policy_inference.h
│   └── policy_inference.c
├── train_ls6.slurm       # SLURM job script
├── DEPLOYMENT.md         # end-to-end flow
├── setup.sh
├── pyproject.toml
└── README.md
```

## Quick start on WSL

**Run on native filesystem** (~/), not /mnt/c/. OneDrive makes /mnt/c
glacially slow for pip installs and training.

```bash
cd ~
rsync -av --exclude='.venv' --exclude='__pycache__' \
      /path/to/racesim/ ~/racesim/
cd ~/racesim
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
pip install stable-baselines3[extra] tensorboard matplotlib pillow
pip install torch --index-url https://download.pytorch.org/whl/cpu

python3 test_smoke.py   # 7 tests, should all pass
python3 pd_test.py      # PD stability verification
```

## Workflow

1. **Training** — Do it on TACC LS6. See DEPLOYMENT.md Phase 1.
2. **Eval** — Pull model back to laptop, run `eval.py` and `live_view.py`.
3. **Deploy** — `export_policy.py` + drop three C files into CCS
   project + replace motor firmware with v9.

## Action/observation spaces

**Observations (22-dim)**: 2 stacked frames × 11 features each.
Features: luna_r, luna_l, ir_front, lidar_runway, lidar_curv_signed,
4-state one-hot FSM, turn_direction, bump_any.

**Actions (6-dim)**: Continuous tanh-squashed outputs decoded to:

| Idx | Name             | Range        |
|-----|------------------|--------------|
| 0   | line_offset      | [-1, +1]     |
| 1   | speed_scale      | [0.9, 1.3]   |
| 2   | brake_aggression | [0, 1]       |
| 3   | apex_speed_frac  | [0.3, 1.0]   |
| 4   | steer_bias       | [-0.3, 0.3]  |
| 5   | mode_override    | [0, 1]       |

These exact ranges are baked into `decode_action_to_mods()` in
`firmware/policy_inference.c`. If you change them in sim, update both.

## Key insight worth remembering

The single biggest fix in v2 was the **servo→steer_cmd sign**. In the
real firmware, SV_LEFT = physical RIGHT turn because of how the servo
wiring was done. In sim there's no wiring flip, but the sim's fsm.py
was incorrectly negating the conversion anyway, which ended up with a
net *wrong* sign. On a straight corridor with any initial offset, the
car would drift toward the closer wall and crash.

This makes a lot of training pathology make sense in retrospect — a
policy trained against a broken controller can't do better than random
at best.
