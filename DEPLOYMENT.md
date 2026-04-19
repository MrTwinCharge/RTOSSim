# RL Policy Deployment Guide

## The three phases

```
LS6 training → laptop eval → flash to car
```

## Phase 1: Train on TACC

```bash
# On LS6, cd $WORK/racesim and activate venv
# Submit SLURM job (see train_ls6.slurm in package)
sbatch train_ls6.slurm
```

Results accumulate in `runs/ls6_run1/`:
- `final.zip` — the trained policy (what gets exported)
- `checkpoints/` — intermediate snapshots (every 500k steps)
- `monitor.csv`, `tb/` — logs

When job completes (email notification), package and scp down:
```bash
# On LS6
tar czf ls6_run1_results.tar.gz runs/ls6_run1/
# On laptop
scp av38674@ls6.tacc.utexas.edu:/work/11106/av38674/ls6/racesim/ls6_run1_results.tar.gz .
tar xzf ls6_run1_results.tar.gz
```

### Resuming if the policy isn't good enough

```bash
# Add 5M more steps, harder curriculum, lower LR for fine-tuning
python3 train.py --resume runs/ls6_run1/final.zip \
                 --extra-timesteps 5000000 \
                 --jagged --difficulty hard \
                 --lr 1e-4 --ent-coef 0.02 \
                 --name ls6_run1_hard_ft

# Or mixed difficulty for generalization
python3 train.py --resume runs/ls6_run1/final.zip \
                 --extra-timesteps 3000000 \
                 --jagged --difficulty mix \
                 --name ls6_run1_mix
```

## Phase 2: Evaluate locally

```bash
source .venv/bin/activate

# Numeric eval — what we really care about
python3 eval.py runs/ls6_run1/final.zip --episodes 20 --difficulty easy   --jagged
python3 eval.py runs/ls6_run1/final.zip --episodes 20 --difficulty medium --jagged
python3 eval.py runs/ls6_run1/final.zip --episodes 20 --difficulty hard   --jagged

# Visual inspection
python3 live_view.py runs/ls6_run1/final.zip --loop --jagged --difficulty medium
```

Deployable if:
- ≥70% lap completion on easy
- ≥40% lap completion on medium
- No crashes within the first 2 meters (startup sanity)

## Phase 3: Flash to car

### 3a. Export model to C weights

```bash
python3 export_policy.py runs/ls6_run1/final.zip \
                         --out policy_weights.h \
                         --verify
```

The `--verify` flag runs a PyTorch-vs-quantized comparison; max-abs-diff
should be < 0.05.

### 3b. Copy three files into your CCS firmware project

```
policy_weights.h       # just generated
policy_inference.h     # from firmware/ in this package
policy_inference.c     # from firmware/ in this package
```

Add `policy_inference.c` to the CCS build targets.

### 3c. Replace RTOS_Lab6_Motor.c with the v9 version

The v9 motor code in `firmware/RTOS_Lab6_Motor.c` is a **drop-in
replacement** for your v8. It adds:

- `#include "policy_inference.h"`
- `#define POLICY_ENABLED 1` toggle at top of file
- Volatile sensor globals (`g_luna_r_raw_mm` etc.) populated in CAN RX
- `PolicyInferenceTask` added at OS priority 2 (lower than FSM)
- FSM now reads `g_policy_mods` each tick and applies modulation:
  - `line_offset` → shifts wall-target within corridor
  - `speed_scale` → multiplies base duty
  - `brake_aggression` → widens IR_GENTLE braking window
  - `apex_speed_frac` → scales corner duty and apex dive offset
  - `steer_bias` → adds ±180 servo-unit offset

If anything misbehaves, set `#define POLICY_ENABLED 0` and rebuild — the
car falls back to pure v8 FSM behavior.

### 3d. Leave RTOS_Lab6_Sensor.c v5 untouched

The sensor board firmware is fine as-is. Keep FWD_PROJ=887, LAT_PROJ=512
(the 30° projection). No changes required.

### 3e. Build, flash, test

```
Test order:
1. Desk test (wheels off ground) — verify no runaway throttle
2. Short straight (2-3 blocks) — PD should center the car
3. Easy oval (3-4 blocks forming loop) — FSM + policy cooperate
4. Medium track with jagged walls — what the policy was trained for
5. Hard track — only if medium passes
```

## Bypass switch (safety net)

If the car acts weird at any point, you can disable the policy in
software without re-flashing:

```c
// From UART interpreter or a test thread:
PolicyMods safe;
PolicyInference_GetDefaults(&safe);
PolicyInference_SetBypass(true, &safe);

// Later, to re-enable:
PolicyInference_SetBypass(false, NULL);
```

Or set `#define POLICY_ENABLED 0` and rebuild.

## Expected runtime cost

- Inference: ~1-2 ms per tick on MSPM0G3507 @ 80 MHz
- Memory: ~6 KB total (5 KB int8 weights + 0.5 KB biases + 0.5 KB scratch)
- CPU load added: ~2-4% at 20 Hz
- No dynamic allocation; all buffers are static

## Troubleshooting

**Car drives straight into walls** — Check that `g_luna_r_raw_mm` and
`g_luna_l_raw_mm` are being populated by the CAN RX loop. Extern names
must match between RTOS_Lab6_Motor.c and policy_inference.c.

**Car is too cautious (never laps)** — Policy probably undertrained.
Resume training with `--extra-timesteps 5000000` and see if eval improves.

**Inference time > 10 ms** — Compiler optimization. Ensure `-O2` or `-Os`
in CCS build settings.

**NaN outputs** — Scales in policy_weights.h are zero. Re-run
`export_policy.py --verify` to diagnose.

**Policy outputs dominate, FSM ignored** — Check that `POLICY_ENABLED=1`
and the FSM code is reading `g_policy_mods` (should be automatic in v9).
