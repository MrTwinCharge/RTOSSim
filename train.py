"""
train.py — PPO training with Stable-Baselines3 + vectorized envs.

NEW IN V2:
  --resume PATH       Continue training from a checkpoint (.zip file).
                      Reuses the same policy + optimizer state.
  --extra-timesteps N Train for N additional steps on top of resumed run.
                      Required when using --resume.
  --lr LR             Override learning rate (useful for fine-tuning —
                      drop from 3e-4 to 1e-4 for late-stage polishing).
  --ent-coef C        Override entropy coefficient (higher = more
                      exploration; try 0.02-0.05 on harder curricula).
  --difficulty mix    Distribute envs across easy/medium/hard for
                      balanced generalization.

Examples:

  # Fresh 10M training, medium, jagged
  python train.py --timesteps 10000000 --num-envs 32 \\
                   --jagged --difficulty medium --corridor-ft 3 \\
                   --name ls6_run1

  # Resume previous run, add 5M more steps on hard
  python train.py --resume runs/ls6_run1/final.zip \\
                   --extra-timesteps 5000000 \\
                   --jagged --difficulty hard \\
                   --lr 1e-4 \\
                   --name ls6_run1_hard_ft

  # Mixed-difficulty curriculum (best for generalization)
  python train.py --resume runs/ls6_run1/final.zip \\
                   --extra-timesteps 3000000 \\
                   --jagged --difficulty mix \\
                   --name ls6_run1_mix
"""
import argparse
import time
from pathlib import Path

from racesim.config import (TrackParams, DomainRandomization,
                             TrainingConfig, FEET_TO_M)
from racesim.env import RaceEnv


def make_env(seed: int, track_params: TrackParams,
             domain_rand: bool, max_steps: int,
             difficulty_pool=None):
    """
    Returns a thunk that creates a RaceEnv.

    If difficulty_pool is given (e.g. ['easy','medium','hard']), this env's
    difficulty is fixed at creation based on seed modulo pool length. Simple
    and reproducible; each worker sees a consistent distribution over its
    lifetime.
    """
    def _init():
        dr = DomainRandomization() if domain_rand else None
        if difficulty_pool:
            tp = TrackParams(
                corridor_width=track_params.corridor_width,
                corridor_width_min=track_params.corridor_width_min,
                corridor_width_max=track_params.corridor_width_max,
                difficulty=difficulty_pool[seed % len(difficulty_pool)],
                track_style=track_params.track_style,
                jagged_walls=track_params.jagged_walls,
            )
        else:
            tp = track_params
        env = RaceEnv(track_params=tp, domain_rand=dr,
                       seed=seed, max_episode_steps=max_steps)
        return env
    return _init


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--timesteps', type=int, default=5_000_000,
                         help='Total steps (ignored if --resume given)')
    parser.add_argument('--num-envs', type=int, default=16)
    parser.add_argument('--no-dr', action='store_true')
    parser.add_argument('--name', type=str, default=None)
    parser.add_argument('--device', type=str, default='cpu',
                         help='cpu (faster for small MLP PPO) or cuda')
    parser.add_argument('--corridor-ft', type=float, default=None)
    parser.add_argument('--difficulty', type=str, default='medium',
                         choices=['easy', 'medium', 'hard', 'mix'])
    parser.add_argument('--track-style', type=str, default='closed',
                         choices=['closed', 'open'])
    parser.add_argument('--jagged', action='store_true')
    parser.add_argument('--max-steps', type=int, default=3000)

    # Resume / curriculum
    parser.add_argument('--resume', type=str, default=None,
                         help='Path to checkpoint .zip to continue from')
    parser.add_argument('--extra-timesteps', type=int, default=None,
                         help='Additional steps when --resume is used')
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--ent-coef', type=float, default=None)
    args = parser.parse_args()

    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
        from stable_baselines3.common.callbacks import CheckpointCallback
    except ImportError:
        print("pip install stable-baselines3 torch tensorboard")
        raise

    tc = TrainingConfig()
    name = args.name or f"ppo_{int(time.time())}"
    run_dir = Path("runs") / name
    run_dir.mkdir(parents=True, exist_ok=True)

    corridor_width = (args.corridor_ft * FEET_TO_M
                       if args.corridor_ft else None)

    difficulty_pool = None
    base_difficulty = args.difficulty
    if args.difficulty == 'mix':
        difficulty_pool = ['easy', 'medium', 'hard']
        base_difficulty = 'medium'  # used for top-level TrackParams only

    tp = TrackParams(corridor_width=corridor_width,
                      difficulty=base_difficulty,
                      track_style=args.track_style,
                      jagged_walls=args.jagged)

    env_fns = [make_env(seed=i, track_params=tp,
                         domain_rand=not args.no_dr,
                         max_steps=args.max_steps,
                         difficulty_pool=difficulty_pool)
               for i in range(args.num_envs)]
    if args.num_envs > 1:
        vec_env = SubprocVecEnv(env_fns)
    else:
        vec_env = env_fns[0]()
    vec_env = VecMonitor(vec_env, filename=str(run_dir / "monitor.csv"))

    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {resume_path}")
        if args.extra_timesteps is None:
            raise ValueError("--extra-timesteps required when --resume given")

        print(f"=== RESUMING from {resume_path} ===")
        model = PPO.load(
            str(resume_path),
            env=vec_env,
            device=args.device,
            tensorboard_log=str(run_dir / "tb"),
        )
        if args.lr is not None:
            print(f"  LR override: {args.lr}")
            model.learning_rate = args.lr
            model.lr_schedule = lambda _: args.lr
        if args.ent_coef is not None:
            print(f"  ent_coef override: {args.ent_coef}")
            model.ent_coef = args.ent_coef
        total_timesteps = args.extra_timesteps
        reset_num_timesteps = False  # keep global step counter continuous
        print(f"  Adding {total_timesteps:,} steps "
              f"(starting at step {model.num_timesteps:,})")
    else:
        print(f"=== FRESH TRAINING: {args.timesteps:,} steps ===")
        lr = args.lr if args.lr is not None else tc.learning_rate
        ent_coef = args.ent_coef if args.ent_coef is not None else tc.ent_coef
        model = PPO(
            "MlpPolicy", vec_env,
            learning_rate=lr,
            n_steps=tc.rollout_steps,
            batch_size=tc.batch_size,
            n_epochs=tc.n_epochs,
            gamma=tc.gamma,
            gae_lambda=tc.gae_lambda,
            clip_range=tc.clip_range,
            ent_coef=ent_coef,
            policy_kwargs=dict(
                net_arch=dict(pi=list(tc.hidden_sizes),
                               vf=list(tc.hidden_sizes)),
            ),
            tensorboard_log=str(run_dir / "tb"),
            verbose=1,
            device=args.device,
        )
        total_timesteps = args.timesteps
        reset_num_timesteps = True

    cb = CheckpointCallback(
        save_freq=max(tc.checkpoint_every // args.num_envs, 1),
        save_path=str(run_dir / "checkpoints"),
        name_prefix="ppo",
    )

    try:
        model.learn(total_timesteps=total_timesteps, callback=cb,
                     reset_num_timesteps=reset_num_timesteps)
    except KeyboardInterrupt:
        print("\nInterrupted — saving partial model...")
    finally:
        model.save(str(run_dir / "final"))
        print(f"Saved to {run_dir / 'final.zip'}")


if __name__ == "__main__":
    main()
