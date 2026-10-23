"""PPO training entry point.

    python train.py --smoke                  two PPO updates; fails if weights did not move
    python train.py                          full run from init.state
    python train.py --resume runs/poke_123   continue, keeping the step counter

Stop a run by creating the STOP file in the run directory; it saves and exits
at the next rollout boundary.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from pokered_rl.callbacks import CLIP_RANGE, LEARNING_RATE, restore_schedules  # noqa: E402
from pokered_rl.config import EnvConfig  # noqa: E402
from pokered_rl.progress import GO_NO_GO, SUCCESS  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "tests" / "fixtures"
OUT_ROOT = Path(r"C:\ml\pokered")

EPISODE_STEPS = 163_840
CHECKPOINT_EVERY = 200_000
DEFAULT_TIMESTEPS = 200_000_000
SMOKE_UPDATES = 2
BATCH_SIZE = 512


def make_env(cfg: EnvConfig, rank: int, workers: int, seed: int):
    def _init():
        import torch

        # Six workers each spawning a full torch thread pool would thrash.
        torch.set_num_threads(1)

        from pokered_rl.env import PokemonRedEnv

        worker_cfg = replace_offset(cfg, rank, workers)
        env = PokemonRedEnv(worker_cfg)
        env.reset(seed=seed + rank)
        return env

    return _init


def replace_offset(cfg: EnvConfig, rank: int, workers: int) -> EnvConfig:
    import dataclasses

    return dataclasses.replace(cfg, step_offset=rank * cfg.max_steps // workers)


def smoke_timesteps(workers: int, n_steps: int, updates: int = SMOKE_UPDATES) -> int:
    return workers * n_steps * updates


def resolved_timesteps(args) -> int:
    if args.timesteps is not None:
        return args.timesteps
    if args.smoke:
        return smoke_timesteps(args.workers, args.n_steps)
    return DEFAULT_TIMESTEPS


def build_model(args, env):
    from stable_baselines3 import PPO

    if args.resume:
        print(f"resuming from {args.resume}")
        model = PPO.load(
            args.resume,
            env=env,
            device=args.device,
            # Unpickle fallback only. restore_schedules overwrites these with
            # the real constants — never pass 0 here, that freezes PPO.
            custom_objects={"lr_schedule": LEARNING_RATE, "clip_range": CLIP_RANGE},
        )
        # A resumed model keeps the old rollout shape until it is rebuilt.
        model.n_steps = args.n_steps
        model.n_envs = args.workers
        model.rollout_buffer.buffer_size = args.n_steps
        model.rollout_buffer.n_envs = args.workers
        model.rollout_buffer.reset()
        restore_schedules(model)
        return model

    return PPO(
        "MultiInputPolicy",
        env,
        device=args.device,
        verbose=1,
        n_steps=args.n_steps,
        batch_size=BATCH_SIZE,
        n_epochs=1,
        gamma=0.997,
        ent_coef=0.01,
        learning_rate=LEARNING_RATE,
        clip_range=CLIP_RANGE,
        seed=args.seed,
        tensorboard_log=str(OUT_ROOT / "tb"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--n-steps", type=int, default=5120)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--run-name", default="poke")
    parser.add_argument("--state", type=Path, help="override the start state")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="two PPO updates from a late start state; fails if weights did not move",
    )
    args = parser.parse_args()
    args.timesteps = resolved_timesteps(args)

    import torch
    from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
    from stable_baselines3.common.utils import set_random_seed
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    from pokered_rl.callbacks import LearningSanityCallback, MetricsCallback, StopSentinelCallback

    torch.set_num_threads(1)
    set_random_seed(args.seed, using_cuda=args.device.startswith("cuda"))

    # The smoke run starts past the hard early exploration so a working reward
    # shows movement within the hour instead of within a day.
    default_state = "has_pokedex_nballs" if args.smoke else "init"
    state = args.state or FIXTURES / f"{default_state}.state"

    cfg = EnvConfig(
        init_state=state,
        out_root=OUT_ROOT,
        max_steps=8192 if args.smoke else EPISODE_STEPS,
        noop_prefix_frames=512,
    )

    run_dir = OUT_ROOT / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    sentinel = run_dir / "STOP"
    sentinel.unlink(missing_ok=True)

    print(f"state      {state.name}")
    print(f"workers    {args.workers}   n_steps {args.n_steps} "
          f"({args.workers * args.n_steps:,} transitions/update)")
    print(f"steps      {args.timesteps:,}")
    print(f"run dir    {run_dir}")
    print(f"stop with  New-Item -ItemType File {sentinel}")

    env = VecMonitor(SubprocVecEnv([make_env(cfg, i, args.workers, args.seed) for i in range(args.workers)]))

    try:
        model = build_model(args, env)
        print(f"device     {model.device}")
        print(f"clip       {float(model.clip_range(1.0))}   lr {float(model.lr_schedule(1.0))}")

        callbacks = [
            # save_freq counts callback calls, not env steps, so divide.
            CheckpointCallback(
                save_freq=max(CHECKPOINT_EVERY // args.workers, 1),
                save_path=str(run_dir),
                name_prefix="poke",
            ),
            MetricsCallback(log_path=run_dir / "metrics.jsonl"),
            StopSentinelCallback(sentinel, run_dir),
        ]
        if args.smoke:
            callbacks.append(LearningSanityCallback(report_path=run_dir / "smoke_report.json"))

        # SB3 adds num_timesteps internally when reset_num_timesteps is False,
        # so this flag always means "train this many more steps".
        if args.resume:
            print(f"resume     {model.num_timesteps:,} done, "
                  f"+{args.timesteps:,} more -> {model.num_timesteps + args.timesteps:,}")

        model.learn(
            total_timesteps=args.timesteps,
            callback=CallbackList(callbacks),
            tb_log_name=args.run_name,
            # Without this every resumed run restarts the TensorBoard x-axis.
            reset_num_timesteps=not args.resume,
        )
        # The last train() records after dump_logs; flush so TB has it.
        model.logger.dump(step=model.num_timesteps)
        model.save(run_dir / "poke_final")
    finally:
        env.close()

    print(f"\ngo/no-go: median map progress >= {GO_NO_GO}; success >= {SUCCESS}")
    print(f"watch:    tensorboard --logdir {OUT_ROOT / 'tb'}")
    print(f"or:       Get-Content {run_dir / 'metrics.jsonl'} -Tail 20")


if __name__ == "__main__":
    main()
