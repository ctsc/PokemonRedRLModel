"""Measure environment throughput, single-process and across workers.

Every wall-clock estimate in the plan derives from this number, so run it after
any change to the step path.

Usage:
    python tools/measure_throughput.py --steps 2000 --workers 6
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from _common import *  # noqa: F401,F403  (puts src/ on sys.path)

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"


def build_config(state: Path, obs_keys=None):
    from pokered_rl.config import ALL_OBS_KEYS, EnvConfig

    return EnvConfig(init_state=state, obs_keys=obs_keys or ALL_OBS_KEYS)


def run_single(cfg, steps: int) -> float:
    from pokered_rl.env import PokemonRedEnv

    env = PokemonRedEnv(cfg)
    try:
        env.reset(seed=0)
        actions = [env.action_space.sample() for _ in range(steps)]
        start = time.perf_counter()
        for action in actions:
            env.step(action)
        return steps / (time.perf_counter() - start)
    finally:
        env.close()


def run_fleet(cfg, steps: int, workers: int) -> float:
    from stable_baselines3.common.vec_env import SubprocVecEnv

    from pokered_rl.env import PokemonRedEnv

    def make(rank: int):
        def _init():
            return PokemonRedEnv(cfg)

        return _init

    vec = SubprocVecEnv([make(i) for i in range(workers)])
    try:
        vec.reset()
        start = time.perf_counter()
        for _ in range(steps):
            vec.step([vec.action_space.sample() for _ in range(workers)])
        elapsed = time.perf_counter() - start
        return steps * workers / elapsed
    finally:
        vec.close()


def profile_components(cfg, steps: int = 300) -> None:
    """Break the step cost down so a slow observation key is obvious."""
    import cProfile
    import pstats

    from pokered_rl.env import PokemonRedEnv

    env = PokemonRedEnv(cfg)
    try:
        env.reset(seed=0)
        actions = [env.action_space.sample() for _ in range(steps)]
        profiler = cProfile.Profile()
        profiler.enable()
        for action in actions:
            env.step(action)
        profiler.disable()
    finally:
        env.close()

    pstats.Stats(profiler).sort_stats("cumulative").print_stats(12)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--state", type=Path, default=FIXTURES / "has_pokedex.state")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--ablate", action="store_true", help="time each obs key dropped")
    args = parser.parse_args()

    cfg = build_config(args.state)

    if args.profile:
        profile_components(cfg)
        return

    single = run_single(cfg, args.steps)
    print(f"single env      {single:8.1f} steps/sec")

    if args.ablate:
        from pokered_rl.config import ALL_OBS_KEYS

        for dropped in sorted(ALL_OBS_KEYS):
            rate = run_single(build_config(args.state, ALL_OBS_KEYS - {dropped}), args.steps // 2)
            print(f"  without {dropped:15} {rate:8.1f} steps/sec  ({rate / single - 1:+.1%})")

    fleet = run_fleet(cfg, args.steps, args.workers)
    print(f"{args.workers} workers      {fleet:8.1f} steps/sec fleet "
          f"({fleet / args.workers:.1f} per worker, {fleet / single:.2f}x single)")
    print(f"\nprojected: {fleet * 3600 / 1e6:.1f}M transitions/hour, "
          f"{fleet * 28800 / 1e6:.1f}M per 8-hour night")


if __name__ == "__main__":
    main()
