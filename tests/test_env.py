"""Environment contract tests.

Reward is fixed at 0.0 in Phase 2, so these check structure: spaces, dtypes,
determinism, truncation, and that each observation key can be switched off.
"""

from pathlib import Path

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from pokered_rl.config import ALL_OBS_KEYS, EnvConfig
from pokered_rl.env import N_ACTIONS, PokemonRedEnv
from pokered_rl.obs import OBS_H, OBS_W, downsample

from conftest import FIXTURES, ROM

pytestmark = pytest.mark.skipif(not ROM.is_file(), reason="ROM not available")

STATE = FIXTURES / "has_pokedex.state"


def make_env(**kwargs) -> PokemonRedEnv:
    return PokemonRedEnv(EnvConfig(init_state=STATE, **kwargs))


@pytest.fixture
def env():
    e = make_env()
    yield e
    e.close()


def test_check_env(env):
    check_env(env, warn=True)


def test_action_space(env):
    assert env.action_space.n == N_ACTIONS == 7


def test_reset_returns_valid_observation(env):
    obs, info = env.reset(seed=0)
    assert info == {}
    assert env.observation_space.contains(obs)


def test_step_returns_five_tuple(env):
    env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(0)
    assert env.observation_space.contains(obs)
    assert reward >= 0.0
    assert terminated is False
    assert truncated is False
    assert isinstance(info, dict)


def test_observation_dtypes_match_space(env):
    obs, _ = env.reset(seed=0)
    for key, space in env.observation_space.spaces.items():
        assert obs[key].dtype == space.dtype, key
        assert obs[key].shape == space.shape, key


def test_no_nan_in_float_keys(env):
    env.reset(seed=0)
    for _ in range(50):
        obs, *_ = env.step(env.action_space.sample())
        for key in ("health", "level"):
            assert np.all(np.isfinite(obs[key])), key


def test_random_rollout_stays_valid(env):
    """Ten thousand random steps without a crash or an out-of-space value."""
    env.reset(seed=0)
    for i in range(10_000):
        obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        assert reward >= 0.0 and terminated is False
        if i % 500 == 0:
            assert env.observation_space.contains(obs)


@pytest.mark.parametrize("dropped", sorted(ALL_OBS_KEYS))
def test_each_observation_key_can_be_disabled(dropped):
    env = make_env(obs_keys=ALL_OBS_KEYS - {dropped})
    try:
        assert dropped not in env.observation_space.spaces
        assert len(env.observation_space.spaces) == len(ALL_OBS_KEYS) - 1
        obs, _ = env.reset(seed=0)
        assert dropped not in obs
        obs, *_ = env.step(0)
        assert env.observation_space.contains(obs)
    finally:
        env.close()


def test_truncates_at_max_steps():
    env = make_env(max_steps=5)
    try:
        env.reset(seed=0)
        flags = [env.step(0)[3] for _ in range(5)]
        assert flags == [False, False, False, False, True]
    finally:
        env.close()


def test_vecenv_reports_truncation_for_bootstrapping():
    """PPO must see TimeLimit.truncated, or it bootstraps V=0 at the time limit
    and every value estimate near the episode boundary is wrong."""
    from stable_baselines3.common.vec_env import DummyVecEnv

    venv = DummyVecEnv([lambda: make_env(max_steps=3)])
    try:
        venv.reset()
        infos = [venv.step([0])[3][0] for _ in range(3)]
    finally:
        venv.close()

    assert infos[-1]["TimeLimit.truncated"] is True
    assert "terminal_observation" in infos[-1]


def test_episode_stats_exposes_training_metrics(env):
    env.reset(seed=0)
    for action in (0, 0, 2, 4):
        env.step(action)
    stats = env.episode_stats()
    assert {
        "event", "badge", "explore", "total_reward", "coords_seen",
        "max_map_progress", "badges", "move_noop_frac",
    } <= set(stats)
    assert 0.0 <= stats["move_noop_frac"] <= 1.0


def test_map_progress_tracks_the_route(env):
    """has_pokedex starts in Oak's lab, which is route index 0."""
    env.reset(seed=0)
    assert env.max_progress == 0


def test_step_offset_applies_only_to_first_episode():
    env = make_env(max_steps=10, step_offset=8)
    try:
        env.reset(seed=0)
        assert env.step_count == 8
        env.reset(seed=0)
        assert env.step_count == 0
    finally:
        env.close()


def test_same_seed_and_actions_give_identical_observations():
    """Determinism is what makes a reward regression reproducible."""
    runs = []
    for _ in range(2):
        env = make_env()
        try:
            env.reset(seed=123)
            for action in [2, 2, 0, 4, 1]:
                obs, *_ = env.step(action)
            runs.append({k: v.copy() for k, v in obs.items()})
        finally:
            env.close()
    for key in runs[0]:
        assert np.array_equal(runs[0][key], runs[1][key]), key


def test_visited_map_records_a_trail(env):
    """Walking marks new cells, and the crop shows the visited trail."""
    env.reset(seed=0)
    before = int(env.observer.visited.sum())
    for action in [0, 0, 2, 2, 3, 3, 1, 1] * 4:
        obs, *_ = env.step(action)
    after = int(env.observer.visited.sum())

    assert after > before
    assert obs["map"].shape == (48, 48, 1)
    assert obs["map"].max() == 255


def test_recent_actions_roll(env):
    env.reset(seed=0)
    for action in (4, 5, 6):
        env.step(action)
    assert list(env.step(0)[0]["recent_actions"]) == [0, 6, 5]


def test_downsample_halves_and_averages():
    frame = np.zeros((144, 160), np.uint8)
    frame[0:2, 0:2] = [[0, 100], [100, 100]]
    out = downsample(frame)
    assert out.shape == (OBS_H, OBS_W)
    assert out[0, 0] == 75


def test_close_is_idempotent_enough():
    env = make_env()
    env.reset(seed=0)
    env.close()
