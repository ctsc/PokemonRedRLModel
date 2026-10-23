"""CLI helpers: smoke must be short, and resume must not zero PPO."""

from types import SimpleNamespace

from pokered_rl.callbacks import CLIP_RANGE, LEARNING_RATE, restore_schedules

import train


def test_smoke_timesteps_is_two_updates():
    assert train.smoke_timesteps(workers=6, n_steps=5120) == 6 * 5120 * 2


def test_resolved_timesteps_smoke_defaults_to_two_updates():
    args = SimpleNamespace(timesteps=None, smoke=True, workers=6, n_steps=5120)
    assert train.resolved_timesteps(args) == 61_440


def test_resolved_timesteps_full_run_is_the_campaign_budget():
    args = SimpleNamespace(timesteps=None, smoke=False, workers=6, n_steps=5120)
    assert train.resolved_timesteps(args) == train.DEFAULT_TIMESTEPS


def test_explicit_timesteps_wins_over_smoke():
    args = SimpleNamespace(timesteps=10_000, smoke=True, workers=6, n_steps=5120)
    assert train.resolved_timesteps(args) == 10_000


def test_resume_unpickle_dummy_is_not_zero():
    """Regression: custom_objects={'clip_range': 0} used to freeze PPO on resume."""
    class Model:
        pass

    model = Model()
    train.restore_schedules(model)
    assert float(model.clip_range(1.0)) == CLIP_RANGE
    assert float(model.lr_schedule(1.0)) == LEARNING_RATE
    assert restore_schedules is train.restore_schedules
