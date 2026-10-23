"""Tests for the route progress metric and the training callbacks."""

from pathlib import Path

import numpy as np
import pytest

from pokered_rl import progress
from pokered_rl.callbacks import (
    CLIP_RANGE,
    LEARNING_RATE,
    LearningSanityCallback,
    MetricsCallback,
    StopSentinelCallback,
    check_learning,
    restore_schedules,
)


def test_route_is_ordered_and_unique():
    ids = [map_id for map_id, _ in progress.ROUTE]
    assert len(ids) == len(set(ids)) == 15


def test_index_of_known_maps():
    assert progress.index_of(40) == 0
    assert progress.index_of(2) == 6
    assert progress.index_of(54) == progress.SUCCESS
    assert progress.index_of(51) == progress.GO_NO_GO


def test_index_of_off_route_map():
    assert progress.index_of(38) == -1
    assert progress.index_of(9999) == -1


def test_gate_thresholds_name_the_right_places():
    assert progress.name_of(progress.GO_NO_GO) == "Viridian Forest"
    assert progress.name_of(progress.SUCCESS) == "Pewter Gym"
    assert progress.name_of(-1) == "off-route"


class FakeModel:
    def __init__(self):
        self.saved = []

    def save(self, path):
        self.saved.append(Path(path))


def test_stop_sentinel_is_inert_without_the_file(tmp_path):
    cb = StopSentinelCallback(tmp_path / "STOP", tmp_path, verbose=0)
    cb.model = FakeModel()
    cb._on_rollout_end()
    assert cb._on_step() is True
    assert cb.model.saved == []


def test_stop_sentinel_saves_then_halts(tmp_path):
    sentinel = tmp_path / "STOP"
    cb = StopSentinelCallback(sentinel, tmp_path, verbose=0)
    cb.model = FakeModel()
    cb.num_timesteps = 4096

    assert cb._on_step() is True
    sentinel.touch()
    cb._on_rollout_end()

    assert len(cb.model.saved) == 1
    assert "4096" in cb.model.saved[0].name
    assert cb._on_step() is False


def test_stop_sentinel_saves_only_once(tmp_path):
    sentinel = tmp_path / "STOP"
    sentinel.touch()
    cb = StopSentinelCallback(sentinel, tmp_path, verbose=0)
    cb.model = FakeModel()
    cb.num_timesteps = 1

    cb._on_rollout_end()
    cb._on_rollout_end()
    assert len(cb.model.saved) == 1


def test_median_beats_mean_for_a_split_fleet():
    """Why the headline metric is a median: one lucky worker must not carry it."""
    route = np.array([0, 0, 0, 0, 0, 14])
    assert np.median(route) == 0.0
    assert route.mean() > 2.0


def test_restore_schedules_rejects_the_zero_dummy():
    class Model:
        pass

    model = Model()
    restore_schedules(model)
    assert model.clip_range(1.0) == CLIP_RANGE
    assert model.clip_range(0.0) == CLIP_RANGE
    assert model.lr_schedule(1.0) == LEARNING_RATE
    assert model.learning_rate == LEARNING_RATE


def test_check_learning_passes_a_real_update():
    assert check_learning(
        clip_range=CLIP_RANGE,
        learning_rate=LEARNING_RATE,
        weight_delta=0.4,
        logs={"train/value_loss": 0.8, "train/policy_gradient_loss": -0.01, "train/loss": 0.4},
    ) == []


def test_check_learning_catches_frozen_ppo():
    problems = check_learning(
        clip_range=0.0,
        learning_rate=0.0,
        weight_delta=0.0,
        logs={},
    )
    assert any("clip_range" in p for p in problems)
    assert any("learning_rate" in p for p in problems)
    assert any("did not move" in p for p in problems)
    assert any("train() never ran" in p for p in problems)


def test_check_learning_catches_nan_loss():
    problems = check_learning(
        clip_range=CLIP_RANGE,
        learning_rate=LEARNING_RATE,
        weight_delta=1.0,
        logs={"train/value_loss": np.nan, "train/policy_gradient_loss": 0.1, "train/loss": 0.1},
    )
    assert any("value_loss" in p for p in problems)


class FakeLogger:
    def __init__(self):
        self.name_to_value = {}

    def record(self, key, value, exclude=None):
        self.name_to_value[key] = value


class FakeObserver:
    def __init__(self):
        self.visited = np.zeros((8, 8), np.uint8)
        self.visited[2, 3] = 255


class FakeVecEnv:
    def env_method(self, name):
        assert name == "episode_stats"
        return [
            {
                "event": 0.0, "badge": 0.0, "explore": 1.2, "total_reward": 1.2,
                "coords_seen": 4, "max_map_progress": 0, "badges": 0,
                "party_levels": 5, "events_gained": 0, "move_noop_frac": 0.7,
            },
            {
                "event": 2.0, "badge": 0.0, "explore": 3.0, "total_reward": 5.0,
                "coords_seen": 12, "max_map_progress": 2, "badges": 0,
                "party_levels": 6, "events_gained": 1, "move_noop_frac": 0.4,
            },
        ]

    def get_attr(self, name):
        assert name == "observer"
        return [FakeObserver(), FakeObserver()]


class FakeTrainModel:
    def __init__(self, policy=None):
        self.logger = FakeLogger()
        self.env = FakeVecEnv()
        self.policy = policy
        self._n_updates = 0

    def get_env(self):
        return self.env

    def clip_range(self, progress):
        return CLIP_RANGE

    def lr_schedule(self, progress):
        return LEARNING_RATE


def test_metrics_callback_writes_jsonl(tmp_path):
    cb = MetricsCallback(log_path=tmp_path / "metrics.jsonl", verbose=0)
    cb.model = FakeTrainModel()
    cb.num_timesteps = 6144
    cb._on_rollout_end()

    lines = (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    import json
    row = json.loads(lines[0])
    assert row["timesteps"] == 6144
    assert row["median_map"] == 1.0
    assert row["best_map"] == 2
    assert row["best_map_name"] == "Route 1"
    assert row["event_max"] == 2.0
    assert row["cells_explored"] == 1
    assert cb.logger.name_to_value["progress/median_map"] == 1.0


def test_learning_sanity_raises_when_train_never_ran(tmp_path):
    class FakePolicy:
        def named_parameters(self):
            import torch
            p = torch.zeros(2, requires_grad=True)
            return [("pi", p)]

    cb = LearningSanityCallback(report_path=tmp_path / "smoke_report.json", verbose=0)
    cb.model = FakeTrainModel(policy=FakePolicy())
    cb.num_timesteps = 0
    cb._on_training_start()
    with pytest.raises(RuntimeError, match="train\\(\\) never ran"):
        cb._on_training_end()
