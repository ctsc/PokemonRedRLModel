"""Training callbacks: clean shutdown, instrumentation, and a learning check.

Overnight blocks on a machine used during the day, so stopping must be
lossless. Six workers is few enough that the frontier worker matters more
than the average. The sanity callback exists so a silent no-op train
(zeroed clip range, frozen weights, NaN losses) fails in minutes, not days.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import Image
from stable_baselines3.common.utils import FloatSchedule

from . import progress

LEARNING_RATE = 3e-4
CLIP_RANGE = 0.2
TRAIN_LOG_KEYS = (
    "train/explained_variance",
    "train/value_loss",
    "train/policy_gradient_loss",
    "train/entropy_loss",
    "train/loss",
    "train/approx_kl",
    "train/clip_fraction",
    "train/clip_range",
    "train/learning_rate",
)


def restore_schedules(model, learning_rate: float = LEARNING_RATE, clip_range: float = CLIP_RANGE) -> None:
    """Re-apply PPO schedules after load.

    `PPO.load(..., custom_objects={"clip_range": 0})` is a common unpickle
    workaround that otherwise leaves clip_range at 0 and freezes the policy
    update. Always set the real values afterwards.
    """
    model.learning_rate = learning_rate
    model.lr_schedule = FloatSchedule(learning_rate)
    model.clip_range = FloatSchedule(clip_range)


def parameter_l2_delta(before: dict, after: dict) -> float:
    total = 0.0
    for name, tensor in before.items():
        total += float((after[name] - tensor).pow(2).sum().item())
    return total ** 0.5


def check_learning(
    *,
    clip_range: float,
    learning_rate: float,
    weight_delta: float,
    logs: dict,
    min_delta: float = 1e-8,
) -> list[str]:
    """Return human-readable failures; empty means the update looked real."""
    problems: list[str] = []
    if clip_range <= 0:
        problems.append(f"clip_range is {clip_range} (a 0 dummy freezes PPO)")
    if learning_rate <= 0:
        problems.append(f"learning_rate is {learning_rate}")
    if weight_delta < min_delta:
        problems.append(f"policy weights did not move (L2 delta {weight_delta})")
    for key in ("train/value_loss", "train/policy_gradient_loss", "train/loss"):
        value = logs.get(key)
        if value is None:
            problems.append(f"{key} was not logged — train() never ran")
        elif not np.isfinite(value):
            problems.append(f"{key} is {value}")
    return problems


def _jsonable(value):
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


class StopSentinelCallback(BaseCallback):
    """Stop cleanly when a STOP file appears.

    SB3's CheckpointCallback fires on a step schedule, not on interrupt, so a
    hard kill loses everything since the last save. The file is checked once
    per rollout rather than per step to keep it off the hot path.
    """

    def __init__(self, sentinel: Path, save_path: Path, verbose: int = 1) -> None:
        super().__init__(verbose)
        self.sentinel = Path(sentinel)
        self.save_path = Path(save_path)
        self._stopping = False

    def _on_rollout_end(self) -> None:
        if self._stopping or not self.sentinel.exists():
            return

        target = self.save_path / f"poke_stopped_{self.num_timesteps}"
        self.model.save(target)
        self._stopping = True
        if self.verbose:
            print(f"\nSTOP seen. Saved {target}.zip, exiting at rollout boundary.")

    def _on_step(self) -> bool:
        return not self._stopping


class MetricsCallback(BaseCallback):
    """Log per-component rewards, cross-worker spread, and the explore map.

    Mean alone hides the run: in hard exploration one worker breaking through
    is the signal, and the mean is dragged down by the ones that are stuck.
    """

    def __init__(
        self,
        log_path: Path | None = None,
        log_images: bool = True,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose)
        self.log_path = Path(log_path) if log_path is not None else None
        self.log_images = log_images

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        stats = self.training_env.env_method("episode_stats")
        if not stats:
            return

        numeric = {
            key: np.array([s[key] for s in stats], dtype=np.float64)
            for key in stats[0]
            if isinstance(stats[0][key], (int, float, np.integer, np.floating))
        }
        for key, values in numeric.items():
            self.logger.record(f"env/{key}_mean", float(values.mean()))
            self.logger.record(f"env/{key}_max", float(values.max()))

        route = numeric["max_map_progress"]
        median = float(np.median(route))
        best = int(route.max())
        self.logger.record("progress/median_map", median)
        self.logger.record("progress/best_map", float(best))
        self.logger.record("progress/best_map_name", progress.name_of(best))
        self.logger.record("progress/workers_past_go_no_go", int((route >= progress.GO_NO_GO).sum()))

        cells = self._log_explore_map() if self.log_images else None

        if self.verbose:
            noop = float(numeric["move_noop_frac"].mean()) if "move_noop_frac" in numeric else 0.0
            print(
                f"t={self.num_timesteps:,}  "
                f"median_map={median:.0f} ({progress.name_of(int(median))})  "
                f"best={best} ({progress.name_of(best)})  "
                f"event_max={float(numeric['event'].max()):.2f}  "
                f"noop={noop:.2f}"
            )

        if self.log_path is not None:
            self._append_jsonl(numeric, median, best, cells)

    def _append_jsonl(self, numeric: dict, median: float, best: int, cells: int | None) -> None:
        row = {
            "timesteps": int(self.num_timesteps),
            "median_map": median,
            "best_map": best,
            "best_map_name": progress.name_of(best),
            "event_max": float(numeric["event"].max()),
            "badge_max": float(numeric["badge"].max()),
            "explore_mean": float(numeric["explore"].mean()),
            "move_noop_frac_mean": float(numeric["move_noop_frac"].mean()),
        }
        if cells is not None:
            row["cells_explored"] = cells
        for key in TRAIN_LOG_KEYS:
            if key in self.logger.name_to_value:
                row[key] = _jsonable(self.logger.name_to_value[key])
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")

    def _log_explore_map(self) -> int | None:
        """Union of every worker's visited cells.

        When the fleet stalls this single picture shows where, which no scalar
        does.
        """
        maps = self.training_env.get_attr("observer")
        union = np.max([o.visited for o in maps], axis=0)
        cells = int((union > 0).sum())
        self.logger.record("progress/cells_explored", cells)
        rows, cols = np.nonzero(union)
        if rows.size == 0:
            return cells

        crop = union[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
        self.logger.record(
            "trajectory/explore_map",
            Image(crop, "HW"),
            exclude=("stdout", "log", "json", "csv"),
        )
        return cells


class LearningSanityCallback(BaseCallback):
    """Fail the run if PPO did not actually update the policy.

    Smoke-sized only: a full overnight run already has TensorBoard. This is
    the gate that `--smoke` must pass before anyone spends a night.
    """

    def __init__(self, report_path: Path | None = None, min_delta: float = 1e-8, verbose: int = 1) -> None:
        super().__init__(verbose)
        self.report_path = Path(report_path) if report_path is not None else None
        self.min_delta = min_delta
        self._before: dict = {}

    def _on_step(self) -> bool:
        return True

    def _on_training_start(self) -> None:
        self._before = {name: param.detach().cpu().clone() for name, param in self.model.policy.named_parameters()}

    def _on_training_end(self) -> None:
        after = {name: param.detach().cpu().clone() for name, param in self.model.policy.named_parameters()}
        delta = parameter_l2_delta(self._before, after)
        clip_range = float(self.model.clip_range(1.0))
        learning_rate = float(self.model.lr_schedule(1.0))
        logs = {key: _jsonable(value) for key, value in self.logger.name_to_value.items()}
        report = {
            "weight_l2_delta": delta,
            "clip_range": clip_range,
            "learning_rate": learning_rate,
            "timesteps": int(self.num_timesteps),
            "n_updates": int(getattr(self.model, "_n_updates", 0)),
            **{key: logs[key] for key in TRAIN_LOG_KEYS if key in logs},
        }
        if self.report_path is not None:
            self.report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        problems = check_learning(
            clip_range=clip_range,
            learning_rate=learning_rate,
            weight_delta=delta,
            logs=logs,
            min_delta=self.min_delta,
        )
        if self.verbose:
            print(
                f"\nlearning check  delta={delta:.4g}  "
                f"clip={clip_range}  lr={learning_rate}  "
                f"value_loss={logs.get('train/value_loss')}  "
                f"explained_var={logs.get('train/explained_variance')}"
            )
        if problems:
            raise RuntimeError("training sanity failed:\n  " + "\n  ".join(problems))
