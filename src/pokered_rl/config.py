"""Environment configuration.

A dataclass rather than a dict so a mistyped key fails immediately instead of
silently falling back to a default.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .rewards import RewardConfig

DEFAULT_ROM = Path(os.environ.get("POKERED_ROM", r"C:\ml\pokered\roms\PokemonRed.gb"))
DEFAULT_OUT = Path(os.environ.get("POKERED_OUT", r"C:\ml\pokered"))

ALL_OBS_KEYS = frozenset(
    {"screens", "health", "level", "badges", "events", "map", "recent_actions"}
)


@dataclass(frozen=True)
class EnvConfig:
    rom_path: Path = DEFAULT_ROM
    init_state: Path | None = None
    out_root: Path = DEFAULT_OUT

    # One agent step presses for 8 frames then coasts to act_freq total.
    act_freq: int = 24
    max_steps: int = 163_840

    movement: Literal["single", "double"] = "single"
    headless: bool = True

    # Decorrelates workers without touching the start state. Frames, not steps.
    noop_prefix_frames: int = 0
    step_offset: int = 0

    frame_stacks: int = 3
    coords_pad: int = 12
    level_freqs: int = 8

    obs_keys: frozenset[str] = field(default_factory=lambda: ALL_OBS_KEYS)
    reward: RewardConfig = field(default_factory=RewardConfig)

    def __post_init__(self) -> None:
        unknown = set(self.obs_keys) - ALL_OBS_KEYS
        if unknown:
            raise ValueError(f"unknown obs_keys: {sorted(unknown)}")
        if not self.obs_keys:
            raise ValueError("obs_keys must not be empty")
        if self.act_freq < 10:
            raise ValueError("act_freq must leave room for press and release")
        if self.movement == "double" and self.act_freq < 18:
            raise ValueError("double-press movement needs act_freq >= 18")
