"""Observation construction.

Seven inputs, each independently switchable via EnvConfig.obs_keys so Phase 5
can ablate them. Pixels alone leave the agent guessing at story progress, so
the event bitfield and the visited-map crop are first-class inputs rather than
things to add later.
"""

from __future__ import annotations

import numpy as np
from gymnasium import spaces

from . import global_map, ram
from .config import EnvConfig

SCREEN_H, SCREEN_W = 144, 160
DOWNSCALE = 2
OBS_H, OBS_W = SCREEN_H // DOWNSCALE, SCREEN_W // DOWNSCALE

BADGE_BITS = 8


def downsample(frame: np.ndarray) -> np.ndarray:
    """Mean-pool a (144, 160) frame to (72, 80).

    Reshaping into 2x2 blocks is several times faster than a generic image
    resize, which matters when this runs on every step of every worker.
    """
    blocks = frame.reshape(OBS_H, DOWNSCALE, OBS_W, DOWNSCALE)
    return blocks.mean(axis=(1, 3)).astype(np.uint8)


class Observer:
    """Owns the rolling buffers and the visited map for one environment."""

    def __init__(self, cfg: EnvConfig, n_actions: int) -> None:
        self.cfg = cfg
        self.n_actions = n_actions
        self.keys = cfg.obs_keys
        self.map_shape = global_map.shape()
        self.crop = cfg.coords_pad * 2
        self.reset()

    def space(self) -> spaces.Dict:
        pad4 = self.cfg.coords_pad * 4
        available = {
            "screens": spaces.Box(0, 255, (OBS_H, OBS_W, self.cfg.frame_stacks), np.uint8),
            "health": spaces.Box(0.0, 1.0, (1,), np.float32),
            "level": spaces.Box(-1.0, 1.0, (self.cfg.level_freqs,), np.float32),
            "badges": spaces.MultiBinary(BADGE_BITS),
            "events": spaces.MultiBinary(ram.EVENT_COUNT),
            "map": spaces.Box(0, 255, (pad4, pad4, 1), np.uint8),
            "recent_actions": spaces.MultiDiscrete([self.n_actions] * self.cfg.frame_stacks),
        }
        return spaces.Dict({k: v for k, v in available.items() if k in self.keys})

    def reset(self) -> None:
        cfg = self.cfg
        self.screens = np.zeros((OBS_H, OBS_W, cfg.frame_stacks), np.uint8)
        self.actions = np.zeros(cfg.frame_stacks, np.int64)
        self.visited = np.zeros(self.map_shape, np.uint8)

    def note_action(self, action: int) -> None:
        self.actions = np.roll(self.actions, 1)
        self.actions[0] = action

    def note_screen(self, screen: np.ndarray) -> None:
        self.screens = np.roll(self.screens, 1, axis=2)
        self.screens[:, :, 0] = downsample(screen[:, :, 0])

    def mark_visited(self, x: int, y: int, map_id: int) -> tuple[int, int] | None:
        position = global_map.local_to_global(x, y, map_id)
        if position is not None:
            self.visited[position] = 255
        return position

    def _map_crop(self, position: tuple[int, int] | None) -> np.ndarray:
        window = np.zeros((self.crop, self.crop), np.uint8)
        if position is not None:
            pad = self.cfg.coords_pad
            row, col = position
            top, left = max(row - pad, 0), max(col - pad, 0)
            patch = self.visited[top : row + pad, left : col + pad]
            window[: patch.shape[0], : patch.shape[1]] = patch
        upscaled = np.repeat(np.repeat(window, 2, axis=0), 2, axis=1)
        return upscaled[:, :, None]

    def observe(self, mem, position: tuple[int, int] | None) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}

        if "screens" in self.keys:
            out["screens"] = self.screens
        if "health" in self.keys:
            out["health"] = np.array([ram.hp_fraction(mem)], np.float32)
        if "level" in self.keys:
            out["level"] = self._level(mem)
        if "badges" in self.keys:
            out["badges"] = np.unpackbits(
                np.uint8(mem[ram.BADGES]), bitorder="little"
            ).astype(np.int8)
        if "events" in self.keys:
            out["events"] = ram.event_bits(mem).astype(np.int8)
        if "map" in self.keys:
            out["map"] = self._map_crop(position)
        if "recent_actions" in self.keys:
            out["recent_actions"] = self.actions

        return out

    def _level(self, mem) -> np.ndarray:
        """Fourier features keep small level differences distinguishable."""
        total = 0.02 * sum(ram.party_levels(mem))
        return np.sin(total * 2 ** np.arange(self.cfg.level_freqs)).astype(np.float32)
