"""Gymnasium environment wrapping the Pokemon Red emulator.

Episodes end by truncation only. Terminating on a faint would make PPO
bootstrap V=0 there, teaching the agent that fainting ends the world, when in
fact it respawns at a Pokemon Center with a fully healed party.
"""

from __future__ import annotations

import numpy as np
from gymnasium import Env, spaces
from pyboy.utils import WindowEvent

from . import ram
from .config import EnvConfig
from .emulator import Emulator
from .obs import Observer
from .rewards import RewardTracker

PRESS = (
    WindowEvent.PRESS_ARROW_DOWN,
    WindowEvent.PRESS_ARROW_LEFT,
    WindowEvent.PRESS_ARROW_RIGHT,
    WindowEvent.PRESS_ARROW_UP,
    WindowEvent.PRESS_BUTTON_A,
    WindowEvent.PRESS_BUTTON_B,
    WindowEvent.PRESS_BUTTON_START,
)

RELEASE = (
    WindowEvent.RELEASE_ARROW_DOWN,
    WindowEvent.RELEASE_ARROW_LEFT,
    WindowEvent.RELEASE_ARROW_RIGHT,
    WindowEvent.RELEASE_ARROW_UP,
    WindowEvent.RELEASE_BUTTON_A,
    WindowEvent.RELEASE_BUTTON_B,
    WindowEvent.RELEASE_BUTTON_START,
)

N_ACTIONS = len(PRESS)
DIRECTIONS = 4
PRESS_FRAMES = 8


class PokemonRedEnv(Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, cfg: EnvConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or EnvConfig()
        self.emulator = Emulator(self.cfg.rom_path, headless=self.cfg.headless)
        self.observer = Observer(self.cfg, N_ACTIONS)
        self.rewards = RewardTracker(self.cfg.reward)

        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = self.observer.space()

        self.step_count = 0
        self._used_offset = False

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)

        if self.cfg.init_state is not None:
            self.emulator.load_state(self.cfg.init_state)

        self.observer.reset()

        # Stagger only the first episode; later ones stay offset in wall time.
        self.step_count = 0 if self._used_offset else self.cfg.step_offset
        self._used_offset = True

        if self.cfg.noop_prefix_frames > 0:
            self.emulator.tick(int(self.np_random.integers(self.cfg.noop_prefix_frames)), False)

        self.emulator.tick(1, True)
        self.observer.note_screen(self.emulator.screen)

        mem = self.emulator.memory
        start = None if ram.in_battle(mem) else ram.coords(mem)
        self.rewards.reset(mem, start)
        position = self.observer.mark_visited(*start) if start is not None else None
        return self.observer.observe(mem, position), {}

    def step(self, action: int):
        self._act(int(action))
        self.observer.note_action(int(action))
        self.observer.note_screen(self.emulator.screen)

        mem = self.emulator.memory
        position = self._track(mem)
        reward = self.rewards.update(mem)

        truncated = self.step_count >= self.cfg.max_steps - 1
        self.step_count += 1
        return self.observer.observe(mem, position), reward, False, truncated, self._info(mem)

    def _track(self, mem) -> tuple[int, int] | None:
        """Record position for both the visited map and the explore reward.

        Coordinates are meaningless mid-battle, so neither is updated then.
        """
        if ram.in_battle(mem):
            return None
        x, y, map_id = ram.coords(mem)
        self.rewards.note_coords((x, y, map_id))
        return self.observer.mark_visited(x, y, map_id)

    def _info(self, mem) -> dict:
        info = self.rewards.components(mem)
        info["coords_seen"] = len(self.rewards.seen_coords)
        return info

    def _act(self, action: int) -> None:
        render = not self.cfg.headless
        emu = self.emulator

        emu.send_input(PRESS[action])
        emu.tick(PRESS_FRAMES, render)
        emu.send_input(RELEASE[action])
        used = PRESS_FRAMES

        # The first directional press only turns; a second one moves a tile.
        if self.cfg.movement == "double" and action < DIRECTIONS:
            emu.send_input(PRESS[action])
            emu.tick(PRESS_FRAMES, render)
            emu.send_input(RELEASE[action])
            used += PRESS_FRAMES

        emu.tick(self.cfg.act_freq - used - 1, render)
        emu.tick(1, True)

    def render(self) -> np.ndarray:
        return self.emulator.screen[:, :, :3]

    def close(self) -> None:
        self.emulator.close()
