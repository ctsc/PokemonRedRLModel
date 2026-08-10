"""Thin wrapper over PyBoy 2.7 exposing only what the environment needs."""

from __future__ import annotations

from pathlib import Path

from pyboy import PyBoy


class Emulator:
    """Owns one PyBoy instance. Always close it or the process leaks.

    Sound emulation is off by default: with no audio sink the sound buffer
    overruns on every tick, which floods the log and costs throughput.
    """

    def __init__(
        self,
        rom_path: str | Path,
        headless: bool = True,
        sound: bool = False,
        log_level: str = "ERROR",
    ) -> None:
        self.rom_path = Path(rom_path)
        if not self.rom_path.is_file():
            raise FileNotFoundError(f"ROM not found: {self.rom_path}")

        self.headless = headless
        self.pyboy = PyBoy(
            str(self.rom_path),
            window="null" if headless else "SDL2",
            sound_emulated=sound,
            log_level=log_level,
        )

    @property
    def memory(self):
        return self.pyboy.memory

    @property
    def screen(self):
        """Raw screen as (144, 160, 4) RGBA uint8."""
        return self.pyboy.screen.ndarray

    def tick(self, count: int = 1, render: bool = False) -> None:
        self.pyboy.tick(count, render)

    def send_input(self, event) -> None:
        self.pyboy.send_input(event)

    def load_state(self, path: str | Path) -> None:
        with open(path, "rb") as handle:
            self.pyboy.load_state(handle)

    def save_state(self, path: str | Path) -> None:
        with open(path, "wb") as handle:
            self.pyboy.save_state(handle)

    def set_speed(self, multiplier: int) -> None:
        self.pyboy.set_emulation_speed(multiplier)

    def close(self) -> None:
        self.pyboy.stop(save=False)

    def __enter__(self) -> "Emulator":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
