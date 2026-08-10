import os
from pathlib import Path

import pytest

from pokered_rl.emulator import Emulator

FIXTURES = Path(__file__).parent / "fixtures"
STATE_NAMES = ["fast_text_start", "init", "has_pokedex", "has_pokedex_nballs"]
ROM = Path(os.environ.get("POKERED_ROM", r"C:\ml\pokered\roms\PokemonRed.gb"))


@pytest.fixture(scope="session")
def emulator():
    """One booted emulator for the whole session; booting per test is slow."""
    if not ROM.is_file():
        pytest.skip(f"ROM not available at {ROM}")
    with Emulator(ROM) as emu:
        yield emu


@pytest.fixture
def load_state(emulator):
    def _load(name: str):
        emulator.load_state(FIXTURES / f"{name}.state")
        emulator.tick(1, False)
        return emulator.memory

    return _load
