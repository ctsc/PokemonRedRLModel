"""Shared helpers for the Phase 1 CLI tools."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Make src/ importable when running these as plain scripts.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

DEFAULT_ROM = Path(os.environ.get("POKERED_ROM", r"C:\ml\pokered\roms\PokemonRed.gb"))


def load_snapshot(emulator, state_path: Path) -> dict:
    """Load a save state and return its decoded game state."""
    from pokered_rl import ram

    emulator.load_state(state_path)
    emulator.tick(1, False)
    return ram.snapshot(emulator.memory)
