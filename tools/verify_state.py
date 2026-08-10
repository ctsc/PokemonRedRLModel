"""Decode one or more save states into a readable game-state table.

Usage:
    python tools/verify_state.py tests/fixtures/*.state
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _common import DEFAULT_ROM, load_snapshot


def format_snapshot(name: str, snap: dict) -> str:
    n = snap["party_count"]
    lines = [
        f"=== {name} ===",
        f"  location      map {snap['map']} at ({snap['x']}, {snap['y']})",
        f"  in battle     {snap['in_battle']}",
        f"  badges        {snap['badges']}",
        f"  party         {n} pokemon",
    ]
    for i in range(n):
        lines.append(
            f"    [{i}] species {snap['party_species'][i]:3}  "
            f"lvl {snap['party_levels'][i]:3}  "
            f"hp {snap['party_hp'][i]}/{snap['party_max_hp'][i]}"
        )
    lines += [
        f"  hp fraction   {snap['hp_fraction']}",
        f"  event flags   {snap['event_count']} set",
        f"  money         ${snap['money']}",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("states", nargs="+", type=Path)
    parser.add_argument("--rom", type=Path, default=DEFAULT_ROM)
    parser.add_argument("--json", action="store_true", help="emit JSON instead")
    args = parser.parse_args()

    from pokered_rl.emulator import Emulator

    results = {}
    with Emulator(args.rom) as emu:
        for state in args.states:
            results[state.name] = load_snapshot(emu, state)

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for name, snap in results.items():
            print(format_snapshot(name, snap))
            print()


if __name__ == "__main__":
    main()
