"""Diff two save states, in decoded fields and in raw WRAM bytes.

This is how you find an address you do not know yet: snapshot, do the thing
in game, snapshot again, then diff and look at what moved.

Usage:
    python tools/ram_diff.py before.state after.state
    python tools/ram_diff.py before.state after.state --raw
"""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import DEFAULT_ROM, load_snapshot

# Work RAM. Everything Pokemon Red tracks about a save lives in here.
WRAM_START = 0xC000
WRAM_END = 0xE000


def known_labels() -> dict[int, str]:
    from pokered_rl import ram

    labels = {
        ram.PARTY_COUNT: "party_count",
        ram.BADGES: "badges",
        ram.MAP_N: "map",
        ram.X_POS: "x_pos",
        ram.Y_POS: "y_pos",
        ram.IN_BATTLE: "in_battle",
    }
    for i, addr in enumerate(ram.PARTY_SPECIES):
        labels[addr] = f"party[{i}].species"
    for i, addr in enumerate(ram.PARTY_LEVEL):
        labels[addr] = f"party[{i}].level"
    for i, addr in enumerate(ram.PARTY_HP):
        labels[addr] = f"party[{i}].hp.hi"
        labels[addr + 1] = f"party[{i}].hp.lo"
    for i, addr in enumerate(ram.PARTY_MAX_HP):
        labels[addr] = f"party[{i}].max_hp.hi"
        labels[addr + 1] = f"party[{i}].max_hp.lo"
    for addr in range(ram.EVENTS_START, ram.EVENTS_END):
        labels[addr] = f"event_byte[{addr - ram.EVENTS_START}]"
    return labels


def read_wram(emulator) -> list[int]:
    return list(emulator.memory[WRAM_START:WRAM_END])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--rom", type=Path, default=DEFAULT_ROM)
    parser.add_argument("--raw", action="store_true", help="also diff raw WRAM")
    parser.add_argument("--limit", type=int, default=80)
    args = parser.parse_args()

    from pokered_rl.emulator import Emulator

    with Emulator(args.rom) as emu:
        before = load_snapshot(emu, args.before)
        before_wram = read_wram(emu) if args.raw else None
        after = load_snapshot(emu, args.after)
        after_wram = read_wram(emu) if args.raw else None

    print(f"=== decoded diff: {args.before.name} -> {args.after.name} ===")
    changed = False
    for key in before:
        if before[key] != after[key]:
            print(f"  {key:16} {before[key]} -> {after[key]}")
            changed = True
    if not changed:
        print("  (no decoded fields differ)")

    if not args.raw:
        return

    labels = known_labels()
    diffs = [
        (WRAM_START + i, b, a)
        for i, (b, a) in enumerate(zip(before_wram, after_wram))
        if b != a
    ]
    print(f"\n=== raw WRAM diff: {len(diffs)} bytes changed ===")
    for addr, b, a in diffs[: args.limit]:
        label = labels.get(addr, "")
        print(f"  0x{addr:04X}  {b:3} -> {a:3}  {label}")
    if len(diffs) > args.limit:
        print(f"  ... {len(diffs) - args.limit} more (raise --limit to see them)")


if __name__ == "__main__":
    main()
