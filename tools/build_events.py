"""Generate the event-name table from pret/pokered's event_constants.asm.

The shipped data/events.json was produced this way upstream. Regenerate it
only if you want names for flags the shipped table labels generically:

    python tools/build_events.py path/to/event_constants.asm -o src/pokered_rl/data/events.json

Flag index N lives at byte EVENTS_START + N // 8, bit N % 8 (LSB first),
which is the pret bit order.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from _common import *  # noqa: F401,F403  (puts src/ on sys.path)

CONST_DEF = re.compile(r"^\s*const_def(?:\s+(-?\w+))?(?:\s*,\s*(-?\w+))?")
CONST = re.compile(r"^\s*const\s+(\w+)")
CONST_NEXT = re.compile(r"^\s*const_next\s+(\w+)")
CONST_SKIP = re.compile(r"^\s*const_skip(?:\s+(\w+))?")


def _to_int(token: str | None, default: int) -> int:
    if token is None:
        return default
    token = token.strip()
    if token.startswith("$"):
        return int(token[1:], 16)
    return int(token, 0)


def parse_constants(text: str) -> dict[int, str]:
    """Walk the const_def/const macros, tracking the running index."""
    names: dict[int, str] = {}
    index, step = 0, 1

    for raw in text.splitlines():
        line = raw.split(";", 1)[0]
        if not line.strip():
            continue

        if match := CONST_DEF.match(line):
            index = _to_int(match.group(1), 0)
            step = _to_int(match.group(2), 1)
        elif match := CONST_NEXT.match(line):
            index = _to_int(match.group(1), index)
        elif match := CONST_SKIP.match(line):
            index += step * _to_int(match.group(1), 1)
        elif match := CONST.match(line):
            names[index] = match.group(1)
            index += step

    return names


def prettify(symbol: str) -> str:
    return symbol.removeprefix("EVENT_").replace("_", " ").title()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asm", type=Path, help="path to event_constants.asm")
    parser.add_argument("-o", "--out", type=Path, required=True)
    args = parser.parse_args()

    from pokered_rl import ram

    names = parse_constants(args.asm.read_text(encoding="utf-8"))
    table = {
        ram.event_key(index): prettify(symbol)
        for index, symbol in sorted(names.items())
        if index < ram.EVENT_COUNT
    }

    args.out.write_text(json.dumps(table, indent=2), encoding="utf-8")
    print(f"wrote {len(table)} event names to {args.out}")


if __name__ == "__main__":
    main()
