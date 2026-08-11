"""Stitch per-map local coordinates into one Kanto-wide frame.

Pokemon Red tracks position as (x, y) within the current map, so the same
coordinate pair means different places on different maps. The offset table in
data/map_data.json places each map in a shared grid, which lets exploration be
measured, and drawn, globally.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

DATA_PATH = Path(__file__).parent / "data" / "map_data.json"

# Border so a crop centred on any edge tile stays inside the array.
PAD = 20

# Region id -1 is the whole-world bounding box, not a real map.
WORLD_ID = -1


@lru_cache(maxsize=1)
def _load() -> tuple[dict[int, tuple[int, int]], tuple[int, int]]:
    regions = json.loads(DATA_PATH.read_text(encoding="utf-8"))["regions"]

    offsets: dict[int, tuple[int, int]] = {}
    width = height = 0
    for region in regions:
        map_id = int(region["id"])
        x, y = region["coordinates"]
        tiles_w, tiles_h = region["tileSize"]
        width = max(width, x + tiles_w)
        height = max(height, y + tiles_h)
        if map_id != WORLD_ID:
            offsets[map_id] = (x, y)

    return offsets, (height + 2 * PAD, width + 2 * PAD)


def map_offsets() -> dict[int, tuple[int, int]]:
    return _load()[0]


def shape() -> tuple[int, int]:
    """Global map shape as (rows, cols), derived from the data not hardcoded."""
    return _load()[1]


def local_to_global(x: int, y: int, map_id: int) -> tuple[int, int] | None:
    """Map a local position to (row, col). None if the map id is unknown."""
    offsets, (rows, cols) = _load()
    origin = offsets.get(map_id)
    if origin is None:
        return None

    col = x + origin[0] + PAD
    row = y + origin[1] + PAD
    if 0 <= row < rows and 0 <= col < cols:
        return row, col
    return None
