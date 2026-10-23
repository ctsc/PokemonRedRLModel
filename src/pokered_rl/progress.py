"""Map-based progress metric.

Total reward is a poor headline number because it rises from tile farming.
This is a monotone index over the maps on the critical path to the first badge
and beyond, so runs are directly comparable.
"""

from __future__ import annotations

# Ordered along the route: Oak's lab through Cerulean.
ROUTE = (
    (40, "Oak's Lab"),
    (0, "Pallet Town"),
    (12, "Route 1"),
    (1, "Viridian City"),
    (13, "Route 2"),
    (51, "Viridian Forest"),
    (2, "Pewter City"),
    (54, "Pewter Gym"),
    (14, "Route 3"),
    (59, "Mt. Moon entrance"),
    (60, "Mt. Moon"),
    (61, "Mt. Moon"),
    (15, "Route 4"),
    (3, "Cerulean City"),
    (65, "map 65"),
)

_INDEX = {map_id: i for i, (map_id, _) in enumerate(ROUTE)}

# Gate 4b requires the fleet median to reach this; Gate 4c is the first badge.
GO_NO_GO = 5
SUCCESS = 7


def index_of(map_id: int) -> int:
    """Route position, or -1 for maps that are not on the critical path."""
    return _INDEX.get(map_id, -1)


def name_of(index: int) -> str:
    if 0 <= index < len(ROUTE):
        return ROUTE[index][1]
    return "off-route"
