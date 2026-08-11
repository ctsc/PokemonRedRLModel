"""Reward shaping.

Three terms only: event, badge, explore. The reference implementation improved
by deleting its level, opponent-level and death terms, so this starts where it
ended up rather than rebuilding what it discarded. The stuck penalty and the
heal term are deliberately deferred to Phase 5 so each is added in response to
an observed failure and its effect can be measured.

Every term is monotone non-decreasing, which makes the per-step delta always
>= 0 and means the agent can never lose points for reversible state.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import ram

Coord = tuple[int, int, int]


@dataclass(frozen=True)
class RewardConfig:
    scale: float = 0.5
    explore_weight: float = 0.25

    event: float = 4.0
    badge: float = 10.0
    per_tile: float = 0.1

    def tile_value(self) -> float:
        return self.scale * self.explore_weight * self.per_tile

    def event_value(self) -> float:
        return self.scale * self.event

    def badge_value(self) -> float:
        return self.scale * self.badge


@dataclass
class RewardTracker:
    """Accumulates progress and reports the change since the previous step."""

    cfg: RewardConfig = field(default_factory=RewardConfig)

    def __post_init__(self) -> None:
        self.seen_coords: dict[Coord, int] = {}
        self.base_events = 0
        self.max_events = 0
        self.total = 0.0

    def reset(self, mem, start: Coord | None = None) -> None:
        """Baselines are measured here, never hardcoded.

        The reference hardcodes 13, which silently breaks the moment the start
        state changes. Pass the starting tile so standing still on step one
        earns nothing.
        """
        self.seen_coords = {}
        self.base_events = self._raw_event_count(mem)
        self.max_events = 0
        if start is not None:
            self.note_coords(start)
        self.total = self._compute(mem)

    def note_coords(self, coord: Coord) -> None:
        """Record a visit. Counts, not timestamps: Phase 5 needs the count."""
        self.seen_coords[coord] = self.seen_coords.get(coord, 0) + 1

    def update(self, mem) -> float:
        new_total = self._compute(mem)
        delta = new_total - self.total
        self.total = new_total
        return delta

    def components(self, mem) -> dict[str, float]:
        return {
            "event": self.cfg.event_value() * self._event_progress(mem),
            "badge": self.cfg.badge_value() * ram.badge_count(mem),
            "explore": self.cfg.tile_value() * len(self.seen_coords),
        }

    def _compute(self, mem) -> float:
        return sum(self.components(mem).values())

    def _raw_event_count(self, mem) -> int:
        return ram.event_count(mem)

    def _event_progress(self, mem) -> int:
        """Events gained since reset, tracked as a running max.

        The museum ticket flag is excluded: it is obtainable early and does not
        represent story progress.
        """
        gained = self._raw_event_count(mem) - self.base_events
        gained -= int(ram.read_bit(mem, *ram.MUSEUM_TICKET))
        self.max_events = max(self.max_events, max(gained, 0))
        return self.max_events
