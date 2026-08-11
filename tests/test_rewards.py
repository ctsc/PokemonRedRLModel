"""Reward invariants.

Verified by scripted play and by exact arithmetic on a fake memory, so a sign
or weight error fails here rather than showing up as a training plateau.
"""

from collections import defaultdict

import pytest

from pokered_rl import ram
from pokered_rl.config import EnvConfig
from pokered_rl.env import PokemonRedEnv
from pokered_rl.rewards import RewardConfig, RewardTracker

from conftest import FIXTURES, ROM, STATE_NAMES


class FakeMem:
    """Minimal stand-in supporting indexing and slicing like PyBoy's memory."""

    def __init__(self, values: dict[int, int] | None = None) -> None:
        self.data = defaultdict(int, values or {})

    def __getitem__(self, key):
        if isinstance(key, slice):
            return [self.data[i] for i in range(key.start, key.stop)]
        return self.data[key]

    def set_events(self, count: int) -> None:
        """Set `count` event bits, skipping the excluded museum ticket byte."""
        remaining, addr = count, ram.EVENTS_START
        while remaining > 0:
            if addr == ram.MUSEUM_TICKET[0]:
                addr += 1
                continue
            take = min(8, remaining)
            self.data[addr] = (1 << take) - 1
            remaining -= take
            addr += 1


@pytest.fixture
def tracker():
    t = RewardTracker(RewardConfig())
    t.reset(FakeMem())
    return t


def test_config_effective_weights():
    """One badge is worth 400 tiles; one event flag 160."""
    cfg = RewardConfig()
    assert cfg.badge_value() == 5.0
    assert cfg.event_value() == 2.0
    assert cfg.tile_value() == pytest.approx(0.0125)
    assert cfg.badge_value() / cfg.tile_value() == pytest.approx(400)
    assert cfg.event_value() / cfg.tile_value() == pytest.approx(160)


def test_new_tile_pays_exactly_one_tile_value(tracker):
    mem = FakeMem()
    tracker.note_coords((1, 1, 0))
    assert tracker.update(mem) == pytest.approx(RewardConfig().tile_value())


def test_revisiting_a_tile_pays_nothing(tracker):
    mem = FakeMem()
    tracker.note_coords((1, 1, 0))
    tracker.update(mem)
    tracker.note_coords((1, 1, 0))
    assert tracker.update(mem) == 0.0


def test_visit_counts_accumulate(tracker):
    for _ in range(3):
        tracker.note_coords((4, 5, 6))
    assert tracker.seen_coords[(4, 5, 6)] == 3
    assert len(tracker.seen_coords) == 1


def test_badge_pays_badge_value(tracker):
    mem = FakeMem({ram.BADGES: 0b1})
    assert tracker.update(mem) == pytest.approx(RewardConfig().badge_value())


def test_events_are_measured_against_the_reset_baseline():
    """A state that already has flags set must start the episode at zero."""
    mem = FakeMem()
    mem.set_events(11)
    tracker = RewardTracker(RewardConfig())
    tracker.reset(mem)
    assert tracker.components(mem)["event"] == 0.0

    mem.set_events(12)
    assert tracker.update(mem) == pytest.approx(RewardConfig().event_value())


def test_event_progress_is_a_running_max(tracker):
    """Losing a flag must not claw back reward already granted."""
    mem = FakeMem()
    mem.set_events(3)
    gained = tracker.update(mem)
    assert gained > 0

    mem.set_events(0)
    assert tracker.update(mem) == 0.0
    assert tracker.components(mem)["event"] == pytest.approx(gained)


def test_museum_ticket_is_excluded(tracker):
    mem = FakeMem({ram.MUSEUM_TICKET[0]: 1 << ram.MUSEUM_TICKET[1]})
    assert tracker.update(mem) == 0.0


def test_components_are_reported_separately(tracker):
    mem = FakeMem({ram.BADGES: 0b11})
    tracker.note_coords((0, 0, 0))
    assert set(tracker.components(mem)) == {"event", "badge", "explore"}
    assert tracker.components(mem)["badge"] == pytest.approx(2 * 5.0)


# --- integration against the real emulator ---------------------------------

pytestmark_rom = pytest.mark.skipif(not ROM.is_file(), reason="ROM not available")
STATE = FIXTURES / "has_pokedex.state"


def make_env(**kwargs) -> PokemonRedEnv:
    return PokemonRedEnv(EnvConfig(init_state=STATE, **kwargs))


@pytestmark_rom
def test_reward_never_goes_negative():
    """The invariant that makes every progress term unloseable."""
    env = make_env()
    try:
        env.reset(seed=0)
        for i in range(5_000):
            _, reward, *_ = env.step(env.action_space.sample())
            assert reward >= 0.0, f"negative reward {reward} at step {i}"
    finally:
        env.close()


@pytestmark_rom
def test_starting_tile_is_banked_at_reset():
    """Regression: the start tile used to be cleared after being recorded, so
    the first step paid an explore reward for standing still."""
    env = make_env()
    try:
        env.reset(seed=0)
        assert len(env.rewards.seen_coords) == 1
        # Button B does nothing in the overworld, so position cannot change.
        assert env.step(5)[1] == 0.0
    finally:
        env.close()


@pytestmark_rom
def test_walking_earns_explore_reward():
    env = make_env()
    try:
        env.reset(seed=0)
        total = sum(env.step(a)[1] for a in [0, 0, 2, 2, 3, 3, 1, 1] * 4)
        assert total > 0
        assert len(env.rewards.seen_coords) > 1
    finally:
        env.close()


@pytestmark_rom
def test_battle_does_not_grow_seen_coords(monkeypatch):
    """The gate that stops mid-battle coordinate churn reading as exploration."""
    env = make_env()
    try:
        env.reset(seed=0)
        env.step(0)
        before = len(env.rewards.seen_coords)

        monkeypatch.setattr(ram, "in_battle", lambda mem: True)
        for action in [0, 1, 2, 3, 0, 1, 2, 3]:
            env.step(action)
        assert len(env.rewards.seen_coords) == before
    finally:
        env.close()


@pytestmark_rom
@pytest.mark.parametrize("name", STATE_NAMES)
def test_every_start_state_begins_at_zero_event_reward(name):
    """Baselines recompute per state, so no start state leaks free reward."""
    env = PokemonRedEnv(EnvConfig(init_state=FIXTURES / f"{name}.state"))
    try:
        env.reset(seed=0)
        assert env.rewards.components(env.emulator.memory)["event"] == 0.0
    finally:
        env.close()


@pytestmark_rom
def test_identical_runs_give_identical_reward_streams():
    streams = []
    for _ in range(2):
        env = make_env()
        try:
            env.reset(seed=7)
            streams.append([env.step(a)[1] for a in [2, 2, 0, 4, 1, 3, 3, 0]])
        finally:
            env.close()
    assert streams[0] == streams[1]


@pytestmark_rom
def test_info_exposes_components():
    env = make_env()
    try:
        env.reset(seed=0)
        info = env.step(0)[4]
        assert {"event", "badge", "explore", "coords_seen"} <= set(info)
    finally:
        env.close()
