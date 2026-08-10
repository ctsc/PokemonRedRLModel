"""Ground-truth tests for the RAM decoders.

The four save states are fixtures at known, different points of progress, so a
mistyped address fails here instead of silently capping the agent later.
Expected values were read off the game screen and cross-checked between states.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from pokered_rl import ram

from conftest import STATE_NAMES

EVENTS_JSON = Path(__file__).parents[1] / "src" / "pokered_rl" / "data" / "events.json"

# map 38 is Red's bedroom, map 40 is Oak's lab.
EXPECTED = {
    "fast_text_start": {"party_count": 0, "map": 38, "x": 3, "y": 6, "events": 0},
    "init": {"party_count": 0, "map": 38, "x": 3, "y": 6, "events": 0},
    "has_pokedex": {"party_count": 1, "map": 40, "x": 5, "y": 3, "events": 11},
    "has_pokedex_nballs": {"party_count": 1, "map": 40, "x": 5, "y": 3, "events": 11},
}


@pytest.mark.parametrize("name", STATE_NAMES)
def test_state_loads(load_state, name):
    assert load_state(name) is not None


@pytest.mark.parametrize("name", STATE_NAMES)
def test_known_values(load_state, name):
    mem = load_state(name)
    want = EXPECTED[name]
    x, y, map_id = ram.coords(mem)
    assert ram.party_count(mem) == want["party_count"]
    assert (map_id, x, y) == (want["map"], want["x"], want["y"])
    assert ram.event_count(mem) == want["events"]


@pytest.mark.parametrize("name", STATE_NAMES)
def test_hp_never_exceeds_max(load_state, name):
    mem = load_state(name)
    for current, maximum in zip(ram.party_hp(mem), ram.party_max_hp(mem)):
        assert current <= maximum


@pytest.mark.parametrize("name", STATE_NAMES)
def test_hp_fraction_in_range(load_state, name):
    assert 0.0 <= ram.hp_fraction(load_state(name)) <= 1.0


@pytest.mark.parametrize("name", STATE_NAMES)
def test_live_party_members_are_consistent(load_state, name):
    """Occupied slots have a species, a level and nonzero max HP."""
    mem = load_state(name)
    count = ram.party_count(mem)
    species, levels, max_hp = ram.party_species(mem), ram.party_levels(mem), ram.party_max_hp(mem)
    for i in range(count):
        assert species[i] != 0
        assert 1 <= levels[i] <= 100
        assert max_hp[i] > 0


@pytest.mark.parametrize("name", STATE_NAMES)
def test_no_badges_in_early_states(load_state, name):
    assert ram.badge_count(load_state(name)) == 0


@pytest.mark.parametrize("name", STATE_NAMES)
def test_not_in_battle(load_state, name):
    assert ram.in_battle(load_state(name)) is False


@pytest.mark.parametrize("name", STATE_NAMES)
def test_money_is_plausible(load_state, name):
    """BCD decoding failures produce absurd values, so bound the result."""
    assert 0 <= ram.read_money(load_state(name)) <= 999999


@pytest.mark.parametrize("name", STATE_NAMES)
def test_event_bit_array_shape(load_state, name):
    bits = ram.event_bits(load_state(name))
    assert bits.shape == (ram.EVENT_COUNT,) == (2488,)
    assert set(np.unique(bits)) <= {0, 1}


def test_progress_is_ordered(load_state):
    """Later states must be supersets: progress flags are never cleared."""
    early = set(np.flatnonzero(ram.event_bits(load_state("init"))).tolist())
    later = set(np.flatnonzero(ram.event_bits(load_state("has_pokedex"))).tolist())
    assert early < later


def test_event_bits_are_lsb_first(load_state):
    """Regression guard for the bit order the reference gets wrong.

    In has_pokedex the player is standing in Oak's lab, so the flag at index 0
    ("Followed Oak Into Lab") must be set. MSB-first ordering reports it clear.
    """
    mem = load_state("has_pokedex")
    assert ram.event_bits(mem)[0] == 1
    assert np.unpackbits(ram.event_bytes(mem), bitorder="big")[0] == 0


def test_event_names_resolve(load_state):
    names = json.loads(EVENTS_JSON.read_text(encoding="utf-8"))
    mem = load_state("has_pokedex")
    resolved = {
        names[key]
        for i in np.flatnonzero(ram.event_bits(mem)).tolist()
        if (key := ram.event_key(i)) in names
    }
    assert {"Followed Oak Into Lab", "Got Starter", "Got Pokedex"} <= resolved


def test_event_key_maps_index_to_address():
    assert ram.event_key(0) == "0xD747-0"
    assert ram.event_key(8) == "0xD748-0"
    assert ram.event_key(2487) == f"0x{ram.EVENTS_END - 1:X}-7"
