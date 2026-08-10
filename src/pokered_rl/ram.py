"""RAM addresses and typed readers for Pokemon Red (sha1 ea9bcae6...).

Every address here was verified against a live code path in the reference
implementation and re-checked against the four save-state fixtures. Addresses
that appear only in commented-out reference code are listed in UNVERIFIED and
must not be used until confirmed with tools/ram_diff.py.
"""

from __future__ import annotations

import numpy as np

# Party members are fixed-size records laid out back to back.
PARTY_STRIDE = 0x2C

PARTY_COUNT = 0xD163
PARTY_SPECIES = tuple(0xD164 + i for i in range(6))
PARTY_LEVEL = tuple(0xD18C + PARTY_STRIDE * i for i in range(6))
PARTY_HP = tuple(0xD16C + PARTY_STRIDE * i for i in range(6))
PARTY_MAX_HP = tuple(0xD18D + PARTY_STRIDE * i for i in range(6))

BADGES = 0xD356
MAP_N = 0xD35E
X_POS = 0xD362
Y_POS = 0xD361

# Zero while walking the overworld, nonzero during battle.
IN_BATTLE = 0xD057

# Half-open range: EVENTS_END is exclusive, giving 311 bytes / 2488 flags.
EVENTS_START = 0xD747
EVENTS_END = 0xD87E
EVENT_COUNT = (EVENTS_END - EVENTS_START) * 8

MUSEUM_TICKET = (0xD754, 0)
ENEMY_LEVEL = tuple(0xD8C5 + PARTY_STRIDE * i for i in range(6))
MONEY = (0xD347, 0xD348, 0xD349)

# Present in reference comments only, never on a live path. Confirm before use.
UNVERIFIED = {
    "opponent_level_single": 0xCFF3,
    "oak_parcel_bit": (0xD74E, 1),
    "pokedex_bit": (0xD74B, 5),
    "enemy_party_count": 0xD89C,
    "pokedex_seen_range": (0xD30A, 0xD31D),
    "party_xp": (0xD179, 0xD1A5, 0xD1D1, 0xD1FD, 0xD229, 0xD255),
}


def read_u8(mem, addr: int) -> int:
    return mem[addr]


def read_u16_be(mem, addr: int) -> int:
    """HP and similar 16-bit values are stored big-endian."""
    return (mem[addr] << 8) | mem[addr + 1]


def read_bit(mem, addr: int, bit: int) -> bool:
    return bool((mem[addr] >> bit) & 1)


def bit_count(value: int) -> int:
    return int(value).bit_count()


def read_bcd(value: int) -> int:
    return 10 * ((value >> 4) & 0x0F) + (value & 0x0F)


def read_money(mem) -> int:
    hi, mid, lo = (mem[a] for a in MONEY)
    return 10000 * read_bcd(hi) + 100 * read_bcd(mid) + read_bcd(lo)


def party_count(mem) -> int:
    return mem[PARTY_COUNT]


def party_species(mem) -> list[int]:
    return [mem[a] for a in PARTY_SPECIES]


def party_levels(mem) -> list[int]:
    return [mem[a] for a in PARTY_LEVEL]


def party_hp(mem) -> list[int]:
    return [read_u16_be(mem, a) for a in PARTY_HP]


def party_max_hp(mem) -> list[int]:
    return [read_u16_be(mem, a) for a in PARTY_MAX_HP]


def hp_fraction(mem) -> float:
    """Party-wide HP as a 0-1 fraction; 0 when the party has no max HP yet."""
    total_max = sum(party_max_hp(mem))
    if total_max <= 0:
        return 0.0
    return sum(party_hp(mem)) / total_max


def badge_count(mem) -> int:
    return bit_count(mem[BADGES])


def coords(mem) -> tuple[int, int, int]:
    """Returns (x, y, map_id)."""
    return mem[X_POS], mem[Y_POS], mem[MAP_N]


def in_battle(mem) -> bool:
    return mem[IN_BATTLE] != 0


def event_bytes(mem) -> np.ndarray:
    # PyBoy returns a list for slice access, so build the buffer explicitly.
    return np.frombuffer(bytes(mem[EVENTS_START:EVENTS_END]), dtype=np.uint8)


def event_bits(mem) -> np.ndarray:
    """Event flags as 2488 uint8 bits, LSB-first to match the pret bit order."""
    return np.unpackbits(event_bytes(mem), bitorder="little")


def event_count(mem) -> int:
    return int(event_bits(mem).sum())


def event_key(index: int) -> str:
    """Flag index to its "0xD747-0" style key used by the event-name table."""
    return f"0x{EVENTS_START + index // 8:X}-{index % 8}"


def enemy_levels(mem) -> list[int]:
    return [mem[a] for a in ENEMY_LEVEL]


def snapshot(mem) -> dict:
    """Decoded game state used by the verify/diff tools and the tests."""
    x, y, map_id = coords(mem)
    return {
        "party_count": party_count(mem),
        "party_species": party_species(mem),
        "party_levels": party_levels(mem),
        "party_hp": party_hp(mem),
        "party_max_hp": party_max_hp(mem),
        "hp_fraction": round(hp_fraction(mem), 4),
        "badges": badge_count(mem),
        "map": map_id,
        "x": x,
        "y": y,
        "in_battle": in_battle(mem),
        "event_count": event_count(mem),
        "money": read_money(mem),
    }
