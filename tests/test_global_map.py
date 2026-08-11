"""Tests for the local-to-global coordinate stitching."""

import pytest

from pokered_rl import global_map


def test_shape_is_derived_from_data():
    rows, cols = global_map.shape()
    assert (rows, cols) == (444 + 2 * global_map.PAD, 436 + 2 * global_map.PAD)


def test_world_bounding_box_is_not_a_map():
    assert global_map.WORLD_ID not in global_map.map_offsets()


def test_known_maps_are_present():
    offsets = global_map.map_offsets()
    for map_id in (0, 1, 2, 3, 12, 38, 40, 51, 54):
        assert map_id in offsets


def test_unknown_map_returns_none():
    assert global_map.local_to_global(0, 0, 9999) is None


def test_origin_includes_pad():
    offsets = global_map.map_offsets()
    x_off, y_off = offsets[0]
    assert global_map.local_to_global(0, 0, 0) == (y_off + global_map.PAD, x_off + global_map.PAD)


def test_distinct_maps_do_not_collide():
    """The point of stitching: same local coords, different global cells."""
    a = global_map.local_to_global(5, 5, 0)
    b = global_map.local_to_global(5, 5, 1)
    assert a is not None and b is not None and a != b


@pytest.mark.parametrize("map_id", [0, 1, 2, 12, 40, 51])
def test_results_stay_inside_the_array(map_id):
    rows, cols = global_map.shape()
    for x, y in ((0, 0), (10, 10), (19, 17)):
        position = global_map.local_to_global(x, y, map_id)
        if position is not None:
            assert 0 <= position[0] < rows and 0 <= position[1] < cols
