"""The vectorised input code must reproduce the original per-frame loops exactly
(tests/reference_inputs.py) on whole recordings."""
import numpy as np
import pytest

import inputs as new
import reference_inputs as ref
from data import episodes

CASES = [("participants", 0), ("participants", 33), ("parkland", 0)]


@pytest.fixture(scope="module", params=CASES, ids=lambda c: f"{c[0]}-{c[1]}")
def ep(request):
    dataset, i = request.param
    return episodes(dataset)[i]


def test_ro_inputs_identical(ep):
    for a, b in zip(ref.ro_inputs(ep), new.ro_inputs(ep)):
        assert a.dtype == b.dtype and np.array_equal(a, b)


@pytest.mark.parametrize("horizon", [10, 20, 40])
def test_wall_grids_identical(ep, horizon):
    assert np.array_equal(ref.wall_grids(ep, horizon), new.wall_grids(ep, horizon))


@pytest.mark.parametrize("horizon", [10, 20, 40])
def test_sectors_identical(ep, horizon):
    a, b = ref.sectors(ep, horizon), new.sectors(ep, horizon)
    assert a.dtype == b.dtype and np.array_equal(a, b)


def test_stack_grids_identical(ep):
    a, b = ref.stack_grids(ep), new.stack_grids(ep)
    for horizon in a:
        assert np.array_equal(a[horizon], b[horizon]), horizon


def test_off_map_and_empty_frames_follow_the_original():
    """Edge cases the original handles specially: no objects at all, and all off the map."""
    shape = (70, 130)
    xs, ys = np.array([[1.0, 2.0], [999.0, 999.0], [0.0, 0.0]]), np.zeros((3, 2))
    valid = np.array([[True, True], [True, True], [False, False]])
    maps_, which = new.distance_maps(xs, ys, valid, shape)
    assert np.all(maps_[which[2]] == max(shape))           # no objects: constant
    assert maps_[which[1]].shape == shape                  # objects off the map: all-free mask
    assert maps_[which[0]].min() == 0.0                    # objects on the map: real distances
    for t in range(3):
        pts = [(x, y) for x, y, v in zip(xs[t], ys[t], valid[t]) if v]
        assert np.array_equal(maps_[which[t]], ref._distance(pts, shape))
