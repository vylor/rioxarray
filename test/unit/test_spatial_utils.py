import math

import pytest
from affine import Affine
from numpy.testing import assert_array_equal

from rioxarray._spatial_utils import _resolution, affine_to_coords


def test_affine_to_coords():
    coords = affine_to_coords(Affine(1.0, 0.0, 0.0, 0.0, -1.0, 2.0), width=3, height=2)
    assert_array_equal(coords["x"], [0.5, 1.5, 2.5])
    assert_array_equal(coords["y"], [1.5, 0.5])


def test_affine_to_coords__rotation():
    coords = affine_to_coords(Affine(1.0, 1.0, 0.0, 0.0, -1.0, 2.0), width=2, height=2)
    assert_array_equal(coords["x"], [[1.0, 2.0], [2.0, 3.0]])
    assert_array_equal(coords["y"], [[1.5, 1.5], [0.5, 0.5]])


@pytest.mark.parametrize(
    "affine, expected",
    [
        # Shear in only one off-diagonal term: the y pixel step is
        # (6, -10), so its full length is sqrt(6**2 + 10**2).
        (Affine(10, 6, 0, 0, -10, 0), (10, math.sqrt(136))),
        # South-up rotation: both pixel steps have length 10.
        (Affine(0, 10, 0, -10, 0, 0), (10, 10)),
        # North-up rasters keep their signed resolution.
        (Affine(10, 0, 0, 0, -10, 0), (10, -10)),
    ],
)
def test_resolution__shear_or_rotation(affine, expected):
    assert _resolution(affine) == pytest.approx(expected)
