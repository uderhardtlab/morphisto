"""Tests for src/label_split.py: one nucleus label divided among centres the
user places -- along the neck of the merged shape, or to the nearest centre."""
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import numpy.testing as npt
import pytest

import label_split as ls

SPACING = (1.0, 1.0, 1.0)


def _dumbbell(shape=(15, 31, 61)):
    """A big ball (r 8) left and a small one (r 5) right, joined by a thin
    bar: two nuclei segmented as one.  Returns the mask, both balls and
    their centres."""
    zz, yy, xx = np.indices(shape)
    big_c, small_c = np.array([7, 15, 18]), np.array([7, 15, 40])
    big = (zz - 7) ** 2 + (yy - 15) ** 2 + (xx - 18) ** 2 <= 8 ** 2
    small = (zz - 7) ** 2 + (yy - 15) ** 2 + (xx - 40) ** 2 <= 5 ** 2
    bar = (abs(zz - 7) <= 1) & (abs(yy - 15) <= 1) & (xx > 18) & (xx < 40)
    return big | small | bar, big, small, big_c, small_c


def _snowman(shape=(19, 21, 41)):
    """Big ball (r 8, x 18) overlapping a small one (r 5, x 30): their waist
    lies at x 25.6, halfway between the centres is x 24."""
    zz, yy, xx = np.indices(shape)
    big = (zz - 9) ** 2 + (yy - 10) ** 2 + (xx - 18) ** 2 <= 8 ** 2
    small = (zz - 9) ** 2 + (yy - 10) ** 2 + (xx - 30) ** 2 <= 5 ** 2
    return big | small, xx, np.array([9, 10, 18]), np.array([9, 10, 30])


def test_the_neck_cut_keeps_each_ball_whole():
    mask, big, small, big_c, small_c = _dumbbell()
    pieces = ls.split_mask(mask, [big_c, small_c], SPACING, cut="neck")
    assert (pieces[big] == 1).all() and (pieces[small] == 2).all()
    assert ((pieces > 0) == mask).all()


def test_the_neck_cut_follows_the_waist():
    mask, xx, big_c, small_c = _snowman()
    pieces = ls.split_mask(mask, [big_c, small_c], SPACING, cut="neck")
    assert (pieces[mask & (xx <= 24)] == 1).all()
    assert (pieces[mask & (xx >= 27)] == 2).all()
    beyond_halfway = mask & (xx == 25)                         # big ball's side
    assert (pieces[beyond_halfway] == 1).mean() > 0.5


def test_the_nearest_cut_goes_halfway_between_the_centres():
    mask, xx, big_c, small_c = _snowman()
    pieces = ls.split_mask(mask, [big_c, small_c], SPACING, cut="nearest")
    assert (pieces[mask & (xx < 24)] == 1).all()
    assert (pieces[mask & (xx > 24)] == 2).all()               # the big ball is cut


def test_nearest_is_measured_in_micrometres():
    mask = np.ones((9, 9, 9), bool)
    centres = [(2, 4, 4), (6, 4, 0)]
    spacing = (2.0, 0.5, 0.5)
    pieces = ls.split_mask(mask, centres, spacing, cut="nearest")
    um = np.indices(mask.shape).reshape(3, -1).T * spacing
    d = [np.linalg.norm(um - np.multiply(c, spacing), axis=1) for c in centres]
    clear = np.abs(d[0] - d[1]) > 1e-6                          # no ties
    expected = np.where(d[0] < d[1], 1, 2)
    npt.assert_array_equal(pieces.ravel()[clear], expected[clear])


@pytest.mark.parametrize("spacing", [(1.0, 1.0, 1.0), (2.0, 0.46, 0.46)])
def test_without_a_neck_the_cut_falls_between_the_centres(spacing):
    # one elongated blob, centres off its middle at different depths: the
    # deeper centre must not flood the other's part
    zz, yy, xx = np.indices((15, 31, 81))
    mask = (((zz - 7) / 6.0) ** 2 + ((yy - 15) / 12.0) ** 2
            + ((xx - 40) / 38.0) ** 2 <= 1)
    centres = [(7, 15, 28), (7, 15, 64)]                      # depth: 28 deeper
    pieces = ls.split_mask(mask, centres, spacing, cut="neck")
    sizes = np.bincount(pieces[mask])[1:]
    assert sizes.min() > 0.3 * mask.sum()
    xx_mid = (28 + 64) / 2
    assert (pieces[mask & (xx < xx_mid - 3)] == 1).all()
    assert (pieces[mask & (xx > xx_mid + 3)] == 2).all()


def test_a_fragment_without_a_centre_goes_to_the_nearest_piece():
    mask, big, small, big_c, small_c = _dumbbell()
    mask = mask.copy()
    mask[7, 15, 58:60] = True                                   # stray, not connected
    pieces = ls.split_mask(mask, [big_c, small_c], SPACING, cut="neck")
    assert ((pieces > 0) == mask).all()
    assert (pieces[7, 15, 58:60] == 2).all()


def test_centres_are_rounded_to_voxels():
    mask, big, small, big_c, small_c = _dumbbell()
    pieces = ls.split_mask(mask, [big_c + 0.4, small_c - 0.3], SPACING)
    assert pieces[tuple(big_c)] == 1 and pieces[tuple(small_c)] == 2


@pytest.mark.parametrize("centres, message", [
    ([(7, 15, 18)], "at least two"),
    ([(7, 15, 18), (0, 0, 0)], "Centre 2 lies outside"),
    ([(7, 15, 18), (7, 15, 99)], "Centre 2 lies outside"),
    ([(7, 15, 18), (7.2, 15, 18)], "same voxel"),
])
def test_bad_centres_are_refused(centres, message):
    mask = _dumbbell()[0]
    with pytest.raises(ValueError, match=message):
        ls.split_mask(mask, centres, SPACING)


def test_an_unknown_cut_is_refused():
    mask, _, _, big_c, small_c = _dumbbell()
    with pytest.raises(ValueError, match="cut"):
        ls.split_mask(mask, [big_c, small_c], SPACING, cut="straight")


def test_three_centres_three_pieces():
    mask = np.zeros((5, 5, 40), bool)
    mask[1:4, 1:4, 2:38] = True
    pieces = ls.split_mask(mask, [(2, 2, 4), (2, 2, 20), (2, 2, 35)], SPACING)
    assert set(np.unique(pieces[mask])) == {1, 2, 3}
    assert pieces[2, 2, 4] == 1 and pieces[2, 2, 20] == 2 and pieces[2, 2, 35] == 3
