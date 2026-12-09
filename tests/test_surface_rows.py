"""Tests for src/surface_rows.py: rows of nuclei counted from the tissue
surface -- the lining row 1, the nuclei beneath it row 2, ... -- in 3D,
into folds and under overhangs, never from the dark below the tissue."""
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import numpy.testing as npt
import pytest

import surface_rows as sr

SPACING = (2.0, 0.5, 0.5)            # Z, Y, X um
THRESHOLD = 50


def _sheet(shape=(40, 60, 200), surface=10, width=None):
    """Joint space at low z (top 'first'), a surface layer of signal (z 10,
    11) and three rows of nuclei beneath it (z 12, 16, 20), 10 um apart in
    X, the second row offset; dark below.  *width*: the sheet ends there in
    X, nothing beyond (an open edge)."""
    width = width or shape[2]
    signal = np.zeros(shape, np.uint8)
    signal[surface:surface + 2, :, :width] = 100
    labels = np.zeros(shape, np.int32)
    expected = {}
    for row, z, offset in ((1, surface + 2, 0), (2, surface + 6, 10),
                           (3, surface + 10, 0)):
        for y in range(6, shape[1] - 10, 20):
            for x in range(offset + 6, width - 10, 20):
                lid = len(expected) + 1
                labels[z:z + 2, y:y + 8, x:x + 8] = lid
                expected[lid] = row
    return signal, labels, expected


def _rows(signal, labels, gap_um=20.0, **kwargs):
    result = sr.surface_rows(signal, labels, SPACING, THRESHOLD, top='first',
                             smooth_um=1.0, gap_um=gap_um, **kwargs)
    return dict(zip(result.ids.tolist(), result.rows.tolist())), result


def test_rows_beneath_a_flat_surface():
    signal, labels, expected = _sheet()
    rows, result = _rows(signal, labels)
    assert rows == expected
    assert result.joint[:10].all() and not result.joint[12:].any()


@pytest.mark.parametrize('top', ['first', 'last'])
def test_a_thin_joint_space_at_the_top_face_stays_open(top):
    # the joint space goes on beyond the stack: 8 um of it are not bridged
    signal, labels, expected = _sheet(surface=4)
    if top == 'last':
        signal, labels = signal[::-1].copy(), labels[::-1].copy()
    result = sr.surface_rows(signal, labels, SPACING, THRESHOLD, top=top, smooth_um=1.0,
                             gap_um=20.0)
    assert dict(zip(result.ids.tolist(), result.rows.tolist())) == expected


def test_the_dark_below_the_tissue_is_no_joint_space():
    # the sheet ends at x 150: the joint space reaches the bottom beside it,
    # the dark under the sheet is still not joint space
    signal, labels, expected = _sheet(width=150)
    rows, result = _rows(signal, labels)
    inner = [lid for lid, row in expected.items()
             if row == 3 and (labels[20:22, :, :100] == lid).any()]
    assert inner and all(rows[lid] == 3 for lid in inner)
    f = result.factor                                   # the joint space: on the grid
    assert result.joint[:, :, 180 // f].all()             # beside the sheet
    assert not result.joint[30:, :, :100 // f].any()       # under it


def test_nuclei_at_a_gap_column_are_flagged():
    # beyond x 150 no tissue down to the bottom: the nuclei at that edge touch
    # the gap or get their rows through it, not from the surface
    signal, labels, expected = _sheet(width=150)
    rows, result = _rows(signal, labels)
    flagged = dict(zip(result.ids.tolist(), result.at_gap.tolist()))
    edge_row_3, edge_row_2 = labels[20, 30, 130], labels[16, 30, 140]
    assert (expected[edge_row_3], expected[edge_row_2]) == (3, 2)
    assert rows[edge_row_3] == 1 and rows[edge_row_2] == 1      # through the gap
    edge = [lid for lid in expected if (labels[:, :, 126:] == lid).any()]
    inner = [lid for lid in expected if (labels[:, :, :100] == lid).any()]
    assert edge and all(flagged[lid] for lid in edge)
    assert inner and not any(flagged[lid] for lid in inner)
    _, closed = _rows(*_sheet()[:2])
    assert not closed.at_gap.any()                         # no gap: nothing flagged


def test_a_nucleus_beside_a_gap_is_flagged_though_its_row_stays():
    # a piece of tissue across an 8 um gap from the sheet: the joint space
    # above its nucleus is its own column's, its row 1 does not need the gap
    # -- it still lies at one
    signal, labels, expected = _sheet(width=150)
    signal[10:22, :, 166:200] = 100                        # 12000 um3: not free
    labels[12:14, 26:34, 176:184] = 99
    rows, result = _rows(signal, labels, gap_um=4.0)
    flagged = dict(zip(result.ids.tolist(), result.at_gap.tolist()))
    assert rows[99] == 1 and flagged[99]


def test_nuclei_under_an_overhang_line_the_pocket():
    signal, labels, expected = _sheet(surface=24)          # base: rows from z 26
    signal[6:8, :, 40:160] = 100                           # a shelf over x 40 - 160
    signal[6:26, :, 150:160] = 100                         # held by a wall at x 150
    rows, result = _rows(signal, labels, gap_um=10.0)
    f = result.factor
    assert result.joint[8:24, :, 60 // f:140 // f].all()   # the pocket under the shelf
    pocket = [lid for lid, row in expected.items() if row == 1
              and (labels[26:28, :, 60:140] == lid).any()]
    assert pocket and all(rows[lid] == 1 for lid in pocket)


def test_gaps_narrower_than_the_bridging_are_closed():
    signal, labels, expected = _sheet()
    signal[10:22] = 100                                 # tissue all through the sheet
    signal[10:16, 22:38, 54:66] = 0                        # a pit 6 um wide, 12 um deep
    beneath = labels[16, 30, 60]                           # onto a row-2 nucleus
    assert expected[beneath] == 2
    rows, _ = _rows(signal, labels, gap_um=20.0)
    assert rows == expected
    rows, _ = _rows(signal, labels, gap_um=2.0)            # not bridged: it lies open
    assert rows[beneath] == 1


def test_a_nucleus_floating_in_the_joint_space_has_no_row():
    signal, labels, expected = _sheet(surface=24)          # 40 um of joint space
    labels[2:4, 26:34, 96:104] = 99
    rows, _ = _rows(signal, labels)
    assert rows[99] == 0
    assert all(rows[lid] == row for lid, row in expected.items())


def test_the_rows_of_some_y_rows_are_those_of_the_whole_volume():
    signal, labels, _ = _sheet(shape=(40, 200, 120))
    whole, _ = _rows(signal, labels)
    part, result = _rows(signal, labels, rows=slice(80, 120))
    assert part and all(whole[lid] == row for lid, row in part.items())
    assert result.joint.shape[1] < labels.shape[1]


def test_the_grid_is_about_a_micrometre():
    assert sr.grid_factor(0.46126) == 2 and sr.grid_factor(0.25) == 4
    assert sr.grid_factor(1.2) == 1


def test_kept_territories_end_where_other_rows_begin():
    signal, labels, expected = _sheet()
    _, result = _rows(signal, labels, territories=True)
    mask = sr.kept_territory(result, max_row=2, shape=labels.shape)
    assert mask.shape == labels.shape and mask.dtype == bool
    for lid, row in expected.items():
        inside = mask[labels == lid]
        assert inside.all() if row <= 2 else not inside.any()
    assert mask[10, 30, 30]                             # the surface layer above row 1
    assert not mask[:9].any()                              # not the joint space


def test_joint_distance_grows_away_from_the_joint_space():
    signal = np.zeros((12, 40, 40), np.uint8)
    signal[:6] = 100                                    # tissue below, joint space above
    distance, factor = sr.joint_distance(signal, np.zeros(signal.shape, np.int32),
                                         (2.0, 0.5, 0.5), 50.0, 'last', 1.0, 4.0)
    assert factor == 2 and distance.shape == (12, 20, 20)
    assert distance[11].max() == 0                      # inside the joint space
    assert distance[5, 10, 10] > 0
    assert distance[0, 10, 10] > distance[5, 10, 10]    # deeper is farther
