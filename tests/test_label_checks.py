"""
tests/test_label_checks.py
Rule-based label checks of notebook E+ (src/label_checks.py): volumes and
centroids of every label, the default size cut-offs, and the review list the
suspect navigator walks -- small labels as 'deleted', large ones as 'split',
duplicates as 'merge'.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import label_checks as lc  # noqa: E402
import label_suspects as ls  # noqa: E402

SPACING = (0.5, 0.25, 0.25)


def _labels() -> np.ndarray:
    """Ten 4x8x8 nuclei, one tiny fragment (11), one double-size nucleus (12)
    and a duplicate pair (13 / 14: one nucleus split down the middle)."""
    labels = np.zeros((10, 120, 120), np.uint16)
    for i in range(10):
        y, x = 5 + 22 * (i // 5), 5 + 22 * (i % 5)
        labels[2:6, y:y + 8, x:x + 8] = i + 1
    labels[3, 100, 100] = 11
    labels[2:6, 60:68, 5:21] = 12
    labels[2:6, 90:98, 40:44] = 13
    labels[2:6, 90:98, 44:48] = 14
    return labels


def test_table_has_volume_and_centroid_of_every_label():
    table = lc.label_table(_labels(), SPACING)
    assert list(table["label_id"]) == list(range(1, 15))
    one = table.set_index("label_id").loc[1]
    assert one["volume_um3"] == pytest.approx(4 * 8 * 8 * np.prod(SPACING))
    assert (one["centroid_z"], one["centroid_y"], one["centroid_x"]) == \
        pytest.approx((3.5, 8.5, 8.5))


def test_table_slab_by_slab_equals_whole(monkeypatch):
    labels = _labels()
    whole = lc.label_table(labels, SPACING)
    monkeypatch.setattr(lc, "SLAB_VOXELS", 120 * 120)       # one plane at a time
    assert whole.equals(lc.label_table(labels, SPACING))


def test_default_cutoffs_bracket_the_median():
    volumes = np.array([10.0] * 20 + [0.5, 40.0])
    small, large = lc.default_cutoffs(volumes)
    assert small == pytest.approx(lc.SMALL_FACTOR * 10.0)
    assert large == pytest.approx(lc.LARGE_FACTOR * 10.0)


def test_review_list_flags_each_kind():
    labels = _labels()
    table = lc.label_table(labels, SPACING)
    one = float(table["volume_um3"].iloc[0])
    checks = lc.check_labels(labels, SPACING, table, small_um3=0.3 * one,
                             large_um3=1.6 * one, duplicate_um=2.0)
    by_id = checks.set_index("label_id")
    assert by_id.loc[11, "p_deleted"] > 0 and by_id.loc[11, "note"].startswith("small")
    assert by_id.loc[12, "p_split"] > 0 and by_id.loc[12, "note"].startswith("large")
    assert by_id.loc[13, "p_merge"] > 0 and by_id.loc[14, "p_merge"] > 0
    assert "14" in by_id.loc[13, "note"]                    # names its partner
    assert (by_id.loc[1:10, "score"] == 0).all()            # the good ones unflagged
    # what the navigator needs
    for column in ("label_id", "score", *ls.CENTROIDS, *(f"p_{k}" for k in ls.KINDS)):
        assert column in checks.columns
    listed = ls.ranked_with_random(checks)
    assert set(listed["label_id"].iloc[:4]) == {11, 12, 13, 14}


def test_counts_line():
    labels = _labels()
    table = lc.label_table(labels, SPACING)
    one = float(table["volume_um3"].iloc[0])
    checks = lc.check_labels(labels, SPACING, table, 0.3 * one, 1.6 * one, 2.0)
    assert lc.counts(checks) == {"small": 1, "large": 1, "duplicate": 2}


def test_empty_labels():
    labels = np.zeros((4, 10, 10), np.uint16)
    table = lc.label_table(labels, SPACING)
    assert table.empty
    assert lc.check_labels(labels, SPACING, table, 1.0, 10.0, 2.0).empty
