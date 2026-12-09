"""label_diff: two label volumes in, a table of the manual changes out."""
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import label_diff as ld  # noqa: E402

SHAPE = (20, 64, 64)


def _empty():
    return np.zeros(SHAPE, np.int32)


def _box(vol, label, z, y, x):
    vol[z[0]:z[1], y[0]:y[1], x[0]:x[1]] = label
    return vol


def _kinds(table):
    return sorted(table["kind"].tolist())


def test_split():
    before = _box(_empty(), 1, (2, 10), (10, 30), (10, 20))
    after = _box(_empty(), 5, (2, 10), (10, 20), (10, 20))
    _box(after, 6, (2, 10), (20, 30), (10, 20))
    table, id_map = ld.diff(before, after)
    assert len(table) == 1 and id_map == {}
    row = table.iloc[0]
    assert row["kind"] == "split"
    assert row["before_ids"] == [1] and row["after_ids"] == [5, 6]
    assert row["before_voxels"] == 8 * 20 * 10
    assert row["after_voxels"] == 8 * 20 * 10
    assert np.isnan(row["iou"])
    assert row["bbox"] == (2, 10, 10, 30, 10, 20)
    assert row["centre_z"] == pytest.approx(5.5)
    assert row["centre_y"] == pytest.approx(19.5)
    assert row["centre_x"] == pytest.approx(14.5)


def test_merge():
    before = _box(_empty(), 1, (2, 10), (10, 20), (10, 20))
    _box(before, 2, (2, 10), (20, 30), (10, 20))
    after = _box(_empty(), 9, (2, 10), (10, 30), (10, 20))
    table, id_map = ld.diff(before, after)
    assert _kinds(table) == ["merge"] and id_map == {}
    row = table.iloc[0]
    assert row["before_ids"] == [1, 2] and row["after_ids"] == [9]


def test_deleted():
    before = _box(_empty(), 1, (2, 10), (10, 20), (10, 20))
    _box(before, 2, (2, 10), (40, 50), (40, 50))
    after = _box(_empty(), 1, (2, 10), (10, 20), (10, 20))
    table, id_map = ld.diff(before, after)
    assert _kinds(table) == ["deleted"] and id_map == {1: 1}
    row = table.iloc[0]
    assert row["before_ids"] == [2] and row["after_ids"] == []
    assert row["after_voxels"] == 0


def test_added():
    before = _box(_empty(), 1, (2, 10), (10, 20), (10, 20))
    after = _box(_empty(), 1, (2, 10), (10, 20), (10, 20))
    _box(after, 4, (2, 10), (40, 50), (40, 50))
    table, id_map = ld.diff(before, after)
    assert _kinds(table) == ["added"] and id_map == {1: 1}
    row = table.iloc[0]
    assert row["before_ids"] == [] and row["after_ids"] == [4]
    assert row["before_voxels"] == 0


def test_reshaped_below_same_iou():
    before = _box(_empty(), 1, (2, 10), (10, 30), (10, 30))
    after = _box(_empty(), 1, (2, 10), (10, 30), (10, 20))
    table, id_map = ld.diff(before, after)
    assert _kinds(table) == ["reshaped"] and id_map == {}
    assert table.iloc[0]["iou"] == pytest.approx(0.5)


def test_tangled():
    before = _box(_empty(), 1, (2, 10), (10, 20), (10, 30))
    _box(before, 2, (2, 10), (20, 30), (10, 30))
    after = _box(_empty(), 5, (2, 10), (10, 30), (10, 20))
    _box(after, 6, (2, 10), (10, 30), (20, 30))
    table, _ = ld.diff(before, after)
    assert _kinds(table) == ["tangled"]
    row = table.iloc[0]
    assert row["before_ids"] == [1, 2] and row["after_ids"] == [5, 6]


def test_brush_slice_links_nothing():
    before = _box(_empty(), 1, (2, 10), (10, 30), (10, 30))
    _box(before, 2, (2, 10), (30, 50), (10, 30))
    after = before.copy()
    # label 2 paints over 10 % of label 1 (two of twenty rows)
    after[2:10, 28:30, 10:30] = 2
    table, _ = ld.diff(before, after)
    assert "merge" not in table["kind"].tolist()
    assert set(table["kind"]) <= {"reshaped"}
    assert len(table) == 0 or all(len(r) == 1 for r in table["before_ids"])


def test_renamed_ids_are_unchanged():
    before = _box(_empty(), 3, (2, 10), (10, 20), (10, 20))
    after = _box(_empty(), 7, (2, 10), (10, 20), (10, 20))
    table, id_map = ld.diff(before, after)
    assert len(table) == 0 and id_map == {3: 7}
    assert list(table.columns) == ld.COLUMNS


def test_reclassified():
    before = _box(_empty(), 3, (2, 10), (10, 20), (10, 20))
    after = _box(_empty(), 7, (2, 10), (10, 20), (10, 20))
    table, id_map = ld.diff(
        before, after, classes_before={3: "pos"}, classes_after={7: "neg"}
    )
    assert _kinds(table) == ["reclassified"] and id_map == {3: 7}
    row = table.iloc[0]
    assert row["class_before"] == "pos" and row["class_after"] == "neg"
    # same class or unknown class: no row
    table, _ = ld.diff(
        before, after, classes_before={3: "pos"}, classes_after={7: "pos"}
    )
    assert len(table) == 0
    table, _ = ld.diff(before, after, classes_before={3: "pos"})
    assert len(table) == 0


def test_chunked_equals_unchunked():
    rng = np.random.default_rng(0)
    before = _empty()
    after = _empty()
    for i in range(12):
        z = int(rng.integers(0, 12))
        y = int(rng.integers(0, 48))
        x = int(rng.integers(0, 48))
        _box(before, i + 1, (z, z + 6), (y, y + 12), (x, x + 12))
    after[...] = before
    after[after == 3] = 0
    after[after == 5] = 40
    after[0:20, 0:6, 0:6] = 41
    results = [ld.diff(before, after, slab=s) for s in (1, 3, 16)]
    ref_table, ref_map = results[0]
    assert len(ref_table) > 0
    for table, id_map in results[1:]:
        pd.testing.assert_frame_equal(table, ref_table)
        assert id_map == ref_map
    pairs = [ld.overlaps(before, after, slab=s) for s in (1, 5, 16)]
    for p, vb, va in pairs[1:]:
        pd.testing.assert_frame_equal(p, pairs[0][0])
        assert vb == pairs[0][1] and va == pairs[0][2]


def test_shape_mismatch_refused():
    with pytest.raises(ValueError) as err:
        ld.diff(np.zeros((4, 5, 6), np.int32), np.zeros((4, 5, 7), np.int32))
    assert "(4, 5, 6)" in str(err.value) and "(4, 5, 7)" in str(err.value)


def test_uint16_vs_int32_inputs():
    before = _box(_empty(), 3, (2, 10), (10, 30), (10, 20)).astype(np.uint16)
    after = _box(_empty(), 5, (2, 10), (10, 20), (10, 20))
    _box(after, 6, (2, 10), (20, 30), (10, 20))
    table, _ = ld.diff(before, after)
    assert _kinds(table) == ["split"]
    assert table.iloc[0]["after_ids"] == [5, 6]


def test_overlaps_counts():
    before = _box(_empty(), 1, (0, 4), (0, 4), (0, 4))
    after = _box(_empty(), 2, (2, 6), (0, 4), (0, 4))
    pairs, vol_b, vol_a = ld.overlaps(before, after)
    assert pairs.to_dict("records") == [{"before": 1, "after": 2, "voxels": 32}]
    assert vol_b == {1: 64} and vol_a == {2: 64}
