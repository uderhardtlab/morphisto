"""Rules of the SAM2 label correction: crop margin and related helpers."""

import sys
from pathlib import Path

import numpy as np

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import crop_repair_session as crs  # noqa: E402
import label_repair as lr  # noqa: E402

FULL = (slice(None),) * 3
VOX = (2.0, 0.25, 0.25)


def _column(z0, z1, shape=(12, 64, 64)):
    labels = np.zeros(shape, np.uint16)
    labels[z0:z1, 20:30, 20:30] = 1
    return labels


class TestCropMargin:
    def test_margin_zero_keeps_todays_spec(self):
        spec = crs.compute_crop_spec(_column(3, 7), 1, 0, crop_size=32)
        assert (spec.z_min, spec.z_max) == (3, 7)
        assert (
            crs.compute_crop_spec(_column(3, 7), 1, 0, crop_size=32, z_margin=0) == spec
        )

    def test_margin_adds_slices_both_sides(self):
        spec = crs.compute_crop_spec(_column(3, 7), 1, 0, crop_size=32, z_margin=2)
        assert (spec.z_min, spec.z_max) == (1, 9)

    def test_margin_clipped_to_volume(self):
        low = crs.compute_crop_spec(_column(0, 3), 1, 0, crop_size=32, z_margin=5)
        high = crs.compute_crop_spec(_column(9, 12), 1, 0, crop_size=32, z_margin=5)
        assert (low.z_min, low.z_max) == (0, 8)
        assert (high.z_min, high.z_max) == (4, 12)

    def test_generate_crop_specs_passes_margin(self):
        specs = crs.generate_crop_specs(_column(3, 7), [1], crop_size=32, z_margin=2)
        assert (specs[0].z_min, specs[0].z_max) == (1, 9)


class TestWindow:
    def test_window_min_side_and_contains_click(self):
        w = lr.sam_window((40, 600, 600), [(20, 300, 300)], VOX)
        assert (w[1].stop - w[1].start, w[2].stop - w[2].start) == (256, 256)
        assert w[1].start <= 300 < w[1].stop and (w[0].start, w[0].stop) == (5, 36)

    def test_window_covers_target_plus_pad(self):
        w = lr.sam_window(
            (40, 600, 600),
            [(15, 250, 250)],
            VOX,
            target_bbox=(10, 21, 100, 400, 200, 260),
        )
        assert w[1].start <= 84 and w[1].stop >= 416
        assert (w[0].start, w[0].stop) == (0, 31)

    def test_window_clipped_at_border_is_shifted_inside(self):
        w = lr.sam_window((40, 600, 600), [(5, 10, 590)], VOX)
        assert (w[1].start, w[1].stop, w[2].start, w[2].stop) == (0, 256, 344, 600)

    def test_window_non_square_when_image_narrow(self):
        w = lr.sam_window((20, 100, 600), [(10, 50, 300)], VOX)
        assert (w[1].stop - w[1].start, w[2].stop - w[2].start) == (100, 256)

    def test_crop_is_used_whole(self):
        w = lr.sam_window(
            (16, 224, 224),
            [(8, 100, 100)],
            (0.8, 0.3, 0.3),
            target_bbox=(3, 13, 80, 120, 80, 120),
        )
        assert w == (slice(0, 16), slice(0, 224), slice(0, 224))

    def test_window_z_contains_click_outside_target(self):
        w = lr.sam_window(
            (40, 600, 600),
            [(30, 300, 300)],
            VOX,
            target_bbox=(2, 4, 290, 310, 290, 310),
        )
        assert (w[0].start, w[0].stop) == (0, 31)

    def test_label_bbox(self):
        labels = np.zeros((6, 20, 20), np.uint16)
        labels[1:3, 4:9, 5:7] = 4
        assert lr.label_bbox(labels, 4) == (1, 3, 4, 9, 5, 7)
        assert lr.label_bbox(labels, 5) is None


def _two():  # L=1 and neighbour M=2, side by side in y
    labels = np.zeros((6, 20, 20), np.uint16)
    labels[1:5, 4:10, 4:10] = 1
    labels[1:5, 10:16, 4:10] = 2
    return labels


def _box(shape, z, y, x):
    m = np.zeros(shape, bool)
    m[z, y, x] = True
    return m


class TestObjectRules:
    def test_new_object_only_into_background(self):
        labels, before = _two(), _two()
        mask = _box(labels.shape, slice(2, 4), slice(12, 18), slice(8, 14))
        _, ok, _, info = lr.apply_sam_object(labels, FULL, mask)
        assert ok and info["label"] == 3 and info["touched"] == [3]
        assert np.all(labels[mask & (before == 0)] == 3)
        assert np.all(labels[mask & (before == 2)] == 2)
        assert info["neighbours_lost"] == {} and info["removed"] == []

    def test_replace_target_keeps_neighbours(self):
        labels, before = _two(), _two()
        mask = _box(labels.shape, slice(1, 6), slice(5, 11), slice(5, 11))
        _, ok, _, info = lr.apply_sam_object(labels, FULL, mask, target=1)
        assert ok and info["label"] == 1 and info["touched"] == [1]
        assert np.all(labels[(before == 1) & ~mask] == 0)
        assert np.all(labels[mask & ((before == 0) | (before == 1))] == 1)
        assert np.all(labels[mask & (before == 2)] == 2)
        assert np.count_nonzero(labels == 2) == np.count_nonzero(before == 2)

    def test_target_outside_window_untouched(self):
        labels = _two()
        labels[0, 0, 19] = 1
        win = (slice(0, 6), slice(0, 20), slice(0, 12))
        mask = _box((6, 20, 12), slice(1, 5), slice(4, 10), slice(4, 10))
        _, ok, _, _ = lr.apply_sam_object(labels, win, mask, target=1)
        assert ok and labels[0, 0, 19] == 1

    def test_replace_refused_when_mask_misses_target(self):
        for switch in (False, True):
            labels, before = _two(), _two()
            mask = _box(labels.shape, slice(1, 5), slice(11, 15), slice(5, 9))
            _, ok, msg, _ = lr.apply_sam_object(
                labels, FULL, mask, target=1, take_neighbours=switch
            )
            assert not ok and "overlap" in msg and np.array_equal(labels, before)

    def test_empty_mask_no_change(self):
        labels, before = _two(), _two()
        _, ok, msg, _ = lr.apply_sam_object(
            labels, FULL, np.zeros(labels.shape, bool), target=1
        )
        assert not ok and "empty" in msg and np.array_equal(labels, before)

    def test_new_id_given_is_used(self):
        labels = _two()
        mask = _box(labels.shape, slice(2, 4), slice(0, 3), slice(0, 3))
        _, ok, _, info = lr.apply_sam_object(labels, FULL, mask, new_id=7)
        assert ok and info["label"] == 7 and info["touched"] == [7]
        assert np.all(labels[mask] == 7) and np.count_nonzero(labels == 7) == 18

    def test_new_id_overflow_refused(self):
        labels = _two()
        labels[0, 0, 0] = 65535
        before = labels.copy()
        mask = _box(labels.shape, slice(2, 4), slice(0, 3), slice(10, 13))
        _, ok, msg, _ = lr.apply_sam_object(labels, FULL, mask)
        assert not ok and "uint16" in msg and np.array_equal(labels, before)

    def test_take_neighbours_shrinks_neighbour(self):
        labels, before = _two(), _two()
        mask = _box(labels.shape, slice(1, 5), slice(8, 12), slice(4, 10))
        n = int(np.count_nonzero(mask & (before == 2)))
        assert n == 4 * 2 * 6
        _, ok, msg, info = lr.apply_sam_object(
            labels, FULL, mask, target=1, take_neighbours=True
        )
        assert ok and info["neighbours_lost"] == {2: n}
        assert 2 in info["touched"] and 1 in info["touched"]
        assert info["removed"] == [] and np.all(labels[mask] == 1)
        assert np.count_nonzero(labels == 2) == np.count_nonzero(before == 2) - n
        assert "2" in msg and str(n) in msg

    def test_take_neighbours_reports_removed_neighbour(self):
        labels = _two()
        labels[2:4, 17:19, 2:4] = 3
        mask = _box(labels.shape, slice(1, 5), slice(16, 20), slice(0, 6))
        mask[1:5, 8:10, 4:6] = True
        _, ok, msg, info = lr.apply_sam_object(
            labels, FULL, mask, target=1, take_neighbours=True
        )
        assert ok and info["removed"] == [3] and info["neighbours_lost"] == {3: 8}
        assert "3" in msg and not np.any(labels == 3)

    def test_neighbour_gone_from_window_but_alive_elsewhere_not_removed(self):
        labels = _two()
        labels[2:4, 17:19, 2:4] = 3
        labels[0, 0, 19] = 3
        win = (slice(0, 6), slice(0, 20), slice(0, 12))
        mask = _box((6, 20, 12), slice(1, 5), slice(16, 20), slice(0, 6))
        mask[1:5, 8:10, 4:6] = True
        _, ok, _, info = lr.apply_sam_object(
            labels, win, mask, target=1, take_neighbours=True
        )
        assert ok and info["removed"] == [] and info["neighbours_lost"] == {3: 8}

    def test_take_neighbours_new_object(self):
        labels, before = _two(), _two()
        mask = _box(labels.shape, slice(2, 4), slice(9, 13), slice(5, 8))
        n = int(np.count_nonzero(mask & (before == 2)))
        _, ok, _, info = lr.apply_sam_object(
            labels, FULL, mask, target=0, take_neighbours=True
        )
        assert ok and info["label"] == 3 and info["neighbours_lost"] == {1: 6, 2: n}
        assert np.all(labels[mask] == 3)
        assert sorted(info["touched"]) == [1, 2, 3]


def _split_labels():
    labels = np.zeros((6, 20, 20), np.uint16)
    labels[1:5, 4:8, 2:18] = 1
    labels[1:5, 10:14, 2:18] = 2
    return labels


class TestSplitRules:
    def test_split_partitions_without_holes(self):
        labels, before = _split_labels(), _split_labels()
        a = _box(labels.shape, slice(1, 5), slice(4, 8), slice(2, 9))
        b = _box(labels.shape, slice(1, 5), slice(4, 14), slice(11, 18))
        _, ok, msg, info = lr.apply_sam_split(labels, FULL, a, b, 1, VOX)
        assert ok and info["label"] == 3 and info["touched"] == [1, 3]
        was_l = before == 1
        xs = np.arange(20)[None, None, :] + np.zeros(labels.shape, int)
        assert np.all((labels[was_l] == 1) | (labels[was_l] == 3))
        n1, n3 = np.count_nonzero(labels == 1), np.count_nonzero(labels == 3)
        assert n1 + n3 == np.count_nonzero(was_l)
        assert np.all(labels[was_l & (xs <= 9)] == 1)
        assert np.all(labels[was_l & (xs >= 10)] == 3)
        assert np.all(labels[before == 0] == 0)
        assert np.array_equal(labels == 2, before == 2)
        assert "SAM Split" in msg and str(n3) in msg

    def test_split_overlap_goes_to_nearer_exclusive_part(self):
        labels = _split_labels()
        a = _box(labels.shape, slice(1, 5), slice(4, 8), slice(2, 13))
        b = _box(labels.shape, slice(1, 5), slice(4, 8), slice(8, 18))
        _, ok, _, _ = lr.apply_sam_split(labels, FULL, a, b, 1, VOX)
        assert ok
        row = labels[2, 5]
        assert np.all(row[2:10] == 1) and row[10] == 1
        assert np.all(row[11:18] == 3)

    def test_split_refused_when_one_part_empty(self):
        labels, before = _split_labels(), _split_labels()
        a = _box(labels.shape, slice(1, 5), slice(4, 8), slice(2, 9))
        b = _box(labels.shape, slice(1, 5), slice(10, 14), slice(2, 9))
        _, ok, msg, _ = lr.apply_sam_split(labels, FULL, a, b, 1, VOX)
        assert not ok and "SAM Split" in msg and np.array_equal(labels, before)

    def test_split_new_id_given_is_used(self):
        labels = _split_labels()
        a = _box(labels.shape, slice(1, 5), slice(4, 8), slice(2, 9))
        b = _box(labels.shape, slice(1, 5), slice(4, 8), slice(11, 18))
        _, ok, _, info = lr.apply_sam_split(labels, FULL, a, b, 1, VOX, new_id=9)
        assert ok and info["label"] == 9 and np.any(labels == 9)
        assert not np.any(labels == 3)

    def test_split_new_id_overflow_refused(self):
        labels = _split_labels()
        labels[0, 0, 0] = 65535
        before = labels.copy()
        a = _box(labels.shape, slice(1, 5), slice(4, 8), slice(2, 9))
        b = _box(labels.shape, slice(1, 5), slice(4, 8), slice(11, 18))
        _, ok, msg, _ = lr.apply_sam_split(labels, FULL, a, b, 1, VOX)
        assert not ok and "uint16" in msg and np.array_equal(labels, before)
