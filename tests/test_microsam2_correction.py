"""
SAM2 corrections in a local window (src/microsam2/correction.py).

- negatives on a slice without a positive click go to a second pass, except
  those the first pass already excludes;
- the window key changes with the data, the norm bounds and the model;
- with a GPU: a click segments a blob through Z, the mask of a label cut
  short in Z is extended again, a negative click is excluded (also inside an
  object), a negative click on another slice corrects that slice, and one
  below or beside the object does not lose it, two touching blobs are split,
  a second request on the same window reuses its embeddings, the last four
  windows are cached, masks have the window shape (also for non-square and
  tiled windows), every object gets a mask, no prompt leaks into the next
  request and prompts outside the window are refused; a tiled window takes
  requests in any of its tiles, also a mask prompt that misses a tile its
  box overlaps; with a negative click on another slice, each object of a
  request gets the mask it gets alone (also for objects clicked on different
  slices).

The windows are 96 px wide, smaller than the 256 px minimum of the widget's
windows. SAM2 then segments only the core of a uniform blob that fills a
large part of the window (IoU about 0.55 for a radius of 4 um, 0.9 in a
256 px window), so the single blob has a radius of 3 um, as in
test_microsam2.
"""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import label_repair as lr  # noqa: E402
from microsam2 import correction as corr  # noqa: E402
from microsam2.prompts import ObjectPrompt  # noqa: E402
from microsam2_synth import VOXEL_UM, blob_image, blob_labels  # noqa: E402

try:
    import micro_sam  # noqa: F401
    import torch

    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    HAS_CUDA = False

FULL = (slice(None),) * 3
BOUNDS = (200.0, 2000.0)
SHAPE = (24, 96, 96)
single_labels = blob_labels(SHAPE, [(12, 48, 48)], [3.0])
large_labels = blob_labels(SHAPE, [(12, 48, 48)], [5.0])
touching_labels = blob_labels(SHAPE, [(12, 48, 28), (12, 48, 68)], [5.0, 5.0])
_seeds = itertools.count(100)


def slow_gpu(test: Callable) -> Callable:
    """``pytest.mark.slow`` plus a skip without micro_sam and CUDA."""
    skip = pytest.mark.skipif(not HAS_CUDA, reason="micro_sam with CUDA missing")
    return pytest.mark.slow(skip(test))


def click(
    object_id: int,
    zyx: Tuple[int, int, int],
    negative: Sequence[Tuple[int, int, int]] = (),
) -> ObjectPrompt:
    """One positive click and optional negative clicks, in window voxels."""
    zyx_all = np.array([zyx, *negative], dtype=int).reshape(-1, 3)
    labels = np.r_[1, np.zeros(len(negative), dtype=int)]
    return ObjectPrompt(object_id, zyx_all[:, 0], zyx_all[:, 1:], labels)


def no_clicks(object_id: int) -> ObjectPrompt:
    """An object without clicks (prompted by a mask only)."""
    return ObjectPrompt(
        object_id, np.zeros(0, int), np.zeros((0, 2), int), np.zeros(0, int)
    )


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def _slices(mask: np.ndarray) -> np.ndarray:
    zs = np.flatnonzero(mask.any(axis=(1, 2)))
    assert len(zs), "empty mask"
    return zs


def z_first(mask: np.ndarray) -> int:
    return int(_slices(mask)[0])


def z_last(mask: np.ndarray) -> int:
    return int(_slices(mask)[-1])


@pytest.fixture
def single_blob() -> Tuple[np.ndarray, np.ndarray]:
    """One blob (radius 3 um, z 6..18) at the centre; a new noise draw per
    test, so that no test finds its window in the session's cache."""
    return blob_image(single_labels, seed=next(_seeds)), single_labels


@pytest.fixture
def large_blob() -> Tuple[np.ndarray, np.ndarray]:
    """One blob of radius 5 um at the centre."""
    return blob_image(large_labels, seed=next(_seeds)), large_labels


@pytest.fixture
def touching_blobs() -> Tuple[np.ndarray, np.ndarray]:
    """Two blobs of radius 5 um touching at x = 48."""
    return blob_image(touching_labels, seed=next(_seeds)), touching_labels


@pytest.fixture(scope="module")
def session():
    s = corr.CorrectionSession("hvit_b_cells")
    yield s
    s.release()


# ----------------------------------------------------------------------
# prompts and keys
# ----------------------------------------------------------------------
def test_split_negatives():
    obj = ObjectPrompt(
        1, np.array([5, 5, 8]), np.array([[1, 1], [2, 2], [3, 3]]), np.array([1, 0, 0])
    )
    first, second = corr.split_negatives(obj)
    assert first.frames.tolist() == [5, 5] and first.labels.tolist() == [1, 0]
    assert second.frames.tolist() == [8] and second.labels.tolist() == [0]
    assert first.points_yx.tolist() == [[1, 1], [2, 2]]
    assert second.points_yx.tolist() == [[3, 3]]
    assert first.object_id == second.object_id == 1


def test_split_negatives_without_positive():
    obj = ObjectPrompt(
        1, np.array([4, 9]), np.array([[1, 1], [2, 2]]), np.array([0, 0])
    )
    first, second = corr.split_negatives(obj)
    assert len(first.frames) == 0 and second.frames.tolist() == [4, 9]
    assert first.points_yx.shape == (0, 2)


class _FakeSegmenter:
    """Records the point prompts of `_two_passes`."""

    def __init__(self) -> None:
        self.points: List[tuple] = []

    def add_point_prompts(
        self,
        frame_ids: List[int],
        points: np.ndarray,
        point_labels: np.ndarray,
        object_id: int,
    ) -> None:
        y, x = (float(v) for v in points[0])
        self.points.append((int(frame_ids[0]), (y, x), int(point_labels[0])))


class _FakeEntry:
    """A window whose n-th propagation returns the n-th mask of object 1 (the
    last one from then on)."""

    def __init__(self, *masks: np.ndarray) -> None:
        self.segmenter = _FakeSegmenter()
        self.passes: List[Optional[int]] = []
        self._masks = masks

    def propagate(self, early_stop_patience: Optional[int]) -> Dict[int, np.ndarray]:
        mask = self._masks[min(len(self.passes), len(self._masks) - 1)]
        self.passes.append(early_stop_patience)
        return {1: mask.copy()}


FIRST_PASS_MASK = np.zeros((6, 8, 8), bool)
FIRST_PASS_MASK[1:5, 2:6, 2:6] = True
SECOND_PASS_MASK = FIRST_PASS_MASK.copy()
SECOND_PASS_MASK[5, 2:6, 2:7] = True  # pass 2 adds slice 5 and a column on 4
SECOND_PASS_MASK[4, 2:6, 6] = True


def test_second_pass_leaves_out_negatives_the_first_excludes() -> None:
    entry = _FakeEntry(FIRST_PASS_MASK)
    obj = click(1, (2, 4, 4), negative=[(4, 3, 3), (4, 7, 7), (0, 4, 4)])
    masks, left_out = corr._two_passes(entry, [obj], {}, 2)
    # only the negative inside the first pass's mask; the one left out below
    # the object no longer turns early stopping off
    assert entry.segmenter.points == [(2, (4.0, 4.0), 1), (4, (3.0, 3.0), 0)]
    assert entry.passes == [2, 2] and left_out == 2


def test_no_second_pass_when_the_first_excludes_every_negative() -> None:
    entry = _FakeEntry(FIRST_PASS_MASK)
    obj = click(1, (2, 4, 4), negative=[(4, 7, 7), (0, 4, 4)])
    masks, left_out = corr._two_passes(entry, [obj], {}, 2)
    assert entry.segmenter.points == [(2, (4.0, 4.0), 1)] and entry.passes == [2]
    np.testing.assert_array_equal(masks[1], FIRST_PASS_MASK)
    assert left_out == 2


def test_kept_negative_below_the_first_slice_turns_early_stopping_off() -> None:
    entry = _FakeEntry(FIRST_PASS_MASK)
    _, left_out = corr._two_passes(
        entry, [click(1, (2, 4, 4), negative=[(1, 3, 3)])], {}, 2
    )
    assert entry.passes == [2, None] and left_out == 0


def test_negative_on_a_voxel_the_second_pass_added_runs_one_more_pass() -> None:
    entry = _FakeEntry(FIRST_PASS_MASK, SECOND_PASS_MASK)
    negatives = [(4, 3, 3), (5, 3, 3), (4, 3, 6), (5, 7, 7)]
    masks, left_out = corr._two_passes(
        entry, [click(1, (2, 4, 4), negative=negatives)], {}, 2
    )
    # pass 2: the negative inside the first mask; pass 3: the two on voxels
    # pass 2 added; (5, 7, 7) lies outside both and stays left out
    assert entry.segmenter.points == [
        (2, (4.0, 4.0), 1),
        (4, (3.0, 3.0), 0),
        (5, (3.0, 3.0), 0),
        (4, (3.0, 6.0), 0),
    ]
    assert entry.passes == [2, 2, 2] and left_out == 1


def test_at_most_one_pass_more() -> None:
    third = SECOND_PASS_MASK.copy()
    third[5, 7, 7] = True  # pass 3 adds the voxel of a left-out negative
    entry = _FakeEntry(FIRST_PASS_MASK, SECOND_PASS_MASK, third)
    _, left_out = corr._two_passes(
        entry, [click(1, (2, 4, 4), negative=[(4, 3, 3), (5, 3, 3), (5, 7, 7)])], {}, 2
    )
    assert entry.passes == [2, 2, 2] and left_out == 1


def test_window_key_changes():
    a = np.zeros((4, 8, 8), np.uint16)
    k = corr.window_key(a, (0.0, 1.0), "m")
    assert k == corr.window_key(a.copy(), (0.0, 1.0), "m")
    others = {
        corr.window_key(a + 1, (0.0, 1.0), "m"),
        corr.window_key(a, (0.0, 2.0), "m"),
        corr.window_key(a, (0.0, 1.0), "n"),
        corr.window_key(a.reshape(4, 4, 16), (0.0, 1.0), "m"),
        corr.window_key(a.astype(np.int16), (0.0, 1.0), "m"),
        corr.window_key(a, None, "m"),
    }
    assert len({k} | others) == 7


# ----------------------------------------------------------------------
# SAM2 on the GPU
# ----------------------------------------------------------------------
@slow_gpu
def test_click_segments_blob_through_z(session, single_blob):
    image, truth = single_blob
    masks, encoded = session.segment(image, [click(1, (12, 48, 48))], BOUNDS)
    assert encoded and iou(masks[1], truth == 1) > 0.6
    assert abs(z_first(masks[1]) - z_first(truth)) <= 2
    assert abs(z_last(masks[1]) - z_last(truth)) <= 2


@slow_gpu
def test_refine_restores_cut_z_extent(session, single_blob):
    image, truth = single_blob
    cut = truth == 1
    cut[:8] = False
    cut[17:] = False
    masks, _ = session.segment(
        image, [no_clicks(1)], BOUNDS, mask_prompts={1: (12, cut[12])}
    )
    assert z_first(masks[1]) <= z_first(truth) + 2
    assert z_last(masks[1]) >= z_last(truth) - 2


@slow_gpu
def test_negative_click_excluded(session, single_blob):
    image, _ = single_blob
    masks, _ = session.segment(
        image, [click(1, (12, 48, 48), negative=[(12, 48, 62)])], BOUNDS
    )
    assert masks[1][12, 48, 48] and not masks[1][12, 48, 62]


@slow_gpu
def test_negative_click_carves_a_large_blob(session, large_blob):
    image, truth = large_blob
    before, _ = session.segment(image, [click(1, (12, 48, 48))], BOUNDS)
    after, _ = session.segment(
        image, [click(1, (12, 48, 48), negative=[(12, 48, 62)])], BOUNDS
    )
    assert truth[12, 48, 62] and before[1][12, 48, 62]
    assert after[1][12, 48, 48] and not after[1][12, 48, 62]


@slow_gpu
def test_negative_click_on_another_slice_corrects_it(session, single_blob):
    image, _ = single_blob
    before, _ = session.segment(image, [click(1, (12, 48, 48))], BOUNDS)
    after, _ = session.segment(
        image, [click(1, (12, 48, 48), negative=[(15, 48, 52)])], BOUNDS
    )
    assert before[1][15, 48, 52] and after[1][12, 48, 48]
    assert session.left_out == 0
    # corrected, not emptied: the object keeps slice 15 and its z extent
    assert after[1][15].any()
    assert after[1][15].sum() < 0.9 * before[1][15].sum()
    assert z_first(after[1]) <= z_first(before[1]) + 1
    assert z_last(after[1]) >= z_last(before[1]) - 1


@slow_gpu
def test_negative_click_outside_the_object_on_another_slice_keeps_it(
    session: corr.CorrectionSession, single_blob: Tuple[np.ndarray, np.ndarray]
) -> None:
    # Found by the GUI check: a negative-only slice outside the object made
    # SAM2 drop the object from that slice on (IoU about 0.7 -> 0.5).
    image, truth = single_blob
    before, _ = session.segment(image, [click(1, (12, 48, 48))], BOUNDS)
    after, _ = session.segment(
        image, [click(1, (12, 48, 48), negative=[(15, 48, 30)])], BOUNDS
    )
    assert truth[15].any() and not before[1][15, 48, 30]
    assert session.left_out == 1
    assert _same(after[1], before[1])
    assert abs(z_last(after[1]) - z_last(truth)) <= 2


@slow_gpu
def test_negative_click_below_the_object_is_left_out(
    session: corr.CorrectionSession, single_blob: Tuple[np.ndarray, np.ndarray]
) -> None:
    image, truth = single_blob
    before, _ = session.segment(image, [click(1, (12, 48, 48))], BOUNDS)
    masks, _ = session.segment(
        image, [click(1, (12, 48, 48), negative=[(3, 48, 48)])], BOUNDS
    )
    assert session.left_out == 1 and _same(masks[1], before[1])
    assert iou(masks[1], truth == 1) > 0.6 and not masks[1][3].any()


@slow_gpu
def test_negative_click_in_the_object_below_the_click_keeps_it(
    session: corr.CorrectionSession, single_blob: Tuple[np.ndarray, np.ndarray]
) -> None:
    # Inside the object below the click slice: the second pass starts there
    # and runs without early stopping; the object stays below that slice.
    image, truth = single_blob
    negative = (9, 48, 52)
    before, _ = session.segment(image, [click(1, (12, 48, 48))], BOUNDS)
    after, _ = session.segment(
        image, [click(1, (12, 48, 48), negative=[negative])], BOUNDS
    )
    assert before[1][negative] and session.left_out == 0
    assert iou(after[1], truth == 1) > 0.6
    assert after[1][9].any() and after[1][:9].any()
    assert abs(z_first(after[1]) - z_first(truth)) <= 2


def _deepest(mask: np.ndarray) -> Tuple[int, int, int]:
    """The voxel farthest inside a mask on its slice with the most voxels."""
    from scipy import ndimage

    z = int(np.argmax(mask.reshape(len(mask), -1).sum(axis=1)))
    depth = ndimage.distance_transform_edt(mask[z])
    y, x = np.unravel_index(int(np.argmax(depth)), depth.shape)
    return z, int(y), int(x)


@slow_gpu
def test_negative_on_a_voxel_the_second_pass_added_is_applied(
    session: corr.CorrectionSession,
) -> None:
    # In this draw a negative inside the blob on slice 15 makes the second
    # pass leak onto slices beyond the blob that the first pass did not
    # have. A negative on that leak lies outside the first pass's mask, yet
    # it is in the label the owner sees: it must be applied.
    image = blob_image(single_labels, seed=900)
    inside = (15, 48, 52)
    first, _ = session.segment(image, [click(1, (12, 48, 48))], BOUNDS)
    second, _ = session.segment(
        image, [click(1, (12, 48, 48), negative=[inside])], BOUNDS
    )
    added = second[1] & ~first[1]
    added[12] = False  # a negative on the click slice joins the first pass
    assert first[1][inside] and added.any()
    late = _deepest(added)
    assert second[1][late] and not first[1][late]
    after, _ = session.segment(
        image, [click(1, (12, 48, 48), negative=[inside, late])], BOUNDS
    )
    assert session.left_out == 0 and not after[1][late]


@slow_gpu
def test_split_of_touching_blobs(session, touching_blobs):
    image, truth = touching_blobs
    masks, _ = session.segment(
        image, [click(1, (12, 48, 28)), click(2, (12, 48, 68))], BOUNDS
    )
    labels = (truth > 0).astype(np.uint16)  # the merged object, id 1
    lr.apply_sam_split(labels, FULL, masks[1], masks[2], 1, VOXEL_UM)
    assert iou(labels == 1, truth == 1) > 0.6 and iou(labels == 2, truth == 2) > 0.6


def _alone_and_together(
    session: corr.CorrectionSession, image: np.ndarray, objects: Sequence[ObjectPrompt]
) -> Tuple[dict, dict]:
    """The masks of each object segmented alone, and of all in one request."""
    alone = {
        o.object_id: session.segment(image, [o], BOUNDS)[0][o.object_id]
        for o in objects
    }
    return alone, session.segment(image, objects, BOUNDS)[0]


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    """Equal up to 1% of the voxels of either mask."""
    return np.logical_xor(a, b).sum() <= 0.01 * max(a.sum(), b.sum(), 1)


@slow_gpu
def test_split_with_a_negative_below_matches_one_object(session, touching_blobs):
    image, _ = touching_blobs
    plain, _ = session.segment(image, [click(1, (12, 48, 28))], BOUNDS)
    a = click(1, (12, 48, 28), negative=[(9, 48, 32)])
    alone, together = _alone_and_together(session, image, [a, click(2, (12, 48, 68))])
    assert plain[1][9, 48, 32] and not alone[1][9, 48, 32]
    assert _same(together[1], alone[1]) and _same(together[2], alone[2])


@slow_gpu
def test_objects_clicked_on_different_slices_match_one_object(session, touching_blobs):
    image, _ = touching_blobs
    a = click(1, (12, 48, 28), negative=[(9, 48, 32)])
    alone, together = _alone_and_together(session, image, [a, click(2, (14, 48, 68))])
    assert alone[1].any() and alone[2][14, 48, 68]
    assert _same(together[1], alone[1]) and _same(together[2], alone[2])


@slow_gpu
def test_second_request_reuses_embeddings(session, single_blob):
    image, _ = single_blob
    _, first = session.segment(image, [click(1, (12, 48, 48))], BOUNDS)
    t = time.perf_counter()
    _, second = session.segment(image, [click(1, (12, 40, 48))], BOUNDS)
    assert first and not second and time.perf_counter() - t < 3.0


@slow_gpu
def test_cache_holds_last_four_windows(session):
    windows = [blob_image(single_labels, seed=s) for s in range(5)]
    for w in windows:
        session.segment(w, [click(1, (12, 48, 48))], BOUNDS)
    assert session.segment(windows[4], [click(1, (12, 48, 48))], BOUNDS)[1] is False
    assert session.segment(windows[0], [click(1, (12, 48, 48))], BOUNDS)[1] is True


@slow_gpu
def test_non_square_window_masks_match_shape(session, single_blob):
    image, _ = single_blob
    masks, _ = session.segment(image[:, 16:80, :], [click(1, (12, 32, 48))], BOUNDS)
    assert masks[1].shape == (24, 64, 96) and masks[1].dtype == bool
    assert masks[1][12, 32, 48]


@slow_gpu
def test_every_object_gets_a_mask(session, single_blob):
    image, _ = single_blob
    only_negative = ObjectPrompt(2, np.array([12]), np.array([[10, 10]]), np.array([0]))
    masks, _ = session.segment(image, [click(1, (12, 48, 48)), only_negative], BOUNDS)
    assert set(masks) == {1, 2}
    assert masks[2].shape == image.shape and masks[2].dtype == bool
    assert not masks[2].any() and masks[1].any()


@slow_gpu
def test_prompts_do_not_leak_into_the_next_request(session, touching_blobs):
    image, truth = touching_blobs
    session.segment(image, [click(1, (12, 48, 28))], BOUNDS)
    masks, encoded = session.segment(image, [click(1, (12, 48, 68))], BOUNDS)
    assert not encoded and masks[1][12, 48, 68]
    assert not (masks[1] & (truth == 1)).any()


@slow_gpu
def test_prompts_outside_the_window_are_refused(session, single_blob):
    image, _ = single_blob
    with pytest.raises(ValueError, match="outside the window"):
        session.segment(image, [click(1, (24, 48, 48))], BOUNDS)
    with pytest.raises(ValueError, match="does not fit"):
        session.segment(
            image, [no_clicks(1)], BOUNDS, mask_prompts={1: (12, np.ones((8, 8)))}
        )


def _tiled(session: corr.CorrectionSession, image: np.ndarray) -> bool:
    return session._windows[corr.window_key(image, BOUNDS, session.model)].tiled


@slow_gpu
def test_wide_window_is_tiled(session):
    labels = blob_labels((12, 64, 800), [(6, 32, 100), (6, 32, 600)], [3.0, 3.0])
    image = blob_image(labels, seed=7)
    for x, label, first in [(600, 2, True), (100, 1, False), (600, 2, False)]:
        masks, encoded = session.segment(image, [click(1, (6, 32, x))], BOUNDS)
        assert encoded is first and _tiled(session, image)
        assert masks[1].shape == image.shape and masks[1].dtype == bool
        assert iou(masks[1], labels == label) > 0.6


@slow_gpu
def test_tiled_mask_prompt_missing_a_tile(session):
    # Two blobs in one mask: its box overlaps all four tiles, its crop to
    # the outer block of tiles 0 and 3 is empty.
    labels = blob_labels((4, 800, 800), [(2, 100, 700), (2, 700, 100)], [3.0, 3.0])
    image = blob_image(labels, seed=3)
    masks, _ = session.segment(
        image, [no_clicks(1)], BOUNDS, mask_prompts={1: (2, labels[2] > 0)}
    )
    assert _tiled(session, image) and iou(masks[1], labels > 0) > 0.6


# --- worker (no GPU) -------------------------------------------------------

import os  # noqa: E402
import subprocess  # noqa: E402

from microsam2 import protocol  # noqa: E402
from microsam2 import worker  # noqa: E402

FAKE_MASK = np.zeros((6, 8, 8), bool)
FAKE_MASK[2:4, 2:5, 2:5] = True


class _Call:
    def __init__(self, window, objects, norm_bounds, mask_prompts, patience):
        self.window = window
        self.objects = objects
        self.norm_bounds = norm_bounds
        self.mask_prompts = mask_prompts
        self.patience = patience


class FakeSession:
    """Records the segment() arguments; release() sets .released."""

    def __init__(self, model: str) -> None:
        self.model = model
        self.calls = []
        self.released = False

    def segment(
        self, window, objects, norm_bounds, mask_prompts=None, early_stop_patience=2
    ):
        self.calls.append(
            _Call(window, objects, norm_bounds, mask_prompts, early_stop_patience)
        )
        return {o.object_id: FAKE_MASK.copy() for o in objects}, True

    def release(self) -> None:
        self.released = True


def _segment_request() -> dict:
    return {
        "op": "segment",
        "model": "m",
        "window": protocol.pack_array(np.zeros((6, 8, 8), np.uint16)),
        "norm_bounds": [200.0, 2000.0],
        "objects": [
            {"id": 1, "zyx": [[3, 10, 11], [5, 12, 13]], "labels": [1, 0]},
            {"id": 2, "zyx": [], "labels": []},
        ],
        "mask_prompts": [
            {"id": 1, "z": 4, "mask": protocol.pack_array(np.ones((8, 8), bool))}
        ],
        "early_stop_patience": 2,
    }


class TestWorker:
    def test_ping(self):
        r = worker.handle({"op": "ping"}, worker.SessionPool(FakeSession))
        assert r["ok"] and isinstance(r["pid"], int)
        protocol.check_plain(r)

    def test_segment_decodes_and_encodes(self):
        pool = worker.SessionPool(FakeSession)
        r = worker.handle(_segment_request(), pool)
        assert r["ok"], r
        call = pool.get("m").calls[0]
        first, second = call.objects
        assert first.frames.tolist() == [3, 5] and first.labels.tolist() == [1, 0]
        assert first.points_yx.tolist() == [[10, 11], [12, 13]]
        assert second.frames.shape == (0,) and second.labels.shape == (0,)
        assert second.points_yx.shape == (0, 2)
        assert call.mask_prompts[1][0] == 4 and call.mask_prompts[1][1].dtype == bool
        assert call.norm_bounds == (200.0, 2000.0) and call.patience == 2
        assert call.window.shape == (6, 8, 8)
        assert np.array_equal(protocol.unpack_array(r["masks"][1]), FAKE_MASK)
        assert r["encoded"] is True
        protocol.check_plain(r)

    def test_segment_logs_left_out_negatives(self):
        import logging

        records = []
        handler = logging.Handler()
        handler.emit = lambda record: records.append(record.getMessage())
        level = worker.logger.level
        worker.logger.addHandler(handler)
        worker.logger.setLevel(logging.INFO)
        try:
            pool = worker.SessionPool(FakeSession)
            pool.get("m").left_out = 2
            assert worker.handle(_segment_request(), pool)["ok"]
        finally:
            worker.logger.removeHandler(handler)
            worker.logger.setLevel(level)
        [line] = [r for r in records if r.startswith("segment ")]
        assert "objects=2 left_out=2 " in line

    def test_segment_without_bounds_or_mask_prompts(self):
        pool = worker.SessionPool(FakeSession)
        request = _segment_request()
        request["norm_bounds"] = None
        request["mask_prompts"] = []
        assert worker.handle(request, pool)["ok"]
        call = pool.get("m").calls[0]
        assert call.norm_bounds is None and call.mask_prompts is None

    def test_load_model(self):
        pool = worker.SessionPool(FakeSession)
        r = worker.handle({"op": "load_model", "model": "m"}, pool)
        assert r["ok"] and type(r["seconds"]) is float
        protocol.check_plain(r)

    def test_unknown_op(self):
        r = worker.handle({"op": "dance"}, worker.SessionPool(FakeSession))
        assert not r["ok"] and "unknown op" in r["error"]

    def test_pool_swaps_model(self):
        pool = worker.SessionPool(FakeSession)
        first = pool.get("a")
        assert pool.get("a") is first and not first.released
        second = pool.get("b")
        assert first.released and second is not first and pool.get("b") is second

    @staticmethod
    def _start(tmp_path):
        port = protocol.free_port()
        key = os.urandom(16)
        key_file = tmp_path / "key.bin"
        key_file.write_bytes(key)
        src = str(ROOT / "src")
        env = dict(os.environ, PYTHONPATH=src)
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "microsam2.worker",
                "--port",
                str(port),
                "--authkey-file",
                str(key_file),
            ],
            cwd=src,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return proc, port, key, key_file

    def test_main_serves_over_socket(self, tmp_path):
        proc, port, key, key_file = self._start(tmp_path)
        try:
            conn = protocol.connect(port, key, 60)
            conn.send({"op": "ping"})
            r = conn.recv()
            assert r["ok"] and r["pid"] == proc.pid
            assert not key_file.exists()
            conn.send({"op": "shutdown"})
            assert conn.recv() == {"ok": True}
            assert proc.wait(timeout=10) == 0
        finally:
            proc.kill()
            proc.wait()

    def test_main_exits_when_client_disconnects(self, tmp_path):
        proc, port, key, _ = self._start(tmp_path)
        try:
            conn = protocol.connect(port, key, 60)
            conn.send({"op": "ping"})
            assert conn.recv()["ok"]
            conn.close()
            assert proc.wait(timeout=10) == 0
        finally:
            proc.kill()
            proc.wait()
