"""Tests for src/duplicate_labels.py: one nucleus split into interwoven ids --
found, merged when its pieces share a class, left to inspection when not."""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import numpy.testing as npt  # noqa: E402
import pytest  # noqa: E402

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import duplicate_labels as dl  # noqa: E402
from interactive_classifier import (CLASS_NEGATIVE, CLASS_POSITIVE,  # noqa: E402
                                    InteractiveCellClassifier)

SPACING = (2.0, 0.5, 0.5)
SHAPE = (12, 60, 80)


def _r_um(centre):
    zz, yy, xx = np.indices(SHAPE)
    return np.sqrt(((zz - centre[0]) * SPACING[0]) ** 2 + ((yy - centre[1]) * SPACING[1]) ** 2
                   + ((xx - centre[2]) * SPACING[2]) ** 2)


def _labels():
    """1/2, 3/4, 5/6: one nucleus each, its voxels alternating between two
    ids; 7/8 two nuclei side by side; 9 a shell around 10, not touching it."""
    labels = np.zeros(SHAPE, np.int32)
    parity = np.indices(SHAPE).sum(axis=0) % 2
    for (a, b), centre in (((1, 2), (3, 10, 10)), ((3, 4), (3, 10, 30)),
                           ((5, 6), (3, 10, 50))):
        ball = _r_um(centre) <= 3.0
        labels[ball] = np.where(parity[ball], b, a)
    labels[_r_um((8, 30, 10)) <= 3.0] = 7
    labels[_r_um((8, 30, 22)) <= 3.0] = 8
    r = _r_um((8, 30, 50))
    labels[(r >= 3.0) & (r <= 4.0)] = 9
    labels[r <= 1.0] = 10
    return labels


def _classifier(labels):
    clf = InteractiveCellClassifier(None, labels, {"int": np.zeros(SHAPE, np.float32)},
                                    SPACING)
    clf._annotations = {2: CLASS_POSITIVE, 3: CLASS_POSITIVE}
    clf._predictions = {1: 0.8, 4: 0.2, 5: 0.9, 7: 0.6, 8: 0.7}
    return clf


def test_interwoven_pieces_are_found_neighbours_and_shells_are_not():
    groups = dl.find_duplicates(_labels(), SPACING)
    assert groups == [[1, 2], [3, 4], [5, 6]]
    # the distance is what keeps the neighbours (6 um apart) out; the shell
    # never touches its core
    assert dl.find_duplicates(_labels(), SPACING, max_distance_um=7.0) == [
        [1, 2], [3, 4], [5, 6], [7, 8]]


def test_pieces_of_one_class_are_merged_the_rest_left_to_inspect():
    labels = _labels()
    union = (labels == 1) | (labels == 2)
    sizes = {i: int((labels == i).sum()) for i in (1, 2)}
    keep = max(sizes, key=lambda i: (sizes[i], -i))
    gone = 3 - keep
    clf = _classifier(labels)
    merged, mixed = dl.merge_same_class(clf, SPACING)
    assert merged == [[1, 2]] and mixed == [[3, 4], [5, 6]]   # 6 unclassified: mixed
    assert clf.labels is labels                                # merged in place
    npt.assert_array_equal(labels == keep, union)
    assert gone not in clf._all_labels and gone not in clf._predictions
    assert clf._annotations[keep] == CLASS_POSITIVE           # the annotation carried over
    assert clf.get_label_class(keep) == "positive"
    npt.assert_allclose(clf._centroids[keep], np.argwhere(union).mean(axis=0))
    assert clf._bbox_slices is None and clf._sphere_labels is None     # rebuilt on use
    assert {3, 4, 5, 6} <= set(np.unique(labels))             # mixed pairs untouched


def test_the_merged_label_is_measured_whole_again():
    labels = _labels()
    clf = _classifier(labels)
    clf._features_cache[1] = clf._features_cache[2] = np.zeros(3)
    dl.merge_same_class(clf, SPACING)
    assert 1 not in clf._features_cache and 2 not in clf._features_cache


@pytest.fixture
def reviewer():
    napari = pytest.importorskip("napari")
    labels = _labels()
    clf = _classifier(labels)
    viewer = napari.Viewer(show=False)
    viewer.add_labels(labels, name="nuclei", scale=SPACING)
    yield dl.DuplicateLabelReviewer(viewer, clf, "nuclei", SPACING), clf, viewer
    viewer.close()


def test_the_panel_shows_only_pieces_of_different_classes(reviewer):
    rev, clf, viewer = reviewer
    pairs = {(p["label_a"], p["label_b"]) for p in rev._pairs}
    assert pairs == {(3, 4), (5, 6)}


def test_merging_in_the_panel_sets_the_class(reviewer):
    rev, clf, viewer = reviewer
    rev._current_idx = [(p["label_a"], p["label_b"]) for p in rev._pairs].index((3, 4))
    rev._do_merge(positive=False)
    labels = viewer.layers["nuclei"].data
    present = {3, 4} & set(np.unique(labels).tolist())
    assert len(present) == 1
    kept = present.pop()
    assert clf._annotations[kept] == CLASS_NEGATIVE           # the call made
    assert (3 if kept == 4 else 4) not in clf._all_labels
    assert clf._bbox_slices is None                           # measured whole again
