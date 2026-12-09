"""Duplicate nucleus labels of notebook F: one nucleus split into two (or
more) interwoven ids.

Segmentation sometimes divides a nucleus between ids that share its
bounding box: on NA13 their centroids lie 0.1-1.8 um apart, while real
touching neighbours lie about a nucleus diameter apart.  Touching labels
whose centroids are closer than ``max_distance_um`` form a group.  A group
of one class -- or all unclassified -- is one nucleus of that class
(:func:`merge_same_class` merges it); a group of mixed classes needs a look
(:class:`DuplicateLabelReviewer`, the touching-label review over these pairs
only).
"""

from __future__ import annotations

import itertools
import time
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy import ndimage

from cell_segmentation import TouchingLabelReviewer, compute_sphericity
from centroid_spheres import label_centroids

MAX_DISTANCE_UM = 2.0


# ----------------------------------------------------------------------------
# Finding
# ----------------------------------------------------------------------------

def _pair_box(labels: np.ndarray, boxes: Sequence, a: int, b: int) -> Tuple[slice, ...]:
    """The bounding box of labels *a* and *b* together, one voxel wider."""
    return tuple(slice(max(0, min(boxes[a - 1][d].start, boxes[b - 1][d].start) - 1),
                       min(labels.shape[d], max(boxes[a - 1][d].stop,
                                                boxes[b - 1][d].stop) + 1))
                 for d in range(labels.ndim))


def _contact(labels: np.ndarray, boxes: Sequence, a: int, b: int) -> np.ndarray:
    """Voxels of *b* face-adjacent to *a*, in their common box."""
    crop = labels[_pair_box(labels, boxes, a, b)]
    return ndimage.binary_dilation(crop == a) & (crop == b)


def find_duplicates(labels: np.ndarray, spacing: Sequence[float],
                    max_distance_um: float = MAX_DISTANCE_UM) -> List[List[int]]:
    """Groups of touching labels whose centroids lie at most
    *max_distance_um* apart (linked pairs join one group).

    Returns
    -------
    list of list of int
        Each group's ids ascending, groups by their first id.
    """
    from scipy.spatial import cKDTree

    centroids = label_centroids(labels)
    ids = np.array(sorted(centroids), int)
    if ids.size < 2:
        return []
    points = np.array([centroids[i] for i in ids]) * np.asarray(spacing, float)
    boxes = ndimage.find_objects(labels)
    parent = {}

    def root(i: int) -> int:
        while parent.get(i, i) != i:
            i = parent[i]
        return i

    for a, b in cKDTree(points).query_pairs(max_distance_um, output_type='ndarray'):
        la, lb = int(ids[a]), int(ids[b])
        if _contact(labels, boxes, la, lb).any():
            parent[root(lb)] = root(la)
    groups: Dict[int, List[int]] = {}
    for i in parent:
        groups.setdefault(root(i), []).append(i)
    for r in list(groups):
        groups[r] = sorted(set(groups[r]) | {r})
    return sorted(groups.values())


# ----------------------------------------------------------------------------
# Merging
# ----------------------------------------------------------------------------

def _refresh(classifier, changed: Iterable[int]) -> None:
    """After the *changed* labels changed shape: their cached features
    dropped and centroids recomputed (labels gone are left to
    ``forget_label``); boxes, sphere labels and territories rebuilt on use;
    the class layers redrawn."""
    ids = sorted({int(i) for i in changed if i > 0})
    for i in ids:
        for key in (i, ('bg', i), ('territory', i), ('shape', i)):
            classifier._features_cache.pop(key, None)
    labels = classifier.labels
    if ids:
        for i, com in zip(ids, ndimage.center_of_mass(labels > 0, labels, ids)):
            if np.all(np.isfinite(com)):
                classifier._centroids[i] = np.array(com)
    classifier._bbox_slices = None
    classifier._all_nuclei_mask = None
    classifier._territory_maps = None
    classifier._sphere_labels = None
    classifier._update_predictions_layer()


def _carry_class(classifier, keep: int, others: Sequence[int]) -> None:
    """*others* forgotten; *keep* takes the group's annotation (one class)
    and the mean of its predictions."""
    group = [keep, *others]
    annotations = [classifier._annotations[i] for i in group if i in classifier._annotations]
    probabilities = [classifier._predictions[i] for i in group
                     if i in classifier._predictions]
    for i in others:
        classifier.forget_label(i)
    if annotations:
        classifier._annotations[keep] = annotations[0]
    if probabilities:
        classifier._predictions[keep] = float(np.mean(probabilities))


def merge_same_class(classifier, spacing: Sequence[float],
                     max_distance_um: float = MAX_DISTANCE_UM
                     ) -> Tuple[List[List[int]], List[List[int]]]:
    """Merge every duplicate group (:func:`find_duplicates`) whose labels
    share their class -- or are all unclassified -- into its largest label,
    in ``classifier.labels`` (in place) and the classifier's state.

    Returns
    -------
    merged : list of list of int
        The groups merged.
    mixed : list of list of int
        The groups of mixed classes, left for inspection.
    """
    labels = classifier.labels
    groups = find_duplicates(labels, spacing, max_distance_um)
    merged, mixed = [], []
    for group in groups:
        classes = {classifier.get_label_class(i) for i in group}
        (merged if len(classes) == 1 else mixed).append(group)
    if not merged:
        return merged, mixed
    boxes = ndimage.find_objects(labels)
    lut = np.arange(int(labels.max()) + 1, dtype=labels.dtype)
    keeps = []
    for group in merged:
        sizes = {i: int((labels[boxes[i - 1]] == i).sum()) for i in group}
        keep = max(group, key=lambda i: (sizes[i], -i))
        others = [i for i in group if i != keep]
        lut[others] = keep
        _carry_class(classifier, keep, others)
        keeps.append(keep)
    np.take(lut, labels, out=labels)
    viewer = getattr(classifier, 'viewer', None)
    if viewer is not None and 'nuclei' in viewer.layers:
        viewer.layers['nuclei'].data = labels           # re-uploaded
    _refresh(classifier, keeps)
    return merged, mixed


# ----------------------------------------------------------------------------
# Inspection
# ----------------------------------------------------------------------------

class DuplicateLabelReviewer(TouchingLabelReviewer):
    """The touching-label review panel over the duplicate pairs of mixed
    class: the same navigation and buttons -- merge as positive or negative,
    keep separate with classes, delete.  Labels it changes are measured
    whole again (:func:`_refresh`).

    Parameters
    ----------
    viewer, classifier, labels_layer_name, voxel_spacing, zoom
        As :class:`cell_segmentation.TouchingLabelReviewer`.
    max_distance_um : float
        See :func:`find_duplicates`.
    """

    TITLE = 'Duplicate Label Review'

    def __init__(self, viewer, classifier, labels_layer_name: str = 'nuclei',
                 voxel_spacing: Tuple[float, ...] = (2.0, 0.461, 0.461),
                 zoom: float = 3.0, max_distance_um: float = MAX_DISTANCE_UM):
        self.max_distance_um = max_distance_um
        super().__init__(viewer, classifier, labels_layer_name, voxel_spacing, zoom)
        from qtpy.QtWidgets import QLabel

        for label in self.widget.findChildren(QLabel):
            if label.text() == 'Touching Label Review':
                label.setText(self.TITLE)

    def find_pairs(self) -> None:
        """Every pair within a duplicate group of mixed classes."""
        t0 = time.perf_counter()
        labels = self._labels
        spacing = np.asarray(self.voxel_spacing, float)
        groups = find_duplicates(labels, spacing, self.max_distance_um)
        mixed = [g for g in groups
                 if len({self.classifier.get_label_class(i) for i in g}) > 1]
        boxes = ndimage.find_objects(labels)
        pairs = []
        for group in mixed:
            for a, b in itertools.combinations(group, 2):
                pairs.append(self._describe_pair(labels, boxes, spacing, a, b))
        self._all_pairs = pairs
        self._bbox_cache = boxes
        self._scan_time = time.perf_counter() - t0
        self._apply_filter()

    @staticmethod
    def _describe_pair(labels: np.ndarray, boxes: Sequence, spacing: np.ndarray,
                       a: int, b: int) -> Dict[str, Any]:
        """The pair as the touching-label review lists it; never filtered
        out by its sphericity."""
        volume = {i: int((labels[boxes[i - 1]] == i).sum()) for i in (a, b)}
        centroid = {i: np.array(ndimage.center_of_mass(labels[boxes[i - 1]] == i))
                    + [s.start for s in boxes[i - 1]] for i in (a, b)}
        sphericity = {i: compute_sphericity(volume[i], boxes, labels, i, spacing)
                      for i in (a, b)}
        return {'label_a': a, 'label_b': b, 'vol_a': volume[a], 'vol_b': volume[b],
                'sph_a': sphericity[a], 'sph_b': sphericity[b], 'min_sph': 0.0,
                'centroid_a': centroid[a], 'centroid_b': centroid[b],
                'contact_center': (centroid[a] + centroid[b]) / 2,
                'contact_voxels': int(_contact(labels, boxes, a, b).sum())}

    def _modify_labels(self, lut: np.ndarray) -> None:
        changed = np.flatnonzero(lut != np.arange(lut.size, dtype=lut.dtype))
        super()._modify_labels(lut)
        _refresh(self.classifier, set(changed.tolist()) | set(lut[changed].tolist()))

    def _do_keep(self, a_positive: bool, b_positive: bool) -> None:
        pair = self._pairs[self._current_idx] if self._pairs else None
        super()._do_keep(a_positive, b_positive)
        if pair is not None:                       # re-segmented between them
            self.classifier.labels = self._labels
            _refresh(self.classifier, (pair['label_a'], pair['label_b']))

    def add_to_viewer(self, area: str = 'right'):
        self.viewer.window.add_dock_widget(self.widget, name=self.TITLE, area=area)
        self._bind_keys()
        return self.widget
