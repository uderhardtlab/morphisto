"""Tests for the multi-marker feature extraction of interactive_classifier.

Synthetic data: a grid of spherical nuclei in a small volume, an intensity
marker that is bright in a shell around the "positive" nuclei, and a
binary mask marker covering the positive nuclei.  No napari viewer is
needed for feature extraction, training or prediction.
"""
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import numpy.testing as npt
import pytest
from scipy import ndimage

import interactive_classifier as icl
from interactive_classifier import (
    InteractiveCellClassifier, ClassifierConfig, RING_FEATURES,
    CENTROID_FEATURES, BACKGROUND_FEATURES, TERRITORY_FEATURES, SHAPE_FEATURES,
    CLASS_POSITIVE, CLASS_NEGATIVE, parse_channel_list,
)

EXTRA = BACKGROUND_FEATURES + TERRITORY_FEATURES + SHAPE_FEATURES
PER_MARKER_EXTRA = len(BACKGROUND_FEATURES) + len(TERRITORY_FEATURES)

VOXEL = (1.0, 1.0, 1.0)


def _synthetic(n_side=3, spacing=14, radius=3, shape=(24, 44, 44)):
    """Labels + two markers; nuclei with odd label ids are 'positive'."""
    labels = np.zeros(shape, np.int32)
    zz, yy, xx = np.indices(shape)
    intensity = np.full(shape, 10.0, np.float32)
    mask = np.zeros(shape, bool)
    lid = 0
    for i in range(n_side):
        for j in range(n_side):
            lid += 1
            cz, cy, cx = shape[0] // 2, 8 + i * spacing, 8 + j * spacing
            d2 = (zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2
            labels[d2 <= radius ** 2] = lid
            if lid % 2 == 1:                      # positive: bright shell + mask
                shell = (d2 > radius ** 2) & (d2 <= (radius + 2) ** 2)
                intensity[shell] = 200.0
                mask[d2 <= (radius + 2) ** 2] = True
    return labels, intensity, mask


def _ring_volume(shape=(14, 48, 48)):
    """Labels + random marker: a one-voxel nucleus, a touching pair and two
    nuclei cut by the volume border."""
    labels = np.zeros(shape, np.int32)
    zz, yy, xx = np.indices(shape)
    blobs = [((7, 24, 24), 0), ((7, 10, 10), 3), ((7, 10, 16), 3),
             ((0, 40, 40), 4), ((13, 6, 40), 2)]
    for lid, ((cz, cy, cx), r) in enumerate(blobs, 1):
        labels[(zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = lid
    marker = np.random.default_rng(0).random(shape).astype(np.float32)
    return labels, marker


def _ellipsoid_ring(labels, lid, radii):
    """Reference ring: the nucleus dilated by the ellipsoid with semi-axes
    *radii* (voxels, boundary included, integer arithmetic), minus all nuclei."""
    rz, ry, rx = radii
    z, y, x = np.ogrid[-rz:rz + 1, -ry:ry + 1, -rx:rx + 1]
    ellipsoid = ((z * ry * rx) ** 2 + (y * rz * rx) ** 2 + (x * rz * ry) ** 2
                 <= (rz * ry * rx) ** 2)
    return ndimage.binary_dilation(labels == lid, ellipsoid) & (labels == 0)


@pytest.fixture
def data():
    return _synthetic()


def _clf(labels, marker, **cfg):
    config = ClassifierConfig(ring_radius_um=2.0, centroid_radius_um=4.0,
                              min_samples_per_class=2, **cfg)
    return InteractiveCellClassifier(viewer=None, labels=labels, marker=marker,
                                     voxel_spacing=VOXEL, config=config)


class TestMarkers:
    def test_single_array_keeps_legacy_names(self, data):
        labels, intensity, _ = data
        clf = _clf(labels, intensity)
        assert clf.marker_names == ["marker"]
        assert clf.marker is clf.markers["marker"]
        assert clf.feature_names("ring") == RING_FEATURES + EXTRA
        assert clf.feature_names("centroid") == CENTROID_FEATURES + EXTRA
        assert clf.feature_names("both") == RING_FEATURES + CENTROID_FEATURES[5:] + EXTRA
        assert clf._compute_features(1).shape == (12,)

    def test_dict_markers_prefixed_names(self, data):
        labels, intensity, mask = data
        clf = _clf(labels, {"int_c1": intensity, "mask_c0": mask})
        assert clf.marker_names == ["int_c1", "mask_c0"]
        names = clf.feature_names("ring")
        assert names[:2] == ["int_c1:nuc_mean", "int_c1:nuc_max"]
        assert names[12:15] == ["int_c1:" + f for f in BACKGROUND_FEATURES]
        assert names[15:21] == ["int_c1:" + f for f in TERRITORY_FEATURES]
        assert names[21] == "mask_c0:nuc_mean"
        assert names[-5:] == SHAPE_FEATURES                # once, no marker prefix
        assert len(names) == 2 * (12 + PER_MARKER_EXTRA) + 5
        assert len(clf.feature_names("both")) == 2 * (19 + PER_MARKER_EXTRA) + 5
        # boolean mask is coerced to float for statistics
        assert clf.markers["mask_c0"].dtype == np.float32

    def test_list_markers_and_shape_check(self, data):
        labels, intensity, mask = data
        clf = _clf(labels, [intensity, mask])
        assert clf.marker_names == ["marker0", "marker1"]
        with pytest.raises(ValueError, match="shape"):
            _clf(labels, {"bad": intensity[:-1]})
        with pytest.raises(ValueError):
            _clf(labels, {})


class TestFeatures:
    def test_values_per_marker(self, data):
        labels, intensity, mask = data
        clf = _clf(labels, {"int": intensity, "mask": mask})
        clf._precompute_bounding_boxes()
        f_pos = clf._compute_features(1).reshape(2, 12)   # positive nucleus
        f_neg = clf._compute_features(2).reshape(2, 12)   # negative nucleus
        # intensity: nucleus is dim in both, ring bright only for positive
        assert f_pos[0, 0] == pytest.approx(10.0)
        assert f_pos[0, 5] > 100 > f_neg[0, 5]
        assert f_pos[0, 11] > f_neg[0, 11]                 # ring/nuc ratio
        # mask: coverage fractions in [0, 1], full for positive, zero for negative
        assert f_pos[1, 0] == pytest.approx(1.0) and f_pos[1, 5] == pytest.approx(1.0)
        assert f_neg[1, 0] == 0.0 and f_neg[1, 5] == 0.0
        # ring voxel count is geometric: identical for every marker
        assert f_pos[0, 10] == f_pos[1, 10] > 0
        # per-marker vectors equal the single-marker computation
        single = _clf(labels, intensity)
        single._precompute_bounding_boxes()
        npt.assert_allclose(single._compute_features(1), f_pos[0])

    def test_stats(self):
        values = np.array([4.0, 1.0, 3.0, 2.0, 10.0])
        assert InteractiveCellClassifier._stats(values) == pytest.approx(
            [4.0, 10.0, values.std(), 2.0, 4.0])
        assert InteractiveCellClassifier._stats(np.array([])) == [0.0] * 5

    @pytest.mark.parametrize("spacing, ring_um, radii", [
        ((2.0, 0.461259, 0.461259), 3.0, (2, 7, 7)),     # NA13
        ((1.0, 1.0, 1.0), 2.0, (2, 2, 2)),
        ((0.65, 0.2, 0.2), 2.6, (4, 13, 13)),            # boundary voxels on it
    ])
    def test_ring_is_the_ellipsoid_dilation(self, spacing, ring_um, radii):
        labels, marker = _ring_volume()
        clf = InteractiveCellClassifier(None, labels, marker, spacing,
                                        ClassifierConfig(ring_radius_um=ring_um))
        everywhere = (slice(None),) * 3
        for lid in range(1, labels.max() + 1):
            ring = _ellipsoid_ring(labels, lid, radii)
            expected = clf._region_features(everywhere, labels == lid, ring)
            npt.assert_allclose(clf._compute_features(lid), expected, rtol=1e-6)

    def test_sphere_and_both_layout(self, data):
        labels, intensity, mask = data
        clf = _clf(labels, {"int": intensity, "mask": mask})
        clf._precompute_bounding_boxes()
        sph = clf._compute_centroid_sphere_features(1).reshape(2, 12)
        assert sph[1, 0] == pytest.approx(1.0)           # mask covers nucleus
        assert sph[0, 10] > 0                            # sphere voxel count
        X, names = clf.get_features_for_training([1], feature_mode="both")
        assert names == clf.feature_names("both")
        assert X.shape == (1, 2 * (19 + PER_MARKER_EXTRA) + 5)
        ring = clf._compute_features(1).reshape(2, 12)
        expected = np.concatenate([ring, sph[:, 5:]], axis=1).ravel()
        region = [i for i, n in enumerate(names) if icl.feature_group(n) == "region"]
        npt.assert_allclose(X[0, region], expected)
        # missing centroid -> zero vector of the right length
        clf._centroids.pop(1)
        assert clf._compute_centroid_sphere_features(1).shape == (24,)

    def test_selected_features_filter(self, data):
        labels, intensity, mask = data
        clf = _clf(labels, {"int": intensity, "mask": mask})
        X, names = clf.get_features_for_training(
            [1, 2, 3], feature_mode="ring",
            selected_features=["mask:nuc_mean", "int:ring_mean", "nope"])
        assert names == ["mask:nuc_mean", "int:ring_mean"]
        assert X.shape == (3, 2)
        assert X[0, 0] == pytest.approx(1.0) and X[1, 0] == 0.0


class TestBackground:
    def test_level_and_contrast(self, data):
        labels, intensity, _ = data
        clf = _clf(labels, intensity, background_um=4.0)
        pos, neg = clf._background_features(1)[0], clf._background_features(2)[0]
        # shell 2-6 um beyond the nucleus is plain tissue (10) for both
        assert pos[0] == pytest.approx(10.0) and neg[0] == pytest.approx(10.0)
        assert pos[1] == pytest.approx(0.0) and neg[1] == pytest.approx(0.0)
        assert pos[2] > 0.8 and neg[2] == pytest.approx(0.0)   # bright ring
        # contrasts do not depend on the intensity scale, the level does
        scaled = _clf(labels, intensity * 7, background_um=4.0)._background_features(1)[0]
        assert scaled[0] == pytest.approx(70.0)
        npt.assert_allclose(scaled[1:], pos[1:], rtol=1e-6)

    def test_enclosed_nucleus_has_no_background(self):
        labels = np.full((15, 15, 15), 2, np.int32)
        labels[6:9, 6:9, 6:9] = 1                          # inside another label
        marker = np.full(labels.shape, 5.0, np.float32)
        level, nuc_contrast, ring_contrast = _clf(labels, marker)._background_features(1)[0]
        assert (level, nuc_contrast, ring_contrast) == (0.0, 1.0, 0.0)

    def test_negative_values_stay_bounded(self, data):
        labels, intensity, _ = data
        f = _clf(labels, intensity - 100.0)._background_features(1)[0]
        assert -1.0 <= f[1] <= 1.0 and -1.0 <= f[2] <= 1.0


def _territory_scene():
    """Iso 1 um voxels, background 10: nucleus 1 inside a bright shell (a
    stained cell), nucleus 2 with a bright blob on its +x side only."""
    shape = (15, 40, 64)
    zz, yy, xx = np.indices(shape)
    d1 = np.sqrt((zz - 7) ** 2 + (yy - 20) ** 2 + (xx - 15) ** 2)
    d2 = np.sqrt((zz - 7) ** 2 + (yy - 20) ** 2 + (xx - 45) ** 2)
    marker = np.full(shape, 10.0, np.float32)
    marker[(d1 > 3) & (d1 <= 5)] = 200.0
    marker[5:10, 17:24, 49:52] = 200.0
    labels = np.zeros(shape, np.int32)
    labels[d1 <= 3] = 1
    labels[d2 <= 3] = 2
    return labels, marker


class TestTerritory:
    def _features(self, labels, marker, ring_um=2.0):
        clf = InteractiveCellClassifier(None, labels, marker, (1.0, 1.0, 1.0),
                                        ClassifierConfig(ring_radius_um=ring_um))
        return clf, [dict(zip(TERRITORY_FEATURES, clf._territory_features(lid)[0]))
                     for lid in (1, 2)]

    def test_surrounded_versus_one_sided(self):
        _, (surrounded, one_sided) = self._features(*_territory_scene())
        assert surrounded["shell_0_1um"] > 0.8                # bright next to the nucleus
        assert surrounded["shell_3_5um"] == pytest.approx(0.0)  # plain tissue further out
        assert surrounded["sector_coverage"] == 1.0 and surrounded["polarity"] < 0.1
        assert one_sided["sector_coverage"] <= 3 / 8 and one_sided["polarity"] > 0.7

    def test_scale_free(self):
        labels, marker = _territory_scene()
        _, plain = self._features(labels, marker)
        _, scaled = self._features(labels, marker * 7)
        for a, b in zip(plain, scaled):
            npt.assert_allclose(list(b.values()), list(a.values()), rtol=1e-6, atol=1e-9)

    def test_neighbour_signal_is_not_owned(self):
        # cell 1's cytoplasm fills its half of the gap to nucleus 2; the old
        # ring of nucleus 2 (4 um) reaches into it, its territory does not
        shape = (11, 21, 41)
        zz, yy, xx = np.indices(shape)
        d1 = np.sqrt((zz - 5) ** 2 + (yy - 10) ** 2 + (xx - 14) ** 2)
        d2 = np.sqrt((zz - 5) ** 2 + (yy - 10) ** 2 + (xx - 26) ** 2)
        labels = np.zeros(shape, np.int32)
        labels[d1 <= 3] = 1
        labels[d2 <= 3] = 2
        marker = np.full(shape, 10.0, np.float32)
        marker[(d1 > 3) & (d1 <= 8) & (d1 < d2)] = 200.0
        clf, (cell1, cell2) = self._features(labels, marker, ring_um=4.0)
        assert clf._compute_features(2)[6] == 200.0          # old ring_max: cell 1's signal
        assert cell1["shell_0_1um"] > 0.8
        assert max(abs(cell2[f]) for f in TERRITORY_FEATURES[:4]) < 0.01
        assert cell2["sector_coverage"] == 0.0 and cell2["polarity"] == 0.0

    def test_map_is_rebuilt_after_label_changes(self, data):
        labels, intensity, _ = data
        clf = _clf(labels, intensity)
        clf._territory_features(1)
        assert clf._territory_maps is not None
        labels[labels == 9] = 0
        clf.reconcile_with_labels(labels)
        assert clf._territory_maps is None


class TestShape:
    SPACING = (2.0, 0.5, 0.5)

    def _box(self, origin=(2, 3, 4)):
        labels = np.zeros((8, 20, 30), np.int32)
        z, y, x = origin
        labels[z:z + 3, y:y + 10, x:x + 20] = 1            # 6 x 5 x 10 um
        return labels

    def test_box(self):
        labels = self._box()
        clf = InteractiveCellClassifier(None, labels, labels.astype(np.float32),
                                        self.SPACING)
        volume, major, elongation, flatness, sphericity = clf._shape_features(1)
        assert volume == pytest.approx(300.0)
        assert major == pytest.approx(10.0 * np.sqrt(20 / 12))   # equal-moment ellipsoid
        assert elongation == pytest.approx(10 / 6)
        assert flatness == pytest.approx(6 / 5)
        area = 2 * (6 * 5 + 6 * 10 + 5 * 10)
        assert sphericity == pytest.approx(np.pi ** (1 / 3) * (6 * 300) ** (2 / 3) / area)

    def test_box_on_volume_border(self):
        inner = self._box()
        edge = self._box(origin=(0, 0, 0))
        f = [InteractiveCellClassifier(None, lab, lab.astype(np.float32),
                                       self.SPACING)._shape_features(1)
             for lab in (inner, edge)]
        npt.assert_allclose(f[0], f[1])

    def test_sphere_is_round(self, data):
        labels, intensity, _ = data
        _, _, elongation, flatness, _ = _clf(labels, intensity)._shape_features(1)
        assert elongation == pytest.approx(1.0, abs=0.05)
        assert flatness == pytest.approx(1.0, abs=0.05)


class TestFeatureGroups:
    def test_only_requested_groups_are_computed(self, data, monkeypatch):
        labels, intensity, _ = data
        clf = _clf(labels, intensity)

        def fail(label_id):
            raise AssertionError("not requested")

        monkeypatch.setattr(clf, "_background_features", fail)
        monkeypatch.setattr(clf, "_territory_features", fail)
        monkeypatch.setattr(clf, "_shape_features", fail)
        X, names = clf.get_features_for_training(
            [1, 2], feature_mode="ring", selected_features=["nuc_mean", "ring_mean"])
        assert X.shape == (2, 2)
        assert clf._territory_maps is None                 # map not built either

    def test_extra_groups_in_every_mode(self, data):
        labels, intensity, mask = data
        clf = _clf(labels, {"int": intensity, "mask": mask})
        wanted = ["int:bg_ring_contrast", "shape_volume_um3", "mask:nuc_mean"]
        for mode in ("ring", "centroid", "both"):
            X, names = clf.get_features_for_training([1, 2], mode, wanted)
            assert names == wanted
            assert X[0, 1] == X[1, 1] > 0                 # identical spheres

    def test_forget_label_drops_cached_groups(self, data):
        labels, intensity, _ = data
        clf = _clf(labels, intensity)
        clf.get_features_for_training([1], "ring")
        assert all((group, 1) in clf._features_cache
                   for group in ("bg", "territory", "shape"))
        clf.forget_label(1)
        assert not any(k == 1 or (isinstance(k, tuple) and k[1] == 1)
                       for k in clf._features_cache)

    def test_training_records_the_features_used(self, data):
        labels, intensity, _ = data
        clf = _clf(labels, intensity)
        clf._annotations = {1: CLASS_POSITIVE, 3: CLASS_POSITIVE,
                            2: CLASS_NEGATIVE, 4: CLASS_NEGATIVE}
        assert clf.train(feature_mode="ring")
        assert clf._training_selected_features == clf.feature_names("ring")

    def test_checkbox_grid(self, data):
        pytest.importorskip("ipywidgets")
        labels, intensity, mask = data
        clf = _clf(labels, {"int": intensity, "mask": mask})
        _, boxes = icl.feature_checkboxes(clf)
        assert list(boxes) == clf.feature_names("both")
        opt_in = ("shape", "territory")                   # ticked only on purpose
        assert all(boxes[f].value == (icl.feature_group(f) not in opt_in) for f in boxes)
        _, boxes = icl.feature_checkboxes(clf, ["int:nuc_mean", "shape_elongation"])
        assert {f for f, b in boxes.items() if b.value} == {"int:nuc_mean",
                                                             "shape_elongation"}


class TestTrainPredict:
    def test_combined_markers_separate_classes(self, data):
        labels, intensity, mask = data
        clf = _clf(labels, {"int": intensity, "mask": mask})
        clf._annotations = {1: CLASS_POSITIVE, 3: CLASS_POSITIVE,
                            2: CLASS_NEGATIVE, 4: CLASS_NEGATIVE}
        assert clf.train(feature_mode="both")
        assert clf._training_feature_names == clf.feature_names("both")
        n = clf.predict(threshold=0.5)
        assert n == 5
        for lid, prob in clf._predictions.items():
            assert (prob > 0.5) == (lid % 2 == 1), (lid, prob)

    def test_mask_only_marker(self, data):
        labels, _, mask = data
        clf = _clf(labels, {"mask_c0": mask})
        clf._annotations = {1: CLASS_POSITIVE, 3: CLASS_POSITIVE,
                            2: CLASS_NEGATIVE, 4: CLASS_NEGATIVE}
        assert clf.train(feature_mode="ring", selected_features=["nuc_mean", "ring_mean"])
        clf.predict()
        assert all((p > 0.5) == (lid % 2 == 1) for lid, p in clf._predictions.items())


class TestRetrain:
    FEATURES = ["int:nuc_mean", "int:ring_mean"]

    def test_review_decisions_join_the_pool(self, data):
        labels, intensity, mask = data
        clf = _clf(labels, {"int": intensity, "mask": mask})
        clf._annotations = {1: CLASS_POSITIVE, 3: CLASS_POSITIVE,
                            2: CLASS_NEGATIVE, 4: CLASS_NEGATIVE}
        assert clf.train(feature_mode="ring", selected_features=self.FEATURES)
        clf.predict()
        # Review: three decisions, then retrain mid-review
        clf.assign_class([5, 7], positive=True)
        clf.assign_class(6, positive=False)
        assert icl.retrain_and_predict(clf)
        assert clf._training_feature_mode == "ring"
        assert clf._training_selected_features == self.FEATURES
        assert clf._scaler.n_samples_seen_ == 7          # 4 initial + 3 reviewed
        assert set(clf._predictions) == {8, 9}           # only the rest is predicted
        assert all((p > 0.5) == (lid % 2 == 1) for lid, p in clf._predictions.items())

    def test_needs_a_first_training(self, data):
        labels, intensity, _ = data
        clf = _clf(labels, intensity)
        clf._annotations = {1: CLASS_POSITIVE, 2: CLASS_NEGATIVE}
        assert not icl.retrain_and_predict(clf)
        assert clf._classifier is None


class TestSession:
    """Saved sessions reload into a classifier with the same or other markers."""

    ANNOTATIONS = {1: CLASS_POSITIVE, 3: CLASS_POSITIVE,
                   2: CLASS_NEGATIVE, 4: CLASS_NEGATIVE}

    def _trained(self, labels, markers, selected):
        clf = _clf(labels, markers)
        clf._annotations = dict(self.ANNOTATIONS)
        clf._test_ids, clf._test_calls = [8, 9], {8: CLASS_NEGATIVE}
        assert clf.train(feature_mode="both", selected_features=selected)
        clf.predict()
        return clf

    def test_same_markers_restore_the_model(self, data):
        labels, intensity, mask = data
        markers = {"int": intensity, "mask": mask}
        saved = self._trained(labels, markers, None).session_data()
        clf = _clf(labels, markers)
        clf.restore_session(saved)
        assert clf._classifier is saved["classifier"]
        assert clf._annotations == self.ANNOTATIONS and clf._test_calls == {8: CLASS_NEGATIVE}
        assert clf._training_selected_features == saved["selected_features"]
        assert clf.predict() == 5

    def test_composite_session_extended_by_its_channels(self, data):
        labels, intensity, _ = data
        selected = ["nuc_mean", "ring_mean", "bg_level", "shape_volume_um3"]
        saved = self._trained(labels, {"int_c0+c1": intensity}, selected).session_data()
        clf = _clf(labels, {"int_c0+c1": intensity, "int_c0": intensity * 0.5,
                            "int_c1": intensity * 0.5})
        message = clf.restore_session(saved)
        # annotations, predictions and the test set carry over, the model cannot
        assert clf._annotations == self.ANNOTATIONS
        assert clf._predictions == saved["predictions"]
        assert clf._test_ids == [8, 9] and clf._test_calls == {8: CLASS_NEGATIVE}
        assert clf._classifier is None and "retrain" in message.lower()
        # every marker gets the composite's choice
        assert clf._training_selected_features == [
            f"{m}:{f}" for m in ("int_c0+c1", "int_c0", "int_c1")
            for f in ("nuc_mean", "ring_mean", "bg_level")] + ["shape_volume_um3"]
        assert clf.train(feature_mode="both",
                         selected_features=clf._training_selected_features)
        assert clf._scaler.n_features_in_ == 10

    def test_markers_kept_dropped_and_added(self, data):
        labels, intensity, mask = data
        saved = self._trained(labels, {"a": intensity, "b": mask},
                              ["a:nuc_mean", "b:ring_mean"]).session_data()
        only_b = _clf(labels, {"b": mask})
        only_b.restore_session(saved)
        assert only_b._training_selected_features == ["ring_mean"]
        b_and_c = _clf(labels, {"b": mask, "c": intensity})
        b_and_c.restore_session(saved)
        assert b_and_c._training_selected_features == [
            "b:ring_mean", "c:nuc_mean", "c:ring_mean"]


def _ticked(settings):
    return {f for f, box in settings["feature_checkboxes"].items() if box.value}


def _sphere_only(markers):
    return {f"{m}:{f}" for m in markers for f in icl.SPHERE_STATS}


class TestTrainingPanel:
    """'Set up training': opens with the region chosen when loading the data,
    the settings of that region, and saves them per region as defaults."""

    ANNOTATIONS = {1: CLASS_POSITIVE, 3: CLASS_POSITIVE,
                   2: CLASS_NEGATIVE, 4: CLASS_NEGATIVE}

    def test_sphere_z_radius(self, data, tmp_path):
        labels, intensity, _ = data
        clf = _clf(labels, {"int": intensity}, feature_mode="centroid")
        box, settings = icl.training_panel(clf, tmp_path / "d.json")
        assert settings["sphere_round"].value                         # round by default
        assert settings["centroid_z_radius"].disabled
        settings["sphere_round"].value = False
        assert not settings["centroid_z_radius"].disabled
        settings["centroid_z_radius"].value = 6.0
        assert icl.apply_training_settings(clf, settings)[0] == "centroid"
        assert clf.config.centroid_z_radius_um == 6.0
        box.children[-1].children[0].click()                          # Set as default
        settings["feature_mode"].value = "ring"                       # no sphere
        assert settings["centroid_z_radius"].disabled and settings["sphere_round"].disabled

        _, fresh = icl.training_panel(_clf(labels, {"int": intensity},
                                           feature_mode="centroid"), tmp_path / "d.json")
        assert not fresh["sphere_round"].value and fresh["centroid_z_radius"].value == 6.0
        fresh["sphere_round"].value = True
        icl.apply_training_settings(clf, fresh)
        assert clf.config.centroid_z_radius_um is None                # follows radius

    def test_apply_writes_the_config(self, data, tmp_path):
        labels, intensity, _ = data
        clf = _clf(labels, {"int": intensity})
        _, settings = icl.training_panel(clf, tmp_path / "d.json")
        settings["feature_mode"].value = "both"
        settings["ring_radius"].value, settings["background"].value = 2.5, 4.5
        settings["centroid_radius"].value = 3.0
        for f, check in settings["feature_checkboxes"].items():
            check.value = f in ("nuc_mean", "sphere_mean", "shape_volume_um3")
        mode, selected = icl.apply_training_settings(clf, settings)
        assert mode == "both" and clf.config.feature_mode == "both"
        assert (clf.config.ring_radius_um, clf.config.background_um,
                clf.config.centroid_radius_um) == (2.5, 4.5, 3.0)
        assert selected == ["nuc_mean", "sphere_mean", "shape_volume_um3"]
        settings["feature_mode"].value = "ring"
        for f, check in settings["feature_checkboxes"].items():
            check.value = f in ("nuc_mean", "sphere_mean")
        assert icl.apply_training_settings(clf, settings)[1] == ["nuc_mean"]  # no sphere

    def test_centroids_measure_the_sphere_only(self, data, tmp_path):
        labels, intensity, mask = data
        clf = _clf(labels, {"int": intensity, "mask": mask}, feature_mode="centroid")
        _, settings = icl.training_panel(clf, tmp_path / "d.json")
        assert settings["feature_mode"].value == "centroid"
        assert _ticked(settings) == _sphere_only(("int", "mask"))
        assert not settings["centroid_radius"].disabled

    def test_region_change_reticks(self, data, tmp_path):
        labels, intensity, mask = data
        clf = _clf(labels, {"int": intensity, "mask": mask})          # 'ring'
        _, settings = icl.training_panel(clf, tmp_path / "d.json")
        assert settings["centroid_radius"].disabled                   # no sphere
        assert {"int:nuc_mean", "mask:ring_mean"} <= _ticked(settings)
        assert not {f for f in _ticked(settings)
                    if icl.feature_group(f) in ("shape", "territory")}
        settings["feature_mode"].value = "centroid"
        assert _ticked(settings) == _sphere_only(("int", "mask"))
        assert not settings["centroid_radius"].disabled

    def test_last_training_of_the_region_wins(self, data, tmp_path):
        labels, intensity, _ = data
        clf = _clf(labels, {"int": intensity})
        clf._annotations = dict(self.ANNOTATIONS)
        assert clf.train(feature_mode="ring", selected_features=["nuc_mean"])
        _, settings = icl.training_panel(clf, tmp_path / "d.json")
        assert _ticked(settings) == {"nuc_mean"}
        settings["feature_mode"].value = "centroid"
        assert _ticked(settings) == set(icl.SPHERE_STATS)
        settings["feature_mode"].value = "ring"
        assert _ticked(settings) == {"nuc_mean"}

    def test_session_opens_with_its_region(self, data, tmp_path):
        labels, intensity, _ = data
        trained = _clf(labels, {"int": intensity})
        trained._annotations = dict(self.ANNOTATIONS)
        assert trained.train(feature_mode="both",
                             selected_features=["nuc_mean", "sphere_mean"])
        clf = _clf(labels, {"int": intensity})
        clf.restore_session(trained.session_data())
        _, settings = icl.training_panel(clf, tmp_path / "d.json")
        assert settings["feature_mode"].value == "both"
        assert _ticked(settings) == {"nuc_mean", "sphere_mean"}

    def test_sphere_size_set_for_the_sphere_view(self, data, tmp_path):
        labels, intensity, _ = data
        clf = _clf(labels, {"int": intensity}, cell_view="spheres")   # region 'ring'
        _, settings = icl.training_panel(clf, tmp_path / "d.json")
        assert not settings["centroid_radius"].disabled               # the spheres shown

    def test_defaults_are_kept_per_region(self, data, tmp_path):
        labels, intensity, mask = data
        markers = {"int": intensity, "mask": mask}
        path = tmp_path / "d.json"
        box, settings = icl.training_panel(_clf(labels, markers), path)
        settings["ring_radius"].value, settings["background"].value = 2.5, 4.5
        for f, check in settings["feature_checkboxes"].items():
            check.value = f in ("int:nuc_mean", "mask:ring_mean")
        box.children[-1].children[0].click()                          # Set as default

        _, ring = icl.training_panel(_clf(labels, markers), path)
        assert (ring["ring_radius"].value, ring["background"].value) == (2.5, 4.5)
        assert _ticked(ring) == {"int:nuc_mean", "mask:ring_mean"}

        box, sphere = icl.training_panel(_clf(labels, markers, feature_mode="centroid"),
                                         path)
        assert _ticked(sphere) == _sphere_only(("int", "mask"))      # not ring's
        sphere["centroid_radius"].value = 3.25
        box.children[-1].children[0].click()
        _, again = icl.training_panel(_clf(labels, markers, feature_mode="centroid"),
                                      path)
        assert again["centroid_radius"].value == 3.25
        _, ring = icl.training_panel(_clf(labels, markers), path)
        assert _ticked(ring) == {"int:nuc_mean", "mask:ring_mean"}   # still there

    def test_defaults_follow_other_markers(self, data, tmp_path):
        labels, intensity, _ = data
        box, settings = icl.training_panel(_clf(labels, {"comp": intensity}),
                                           tmp_path / "d.json")
        for f, check in settings["feature_checkboxes"].items():
            check.value = f in ("nuc_mean", "ring_mean")
        box.children[-1].children[0].click()
        _, fresh = icl.training_panel(
            _clf(labels, {"comp": intensity, "c0": intensity}), tmp_path / "d.json")
        assert _ticked(fresh) == {"comp:nuc_mean", "comp:ring_mean",
                                  "c0:nuc_mean", "c0:ring_mean"}


class TestSphere:
    def test_sphere_is_round_in_um(self):
        spacing = (2.0, 0.5, 0.5)
        labels = np.zeros((11, 31, 31), np.int32)
        labels[4:7, 13:18, 13:18] = 1
        marker = np.ones(labels.shape, np.float32)
        clf = InteractiveCellClassifier(None, labels, marker, spacing,
                                        ClassifierConfig(centroid_radius_um=2.0))
        region, sphere = clf._sphere_region(1)
        zz, yy, xx = np.indices(labels.shape)
        dist = np.sqrt(((zz - 5) * 2.0) ** 2 + ((yy - 15) * 0.5) ** 2
                       + ((xx - 15) * 0.5) ** 2)
        expected = np.zeros(labels.shape, bool)
        expected[region] = sphere
        npt.assert_array_equal(expected, dist <= 2.0)
        assert np.ptp(np.nonzero(expected)[0]) == 2                   # +-1 plane
        assert np.ptp(np.nonzero(expected)[1]) == 8                   # +-4 voxels
        sphere_area = clf._compute_centroid_sphere_features(1)[10]
        assert sphere_area == (dist <= 2.0).sum()

    def test_z_radius_stretches_it(self):
        spacing = (2.0, 0.5, 0.5)
        labels = np.zeros((15, 21, 21), np.int32)
        labels[6:9, 8:13, 8:13] = 1
        clf = InteractiveCellClassifier(
            None, labels, np.ones(labels.shape, np.float32), spacing,
            ClassifierConfig(centroid_radius_um=1.0, centroid_z_radius_um=4.0))
        region, sphere = clf._sphere_region(1)
        zz, yy, xx = np.indices(labels.shape)
        inside = (((zz - 7) * 2.0 / 4.0) ** 2 + ((yy - 10) * 0.5) ** 2
                  + ((xx - 10) * 0.5) ** 2) <= 1.0
        expected = np.zeros(labels.shape, bool)
        expected[region] = sphere
        npt.assert_array_equal(expected, inside)
        assert np.ptp(np.nonzero(expected)[0]) == 4                   # +-2 planes
        assert np.ptp(np.nonzero(expected)[1]) == 4                   # +-2 voxels

    def test_spheres_are_shared_by_the_nearest_centre(self):
        labels = np.zeros((9, 9, 21), np.int32)
        labels[4, 4, 6], labels[4, 4, 12] = 1, 2                      # 6 um apart
        clf = InteractiveCellClassifier(None, labels, np.ones(labels.shape, np.float32),
                                        (1.0, 1.0, 1.0),
                                        ClassifierConfig(centroid_radius_um=4.0))
        zz, yy, xx = np.indices(labels.shape)
        d1 = (zz - 4) ** 2 + (yy - 4) ** 2 + (xx - 6) ** 2
        d2 = (zz - 4) ** 2 + (yy - 4) ** 2 + (xx - 12) ** 2
        expected = np.where((d1 <= 16) & ((d1 <= d2) | (d2 > 16)), 1,
                            np.where(d2 <= 16, 2, 0))
        npt.assert_array_equal(clf.sphere_labels(), expected)

    def test_old_voxel_sphere_is_reproduced(self):
        spacing = (2.0, 0.461259, 0.461259)                           # NA13
        labels = np.zeros((13, 25, 25), np.int32)
        labels[5:8, 10:15, 10:15] = 1
        clf = InteractiveCellClassifier(
            None, labels, np.ones(labels.shape, np.float32), spacing,
            ClassifierConfig(centroid_radius_um=5 * spacing[1],
                             centroid_z_radius_um=5 * spacing[0]))
        region, sphere = clf._sphere_region(1)
        zz, yy, xx = np.indices(labels.shape)
        expected = np.zeros(labels.shape, bool)
        expected[region] = sphere
        npt.assert_array_equal(
            expected, (zz - 6) ** 2 + (yy - 12) ** 2 + (xx - 12) ** 2 <= 25)


def test_session_with_a_sphere_in_voxels(data):
    """Sessions before 2026-10-26 kept the sphere radius in voxels: it becomes
    the same ellipsoid in um (XY and Z radius), so the model still fits --
    unless X and Y spacing differ, which an XY radius cannot express."""
    labels, intensity, _ = data
    trained = _clf(labels, {"int": intensity})
    trained._annotations = {1: CLASS_POSITIVE, 3: CLASS_POSITIVE,
                            2: CLASS_NEGATIVE, 4: CLASS_NEGATIVE}
    assert trained.train(feature_mode="both")
    saved = trained.session_data()
    cfg = {k: v for k, v in saved["config"].items() if not k.startswith("centroid")}
    cfg["centroid_radius_px"] = 3
    old = {**saved, "config": cfg}

    clf = InteractiveCellClassifier(None, labels, {"int": intensity}, (2.0, 0.5, 0.5),
                                    ClassifierConfig())
    clf.restore_session(old)
    assert (clf.config.centroid_radius_um, clf.config.centroid_z_radius_um) == (1.5, 6.0)
    assert clf._classifier is saved["classifier"]

    skewed = InteractiveCellClassifier(None, labels, {"int": intensity},
                                       (1.0, 1.0, 0.5), ClassifierConfig())
    message = skewed.restore_session(old)
    assert skewed._classifier is None and "retrain" in message.lower()
    assert skewed._annotations == trained._annotations


def test_cell_view_is_chosen_with_the_files():
    form = icl.ClassifierWidgets()
    info = form.get_file_paths()
    assert info["cell_view"] == "labels" and "feature_mode" not in info
    assert form.widgets["sphere_radius"].disabled                    # labels: no sphere
    form.widgets["cell_view"].value = "spheres"
    form.widgets["sphere_radius"].value = 3.0
    assert not form.widgets["sphere_radius"].disabled
    assert form.widgets["sphere_z_radius"].disabled                  # round
    assert form.get_file_paths()["centroid_z_radius_um"] is None
    form.widgets["sphere_round"].value = False
    form.widgets["sphere_z_radius"].value = 8.0
    info = form.get_file_paths()
    assert (info["cell_view"], info["centroid_radius_um"],
            info["centroid_z_radius_um"]) == ("spheres", 3.0, 8.0)


def test_file_fields_say_what_they_hold():
    form = icl.ClassifierWidgets()
    names = {key: form.widgets[key].description
             for key in ("labels_path", "nuclei_path", "mask_path", "intensity_path")}
    assert names == {"labels_path": "Nuclei labels:",
                     "nuclei_path": "Nuclei intensities:",
                     "mask_path": "Binary cell mask:",
                     "intensity_path": "Cell intensities:"}
    widths = {form.widgets[key].style.description_width for key in names}
    assert widths == {"140px"}                                   # aligned, not cut


def test_nucleus_channel_is_chosen_with_the_files():
    form = icl.ClassifierWidgets()
    assert form.get_file_paths()["nuclei_path"] is None                # optional
    form.widgets["nuclei_path"].value = "stack.ims"
    form.widgets["nuclei_channel"].value = "c0+c5"
    info = form.get_file_paths()
    assert info["nuclei_path"] == "stack.ims"
    assert [s.label for s in info["nuclei_specs"]] == ["c0+c5"]


def test_voxel_size_from_an_ims_file(monkeypatch):
    import morphology_inputs
    monkeypatch.setattr(morphology_inputs, "file_voxel_spacing",
                        lambda p: (2.5, 0.4, 0.3) if str(p).endswith(".ims") else None)
    form = icl.ClassifierWidgets()
    w = form.widgets
    voxel = lambda: (w["voxel_z"].value, w["voxel_y"].value, w["voxel_x"].value)  # noqa: E731
    w["labels_path"].value = "labels.tif"                     # a TIFF records none
    assert voxel() == (2.0, 0.461, 0.461) and "typed" in w["voxel_note"].value
    w["intensity_path"].value = "stack.ims"
    assert voxel() == (2.5, 0.4, 0.3) and "stack.ims" in w["voxel_note"].value
    w["voxel_z"].value = 2.0                                  # still editable
    assert "typed" in w["voxel_note"].value
    assert form.get_file_paths()["voxel_spacing"] == (2.0, 0.4, 0.3)


def test_inputs_start_from_e_and_the_last_load(tmp_path, monkeypatch):
    import os
    import morphisto_widgets as mw
    monkeypatch.setattr(mw, "_DEFAULTS_DIR", tmp_path)       # the remembered inputs
    data = tmp_path / "data"
    d_dir = data / "E_nuclear_segmentation"
    d_dir.mkdir(parents=True)
    older, newest = d_dir / "s_cp_20260101.tif", d_dir / "s_repaired_20260102.tif"
    older.write_bytes(b"x")
    newest.write_bytes(b"x")
    os.utime(older, (1, 1))
    mask = tmp_path / "mask.tif"
    mask.write_bytes(b"m")

    first = icl.ClassifierWidgets()
    inputs = first.start("F_test", data)
    assert first.widgets["labels_path"].value == str(newest)         # E's newest
    assert first.widgets["mask_channel"].value == "0"                # nothing remembered
    first.widgets["mask_path"].value = str(mask)
    first.widgets["mask_channel"].value = "c0+c2"
    first.widgets["voxel_z"].value = 3.0
    inputs.save()

    w = icl.ClassifierWidgets()
    w.start("F_test", data)
    w = w.widgets
    assert w["labels_path"].value == str(newest)
    assert (w["mask_path"].value, w["mask_channel"].value) == (str(mask), "c0+c2")
    assert (w["intensity_channel"].value, w["voxel_z"].value) == ("0", 3.0)
    newest.unlink()
    older.unlink()
    third = icl.ClassifierWidgets()
    third.start("F_test", data)                                       # no E export
    assert third.widgets["labels_path"].value == ""                   # the last one moved


def test_pool_changes():
    trained = {1: CLASS_POSITIVE, 2: CLASS_NEGATIVE}
    now = {1: CLASS_POSITIVE, 2: CLASS_POSITIVE, 5: CLASS_NEGATIVE}
    assert icl.pool_changes(now, trained) == 2           # 2 flipped, 5 new
    assert icl.pool_changes(trained, trained) == 0


def test_parse_channel_list():
    assert parse_channel_list("0") == [0]
    assert parse_channel_list(" 1, 3 ;3") == [1, 3]
    assert parse_channel_list("") == [0]
    assert parse_channel_list(2) == [2]
    with pytest.raises(ValueError):
        parse_channel_list("-1")
    assert parse_channel_list("1, c0+c3, max(c1,c7)") == [1, 0, 3, 7]


def test_load_markers_names_and_kinds(monkeypatch):
    from channel_expression import parse_channel_specs
    vols = {0: np.array([0, 2, 0], np.uint16), 1: np.array([0, 0, 5], np.uint16)}
    monkeypatch.setattr(icl, "load_volume", lambda path, channel=0: vols[channel])
    out = icl.load_markers("x.ims", parse_channel_specs("0, c0+c1"), "intensity")
    assert list(out) == ["intensity_c0", "intensity_c0+c1"]
    assert out["intensity_c0"] is vols[0]
    npt.assert_array_equal(out["intensity_c0+c1"], [0, 2, 5])
    masks = icl.load_markers("x.ims", parse_channel_specs("c0+c1"), "mask")
    npt.assert_array_equal(masks["mask_c0+c1"], [False, True, True])
    assert icl.load_markers(None, parse_channel_specs("0"), "mask") == {}


class TestExport:
    def test_class_spheres_keep_ids(self, data, tmp_path):
        import tifffile
        labels, intensity, _ = data
        clf = _clf(labels, {"int": intensity})
        clf._annotations = {1: CLASS_POSITIVE, 2: CLASS_NEGATIVE}
        assert clf.export_class_labels(tmp_path / "p.tif", tmp_path / "n.tif",
                                       spheres=True) == (1, 1)
        positive = tifffile.imread(str(tmp_path / "p.tif"))
        region, sphere = clf._sphere_region(1)
        assert set(np.unique(positive)) == {0, 1}
        assert (positive[region][sphere] == 1).all() and (positive > 0).sum() == sphere.sum()

    def test_separate_class_labels_keep_ids(self, data, tmp_path):
        import tifffile
        labels, intensity, mask = data
        clf = _clf(labels, {"int": intensity, "mask": mask})
        clf._annotations = {1: CLASS_POSITIVE, 2: CLASS_NEGATIVE}
        clf._predictions = {3: 0.9, 4: 0.1, 5: 0.5}      # 0.5 counts as positive
        # label 6..9 unclassified: in neither file
        pos, neg = clf.classified_label_ids()
        assert pos == [1, 3, 5] and neg == [2, 4]
        n_pos, n_neg = clf.export_class_labels(tmp_path / "pos.tif", tmp_path / "neg.tif")
        assert (n_pos, n_neg) == (3, 2)
        pos_img = tifffile.imread(str(tmp_path / "pos.tif"))
        neg_img = tifffile.imread(str(tmp_path / "neg.tif"))
        assert pos_img.dtype == np.uint16 and pos_img.shape == labels.shape
        assert set(np.unique(pos_img)) == {0, 1, 3, 5}
        assert set(np.unique(neg_img)) == {0, 2, 4}
        # original ids and voxels preserved; the two files never overlap
        npt.assert_array_equal(pos_img == 3, labels == 3)
        assert not np.any((pos_img > 0) & (neg_img > 0))
        # combined export still renumbers: positives 1..3, negatives 4..5
        clf.export_classified_labels(tmp_path / "both.tif")
        both = tifffile.imread(str(tmp_path / "both.tif"))
        assert set(np.unique(both)) == {0, 1, 2, 3, 4, 5}
        assert set(np.unique(both[labels == 2])) == {4} or set(np.unique(both[labels == 2])) == {5}


def _merged_scene():
    """Label 1: two nuclei segmented as one (balls of r 6 and 5 along x);
    labels 2 and 3 single nuclei.  The marker is bright in the left ball."""
    shape = (19, 32, 50)
    zz, yy, xx = np.indices(shape)
    left = (zz - 9) ** 2 + (yy - 10) ** 2 + (xx - 12) ** 2 <= 36
    right = (zz - 9) ** 2 + (yy - 10) ** 2 + (xx - 22) ** 2 <= 25
    labels = np.zeros(shape, np.int32)
    labels[left | right] = 1
    labels[(zz - 9) ** 2 + (yy - 24) ** 2 + (xx - 38) ** 2 <= 16] = 2
    labels[(zz - 9) ** 2 + (yy - 24) ** 2 + (xx - 12) ** 2 <= 16] = 3
    marker = np.full(shape, 10.0, np.float32)
    marker[left] = 200.0
    return labels, marker, np.array([(9, 10, 12), (9, 10, 22)], float)


class TestSplit:
    """An undersegmented nucleus replaced by one label per placed centre."""

    def _split(self, **cfg):
        labels, marker, centres = _merged_scene()
        clf = _clf(labels, {"int": marker}, **cfg)
        clf._annotations = {1: CLASS_POSITIVE, 2: CLASS_NEGATIVE}
        clf._predictions = {3: 0.7}
        merged = labels == 1
        new = icl.split_label(clf, 1, centres, [True, False])
        return clf, labels, merged, centres, new

    def test_one_label_per_centre_in_place(self):
        clf, labels, merged, centres, new = self._split()
        assert new == [4, 5]
        assert clf.labels is labels                              # shared with napari
        assert not (labels == 1).any() and 1 not in clf._all_labels
        npt.assert_array_equal(np.isin(labels, new), merged)     # no voxel lost
        assert {4, 5} <= set(clf._all_labels)
        assert clf._annotations == {2: CLASS_NEGATIVE, 4: CLASS_POSITIVE,
                                    5: CLASS_NEGATIVE}
        assert clf._predictions == {3: 0.7}
        npt.assert_array_equal(clf._centroids[4], centres[0])   # where placed
        npt.assert_array_equal(clf._centroids[5], centres[1])
        assert clf._split_from == {4: 1, 5: 1}

    def test_pieces_are_measured_on_their_own_voxels(self):
        clf, labels, merged, centres, new = self._split()
        X, names = clf.get_features_for_training(new, feature_mode="both")
        for row, lid in enumerate(new):
            assert X[row, names.index("nuc_mean")] == pytest.approx(
                clf.marker[labels == lid].mean())
        assert X[0, names.index("nuc_mean")] > X[1, names.index("nuc_mean")]
        spheres = clf.sphere_labels()
        assert spheres[tuple(centres[0].astype(int))] == 4
        assert spheres[tuple(centres[1].astype(int))] == 5

    def test_neighbours_keep_their_measurements(self):
        # the nuclei cover the same voxels: rings, backgrounds and territories
        # of the others stay as they were, so their cache stays valid
        labels, marker, centres = _merged_scene()
        clf = _clf(labels, {"int": marker})
        before, names = clf.get_features_for_training([2, 3], feature_mode="both")
        icl.split_label(clf, 1, centres, [True, True])
        assert ("territory", 3) in clf._features_cache
        assert clf._territory_maps is None                       # new owners
        fresh = _clf(labels.copy(), {"int": marker})
        after, _ = fresh.get_features_for_training([2, 3], feature_mode="both")
        npt.assert_allclose(before, after)

    def test_a_piece_split_again_names_the_original(self):
        clf, labels, merged, centres, new = self._split()
        piece = np.argwhere(labels == 4)
        far = piece[np.argsort(piece[:, 2])[[0, -1]]]            # its two x ends
        again = icl.split_label(clf, 4, far, [True, True], cut="nearest")
        assert again == [6, 7] and clf._split_from == {5: 1, 6: 1, 7: 1}

    def test_a_refused_split_changes_nothing(self):
        labels, marker, centres = _merged_scene()
        clf = _clf(labels, {"int": marker})
        before = labels.copy()
        with pytest.raises(ValueError, match="outside"):
            icl.split_label(clf, 1, [centres[0], (9, 30, 40)], [True, True])
        npt.assert_array_equal(labels, before)
        assert 1 in clf._all_labels and not getattr(clf, "_split_from", {})
        with pytest.raises(ValueError, match="class"):
            icl.split_label(clf, 1, centres, [True])

    def test_no_free_label_id(self):
        labels, marker, centres = _merged_scene()
        labels = labels.astype(np.uint8)
        labels[0, 0, 0] = 254                                    # room for one only
        clf = _clf(labels, {"int": marker})
        with pytest.raises(ValueError, match="label id"):
            icl.split_label(clf, 1, centres, [True, True])
        assert (labels == 1).any()

    def test_a_blind_test_cell_passes_the_test_set_to_its_pieces(self):
        labels, marker, centres = _merged_scene()
        clf = _clf(labels, {"int": marker})
        clf._test_ids, clf._test_calls = [1, 2], {1: CLASS_NEGATIVE}
        icl.split_label(clf, 1, centres, [True, False])
        assert clf._test_ids == [2, 4, 5]
        assert clf._test_calls == {4: CLASS_POSITIVE, 5: CLASS_NEGATIVE}

    def test_results_and_session_carry_the_split(self):
        clf, labels, merged, centres, new = self._split()
        rows = clf.get_results().set_index("label_id")
        assert rows.loc[4, "split_from"] == 1 and rows.loc[2, "split_from"] == 0
        npt.assert_allclose(rows.loc[5, ["centroid_z", "centroid_y", "centroid_x"]]
                            .to_numpy(float), centres[1])
        # reloaded on the exported labels: spheres stay where they were placed
        reloaded = _clf(labels.copy(), {"int": clf.marker})
        reloaded.restore_session(clf.session_data())
        npt.assert_array_equal(reloaded._centroids[4], centres[0])
        assert reloaded._split_from == {4: 1, 5: 1}
        assert reloaded.sphere_labels()[tuple(centres[1].astype(int))] == 5

    def test_retrain_predict_and_export_use_the_pieces(self, tmp_path):
        import tifffile

        labels, marker, centres = _merged_scene()
        clf = _clf(labels, {"int": marker})
        clf.config.min_samples_per_class = 1
        clf._annotations = {1: CLASS_POSITIVE, 2: CLASS_NEGATIVE}
        assert clf.train(feature_mode="both")
        clf.predict()
        icl.split_label(clf, 1, centres, [True, False])          # pieces 4 +, 5 -
        measured = []
        real = clf.get_features_for_training
        clf.get_features_for_training = (
            lambda ids, **kw: measured.append(list(ids)) or real(ids, **kw))
        assert icl.retrain_and_predict(clf)
        assert sorted(measured[0]) == [2, 4, 5]                  # the pool: the pieces
        assert set(clf._predictions) == {3}                      # the rest, again
        # the export: reconciled with the napari labels, a stack per class
        clf.reconcile_with_labels(labels)
        assert clf._split_from == {4: 1, 5: 1} and {4, 5} <= set(clf._all_labels)
        rows = clf.get_results().set_index("label_id")
        assert rows.loc[4, "class"] == "positive" and rows.loc[5, "class"] == "negative"
        clf.export_class_labels(tmp_path / "pos.tif", tmp_path / "neg.tif", spheres=True)
        pos, neg = (tifffile.imread(tmp_path / n) for n in ("pos.tif", "neg.tif"))
        assert pos[tuple(centres[0].astype(int))] == 4           # spheres where placed
        assert neg[tuple(centres[1].astype(int))] == 5
        assert not ((pos == 1).any() or (neg == 1).any())

    def test_a_classifier_made_before_the_split_existed_can_split(self):
        # notebook cells reload the module; the classifier keeps its old class
        labels, marker, centres = _merged_scene()

        class Old(InteractiveCellClassifier):
            pass

        clf = Old(viewer=None, labels=labels, marker={"int": marker},
                  voxel_spacing=VOXEL, config=ClassifierConfig(ring_radius_um=2.0))
        del clf._test_ids, clf._test_calls                       # saved before them
        assert icl.split_label(clf, 1, centres, [True, False]) == [4, 5]


def test_delete_forgets_the_neighbours_measurements():
    # 2 and 3 touch: without 3, the ring, background and territory of 2 reach
    # into its voxels; nucleus 5 is too far away to change
    labels, marker = _ring_volume()
    clf = _clf(labels, marker)
    clf.get_features_for_training(clf._all_labels, feature_mode="both")
    assert clf.delete_labels(3) == 1
    for key in (2, ("bg", 2), ("territory", 2)):
        assert key not in clf._features_cache
    assert ("territory", 5) in clf._features_cache
    assert ("shape", 2) in clf._features_cache
    rest = list(clf._all_labels)
    X, _ = clf.get_features_for_training(rest, feature_mode="both")
    fresh = _clf(labels.copy(), marker)
    Y, _ = fresh.get_features_for_training(rest, feature_mode="both")
    npt.assert_allclose(X, Y)


class TestSplitIdFloor:
    """New ids clear the largest id of the whole chain, not just the panel's."""

    def test_split_ids_above_id_floor(self):
        labels, marker, centres = _merged_scene()
        clf = _clf(labels, {"int": marker})
        clf.id_floor = 1000
        new = icl.split_label(clf, 1, centres, [True, False])
        assert new == [1001, 1002]

    def test_split_without_id_floor_unchanged(self):
        labels, marker, centres = _merged_scene()
        clf = _clf(labels, {"int": marker})
        assert not hasattr(clf, "id_floor")
        assert icl.split_label(clf, 1, centres, [True, False]) == [4, 5]


class _StubClassifier:
    """Just the state load_classes_csv touches."""

    def __init__(self, labels):
        self._all_labels = list(labels)
        self._annotations = {}
        self._predictions = {}


def _write_classes(path, rows):
    import pandas as pd

    pd.DataFrame(
        rows, columns=["label_id", "class", "probability", "source"]
    ).to_csv(path, index=False)


def test_f_review_rows_become_annotations(tmp_path):
    csv = tmp_path / "x_classification.csv"
    _write_classes(csv, [(1, "positive", 1.0, "F review"),
                         (2, "negative", 0.2, "prediction")])
    clf = _StubClassifier([1, 2])
    msg = icl.load_classes_csv(clf, csv)
    assert clf._annotations == {1: CLASS_POSITIVE}
    assert clf._predictions == {2: 0.2}
    assert msg == "Loaded CSV: 1 annotations, 1 predictions"


def test_annotation_rows_unchanged(tmp_path):
    csv = tmp_path / "x_classification.csv"
    _write_classes(csv, [(1, "negative", 0.0, "annotation"),
                         (2, "positive", 0.9, "prediction")])
    clf = _StubClassifier([1, 2])
    clf._annotations[9] = CLASS_POSITIVE          # replaced, not merged
    icl.load_classes_csv(clf, csv)
    assert clf._annotations == {1: CLASS_NEGATIVE}
    assert icl.HAND_SOURCES == ("annotation", "F review")


def test_message_format_unchanged(tmp_path):
    csv = tmp_path / "x_classification.csv"
    _write_classes(csv, [(1, "positive", 1.0, "annotation"),
                         (2, "negative", 0.1, "prediction"),
                         (99, "positive", 1.0, "prediction")])
    msg = icl.load_classes_csv(_StubClassifier([1, 2]), csv)
    assert msg == ("Loaded CSV: 1 annotations, 1 predictions, "
                   "1 skipped (not in current labels)")
