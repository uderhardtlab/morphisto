"""Tests for src/training_pool.py: the nuclei classified by hand in one
sample, with their features, train the classifier of the next -- put on
the next sample's scale first."""
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import numpy.testing as npt
import pytest

import interactive_classifier as icl
import training_pool as tp
from interactive_classifier import (CLASS_NEGATIVE, CLASS_POSITIVE, ClassifierConfig,
                                    InteractiveCellClassifier)

VOXEL = (2.0, 0.5, 0.5)


def _sample(gain=1.0, offset=0.0, marker="int", ring_radius_um=2.0):
    """Twelve box nuclei; odd ids bright (positive), each a little different.
    Another sample: the same nuclei, *gain* and *offset* on the signal."""
    labels = np.zeros((8, 60, 90), np.int32)
    signal = np.full(labels.shape, 5.0, np.float32)
    for lid in range(1, 13):
        y, x = 4 + 18 * ((lid - 1) // 4), 4 + 20 * ((lid - 1) % 4)
        labels[2:5, y:y + 8, x:x + 8] = lid
        signal[labels == lid] = 100.0 + 10 * lid if lid % 2 else 10.0 + lid
    config = ClassifierConfig(ring_radius_um=ring_radius_um, min_samples_per_class=2)
    return InteractiveCellClassifier(viewer=None, labels=labels,
                                     marker={marker: gain * signal + offset},
                                     voxel_spacing=VOXEL, config=config)


def _pool(tmp_path, annotations, name="a", **sample):
    clf = _sample(**sample)
    clf._annotations = dict(annotations)
    return tp.load_pool(tp.save_pool(clf, tmp_path / f"{name}{tp.POOL_SUFFIX}"))


def test_the_pool_holds_the_nuclei_decided_by_hand_and_their_features(tmp_path):
    clf = _sample()
    clf._annotations = {1: CLASS_POSITIVE, 2: CLASS_NEGATIVE, 3: CLASS_POSITIVE}
    clf._predictions = {4: 0.9}                                # not a decision
    clf._test_ids = [5, 6]
    clf._test_calls = {5: CLASS_NEGATIVE, 6: icl.CLASS_UNASSIGNED}   # 6: unsure
    path = tp.save_pool(clf, tmp_path / f"a{tp.POOL_SUFFIX}")
    pool = tp.load_pool(path)
    assert pool["sample"] == "a" and pool["path"] == str(path)
    assert pool["label_ids"] == [1, 2, 3, 5]
    assert pool["classes"] == ["positive", "negative", "positive", "negative"]
    assert pool["features"] == clf.feature_names("both")
    X, _ = clf.get_features_for_training([1, 2, 3, 5], feature_mode="both")
    npt.assert_allclose(pool["values"], X)
    assert pool["markers"] == ["int"] and pool["radii"]["ring_radius_um"] == 2.0
    assert len(pool["median"]) == len(pool["iqr"]) == len(pool["features"])
    assert tp.save_pool(_sample(), tmp_path / "none.json") is None  # nothing decided


def test_earlier_nuclei_are_put_on_the_current_samples_scale(tmp_path):
    pool = _pool(tmp_path, {1: CLASS_POSITIVE, 2: CLASS_NEGATIVE})
    brighter = _sample(gain=2.0, offset=5.0)       # stained and imaged otherwise
    names = ["nuc_mean", "nuc_max", "nuc_p75"]
    X, y = tp.pooled_rows(brighter, [pool], names)
    same, _ = brighter.get_features_for_training([1, 2], feature_mode="both",
                                                selected_features=names)
    npt.assert_allclose(X, same, rtol=1e-5)
    assert y.tolist() == [1, 0]


def test_a_new_sample_trains_on_earlier_pools_alone_or_with_its_own(tmp_path):
    pool = _pool(tmp_path, {1: CLASS_POSITIVE, 3: CLASS_POSITIVE,
                            2: CLASS_NEGATIVE, 4: CLASS_NEGATIVE})
    new = _sample(gain=2.0, offset=5.0)
    new._training_pools = [pool]
    assert new.train(feature_mode="ring")                       # none of its own yet
    new.predict()
    assert all((p >= 0.5) == (lid % 2 == 1) for lid, p in new._predictions.items())
    new._annotations = {5: CLASS_POSITIVE}
    assert icl.retrain_and_predict(new)                         # the pool stays
    assert new._classifier.n_features_in_ == len(new._training_feature_names)
    alone = _sample(gain=2.0, offset=5.0)
    alone._annotations = {5: CLASS_POSITIVE}
    assert not alone.train(feature_mode="ring")                 # too few without it


def test_a_pool_measured_otherwise_is_refused(tmp_path):
    pool = _pool(tmp_path, {1: CLASS_POSITIVE, 3: CLASS_POSITIVE,
                            2: CLASS_NEGATIVE, 4: CLASS_NEGATIVE})
    wider = _sample(ring_radius_um=3.0)
    wider._training_pools = [pool]
    with pytest.raises(ValueError, match="ring_radius_um"):
        wider.train(feature_mode="ring")
    other = _sample(marker="cd44")
    other._training_pools = [pool]
    with pytest.raises(ValueError, match="markers"):
        other.train(feature_mode="ring")


def test_pools_are_picked_in_set_up_training(tmp_path):
    pool = _pool(tmp_path, {1: CLASS_POSITIVE, 2: CLASS_NEGATIVE})
    new = _sample()
    _, settings = icl.training_panel(new, path=tmp_path / "defaults.json")
    picker = settings["pools"]
    assert "this sample" in picker.listing.value
    picker.add([pool["path"], str(tmp_path / "missing.json")])
    assert "a: 2 nuclei (1 positive, 1 negative)" in picker.listing.value
    assert "missing.json" in picker.listing.value               # said, not raised
    icl.apply_training_settings(new, settings)
    assert [p["sample"] for p in new._training_pools] == ["a"]
    picker.clear()
    icl.apply_training_settings(new, settings)
    assert new._training_pools == []


def test_a_saved_session_keeps_its_pools(tmp_path):
    pool = _pool(tmp_path, {1: CLASS_POSITIVE, 3: CLASS_POSITIVE,
                            2: CLASS_NEGATIVE, 4: CLASS_NEGATIVE})
    new = _sample()
    new._training_pools = [pool]
    assert new.train(feature_mode="ring")
    session = new.session_data()
    assert session["training_pools"] == [pool["path"]]
    again = _sample()
    again.restore_session(session)
    assert [p["sample"] for p in again._training_pools] == ["a"]
