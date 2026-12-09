"""Tests for classifier_test_set: blind test set of the nucleus classifier."""
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root), str(_root / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pytest

import classifier_test_set as cts
from interactive_classifier import (
    InteractiveCellClassifier, ClassifierConfig, CLASS_POSITIVE, CLASS_NEGATIVE,
)
from test_interactive_classifier import _synthetic


def _classifier():
    """16 nuclei, odd ids positive (bright shell), all annotated."""
    labels, intensity, _ = _synthetic(n_side=4, shape=(24, 58, 58))
    config = ClassifierConfig(ring_radius_um=2.0, centroid_radius_um=4.0,
                              min_samples_per_class=2, feature_mode="ring")
    clf = InteractiveCellClassifier(None, labels, intensity, (1.0, 1.0, 1.0), config)
    clf._annotations = {lid: CLASS_POSITIVE if lid % 2 else CLASS_NEGATIVE
                        for lid in clf._all_labels}
    return clf


def _truth(lid):
    return "positive" if lid % 2 else "negative"


class TestDraw:
    def test_uniform_sample_of_all_nuclei(self):
        clf = _classifier()
        ids = cts.draw(clf, 6, seed=1)
        assert ids == clf._test_ids and len(set(ids)) == 6
        assert set(ids) <= set(clf._all_labels)
        assert cts.draw(clf, 100, seed=1) == clf._test_ids and len(clf._test_ids) == 16

    def test_new_draw_clears_calls(self):
        clf = _classifier()
        ids = cts.draw(clf, 4, seed=0)
        cts.record(clf, ids[0], "positive")
        cts.draw(clf, 4, seed=1)
        assert clf._test_calls == {}


class TestCalls:
    def test_call_becomes_the_annotation_unsure_does_not(self):
        clf = _classifier()
        a, b = cts.draw(clf, 2, seed=0)
        cts.record(clf, a, "negative" if a % 2 else "positive")    # against the old one
        cts.record(clf, b, "unsure")
        assert clf._annotations[a] == (CLASS_NEGATIVE if a % 2 else CLASS_POSITIVE)
        assert clf._annotations[b] == (CLASS_POSITIVE if b % 2 else CLASS_NEGATIVE)
        assert set(clf._test_calls) == {a, b}
        with pytest.raises(ValueError):
            cts.record(clf, a, "maybe")

    def test_forgotten_label_leaves_the_test_set(self):
        clf = _classifier()
        ids = cts.draw(clf, 3, seed=0)
        cts.record(clf, ids[0], "positive")
        clf.forget_label(ids[0])
        assert ids[0] not in clf._test_ids and ids[0] not in clf._test_calls


class TestTrainingAndScore:
    def test_test_cells_are_never_trained_on(self):
        clf = _classifier()
        ids = cts.draw(clf, 5, seed=2)
        assert clf.train()
        assert clf._scaler.n_samples_seen_ == 16 - 5

    def test_score_on_the_calls(self, capsys):
        clf = _classifier()
        ids = cts.draw(clf, 6, seed=3)
        assert cts.evaluate(clf) is None                      # not trained yet
        for lid in ids[:-1]:
            cts.record(clf, lid, _truth(lid))
        cts.record(clf, ids[-1], "unsure")
        assert clf.train()
        assert "Blind test set" in capsys.readouterr().out    # every training reports
        report = cts.evaluate(clf)
        n_pos = sum(lid % 2 for lid in ids[:-1])
        assert (report.tp, report.fn) == (n_pos, 0)
        assert (report.tn, report.fp) == (5 - n_pos, 0)
        assert report.n_unsure == 1 and report.errors == []
        assert report.balanced_accuracy == 1.0

    def test_no_score_for_a_model_trained_on_the_test_cells(self):
        clf = _classifier()
        assert clf.train()                                    # before the draw
        ids = cts.draw(clf, 4, seed=6)
        for lid in ids:
            cts.record(clf, lid, _truth(lid))
        assert cts.evaluate(clf) is None                      # it has seen them
        assert clf.train()
        assert cts.evaluate(clf) is not None

    def test_wrong_call_is_listed_as_error(self):
        clf = _classifier()
        ids = cts.draw(clf, 4, seed=4)
        flipped = ids[0]
        for lid in ids:
            cts.record(clf, lid, _truth(lid) if lid != flipped else
                       ("negative" if flipped % 2 else "positive"))
        clf.train()
        report = cts.evaluate(clf)
        assert [e[0] for e in report.errors] == [flipped]
        assert report.fp + report.fn == 1


def test_wilson_interval():
    low, high = cts.wilson(8, 10)
    assert low == pytest.approx(0.490, abs=1e-3) and high == pytest.approx(0.943, abs=1e-3)
    assert all(np.isnan(cts.wilson(0, 0)))


def test_restore_keeps_present_labels_only():
    clf = _classifier()
    cts.restore(clf, {"test_ids": [3, 99, 5], "test_calls": {3: CLASS_POSITIVE,
                                                               99: CLASS_NEGATIVE}})
    assert clf._test_ids == [3, 5] and clf._test_calls == {3: CLASS_POSITIVE}
    cts.restore(clf, {})                                  # session saved before
    assert clf._test_ids == [] and clf._test_calls == {}


def test_session_round_trip(tmp_path):
    clf = _classifier()
    ids = cts.draw(clf, 4, seed=5)
    cts.record(clf, ids[0], "positive")
    clf.train()
    clf.save_model(tmp_path / "m.joblib")
    other = _classifier()
    assert other.load_model(tmp_path / "m.joblib")
    assert other._test_ids == ids and other._test_calls == {ids[0]: CLASS_POSITIVE}


def test_blind_calls_hide_the_classes_on_the_nuclei():
    import interactive_classifier as icl
    assert icl.NUCLEI_CLASSES_LAYER in cts.REVEALING_LAYERS
