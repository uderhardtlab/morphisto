"""TestSetReviewer in napari: blind calls with the answer hidden, then the
cells the model gets wrong with the answer shown."""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root), str(_root / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

napari = pytest.importorskip("napari")

import classifier_test_set as cts  # noqa: E402
import interactive_classifier as icl  # noqa: E402
from test_uncertain_navigator_napari import SPACING, _assert_highlights, _labels  # noqa: E402

REVEALING = ("predictions", "positive_points", "negative_points")


@pytest.fixture
def reviewer():
    labels, intensity = _labels()
    viewer = napari.Viewer(show=False)
    clf = icl.InteractiveCellClassifier(
        viewer=viewer, labels=labels, marker={"int": intensity}, voxel_spacing=SPACING,
        config=icl.ClassifierConfig(ring_radius_um=2.0, min_samples_per_class=1))
    clf.setup_layers()
    clf._annotations = {lid: icl.CLASS_POSITIVE if lid % 2 else icl.CLASS_NEGATIVE
                        for lid in range(1, 7)}
    clf._test_ids, clf._test_calls = [1, 2, 3], {}       # trained on 4, 5, 6
    assert clf.train(feature_mode="ring")
    clf.predict()
    for name in REVEALING:
        viewer.layers[name].visible = True
    rev = cts.TestSetReviewer(clf)
    yield rev
    viewer.close()


def _visible(rev):
    return {name: rev.viewer.layers[name].visible for name in REVEALING}


def test_blind_calls_hide_the_answer(reviewer):
    rev = reviewer
    assert rev.current == 1
    assert not any(_visible(rev).values())
    assert "p =" not in rev._info.text() and "prob" not in rev._info.text().lower()
    _assert_highlights(rev, 1)


def test_call_records_and_moves_on(reviewer):
    rev = reviewer
    rev._call("positive")
    assert rev.classifier._test_calls[1] == icl.CLASS_POSITIVE and rev.current == 2
    _assert_highlights(rev, 2)
    rev._call("negative")
    rev._call("unsure")
    assert rev.current is None                            # all called
    assert all(_visible(rev).values())                    # answer shown again
    assert not rev.viewer.layers[icl.HIGHLIGHT_LAYER].visible
    assert "Blind test set: 3 of 3 called" in rev._score.text()
    shown = rev.viewer.layers["predictions"].data         # refreshed with the calls
    labels = rev.classifier.labels
    assert (shown[labels == 1] == icl.CLASS_POSITIVE).all()
    assert (shown[labels == 2] == icl.CLASS_NEGATIVE).all()


def test_calls_do_not_redraw_the_hidden_predictions(reviewer, monkeypatch):
    rev = reviewer
    redraws = []
    monkeypatch.setattr(rev.classifier, "_update_predictions_layer",
                        lambda *a, **k: redraws.append(1))
    rev._call("positive")
    rev._call("negative")
    assert redraws == []                                  # still blind
    rev._call("unsure")
    assert len(redraws) == 1                              # once, when shown again


def test_errors_mode_shows_the_wrong_calls(reviewer):
    rev = reviewer
    rev._call("negative")                                 # 1 is bright: a wrong call
    rev._call("negative")
    rev._call("positive")
    rev._errors_btn.setChecked(True)
    assert rev.current == 1
    assert "called negative" in rev._info.text() and "p =" in rev._info.text()
    assert all(_visible(rev).values())
    rev._errors_btn.setChecked(False)
    assert rev.current is None                            # back in blind mode, all called


def test_draw_new_set(reviewer):
    rev = reviewer
    rev._n_spin.setValue(20)                              # more than there are nuclei
    rev._draw()
    assert sorted(rev.classifier._test_ids) == list(range(1, 7))
    assert rev.classifier._test_calls == {}
    assert rev.current == rev.classifier._test_ids[0]
