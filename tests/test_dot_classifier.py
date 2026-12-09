"""dot_classifier: the user's dot decisions (saved as they come), the
random forest, its blind score, the per-cell dot measures with the joint
space, and training pools across samples."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dot_classifier as dcl  # noqa: E402


def _candidates(n=6):
    return pd.DataFrame({"z": np.arange(n), "y": np.arange(n) * 2, "x": np.arange(n) * 3})


def test_labels_saved_on_every_decision_and_reloaded(tmp_path):
    path = tmp_path / "S1_dot_labels.csv"
    labels = dcl.DotLabels(path, channel="LYVE1")
    labels.set((1, 2, 3), "dot")
    labels.set((2, 4, 6), "not", blind=True)
    labels.set((3, 6, 9), "dot")
    labels.clear((3, 6, 9))
    again = dcl.DotLabels.load(path, "LYVE1")
    assert again.get((1, 2, 3)) == "dot" and again.get((2, 4, 6)) == "not"
    assert again.get((3, 6, 9)) is None
    table = again.table()
    assert list(table.columns) == ["z", "y", "x", "label", "blind", "channel"]
    assert bool(table.loc[table["label"] == "not", "blind"].iloc[0])


def test_labels_of_other_candidates_are_reported(tmp_path):
    labels = dcl.DotLabels(tmp_path / "l.csv", channel="LYVE1")
    labels.set((1, 2, 3), "dot")
    labels.set((9, 9, 9), "not")                          # no such candidate any more
    labels.set((2, 4, 6), "not", blind=True)
    found, blind, unmatched = labels.attach(_candidates())
    assert found.tolist() == ["", "dot", "not", "", "", ""]
    assert blind.tolist() == [False, False, True, False, False, False]
    assert unmatched == 1


def test_labels_of_another_channel_are_kept_but_not_used(tmp_path):
    path = tmp_path / "l.csv"
    dcl.DotLabels(path, channel="Vsig4").set((1, 2, 3), "dot")
    lyve = dcl.DotLabels.load(path, "LYVE1")
    assert lyve.get((1, 2, 3)) is None
    lyve.set((2, 4, 6), "not")
    assert len(pd.read_csv(path)) == 2                    # the Vsig4 row survives


def _clouds(n_dot, n_not, seed=0):
    rng = np.random.default_rng(seed)
    a = pd.DataFrame(rng.normal(5, 0.5, (n_dot, 3)), columns=["f1", "f2", "f3"])
    b = pd.DataFrame(rng.normal(0, 0.5, (n_not, 3)), columns=["f1", "f2", "f3"])
    return pd.concat([a, b], ignore_index=True), np.array(["dot"] * n_dot + ["not"] * n_not)


def test_train_refuses_too_few_of_a_class():
    features, labels = _clouds(4, 20)
    with pytest.raises(ValueError, match="dots"):
        dcl.train(features, labels)


def test_train_and_predict_separate_two_clouds():
    features, labels = _clouds(20, 20)
    model = dcl.train(features, labels)
    test, _ = _clouds(5, 5, seed=1)
    p = dcl.predict(model, test)
    assert (p[:5] > 0.9).all() and (p[5:] < 0.1).all()
    test.iloc[0, 0] = np.nan                                  # missing features do not raise
    assert np.isfinite(dcl.predict(model, test)).all()


def test_blind_rows_never_train():
    labels = np.array(["dot", "not", "", "dot"])
    blind = np.array([False, False, False, True])
    assert dcl.training_rows(labels, blind).tolist() == [True, True, False, False]


def test_blind_score():
    score = dcl.blind_score(np.array([True, True, False, False]),
                            np.array([True, False, True, False]))
    assert score["precision"] == 0.5 and score["recall"] == 0.5 and score["f1"] == 0.5
    assert score["n_dots"] == 2 and score["n_not"] == 2


def test_most_uncertain_skips_labelled():
    picks = dcl.most_uncertain(np.array([0.5, 0.49, 0.9, 0.51]),
                               np.array([False, True, False, False]), n=2)
    assert sorted(picks.tolist()) == [0, 3]


def test_cell_measures_count_every_cell():
    distance = np.repeat(((10 - np.arange(10)) * 2.0)[:, None, None], 4, axis=1)
    depth = dcl.JointDepth(np.repeat(distance, 4, axis=2), 1)  # deeper = smaller z
    dots = pd.DataFrame({"cell": [1, 1, 2], "z": [2, 6, 5], "y": [1, 1, 1], "x": [1, 1, 1]})
    centres = pd.DataFrame({"z": [4.0, 5.0, 1.0], "y": [1.0, 1.0, 1.0], "x": [1.0, 1.0, 1.0]},
                           index=[1, 2, 3])
    m = dcl.cell_measures(dots, [1, 2, 3], centres, "LYVE1", depth).set_index("label_id")
    assert m["LYVE1_dots_n"].tolist() == [2, 1, 0]
    assert m["LYVE1_dots_cavity_n"].tolist() == [1, 0, 0]
    assert m.loc[1, "LYVE1_dots_cavity_frac"] == 0.5 and m.loc[2, "LYVE1_dots_cavity_frac"] == 0
    assert np.isnan(m.loc[3, "LYVE1_dots_cavity_frac"])
    assert m.loc[1, "LYVE1_dots_advance_um"] == 0.0 and np.isnan(m.loc[3, "LYVE1_dots_advance_um"])
    plain = dcl.cell_measures(dots, [1, 2, 3], centres, "LYVE1").set_index("label_id")
    assert plain["LYVE1_dots_n"].tolist() == [2, 1, 0]
    assert plain[["LYVE1_dots_cavity_n", "LYVE1_dots_cavity_frac",
                  "LYVE1_dots_advance_um"]].isna().all().all()


def test_nucleus_centres():
    nuclei = np.zeros((4, 10, 10), np.int32)
    nuclei[1:3, 2:4, 6:8] = 7
    centres = dcl.nucleus_centres(nuclei, [7])
    assert centres.loc[7].tolist() == [1.5, 2.5, 6.5]


def test_joint_depth_from_a_record(tmp_path):
    signal = np.zeros((12, 40, 40), np.uint8)
    signal[:6] = 100
    tifffile.imwrite(tmp_path / "tissue.tif", signal)
    record = {"file": str(tmp_path / "tissue.tif"), "channels": "0", "threshold": 50.0,
              "top": "last", "blur": 1.0, "surface": 4.0}
    depth = dcl.joint_depth(record, np.zeros(signal.shape, np.int32), (2.0, 0.5, 0.5))
    assert depth.factor == 2 and depth.distance[11].max() == 0
    assert depth.at(np.array([0, 11]), np.array([20, 20]), np.array([20, 20])).tolist()[1] == 0


def test_find_joint_record_falls_back_to_e_dir(tmp_path):
    csv = tmp_path / "G" / "S1_20261029_0930_classification.csv"
    csv.parent.mkdir()
    csv.write_text("label_id\n")
    e_dir = tmp_path / "F"
    e_dir.mkdir()
    old, new = e_dir / "a_tissue_mask.json", e_dir / "b_tissue_mask.json"
    old.write_text("{}")
    new.write_text("{}")
    os.utime(old, (time.time() - 100, time.time() - 100))
    assert dcl.find_joint_record(csv, e_dir) == new
    assert dcl.find_joint_record(csv, None) is None


def test_pool_rows_rescaled(tmp_path):
    features = pd.DataFrame({"peak": [12.0, 8.0]})
    path = tmp_path / "S0_dot_pool.json"
    dcl.save_pool(path, features, np.array(["dot", "not"]), {"peak": (10.0, 2.0)},
                  "LYVE1", "S0")
    pool = dcl.load_pool(path)
    assert pool["channel"] == "LYVE1" and pool["sample"] == "S0"
    rows, labels = dcl.pooled_rows([pool], {"peak": (20.0, 4.0)})
    assert rows["peak"].tolist() == [24.0, 16.0] and labels.tolist() == ["dot", "not"]
    spread = dcl.feature_spread(pd.DataFrame({"peak": [1.0, 2.0, 3.0, 4.0, 5.0]}))
    assert spread["peak"] == (3.0, 2.0)
    assert json.loads(path.read_text())["features"] == ["peak"]


def test_pool_rows_skip_blind_decisions(tmp_path):
    features = pd.DataFrame({"peak": [12.0, 8.0, 9.0]})
    path = tmp_path / "S0_dot_pool.json"
    dcl.save_pool(path, features, np.array(["dot", "not", "dot"]), {"peak": (10.0, 2.0)},
                  "LYVE1", "S0", blind=np.array([False, False, True]))
    rows, labels = dcl.pooled_rows([dcl.load_pool(path)], {"peak": (10.0, 2.0)})
    assert labels.tolist() == ["dot", "not"] and len(rows) == 2
