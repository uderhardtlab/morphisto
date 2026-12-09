"""
tests/test_training_record.py
Training-run records: the log captures printed output and Cellpose's log, the
JSON record survives failures and numpy values, per-slice test metrics reach
the CSV, and the reconstructed learning-rate schedule matches train_seg.
"""

from __future__ import annotations

import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import training_record as tr  # noqa: E402
import training_utils as tu  # noqa: E402


def _read_json(run):
    return json.loads(run.json_path.read_text(encoding="utf-8"))


def test_lr_schedule_matches_train_seg():
    lr = 1e-5
    short = tu.cellpose_lr_schedule(30, lr)
    assert len(short) == 30 and short[0] == 0 and np.allclose(short[9:], lr)

    mid = tu.cellpose_lr_schedule(100, lr)
    assert len(mid) == 100
    assert np.isclose(mid[49], lr) and np.isclose(mid[50], lr / 2)
    assert np.isclose(mid[55], lr / 4) and np.isclose(mid[99], lr / 2 ** 10)

    long = tu.cellpose_lr_schedule(400, lr)
    assert len(long) == 400
    assert np.isclose(long[299], lr) and np.isclose(long[300], lr / 2)
    assert np.isclose(long[399], lr / 2 ** 10)


def test_log_captures_prints_and_cellpose_lines(tmp_path):
    stdout = sys.stdout
    cp_logger = logging.getLogger("cellpose")
    n_handlers = len(cp_logger.handlers)
    with tr.TrainingRun(tmp_path / "run_a") as run:
        print("Preparing training data...")
        logging.getLogger("cellpose.train").info("0, train_loss=0.1091, test_loss=0.1131")
    log = run.log_path.read_text(encoding="utf-8")
    assert "Preparing training data..." in log
    assert "train_loss=0.1091" in log
    assert sys.stdout is stdout
    assert len(cp_logger.handlers) == n_handlers
    assert _read_json(run)["status"] == "no model"


def test_failure_is_recorded_and_streams_restored(tmp_path):
    stdout = sys.stdout
    with pytest.raises(RuntimeError):
        with tr.TrainingRun(tmp_path / "run_b") as run:
            print("before the crash")
            raise RuntimeError("CUDA out of memory")
    record = _read_json(run)
    assert record["status"].startswith("failed")
    assert "CUDA out of memory" in record["status"]
    log = run.log_path.read_text(encoding="utf-8")
    assert "before the crash" in log and "Traceback" in log
    assert sys.stdout is stdout


def test_interrupt_is_recorded_as_stopped(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        with tr.TrainingRun(tmp_path / "run_s") as run:
            raise KeyboardInterrupt
    assert _read_json(run)["status"] == "stopped"


def test_summary_names_results_and_where_they_are(tmp_path):
    with tr.TrainingRun(tmp_path / "nuclei_finetuned_20261009_1516") as run:
        run.update(config={"base_model": "cpsam", "n_epochs": 300, "nimg_per_epoch": 100,
                           "learning_rate": 1e-5, "batch_size": 1,
                           "normalization_mode": "per_source"},
                   slice_params={"min_masks_per_slice": 5, "min_z_spacing": 2,
                                 "elastic_augment": True},
                   data={"train_crops": {"a": 3, "b": 2}, "test_crops": {"c": 1},
                         "n_train_slices": 5, "n_test_slices": 1},
                   checkpoints=[{"checkpoint": "0025", "f1": 0.836, "kept": False},
                                {"checkpoint": "0175", "f1": 0.889, "kept": True}],
                   model_path=tmp_path / "models" / "nuclei_finetuned_20261009_1516")
        run.record_test_metrics(_comparison())
    text = run.summary_path.read_text(encoding="utf-8")
    assert text == tr.run_summary(run.dir)
    for expected in ("nuclei_finetuned_20261009_1516", "completed", "300 epochs x 100",
                     "2 train / 1 test crops", "elastic on", "0.750", "0.850", "+0.100",
                     "kept 0175", str(run.dir), "models"):
        assert expected in text, expected


def test_summary_of_a_run_stopped_early(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        with tr.TrainingRun(tmp_path / "run_t") as run:
            raise KeyboardInterrupt
    assert "stopped" in tr.run_summary(run.dir) and str(run.dir) in run.summary_path.read_text()


def test_update_merges_sections_and_converts_numpy(tmp_path):
    run = tr.TrainingRun(tmp_path / "run_c")
    run.update(config={"lr": np.float32(1e-5), "dir": tmp_path})
    run.update(model_path=tmp_path / "model", counts=np.array([1, 2]))
    record = _read_json(run)
    assert record["config"]["lr"] == pytest.approx(1e-5)
    assert record["config"]["dir"] == str(tmp_path)
    assert record["counts"] == [1, 2]
    assert record["model_path"] == str(tmp_path / "model")


def test_start_gives_each_run_its_own_folder(tmp_path):
    a = tr.TrainingRun.start(tmp_path, "nuclei_finetuned")
    b = tr.TrainingRun.start(tmp_path, "nuclei_finetuned")
    assert a.name.startswith("nuclei_finetuned_") and a.dir != b.dir
    assert a.dir.is_dir() and b.dir.is_dir()


def test_losses_keep_cellpose_epochs(tmp_path):
    run = tr.TrainingRun(tmp_path / "run_d")
    train = np.linspace(0.1, 0.05, 12)
    test = np.zeros(12)
    test[[0, 5, 10]] = [0.11, 0.08, 0.07]
    run.record_losses(train, test, tu.cellpose_lr_schedule(12, 1e-5))
    losses = _read_json(run)["losses"]
    assert losses["test"] == {"epoch": [0, 5, 10], "loss": [0.11, 0.08, 0.07]}
    assert len(losses["train"]) == 12 and len(losses["lr"]) == 12


def _comparison():
    rows_base = [
        {"image": "/x/repair_a_z00.tif", "n_gt": 10, "n_pred": 9, "tp": 8, "fp": 1, "fn": 2,
         "mean_iou": 0.8},
        {"image": "/x/repair_b_z03.tif", "n_gt": 5, "n_pred": 5, "tp": 4, "fp": 1, "fn": 1,
         "mean_iou": 0.7},
    ]
    rows_fine = [dict(r, tp=r["tp"] + 1, fn=r["fn"] - 1) for r in rows_base]
    agg = {"precision": 0.8, "recall": 0.7, "f1": 0.75, "mean_iou": 0.75}
    return {"baseline": dict(agg, per_image=rows_base),
            "finetuned": dict(agg, f1=0.85, per_image=rows_fine),
            "improvement": 0.1}


def test_test_metrics_reach_csv_and_per_source_summary(tmp_path):
    run = tr.TrainingRun(tmp_path / "run_e")
    run.update(data={"sources": {"repair_a": "vol1 (uint8)", "repair_b": "vol2 (uint16)"}})
    run.record_test_metrics(_comparison())
    with open(run.metrics_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert {r["model"] for r in rows} == {"baseline", "finetuned"}
    assert rows[0]["crop"] == "repair_a" and rows[0]["source"] == "vol1 (uint8)"
    metrics = _read_json(run)["test_metrics"]
    assert "per_image" not in metrics["baseline"]
    assert metrics["per_source"]["vol1 (uint8)"]["finetuned_f1"] == pytest.approx(
        2 * 9 / (2 * 9 + 1 + 1))


def test_evaluate_reports_per_image_rows():
    gt = np.zeros((32, 32), np.uint16)
    gt[2:10, 2:10] = 1
    gt[20:28, 20:28] = 2

    class _Model:
        def eval(self, img, **kwargs):
            return gt.copy(), None, None

    out = tu._evaluate_model_on_images(_Model(), [np.zeros((32, 32), np.float32)], [gt],
                                       names=["slice_z00.tif"])
    assert out["f1"] == 1.0
    assert out["per_image"] == [{"image": "slice_z00.tif", "n_gt": 2, "n_pred": 2, "tp": 2,
                                 "fp": 0, "fn": 0, "mean_iou": 1.0}]


def test_describe_training_data_lists_split(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    crops, train, test = tmp_path / "crops", tmp_path / "train", tmp_path / "test"
    for d in (crops, train, test):
        d.mkdir()
    for name, d, zs in (("repair_a", train, (0, 2)), ("repair_b", test, (1,))):
        for z in zs:
            tifffile.imwrite(d / f"{name}_z{z:02d}.tif", np.zeros((8, 8), np.float32))
            tifffile.imwrite(d / f"{name}_z{z:02d}_masks.tif", np.ones((8, 8), np.uint16))
    # the repair widget's sidecar already names the dtype: it must not be doubled
    (crops / "repair_b_meta.json").write_text(json.dumps({"source": "vol.ims (uint8)"}))
    tifffile.imwrite(crops / "repair_b_img.tif", np.zeros((2, 8, 8), np.uint8))
    tifffile.imwrite(crops / "repair_a_img.tif", np.zeros((2, 8, 8), np.uint16))
    data = tr.describe_training_data(crops, train, test)
    assert data["train_crops"] == {"repair_a": 2}
    assert data["test_crops"] == {"repair_b": 1}
    assert data["sources"]["repair_b"] == "vol.ims (uint8)"
    assert data["sources"]["repair_a"] == "a (uint16)"   # no sidecar: commit-date proxy
    assert data["n_train_slices"] == 2 and data["n_test_slices"] == 1


def test_run_table_lists_runs(tmp_path):
    run = tr.TrainingRun(tmp_path / "nuclei_finetuned_20261008_1512")
    run.update(status="completed", config={"base_model": "cpsam", "n_epochs": 100,
                                           "nimg_per_epoch": 100},
               data={"n_train_slices": 570, "n_test_slices": 136})
    run.record_test_metrics(_comparison())
    table = tr.format_run_table(tmp_path)
    assert "nuclei_finetuned_20261008_1512" in table
    assert "570/136" in table and "+0.100" in table
    assert tr.latest_run(tmp_path) == run.dir
