"""
tests/test_training_overview.py
The model overview page (src/training_overview.py): one row per recorded
model with its settings and test scores, test sets labelled so that only
comparable scores share a letter, augmentation described as it was done, and
model files without a record listed apart.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import training_overview as tov  # noqa: E402
import training_record as tr  # noqa: E402


def _metrics(f1: float, nuclei: int = 100) -> dict:
    tp = int(nuclei * f1)
    return {"precision": f1, "recall": f1, "f1": f1, "mean_iou": 0.8,
            "true_positives": tp, "false_positives": 5, "false_negatives": nuclei - tp}


def _run(runs: Path, name: str, f1: float, test_crops: dict, nuclei: int = 100,
         **extra) -> None:
    record = {
        "name": name, "status": "completed", "started": "2026-10-09T15:16:00",
        "duration_min": 72.0, "model_path": str(runs.parent / "models" / name),
        "slice_params": {"min_masks_per_slice": 5, "min_z_spacing": 2,
                         "test_fraction": 0.2, "elastic_augment": False},
        "data": {"train_crops": {"repair_a": 4}, "test_crops": test_crops,
                 "n_train_slices": 4, "n_test_slices": sum(test_crops.values())},
        "config": {"base_model": "cpsam", "n_epochs": 300, "nimg_per_epoch": 100,
                   "learning_rate": 1e-5, "batch_size": 1, "weight_decay": 0.1,
                   "normalization_mode": "per_source"},
        "test_metrics": {"baseline": _metrics(0.8, nuclei), "finetuned": _metrics(f1, nuclei),
                         "improvement": f1 - 0.8,
                         "per_source": {"<vol>.ims (uint8)": {"baseline_f1": 0.8,
                                                              "finetuned_f1": f1,
                                                              "n_gt": nuclei}}},
        "checkpoints": [{"checkpoint": "0100", "precision": f1, "recall": f1, "f1": f1,
                         "kept": True}],
    }
    for key, value in extra.items():
        record[key] = {**record.get(key, {}), **value} if isinstance(value, dict) else value
    (runs / name).mkdir(parents=True)
    (runs / name / tr.RECORD_FILE).write_text(json.dumps(record), encoding="utf-8")


@pytest.fixture
def runs(tmp_path):
    runs, models = tmp_path / "runs", tmp_path / "models"
    models.mkdir()
    same = {"repair_t1": 3, "repair_t2": 2}
    _run(runs, "nuclei_finetuned_20261009_1516", 0.88, same)
    _run(runs, "nuclei_finetuned_20261009_1632", 0.90, same,
         slice_params={"elastic_augment": True, "elastic_alpha": 30.0})
    _run(runs, "nuclei_finetuned_20261014_2201", 0.86, {"repair_t1": 3, "repair_t3": 4},
         slice_params={"elastic_augment": True, "elastic_alpha": 20.0, "elastic_sigma": 5.0},
         data={"n_elastic_slices": 7, "elastic_planes": "in between"},
         config={"base_model": str(models / "nuclei_finetuned_20260930_2019")})
    (runs / "nuclei_finetuned_20261009_1430").mkdir()
    (runs / "nuclei_finetuned_20261009_1430" / tr.RECORD_FILE).write_text(
        json.dumps({"name": "nuclei_finetuned_20261009_1430", "status": "stopped"}))
    # model files from before run records: one with a sidecar, one deleted (notes left)
    (models / "nuclei_finetuned_20260730_1414").write_bytes(b"\0" * 1_000_000)
    (models / "nuclei_finetuned_20260730_1414_norm.json").write_text(
        json.dumps({"lowhigh": [3.0, 80.0]}))
    (models / "nuclei_finetuned_20260127_1415_notes.txt").write_text("Base model: cpsam\n")
    (models / "nuclei_finetuned_20261009_1516").write_bytes(b"\0" * 1_000_000)
    return runs


def test_test_sets_share_a_letter_only_when_comparable(runs):
    labels = tov.test_set_labels(tov.load_runs(runs))
    assert labels == {"nuclei_finetuned_20261009_1516": "A",
                      "nuclei_finetuned_20261009_1632": "A",
                      "nuclei_finetuned_20261014_2201": "B"}


def test_same_crops_with_other_slices_are_another_test_set(runs):
    _run(runs, "nuclei_finetuned_20261015_0900", 0.9, {"repair_t1": 3, "repair_t2": 2},
         nuclei=250)
    assert tov.test_set_labels(tov.load_runs(runs))["nuclei_finetuned_20261015_0900"] == "C"


def test_overview_lists_every_model_with_its_settings(runs):
    page = tov.write_overview(runs).read_text(encoding="utf-8")
    assert (runs / tov.OVERVIEW_FILE).exists()
    main, legacy = page.split("Models without a run record")
    legacy, unfinished = legacy.split("Runs without a model")
    for name in ("20261009_1516", "20261009_1632", "20261014_2201"):
        assert f"nuclei_finetuned_{name}" in main
    # newest first, the best of the shared set marked, the lone one not
    assert main.index("20261014_2201") < main.index("20261009_1632") < main.index("20261009_1516")
    assert main.count(">best<") == 1
    assert "0.900" in main and "+0.100" in main
    # augmentation as it was done; sigma not recorded before 2026-10-15 was the default
    assert "copies of used planes" in main and "&sigma; 4" in main
    assert "planes in between, 7 slices" in main and "&sigma; 5" in main
    assert "nuclei_finetuned_20260930_2019" in main and "continued fine-tune" in main
    assert "&lt;vol&gt;.ims" in main and "<vol>" not in page
    # model files without a record; the recorded model's file is not repeated there
    assert "nuclei_finetuned_20260730_1414" in legacy and "fixed range [3, 80]" in legacy
    assert "nuclei_finetuned_20260127_1415" in legacy and "model file deleted" in legacy
    assert "nuclei_finetuned_20261009_1516" not in legacy
    assert "nuclei_finetuned_20261009_1430" in unfinished and "stopped" in unfinished


def test_finished_run_rewrites_the_overview(tmp_path):
    with tr.TrainingRun(tmp_path / "nuclei_finetuned_20261015_1000") as run:
        run.update(model_path=str(tmp_path / "m"), config={"base_model": "cpsam"})
    page = (tmp_path / tov.OVERVIEW_FILE).read_text(encoding="utf-8")
    assert "nuclei_finetuned_20261015_1000" in page


def test_describe_training_data_tells_elastic_planes_apart(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    crops, train, test = tmp_path / "crops", tmp_path / "train", tmp_path / "test"
    for d in (crops, train, test):
        d.mkdir()

    def slice_(stem):
        tifffile.imwrite(train / f"{stem}.tif", np.zeros((8, 8), np.float32))
        tifffile.imwrite(train / f"{stem}_masks.tif", np.ones((8, 8), np.uint16))

    for stem in ("repair_a_z01", "repair_a_z00_elastic", "repair_a_z02_elastic"):
        slice_(stem)
    data = tr.describe_training_data(crops, train, test)
    assert data["n_elastic_slices"] == 2 and data["elastic_planes"] == "in between"
    assert data["train_crops"] == {"repair_a": 3}
    slice_("repair_a_z01_elastic")                       # a copy of a used plane
    assert tr.describe_training_data(crops, train, test)["elastic_planes"] == "used planes"
