"""
tests/test_crop_training_survey.py
Repair-crop training preparation: crops from sources on different intensity
scales are reported, prepared slices share one format (float32), and the
repair widget's provenance sidecar groups crops by source.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import crop_training as ct  # noqa: E402


def _crop(tmp: Path, name: str, scale: float, dtype, source: str | None = None,
          offset_masks: bool = False) -> None:
    rng = np.random.default_rng(0)
    img = rng.random((6, 64, 64)) * 0.05 * scale
    masks = np.zeros((6, 64, 64), np.uint16)
    for k, (y, x) in enumerate([(12, 12), (12, 40), (40, 12), (40, 40), (26, 26)], 1):
        img[:, y - 5:y + 5, x - 5:x + 5] += scale
        dy = 20 if offset_masks else 0
        masks[:, (y - 5 + dy) % 64:(y + 5 + dy) % 64 or 64, x - 5:x + 5] = k
    tifffile.imwrite(tmp / f"{name}_img.tif", img.astype(dtype))
    tifffile.imwrite(tmp / f"{name}_masks.tif", masks)
    if source:
        (tmp / f"{name}_meta.json").write_text(json.dumps({"source": source}))


def test_survey_groups_and_flags(tmp_path, capsys):
    _crop(tmp_path, "repair_20260101_1_a", 10.0, np.uint8)
    _crop(tmp_path, "repair_20260101_2_b", 12.0, np.uint8)
    _crop(tmp_path, "repair_20260801_3_c", 0.6, np.float32, source="deconv.h5")
    _crop(tmp_path, "repair_20260801_4_d", 60.0, np.float32, offset_masks=True)
    rows = ct.survey_repair_crops(tmp_path)
    assert {r["source"] for r in rows} == {"20260101 (uint8)", "deconv.h5 (float32)",
                                           "20260801 (float32)"}
    assert ct.report_crop_survey(rows) is True           # 100x apart
    out = capsys.readouterr().out
    assert "per-source" in out
    assert "CHECK repair_20260801_4_d" in out
    assert "CHECK repair_20260101" not in out


def test_same_scale_is_not_mixed(tmp_path):
    _crop(tmp_path, "repair_20260101_1_a", 10.0, np.uint8)
    _crop(tmp_path, "repair_20260102_2_b", 14.0, np.uint16)
    assert ct.report_crop_survey(ct.survey_repair_crops(tmp_path)) is False


def test_plan_crop_slices():
    counts = np.array([6, 6, 2, 6, 6, 6, 6])            # centre z=3
    assert ct.plan_crop_slices(counts, 2, 5) == [
        'spacing', 'use', 'spacing', 'use', 'spacing', 'use', 'spacing']
    assert ct.plan_crop_slices(counts, 1, 5)[2] == 'few masks'
    # augmentation uses the planes in between deformed, under the same mask rule
    assert ct.plan_crop_slices(counts, 2, 5, augment=True) == [
        'elastic', 'use', 'spacing', 'use', 'elastic', 'use', 'elastic']
    assert 'elastic' not in ct.plan_crop_slices(counts, 1, 5, augment=True)
    # labels under 16 px do not count
    masks = np.zeros((1, 32, 32), np.uint16)
    masks[0, :5, :5] = 1
    masks[0, 10:12, 10:12] = 2
    assert ct.valid_mask_counts(masks).tolist() == [1]


def test_excluded_crops_stay_out(tmp_path):
    crops = tmp_path / "crops"
    crops.mkdir()
    for i in range(6):
        _crop(crops, f"repair_2026010{i}_{i}_x", 20.0, np.uint8)
    ct.save_excluded_crops(crops, {"repair_20260100_0_x": "bad", "repair_20260101_1_x": "bad"})
    assert set(ct.load_excluded_crops(crops)) == {"repair_20260100_0_x", "repair_20260101_1_x"}
    train, test, *_ = ct.prepare_repair_crops_for_training(crops, tmp_path / "out",
                                                           min_masks_per_slice=2)
    used = {p.name.split("_z")[0] for d in (train, test) for p in d.glob("*.tif")}
    assert used == {f"repair_2026010{i}_{i}_x" for i in range(2, 6)}
    # an explicit set overrides the saved list
    train, test, *_ = ct.prepare_repair_crops_for_training(crops, tmp_path / "out",
                                                           min_masks_per_slice=2,
                                                           exclude=set())
    assert len({p.name.split("_z")[0] for d in (train, test) for p in d.glob("*.tif")}) == 6


def test_elastic_augments_the_planes_in_between(tmp_path):
    crops = tmp_path / "crops"
    crops.mkdir()
    for i, dt in enumerate((np.uint8, np.uint16, np.float32, np.uint8, np.uint16)):
        _crop(crops, f"repair_2026010{i}_{i}_x", 20.0, dt)
    train, test, n_train, n_test = ct.prepare_repair_crops_for_training(
        crops, tmp_path / "out", min_masks_per_slice=2, min_z_spacing=2,
        elastic_augment=True)

    def planes(folder: Path, elastic: bool) -> set:
        return {p.name.split("_z")[1][:2] for p in folder.glob("*_masks.tif")
                if p.name.endswith("_elastic_masks.tif") == elastic}

    # 6 planes, centre 3: 1, 3, 5 as they are; 0, 2, 4 deformed, training only
    assert planes(train, False) == planes(test, False) == {"01", "03", "05"}
    assert planes(train, True) == {"00", "02", "04"}
    assert not planes(test, True)
    assert n_train == len(list(train.glob("*_masks.tif")))


def _tissue(path: Path, level: float) -> None:
    """Add a tissue band (above the tissue threshold) to a saved crop."""
    img = tifffile.imread(path)
    img[:, 48:, :] = np.maximum(img[:, 48:, :], level).astype(img.dtype)
    tifffile.imwrite(path, img)


def test_per_source_ranges(tmp_path):
    # the same structure from two sources 50x apart in brightness
    for name, scale in (("repair_20260101_1_a", 100.0), ("repair_20260101_2_b", 100.0),
                        ("repair_20260801_3_c", 5000.0)):
        _crop(tmp_path, name, scale, np.uint16)
        _tissue(tmp_path / f"{name}_img.tif", 0.3 * scale)
    # a crop whose volume range the repair widget recorded
    _crop(tmp_path, "repair_20260901_4_d", 100.0, np.uint16)
    (tmp_path / "repair_20260901_4_d_meta.json").write_text(
        json.dumps({"source": "vol.ims", "volume_lowhigh": [5.0, 400.0]}))
    rows = ct.survey_repair_crops(tmp_path)
    ranges = ct.crop_norm_ranges(rows, tmp_path)
    assert ranges["repair_20260901_4_d"] == {"lowhigh": (5.0, 400.0), "how": "volume",
                                             "source": "vol.ims (uint16)"}
    a, b = ranges["repair_20260101_1_a"], ranges["repair_20260101_2_b"]
    assert a == b and a["how"] == "pooled crops"       # pooled per time point
    # after normalization both sources put nuclei on the same scale
    nuc = []
    for name in ("repair_20260101_1_a", "repair_20260801_3_c"):
        img = tifffile.imread(tmp_path / f"{name}_img.tif")
        m = tifffile.imread(tmp_path / f"{name}_masks.tif")
        nuc.append(np.median(ct.normalize_to_range(img, ranges[name]["lowhigh"])[m > 0]))
    assert 0.8 < nuc[0] / nuc[1] < 1.25 and nuc[0] > 0.5


def test_prepare_per_source_writes_normalized(tmp_path):
    crops = tmp_path / "crops"
    crops.mkdir()
    for i, scale in enumerate((10.0, 10.0, 400.0, 400.0, 10.0)):
        _crop(crops, f"repair_2026010{i % 2}_{i}_x", scale, np.uint16)
    train, test, *_ = ct.prepare_repair_crops_for_training(
        crops, tmp_path / "out", min_masks_per_slice=2, per_source_norm=True)
    maxima = [tifffile.imread(p).max() for d in (train, test) for p in d.glob("*.tif")
              if not p.name.endswith("_masks.tif")]
    assert maxima and max(maxima) < 3.0                # normalized, not raw 400


def test_norm_sidecar_roundtrip(tmp_path):
    import normalization as nz

    model = tmp_path / "m"
    model.write_bytes(b"")
    (tmp_path / "m_norm.json").write_text(json.dumps(nz.PER_VOLUME_TISSUE))
    side = nz.load_norm_sidecar(str(model))
    assert side["method"] == "tissue" and side["percentiles"] == [1.0, 99.0]
    vol = np.zeros((4, 40, 40), np.uint16)
    vol[:, 10:30, 10:30] = np.arange(400).reshape(20, 20) + 10
    lo, hi = nz.tissue_range(vol)
    assert 10 <= lo < 20 and 400 < hi <= 409
    (tmp_path / "m_norm.json").write_text(json.dumps({"lowhigh": [1, 60]}))
    assert nz.load_norm_sidecar(str(model)) == {"lowhigh": [1.0, 60.0]}


def test_prepared_slices_are_float32(tmp_path):
    crops = tmp_path / "crops"
    crops.mkdir()
    for i, dt in enumerate((np.uint8, np.uint16, np.float32, np.uint8, np.uint16)):
        _crop(crops, f"repair_2026010{i}_{i}_x", 20.0, dt)
    train, test, n_train, n_test = ct.prepare_repair_crops_for_training(
        crops, tmp_path / "out", min_masks_per_slice=2)
    assert n_train and n_test
    for d in (train, test):
        for p in d.glob("*.tif"):
            if not p.name.endswith("_masks.tif"):
                assert tifffile.imread(p).dtype == np.float32
