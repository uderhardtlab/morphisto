"""
tests/test_crop_split.py
Persistent, leakage-free train/test split of repair crops: overlapping crops
(same nucleus or shared field of view) stay on one side, assignments never
change once made except that a group touching training moves there, and new
groups keep every source's held-out share near the test fraction.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import crop_split as cs  # noqa: E402
import crop_training as ct  # noqa: E402

SIZE = 96


def _field(seed: int, size: int = 3 * SIZE) -> np.ndarray:
    """A random field of nucleus-like blobs, larger than one crop."""
    rng = np.random.default_rng(seed)
    img = rng.random((size, size)).astype(np.float32) * 0.1
    yy, xx = np.mgrid[:size, :size]
    for y, x in rng.integers(0, size, (size * size // 600, 2)):
        img += np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 18.0).astype(np.float32)
    return img


def _write(crops: Path, name: str, view: np.ndarray, source: str | None = None) -> None:
    img = np.stack([view] * 4).astype(np.float32)
    masks = np.zeros(img.shape, np.uint16)
    masks[:, 10:20, 10:20] = 1
    masks[:, 40:50, 40:50] = 2
    tifffile.imwrite(crops / f"{name}_img.tif", img, photometric="minisblack")
    tifffile.imwrite(crops / f"{name}_masks.tif", masks, photometric="minisblack")
    if source:
        (crops / f"{name}_meta.json").write_text(json.dumps({"source": source}))


def test_nucleus_ids_from_name():
    assert cs.nucleus_ids("repair_20260325_110832_12949_9691") == {"12949", "9691"}
    assert cs.nucleus_ids("repair_20261002_085044_2497") == {"2497"}
    assert cs.nucleus_ids("repair_20260101_1_x") == set()


@pytest.mark.parametrize("dy, dx", [(20, -30), (-60, 10), (70, 65)])
def test_crop_overlap_finds_shared_field(dy, dx):
    field = _field(1)
    a = field[100:100 + SIZE, 100:100 + SIZE]
    b = field[100 + dy:100 + dy + SIZE, 100 + dx:100 + dx + SIZE]
    overlap, r_projection, r_planes = cs.crop_overlap(a, b)
    expected = (SIZE - abs(dy)) * (SIZE - abs(dx)) / SIZE ** 2
    assert overlap == pytest.approx(expected, abs=0.02)
    assert r_projection > 0.95 and r_planes > 0.99


def test_crop_overlap_sees_shared_planes_in_offset_z_ranges():
    volume = np.stack([_field(20 + z) for z in range(8)])      # distinct planes
    a = volume[0:5, 100:100 + SIZE, 100:100 + SIZE]
    b = volume[3:8, 130:130 + SIZE, 90:90 + SIZE]               # shares planes 3, 4
    _, r_projection, r_planes = cs.crop_overlap(a, b)
    assert r_planes > 0.99 and r_projection < cs.MIN_CORRELATION


def test_crop_overlap_rejects_unrelated_crops():
    _, r_projection, r_planes = cs.crop_overlap(_field(1)[:SIZE, :SIZE],
                                                _field(2)[:SIZE, :SIZE])
    assert r_projection < 0.5 and r_planes < 0.5


def test_groups_join_same_nucleus_and_shared_view_within_a_source(tmp_path):
    field = _field(3)
    _write(tmp_path, "repair_20260325_100000_11_12", field[:SIZE, :SIZE])
    _write(tmp_path, "repair_20260325_100005_12", _field(4)[:SIZE, :SIZE])      # same nucleus
    _write(tmp_path, "repair_20260325_100010_77", field[30:30 + SIZE, 20:20 + SIZE])  # view
    _write(tmp_path, "repair_20260325_100020_88", _field(5)[:SIZE, :SIZE])      # unrelated
    names = sorted(p.stem[:-4] for p in tmp_path.glob("*_img.tif"))
    sources = {n: "vol (float32)" for n in names}
    sources["repair_20260325_100005_12"] = "other (float32)"   # different source: no link
    groups = cs.group_crops(names, sources, tmp_path)
    as_sets = sorted(sorted(g) for g in groups)
    assert as_sets == [["repair_20260325_100000_11_12", "repair_20260325_100010_77"],
                       ["repair_20260325_100005_12"], ["repair_20260325_100020_88"]]


def _many(tmp_path, n, source="vol (float32)", start=0):
    names = []
    for i in range(start, start + n):
        name = f"repair_20260401_{100000 + i}_{1000 + i}"
        _write(tmp_path, name, _field(100 + i)[:SIZE, :SIZE])
        names.append(name)
    return names, {n_: source for n_ in names}


def test_new_groups_keep_each_source_near_the_test_fraction(tmp_path):
    names, sources = _many(tmp_path, 10)
    split, _ = cs.assign_crop_split(names, sources, tmp_path, test_fraction=0.2)
    assert [split[n] for n in names].count("test") == 2
    assert split[names[4]] == "test" and split[names[9]] == "test"   # 5th and 10th


def test_assignments_persist_when_crops_are_added(tmp_path):
    names, sources = _many(tmp_path, 10)
    first, _ = cs.assign_crop_split(names, sources, tmp_path, test_fraction=0.2)
    more, more_sources = _many(tmp_path, 5, start=10)
    second, _ = cs.assign_crop_split(names + more, {**sources, **more_sources}, tmp_path,
                                     test_fraction=0.5)
    assert {n: second[n] for n in names} == first        # fraction change: new crops only
    assert json.loads((tmp_path / cs.SPLIT_FILE).read_text()) == second


def test_group_touching_training_moves_there(tmp_path):
    field = _field(7)
    _write(tmp_path, "repair_20260325_100000_1", field[:SIZE, :SIZE])
    _write(tmp_path, "repair_20260325_100100_2", field[10:10 + SIZE, 5:5 + SIZE])
    names = ["repair_20260325_100000_1", "repair_20260325_100100_2"]
    sources = {n: "vol (float32)" for n in names}
    cs.save_crop_split(tmp_path, {names[0]: "train", names[1]: "test"})
    split, notes = cs.assign_crop_split(names, sources, tmp_path, test_fraction=0.2)
    assert split == {names[0]: "train", names[1]: "train"}
    assert any(names[1] in note and "train" in note for note in notes)


def test_new_crop_overlapping_a_test_crop_joins_the_test_set(tmp_path):
    field = _field(8)
    _write(tmp_path, "repair_20260325_100000_1", field[:SIZE, :SIZE])
    _write(tmp_path, "repair_20260325_100100_2", field[10:10 + SIZE, 5:5 + SIZE])
    names = ["repair_20260325_100000_1", "repair_20260325_100100_2"]
    cs.save_crop_split(tmp_path, {names[0]: "test"})
    split, _ = cs.assign_crop_split(names, {n: "vol (float32)" for n in names}, tmp_path,
                                    test_fraction=0.2)
    assert split == {names[0]: "test", names[1]: "test"}


def test_at_least_one_test_group_on_a_fresh_start(tmp_path):
    names, sources = _many(tmp_path, 3)          # too few for the fraction rule
    split, _ = cs.assign_crop_split(names, sources, tmp_path, test_fraction=0.2)
    assert [split[n] for n in names] == ["train", "train", "test"]


def test_excluded_crops_keep_their_saved_side(tmp_path):
    names, sources = _many(tmp_path, 4)
    cs.save_crop_split(tmp_path, {names[0]: "test", "repair_gone": "test"})
    cs.assign_crop_split(names[1:], sources, tmp_path, test_fraction=0.2)
    saved = json.loads((tmp_path / cs.SPLIT_FILE).read_text())
    assert saved[names[0]] == "test" and saved["repair_gone"] == "test"


def test_split_counts_reports_saved_sides(tmp_path):
    cs.save_crop_split(tmp_path, {"a": "train", "b": "test", "c": "train"})
    assert cs.split_counts(["a", "b", "d"], tmp_path) == {"train": 1, "test": 1, "new": 1}


def test_prepare_uses_the_persisted_split(tmp_path):
    crops = tmp_path / "crops"
    crops.mkdir()
    names, _ = _many(crops, 6)
    cs.save_crop_split(crops, {names[0]: "test"})
    _, test_dir, _, n_test = ct.prepare_repair_crops_for_training(
        crops, tmp_path / "out", min_masks_per_slice=2)
    test_crops = {p.stem.rsplit("_z", 1)[0] for p in test_dir.glob("*_masks.tif")}
    assert names[0] in test_crops and n_test > 0
    assert json.loads((crops / cs.SPLIT_FILE).read_text())[names[0]] == "test"
