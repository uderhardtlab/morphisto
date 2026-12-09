"""crop_ledger: before/after pairs of repaired training crops and their rows."""
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402

import crop_ledger as cl  # noqa: E402
import crop_merge  # noqa: E402

SHAPE = (6, 24, 24)


def _before() -> np.ndarray:
    vol = np.zeros(SHAPE, np.int32)
    vol[1:4, 4:9, 4:9] = 1  # interior, unchanged
    vol[1:4, 12:18, 12:18] = 2  # interior, deleted in after
    vol[0:3, 18:23, 2:7] = 3  # touches the Z face, unchanged
    return vol


def _after() -> np.ndarray:
    vol = _before()
    vol[vol == 2] = 0
    return vol


def _write_crop(crops: Path, name: str, meta: dict, before=True) -> None:
    crops.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(crops / f"{name}_img.tif"), np.zeros(SHAPE, np.uint16))
    tifffile.imwrite(str(crops / f"{name}_masks.tif"), _after())
    (crops / f"{name}_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    if before:
        path = crop_merge.before_path(crops, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(str(path), _before())


def _exchange(tmp_path: Path, batch="b1", window="w000", voxel=(2.0, 0.5, 0.5)):
    folder = tmp_path / "ex" / "batches" / batch
    (folder / "crops").mkdir(parents=True)
    (folder / "batch.json").write_text(json.dumps({"voxel_um": list(voxel)}))
    window_before = np.zeros((8, 30, 30), np.int32)
    window_before[2:8, 3:30, 3:30] = np.pad(_before(), ((0, 0), (0, 3), (0, 3)))[
        :, :27, :27
    ]
    tifffile.imwrite(str(folder / "crops" / f"{window}_masks.tif"), window_before)
    return tmp_path / "ex"


def test_before_from_before_repair(tmp_path):
    _write_crop(tmp_path / "c", "a", {"source_path": "S1.ims"})
    pairs = cl.crop_pairs(tmp_path / "c", exchange_dir=tmp_path / "none")
    assert [p.name for p in pairs] == ["a"]
    assert np.array_equal(pairs[0].before, _before())
    assert np.array_equal(pairs[0].after, _after())
    assert pairs[0].sample == "S1.ims"


def test_before_from_exchange_window_bounds(tmp_path):
    ex = _exchange(tmp_path)
    meta = {
        "batch": "b1",
        "window": "w000",
        "bounds_zyx": [2, 8, 3, 27, 3, 27],
        "source": "S2.ims (uint8)",
    }
    _write_crop(tmp_path / "c", "a", meta, before=False)
    pairs, skipped = cl.scan_crops(tmp_path / "c", exchange_dir=ex)
    assert skipped == 0 and len(pairs) == 1
    assert pairs[0].before.shape == pairs[0].after.shape == SHAPE
    assert np.array_equal(pairs[0].before, _before())
    assert pairs[0].sample == "S2.ims (uint8)"


def test_crop_without_before_skipped(tmp_path):
    _write_crop(tmp_path / "c", "a", {"source": "x"}, before=False)
    _write_crop(tmp_path / "c", "b", {"source": "x"})
    pairs, skipped = cl.scan_crops(tmp_path / "c", exchange_dir=tmp_path / "none")
    assert [p.name for p in pairs] == ["b"] and skipped == 1


def test_unreachable_exchange_and_shape_mismatch_skipped(tmp_path):
    meta = {"batch": "b1", "window": "w000", "bounds_zyx": [0, 6, 0, 24, 0, 24]}
    _write_crop(tmp_path / "c", "a", meta, before=False)
    _, skipped = cl.scan_crops(tmp_path / "c", exchange_dir=tmp_path / "none")
    assert skipped == 1
    _write_crop(tmp_path / "d", "m", {"source": "x"})
    tifffile.imwrite(
        str(crop_merge.before_path(tmp_path / "d", "m")), np.zeros((5, 24, 24), np.int32)
    )
    pairs, skipped = cl.scan_crops(tmp_path / "d")
    assert pairs == [] and skipped == 1


def test_unchanged_rows_present(tmp_path):
    _write_crop(tmp_path / "c", "a", {"source": "x"})
    rows = cl.crop_rows(cl.crop_pairs(tmp_path / "c"))
    kinds = dict(zip(rows["before_ids"].map(lambda v: v[0]), rows["kind"]))
    assert kinds == {1: "unchanged", 2: "deleted", 3: "unchanged"}
    unchanged = rows[rows["kind"] == "unchanged"].set_index(
        rows[rows["kind"] == "unchanged"]["before_ids"].map(lambda v: v[0])
    )
    assert unchanged.loc[1, "after_ids"] == [1]
    assert unchanged.loc[1, "before_voxels"] == 3 * 5 * 5
    assert tuple(unchanged.loc[1, "bbox"]) == (1, 4, 4, 9, 4, 9)
    assert unchanged.loc[1, "centre_z"] == 2.0
    assert (rows["stage"] == "E-crop").all() and (rows["crop"] == "a").all()
    assert (rows["sample"] == "x").all()


def test_interior_flag(tmp_path):
    _write_crop(tmp_path / "c", "a", {"source": "x"})
    rows = cl.crop_rows(cl.crop_pairs(tmp_path / "c"))
    flag = {r.before_ids[0]: r.interior for r in rows.itertuples()}
    assert flag == {1: True, 2: True, 3: False}


def test_spacing_sources(tmp_path):
    ex = _exchange(tmp_path, voxel=(2.0, 0.5, 0.5))
    own = {"source": "x", "voxel_um": [1.0, 0.3, 0.3]}
    batch = {"source": "x", "batch": "b1", "window": "w000",
             "bounds_zyx": [2, 8, 3, 27, 3, 27]}
    _write_crop(tmp_path / "c", "own", own)
    _write_crop(tmp_path / "c", "viabatch", batch)
    _write_crop(tmp_path / "c", "none", {"source": "x"})
    by_name = {p.name: p for p in cl.crop_pairs(tmp_path / "c", exchange_dir=ex)}
    assert by_name["own"].spacing == (1.0, 0.3, 0.3)
    assert by_name["viabatch"].spacing == (2.0, 0.5, 0.5)
    assert by_name["none"].spacing is None


def test_write_crops_ledger_roundtrip(tmp_path):
    _write_crop(tmp_path / "c", "a", {"source": "x"})
    rows = cl.crop_rows(cl.crop_pairs(tmp_path / "c"))
    path = cl.write_crops_ledger(rows, tmp_path / "out" / "deep")
    assert path.is_file()
    table = pd.read_csv(path, dtype=str)
    assert len(table) == len(rows)
    assert "1 3" not in set(table["before_ids"])
    assert "1 4 4 9 4 9" in set(table["bbox"])
