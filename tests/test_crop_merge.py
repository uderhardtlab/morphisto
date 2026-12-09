"""
tests/test_crop_merge.py
Merging repair crops committed on another machine (src/crop_merge.py): new
crops arrive with their sidecars, crops already present are skipped, a changed
crop under a known name is reported and never overwritten, unticking travels
with the new crops only, and the target's train/test split is left alone.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import crop_merge as cm  # noqa: E402
import crop_training as ct  # noqa: E402


def _crop(folder: Path, name: str, value: int = 10, meta: bool = True) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    img = np.full((4, 16, 16), value, np.uint8)
    masks = np.zeros((4, 16, 16), np.uint16)
    masks[:, 4:10, 4:10] = 1
    tifffile.imwrite(folder / f"{name}_img.tif", img, photometric="minisblack")
    tifffile.imwrite(folder / f"{name}_masks.tif", masks, photometric="minisblack")
    if meta:
        (folder / f"{name}_meta.json").write_text(json.dumps({"source": "vol.ims (uint8)"}))


def _names(folder: Path):
    return sorted(p.name for p in folder.iterdir())


@pytest.fixture
def folders(tmp_path):
    away, main = tmp_path / "laptop", tmp_path / "main"
    _crop(main, "repair_20261001_100000_1")
    _crop(away, "repair_20261001_100000_1")                 # copy of a main crop
    _crop(away, "repair_20261012_090000_7")                 # committed away
    _crop(away, "repair_20261012_091500_8", meta=False)     # older widget: no sidecar
    return away, main


def test_preview_changes_nothing(folders):
    away, main = folders
    before = _names(main)
    report = cm.merge_repair_crops(away, main, apply=False)
    assert report["added"] == ["repair_20261012_090000_7", "repair_20261012_091500_8"]
    assert report["present"] == ["repair_20261001_100000_1"]
    assert _names(main) == before


def test_merge_adds_new_crops_with_their_sidecars(folders):
    away, main = folders
    cm.merge_repair_crops(away, main, apply=True)
    for suffix in ("_img.tif", "_masks.tif", "_meta.json"):
        src = away / f"repair_20261012_090000_7{suffix}"
        assert (main / src.name).read_bytes() == src.read_bytes()
    assert (main / "repair_20261012_091500_8_masks.tif").exists()
    assert not (main / "repair_20261012_091500_8_meta.json").exists()


def test_merging_twice_adds_nothing(folders):
    away, main = folders
    cm.merge_repair_crops(away, main, apply=True)
    again = cm.merge_repair_crops(away, main, apply=True)
    assert again["added"] == [] and len(again["present"]) == 3


def test_changed_crop_is_reported_not_overwritten(folders):
    away, main = folders
    _crop(away, "repair_20261001_100000_1", value=99)        # re-repaired away
    original = (main / "repair_20261001_100000_1_img.tif").read_bytes()
    report = cm.merge_repair_crops(away, main, apply=True)
    assert report["conflict"] == ["repair_20261001_100000_1"]
    assert (main / "repair_20261001_100000_1_img.tif").read_bytes() == original


def test_incomplete_crop_is_skipped(folders):
    away, main = folders
    (away / "repair_20261012_093000_9_img.tif").write_bytes(
        (away / "repair_20261012_090000_7_img.tif").read_bytes())
    report = cm.merge_repair_crops(away, main, apply=True)
    assert report["incomplete"] == ["repair_20261012_093000_9"]
    assert not (main / "repair_20261012_093000_9_img.tif").exists()


def test_unticking_travels_with_new_crops_only_and_the_split_stays(folders):
    away, main = folders
    ct.save_excluded_crops(away, {"repair_20261012_090000_7": "excluded by hand",
                                  "repair_20261001_100000_1": "excluded by hand"})
    (away / "crop_split.json").write_text(json.dumps({"repair_20261012_090000_7": "test"}))
    (main / "crop_split.json").write_text(json.dumps({"repair_20261001_100000_1": "train"}))
    report = cm.merge_repair_crops(away, main, apply=True)
    assert report["excluded"] == ["repair_20261012_090000_7"]
    assert ct.load_excluded_crops(main) == {"repair_20261012_090000_7": "excluded by hand"}
    assert json.loads((main / "crop_split.json").read_text()) == {
        "repair_20261001_100000_1": "train"}


def test_same_folder_is_an_error(folders):
    _, main = folders
    with pytest.raises(ValueError):
        cm.merge_repair_crops(main, main)


def test_report_reads_as_plain_text(folders):
    away, main = folders
    text = cm.format_merge_report(cm.merge_repair_crops(away, main, apply=False), applied=False)
    assert "2 to add" in text and "1 already present" in text and "preview" in text.lower()


def test_merge_carries_before_masks(folders):
    away, main = folders
    before = np.full((4, 16, 16), 3, np.uint16)
    cm.write_before_masks(away, "repair_20261012_090000_7", before)
    report = cm.merge_repair_crops(away, main, apply=True)
    assert report["added"] == ["repair_20261012_090000_7", "repair_20261012_091500_8"]
    np.testing.assert_array_equal(
        tifffile.imread(cm.before_path(main, "repair_20261012_090000_7")), before)
    assert not cm.before_path(main, "repair_20261012_091500_8").exists()
    assert cm.before_path(main, "x") == main / "before_repair" / "x_masks.tif"


def test_delete_crops_takes_every_file_of_a_crop(tmp_path):
    """'Delete all crops' of notebook E: image, masks, sidecar and masks
    before the repair go -- also of a crop whose image is already gone; the
    crop list, the split and the prepared slices stay."""
    crops = tmp_path / "crops"
    _crop(crops, "repair_a")
    _crop(crops, "repair_b")
    cm.write_before_masks(crops, "repair_a", np.zeros((4, 16, 16), np.uint16))
    (crops / "repair_b_img.tif").unlink()                     # half-deleted before
    ct.save_excluded_crops(crops, {"repair_a": "bad"})
    (crops / "crop_split.json").write_text("{}")
    (crops / "cellpose_training").mkdir()
    files = cm.crop_files(crops)
    assert sorted(files) == ["repair_a", "repair_b"]
    assert len(files["repair_a"]) == 4 and len(files["repair_b"]) == 2
    assert cm.delete_crops(crops) == 2
    assert cm.crop_files(crops) == {}
    left = _names(crops)
    assert "crop_split.json" in left and "cellpose_training" in left
    assert not list((crops / cm.BEFORE_DIR).iterdir())

