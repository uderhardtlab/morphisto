"""
tests/test_ipad_batches.py
iPad repair through a Drive folder: the workstation exports crop windows with
their provenance (src/ipad_batches.py), the app's repair session
(ipad_repair/py/repair_core.py) edits and commits them in the training format,
and the workstation imports the commits into the training crops.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ipad_repair" / "py"))

import crop_training as ct  # noqa: E402
import ipad_batches as ib  # noqa: E402
import repair_core as rc  # noqa: E402

PROVENANCE = {"source": "vol.ims (uint16)", "source_path": "D:/data/vol.ims",
              "source_range": (3.0, 60.0)}


@pytest.fixture
def volume():
    """12 x 400 x 400 volume: two touching nuclei (1, 2) and a far one (3)."""
    rng = np.random.default_rng(0)
    img = rng.integers(0, 5, (12, 400, 400)).astype(np.uint16)
    labels = np.zeros(img.shape, np.uint16)
    for k, (z0, z1, y, x) in enumerate([(2, 8, 200, 190), (3, 9, 200, 210),
                                        (5, 10, 60, 330)], 1):
        img[z0:z1, y - 10:y + 10, x - 10:x + 10] += 300
        labels[z0:z1, y - 10:y + 10, x - 10:x + 10] = k
    return img, labels


@pytest.fixture
def batch(tmp_path, volume):
    img, labels = volume
    folder = ib.export_batch(img, labels, [1, 3], PROVENANCE, (0.3, 0.116, 0.116),
                             exchange_dir=tmp_path / "exchange")
    return folder, json.loads((folder / ib.BATCH_FILE).read_text())


def _session(folder, info, i=0):
    w = info["crops"][i]
    return rc.Session(folder / "crops" / f"{w['name']}_img.tif",
                      folder / "crops" / f"{w['name']}_masks.tif", w, info)


def test_export_cuts_the_windows_the_repair_widget_would(batch, volume):
    folder, info = batch
    img, labels = volume
    assert [w["primary_label"] for w in info["crops"]] == [1, 3]
    w = info["crops"][0]
    assert w["connected_labels"] == [2]                     # touching mask sets the Z range
    z0, z1, y0, y1, x0, x1 = w["window_zyx"]
    assert (z0, z1, y1 - y0, x1 - x0) == (2, 9, 224, 224)
    crop = tifffile.imread(folder / "crops" / f"{w['name']}_img.tif")
    np.testing.assert_array_equal(crop, img[z0:z1, y0:y1, x0:x1])
    assert info["source_range"] == [3.0, 60.0] and info["voxel_um"] == [0.3, 0.116, 0.116]
    assert (folder / "repaired").is_dir() and (folder / "status").is_dir()


def test_missing_masks_are_an_error(tmp_path, volume):
    img, labels = volume
    with pytest.raises(ValueError):
        ib.export_batch(img, labels, [99], PROVENANCE, (1, 1, 1), exchange_dir=tmp_path)


def test_session_reads_planes_and_labels(batch):
    folder, info = batch
    s = _session(folder, info)
    meta = json.loads(s.info())
    assert meta["shape"] == [7, 224, 224] and meta["display"] == [3.0, 60.0]
    assert meta["primary"] == 1 and meta["n_labels"] == 2
    assert s.label_plane(2).dtype == np.int32 and s.label_plane(2).size == 224 * 224
    assert s.image_plane(2).dtype == np.float32


def test_paint_then_undo(batch):
    folder, info = batch
    s = _session(folder, info)
    plane = s.label_plane(4).reshape(224, 224).copy()
    new = s.next_label()
    plane[10:20, 10:20] = new
    out = json.loads(s.set_plane(4, plane.tobytes()))     # bytes, as the app hands over
    assert out["edited"] == [new] and s.label_at(4, 15, 15) == new
    assert s.undo() and s.label_at(4, 15, 15) == 0 and not s.undo()


def test_operations_of_label_repair_run_unchanged(batch):
    folder, info = batch
    s = _session(folder, info)
    z0, _, y0, _, x0, _ = info["crops"][0]["window_zyx"]
    a = [4, 200 - y0, 190 - x0]                              # inside nucleus 1
    b = [4, 200 - y0, 210 - x0]                              # inside nucleus 2
    merged = json.loads(s.run("merge3d", [a, b]))
    assert merged["ok"] and s.label_at(*b) == s.label_at(*a)
    assert s.undo() and s.label_at(*b) != s.label_at(*a)
    n_before = len(np.unique(s.labels))
    # drawn across nucleus 1, starting and ending outside it
    cut = json.loads(s.run("cut", json.dumps([[4, 185 - y0, 190 - x0],
                                               [4, 215 - y0, 190 - x0]])))
    assert cut["ok"], cut["msg"]
    assert len(np.unique(s.labels)) == n_before + 1
    left, right = s.label_at(4, 200 - y0, 185 - x0), s.label_at(4, 200 - y0, 195 - x0)
    assert left != right and 0 not in (left, right)
    gone = json.loads(s.run("delete2d", [b]))
    assert gone["ok"] and s.label_at(*b) == 0
    assert json.loads(s.run("merge2d", [a]))["ok"] is False      # wrong number of points


def test_commit_writes_the_training_format_with_provenance(batch, tmp_path):
    folder, info = batch
    s = _session(folder, info)
    z0, _, y0, _, x0, _ = info["crops"][0]["window_zyx"]
    # unedited: the primary's planes (volume 2-7 -> window 0-5)
    assert s.commit_bounds() == [0, 6, 0, 224, 0, 224]
    json.loads(s.run("delete2d", [[3, 200 - y0, 210 - x0]]))    # edit nucleus 2 (window 1-6)
    assert s.commit_bounds() == [0, 7, 0, 224, 0, 224]
    out = json.loads(s.commit(folder / "repaired", device="iPad", now="2026-10-12T15:00:00"))
    assert out["name"] == "repair_20261012_150000_1_2"
    meta = out["meta"]
    assert meta["bounds_zyx"] == [0, 7, 0, 224, 0, 224]
    assert meta["volume_bounds_zyx"] == [z0, z0 + 7, y0, y0 + 224, x0, x0 + 224]
    assert meta["source"] == "vol.ims (uint16)" and meta["volume_lowhigh"] == [3.0, 60.0]
    assert meta["batch"] == info["name"] and meta["host"] == "iPad"
    masks = tifffile.imread(folder / "repaired" / out["files"][1])
    assert masks.shape == (7, 224, 224) and masks.dtype == np.uint16
    rows = ct.survey_repair_crops(folder / "repaired")          # training reads it
    assert rows[0]["source"] == "vol.ims (uint16)" and rows[0]["volume_lowhigh"] == (3.0, 60.0)


def test_painted_then_erased_label_is_not_recorded(batch):
    folder, info = batch
    s = _session(folder, info)
    plane = s.label_plane(4).reshape(224, 224).copy()
    new = s.next_label()
    plane[5:9, 5:9] = new
    s.set_plane(4, plane)
    plane[5:9, 5:9] = 0
    s.set_plane(4, plane)
    out = json.loads(s.commit(folder / "repaired", now="2026-10-12T15:00:00"))
    assert str(new) not in out["name"] and new not in out["meta"]["edited_labels"]


def test_list_and_import_repaired(batch, tmp_path):
    folder, info = batch
    s = _session(folder, info)
    out = json.loads(s.commit(folder / "repaired", now="2026-10-12T15:00:00"))
    (folder / "status" / f"{info['crops'][0]['name']}.json").write_text(
        json.dumps({"state": "done", "crops": [out["name"]]}))
    (folder / "status" / f"{info['crops'][1]['name']}.json").write_text(
        json.dumps({"state": "skipped"}))
    [b] = ib.list_batches(tmp_path / "exchange")
    assert (b["windows"], b["done"], b["skipped"], b["repaired"]) == (2, 1, 1, 1)
    assert info["name"] in ib.format_batches([b])
    target = tmp_path / "training_crops"
    preview = ib.import_repaired(tmp_path / "exchange", target)
    assert preview[info["name"]]["added"] == [out["name"]] and not target.exists()
    ib.import_repaired(tmp_path / "exchange", target, apply=True)
    assert (target / f"{out['name']}_masks.tif").exists()
    again = ib.import_repaired(tmp_path / "exchange", target, apply=True)
    assert again[info["name"]]["added"] == []


def test_export_batch_without_roles_unchanged(batch):
    folder, info = batch
    assert set(info) == {"format", "name", "created", "host", "source", "source_path",
                         "source_range", "dtype", "voxel_um", "crop_size", "crops"}
    for w in info["crops"]:
        assert set(w) == {"name", "primary_label", "connected_labels", "window_zyx",
                          "shape_zyx"}


def test_export_batch_records_roles(tmp_path, volume):
    img, labels = volume
    folder = ib.export_batch(img, labels, [1, 3, 2], PROVENANCE, (0.3, 0.116, 0.116),
                             exchange_dir=tmp_path, roles={1: "fix", 3: "random"})
    info = json.loads((folder / ib.BATCH_FILE).read_text())
    assert info["format"] == ib.FORMAT_VERSION == 1
    assert {w["primary_label"]: w["role"] for w in info["crops"]} == {
        1: "fix", 3: "random", 2: "selected"}


def test_large_label_ids_survive_export(tmp_path, volume):
    img, labels = volume
    big = labels.astype(np.uint32)
    big[big == 1] = 70000
    folder = ib.export_batch(img, big, [70000], PROVENANCE, (1, 1, 1), exchange_dir=tmp_path)
    w = json.loads((folder / ib.BATCH_FILE).read_text())["crops"][0]
    masks = tifffile.imread(folder / "crops" / f"{w['name']}_masks.tif")
    assert masks.dtype == np.uint32 and 70000 in masks


def test_notebook_panels_export_then_import(tmp_path, volume):
    from types import SimpleNamespace

    import label_repair_panel as lrp

    img, labels = volume

    class Widget:                     # what the napari crop widget offers
        selected_labels = [1]
        crop_size = 224
        include_connected = True

        def current_labels(self):
            return labels

    repair = SimpleNamespace(widget=Widget(), image=img, provenance=PROVENANCE,
                             voxel_um=(0.3, 0.116, 0.116))
    exchange = tmp_path / "exchange"
    export = lrp.IpadExportPanel(repair, exchange)
    export._export()
    assert "Exported 1 crops" in export.report.value
    [b] = ib.list_batches(exchange)
    info = json.loads((b["folder"] / ib.BATCH_FILE).read_text())
    _session(b["folder"], info).commit(b["folder"] / "repaired", now="2026-10-12T15:00:00")
    target = tmp_path / "training"
    imp = lrp.IpadImportPanel(target, exchange)
    imp._run(False)
    assert "1 to add" in imp.report.value and not target.exists()
    imp._run(True)
    assert "1 added" in imp.report.value and len(list(target.glob("*_masks.tif"))) == 1


def test_changed_compares_with_the_starting_masks(batch):
    folder, info = batch
    s = _session(folder, info)
    assert not s.changed()
    plane = s.label_plane(4).reshape(224, 224).copy()
    plane[5:9, 5:9] = s.next_label()
    s.set_plane(4, plane)
    assert s.changed()
    s.undo()
    assert not s.changed()                       # undone to the start: nothing to commit


def test_recommit_replaces_the_committed_crop(batch):
    folder, info = batch
    s = _session(folder, info)
    z0, _, y0, _, x0, _ = info["crops"][0]["window_zyx"]
    s.run("delete2d", [[3, 200 - y0, 210 - x0]])
    first = json.loads(s.commit(folder / "repaired", now="2026-10-12T15:00:00"))
    # reopen: the window's masks with the committed planes laid over them
    s2 = _session(folder, info)
    s2.apply_commit(folder / "repaired" / f"{first['name']}_masks.tif",
                    first["meta"]["bounds_zyx"], first["name"])
    assert s2.label_at(3, 200 - y0, 210 - x0) == 0 and not s2.changed()
    s2.run("delete2d", [[4, 200 - y0, 210 - x0]])
    second = json.loads(s2.commit(folder / "repaired", now="2026-10-12T15:05:00"))
    assert second["name"] == first["name"]                     # same crop, files replaced
    assert len(list((folder / "repaired").glob("*_img.tif"))) == 1
    assert second["meta"]["created"] == "2026-10-12T15:00:00"
    assert second["meta"]["updated"] == "2026-10-12T15:05:00"
    b1, b2 = first["meta"]["bounds_zyx"], second["meta"]["bounds_zyx"]
    assert b2[0] <= b1[0] and b2[1] >= b1[1]                   # covers the earlier planes
    masks = tifffile.imread(folder / "repaired" / f"{first['name']}_masks.tif")
    assert masks[4 - b2[0], 200 - y0, 210 - x0] == 0           # the newer repair


def test_after_a_commit_nothing_is_unsaved(batch):
    folder, info = batch
    s = _session(folder, info)
    z0, _, y0, _, x0, _ = info["crops"][0]["window_zyx"]
    s.run("delete2d", [[3, 200 - y0, 210 - x0]])
    first = json.loads(s.commit(folder / "repaired", now="2026-10-12T15:00:00"))
    assert not s.changed()                       # no draft of what was just committed
    s.run("delete2d", [[4, 200 - y0, 210 - x0]])
    again = json.loads(s.commit(folder / "repaired", now="2026-10-12T15:01:00"))
    assert again["name"] == first["name"]


def test_draft_snapshot_restores_edits(batch):
    folder, info = batch
    s = _session(folder, info)
    plane = s.label_plane(4).reshape(224, 224).copy()
    new = s.next_label()
    plane[5:9, 5:9] = new
    s.set_plane(4, plane)
    labels, state = s.snapshot()
    s2 = _session(folder, info)
    s2.restore(labels, state)
    assert s2.label_at(4, 6, 6) == new and s2.changed()
    assert new in json.loads(state)["edited"]
    assert s2.commit_bounds() == s.commit_bounds()


def test_import_updates_a_crop_committed_again(batch, tmp_path):
    folder, info = batch
    z0, _, y0, _, x0, _ = info["crops"][0]["window_zyx"]
    s = _session(folder, info)
    first = json.loads(s.commit(folder / "repaired", now="2026-10-12T15:00:00"))
    target = tmp_path / "training"
    ib.import_repaired(tmp_path / "exchange", target, apply=True)    # imported once
    s.run("delete2d", [[4, 200 - y0, 210 - x0]])
    s.commit(folder / "repaired", now="2026-10-12T15:05:00")         # committed again
    report = ib.import_repaired(tmp_path / "exchange", target, apply=True)[info["name"]]
    assert report["updated"] == [first["name"]] and report["added"] == []
    np.testing.assert_array_equal(
        tifffile.imread(target / f"{first['name']}_masks.tif"),
        tifffile.imread(folder / "repaired" / f"{first['name']}_masks.tif"))
    again = ib.import_repaired(tmp_path / "exchange", target, apply=True)[info["name"]]
    assert again["updated"] == [] and again["present"] == [first["name"]]


def test_earlier_duplicates_are_skipped_and_counted_once(batch, tmp_path):
    """Commits made before re-commits replaced in place carry ``supersedes``."""
    folder, info = batch
    s = _session(folder, info)
    first = json.loads(s.commit(folder / "repaired", now="2026-10-12T15:00:00"))
    target = tmp_path / "training"
    ib.import_repaired(tmp_path / "exchange", target, apply=True)
    newer = "repair_20261012_150500_1"                   # as the earlier app wrote it
    for suffix in ("_img.tif", "_masks.tif"):
        (folder / "repaired" / f"{newer}{suffix}").write_bytes(
            (folder / "repaired" / f"{first['name']}{suffix}").read_bytes())
    meta = dict(first["meta"], supersedes=first["name"])
    (folder / "repaired" / f"{newer}_meta.json").write_text(json.dumps(meta))
    [b] = ib.list_batches(tmp_path / "exchange")
    assert b["repaired"] == 1                            # one crop, not two
    report = ib.import_repaired(tmp_path / "exchange", target, apply=True)[info["name"]]
    assert report["added"] == [newer] and report["superseded"] == [first["name"]]
    assert ct.load_excluded_crops(target)[first["name"]].startswith("replaced by")


def test_import_writes_before_from_the_window(batch, tmp_path):
    import crop_merge as cm

    folder, info = batch
    window = info["crops"][0]["name"]
    s = _session(folder, info)
    _, _, wy0, _, wx0, _ = info["crops"][0]["window_zyx"]
    s.run("delete2d", [[4, 200 - wy0, 210 - wx0]])
    out = json.loads(s.commit(folder / "repaired", now="2026-10-12T15:00:00"))
    meta = json.loads((folder / "repaired" / f"{out['name']}_meta.json").read_text())
    z0, z1, y0, y1, x0, x1 = meta["bounds_zyx"]
    target = tmp_path / "training"
    ib.import_repaired(tmp_path / "exchange", target, apply=True)
    original = tifffile.imread(folder / "crops" / f"{window}_masks.tif")
    before = tifffile.imread(cm.before_path(target, out["name"]))
    np.testing.assert_array_equal(before, original[z0:z1, y0:y1, x0:x1])
    assert not np.array_equal(before, tifffile.imread(target / f"{out['name']}_masks.tif"))
