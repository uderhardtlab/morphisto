"""
tests/test_label_repair_panel.py
Stand-alone label repair (notebooks/morphisto/E+_repair_labels.ipynb): raw image and
segmentation are loaded from files and checked against each other, voxel
sizes come from the files, committed crops record where they came from (file,
position in the volume, machine), and crops are normalized with the range of
the original dataset.
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import label_repair_panel as lrp  # noqa: E402
import normalization as nz  # noqa: E402
import repair_widget as rw  # noqa: E402


def _volume(shape=(6, 40, 40), dtype=np.uint16) -> np.ndarray:
    vol = np.zeros(shape, dtype)
    vol[:, 10:30, 10:30] = 200
    vol[:, 12:16, 12:16] = 900
    return vol


def test_source_names_file_and_dtype(tmp_path):
    assert lrp.repair_source(tmp_path / "LSM_2026-09-21.ims", np.uint8) == \
        "LSM_2026-09-21.ims (uint8)"


def test_voxel_size_from_an_imagej_tiff(tmp_path):
    path = tmp_path / "raw.tif"
    tifffile.imwrite(path, _volume(), imagej=True, resolution=(1 / 0.116, 1 / 0.116),
                     metadata={"spacing": 0.3, "unit": "um", "axes": "ZYX"})
    z, yx = lrp.file_voxel_size(path)
    assert z == pytest.approx(0.3) and yx == pytest.approx(0.116, rel=1e-3)
    tifffile.imwrite(tmp_path / "plain.tif", _volume())
    assert lrp.file_voxel_size(tmp_path / "plain.tif") is None


def test_load_checks_image_against_labels(tmp_path):
    tifffile.imwrite(tmp_path / "raw.tif", _volume())
    labels = (_volume() > 0).astype(np.uint16)
    tifffile.imwrite(tmp_path / "labels.tif", labels)
    image, loaded = lrp.load_repair_data(tmp_path / "raw.tif", tmp_path / "labels.tif")
    assert image.shape == loaded.shape and loaded.max() == 1
    tifffile.imwrite(tmp_path / "small.tif", labels[:, :20])
    with pytest.raises(ValueError, match="shape"):
        lrp.load_repair_data(tmp_path / "raw.tif", tmp_path / "small.tif")
    tifffile.imwrite(tmp_path / "prob.tif", labels.astype(np.float32) * 0.5)
    with pytest.raises(ValueError, match="integer"):
        lrp.load_repair_data(tmp_path / "raw.tif", tmp_path / "prob.tif")


def test_crops_are_normalized_with_the_dataset_range(tmp_path):
    path = tmp_path / "raw.tif"
    vol = _volume()
    tifffile.imwrite(path, vol)
    low_high = lrp.source_range(path, 0, vol)
    assert (tmp_path / f"raw{nz.DATASET_RANGE_SUFFIX}").is_file()   # stored with the original
    assert low_high == tuple(nz.dataset_range(path, 0)["lowhigh"])


def test_provenance_of_data_loaded_from_a_file(tmp_path):
    path = tmp_path / "raw.tif"
    vol = _volume()
    tifffile.imwrite(path, vol)
    p = lrp.repair_provenance(vol, path, channel=0)
    assert p["source"] == "raw.tif (uint16)"
    assert p["source_path"] == str(path.resolve())
    assert p["source_range"] == tuple(nz.dataset_range(path, 0)["lowhigh"])


def test_provenance_of_a_crop_uses_its_originals_range(tmp_path):
    original = tmp_path / "whole.tif"
    vol = _volume()
    vol[:, 30:, :] = 4000                                   # bright tissue outside the crop
    tifffile.imwrite(original, vol)
    crop = vol[:, :30]
    tifffile.imwrite(tmp_path / "crop.tif", crop)
    p = lrp.repair_provenance(crop, tmp_path / "crop.tif", channel=0, original=original)
    assert p["source"] == "crop.tif (uint16)"              # what the crops were cut from
    assert p["source_range"] == tuple(nz.dataset_range(original, 0)["lowhigh"])
    assert p["source_range"][1] == pytest.approx(4000)     # not the crop's own range
    assert not (tmp_path / f"crop{nz.DATASET_RANGE_SUFFIX}").exists()


def test_provenance_reads_the_original_in_its_own_channel(tmp_path):
    from ims_writer import write_ims

    nuclei = _volume()
    nuclei[:, 30:, :] = 4000                                # bright tissue outside the crop
    other = (_volume() // 4).astype(np.uint16)              # a dim marker in channel 0
    original = write_ims(tmp_path / "whole.ims", np.stack([other, nuclei]),
                         voxel_um=(2.0, 0.5, 0.5), channel_names=["CD34", "Hoechst"],
                         build_pyramid=False)
    crop = nuclei[:, :30]                                   # exported alone: channel 0
    tifffile.imwrite(tmp_path / "crop.tif", crop)
    p = lrp.repair_provenance(crop, tmp_path / "crop.tif", channel=0, original=original,
                              original_channel=1)
    assert p["source_range"] == tuple(nz.dataset_range(original, 1)["lowhigh"])
    assert p["source_range"][1] == pytest.approx(4000)
    # without its own channel the original is read in the crop's
    p = lrp.repair_provenance(crop, tmp_path / "crop.tif", channel=0, original=original)
    assert p["source_range"] == tuple(nz.dataset_range(original, 0)["lowhigh"])


def test_committed_crop_records_file_position_and_machine(tmp_path):
    meta_path = tmp_path / "repair_x_meta.json"
    rw._write_crop_meta(meta_path, _volume(), "raw.tif (uint16)", (1, 5, 0, 224, 0, 224),
                        (3.0, 60.0), origin_zyx=(10, 300, 400),
                        source_path=str(tmp_path / "raw.tif"))
    meta = json.loads(meta_path.read_text())
    assert meta["bounds_zyx"] == [1, 5, 0, 224, 0, 224]          # within the repaired crop
    assert meta["volume_bounds_zyx"] == [11, 15, 300, 524, 400, 624]
    assert meta["source_path"] == str(tmp_path / "raw.tif")
    assert meta["host"] == platform.node()


def test_direct_repair_bounds_are_volume_bounds(tmp_path):
    meta_path = tmp_path / "repair_y_meta.json"
    rw._write_crop_meta(meta_path, _volume(), "raw.tif (uint16)", (2, 6, 8, 40, 0, 32))
    meta = json.loads(meta_path.read_text())
    assert meta["volume_bounds_zyx"] == meta["bounds_zyx"] == [2, 6, 8, 40, 0, 32]


def test_crops_summary_counts_this_machines_commits(tmp_path):
    for i, host in enumerate((platform.node(), "workstation", platform.node())):
        name = f"repair_2026101{i}_100000_{i}"
        tifffile.imwrite(tmp_path / f"{name}_img.tif", _volume())
        (tmp_path / f"{name}_meta.json").write_text(json.dumps({"host": host}))
    text = lrp.crops_summary(tmp_path)
    assert "3 crops" in text and "2 committed on this machine" in text


# ------------------------------------------------------------ iPad batches
SAMPLE = "s1"


def _grid_labels(n: int = 24) -> np.ndarray:
    """*n* separate nuclei on a 6-wide grid, ids 1 .. n."""
    labels = np.zeros((8, 260, 260), np.uint16)
    for label in range(1, n + 1):
        y, x = 20 + 40 * ((label - 1) // 6), 20 + 40 * ((label - 1) % 6)
        labels[2:6, y:y + 12, x:x + 12] = label
    return labels


def _repair(tmp_path, labels, name="s1_D.tif", folder="E_nuclear_segmentation"):
    """A RepairPanel stand-in holding *labels* loaded from a workspace file."""
    path = tmp_path / "workspace" / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, labels, photometric="minisblack")

    class Widget:
        selected_labels = [1]
        crop_size = 224
        include_connected = False

        def current_labels(self):
            return labels

    image = np.full(labels.shape, 7, np.uint16)
    provenance = {"source": "vol.ims (uint16)", "source_path": "D:/data/vol.ims",
                  "source_range": (3.0, 60.0)}
    return SimpleNamespace(widget=Widget(), image=image, provenance=provenance,
                           voxel_um=(0.3, 0.116, 0.116), labels_path=path)


def _suspects(repair, sha1=None, n=24):
    import pandas as pd

    import label_suspects as ls
    from label_lineage import labels_sha1

    score = 1.0 - np.arange(n) / 100.0
    table = pd.DataFrame({"label_id": np.arange(1, n + 1), "score": score,
                          "rank": np.arange(1, n + 1), "model": "m"})
    for column in ls.CENTROIDS:
        table[column] = 0.0
    for kind in ls.KINDS:
        table[f"p_{kind}"] = score
    folder = repair.labels_path.parent.parent / "label_ledger"
    ls.write_suspects(table, folder, SAMPLE, repair.labels_path,
                      sha1 or labels_sha1(repair.widget.current_labels()), "m")
    return folder


def _batches(exchange):
    import ipad_batches as ib

    return ib.list_batches(exchange)


def _batch_info(exchange):
    [b] = _batches(exchange)
    return json.loads((b["folder"] / "batch.json").read_text())


def _panel(repair, tmp_path, source, count):
    panel = lrp.IpadExportPanel(repair, tmp_path / "exchange")
    panel.w_fill.value = source
    panel.w_count.value = count
    return panel


def test_fill_from_defaults_to_the_napari_selection(tmp_path):
    repair = _repair(tmp_path, _grid_labels())
    panel = lrp.IpadExportPanel(repair, tmp_path / "exchange")
    assert panel.w_fill.value == "napari selection" and panel.w_count.value == 50
    assert panel.w_count.disabled and panel.w_kind.disabled
    panel._export()
    [window] = _batch_info(tmp_path / "exchange")["crops"]
    assert "role" not in window and window["primary_label"] == 1
    panel.w_fill.value = "top suspects"
    assert not panel.w_count.disabled and not panel.w_kind.disabled


def test_fill_from_suspects_refuses_other_labels(tmp_path):
    repair = _repair(tmp_path, _grid_labels())
    panel = _panel(repair, tmp_path, "top suspects", 5)
    with pytest.raises(ValueError, match="no suspects") as none:
        panel._export()
    assert "s1_D.tif" in str(none.value)
    _suspects(repair, sha1="0" * 40)
    with pytest.raises(ValueError) as error:
        panel._export()
    assert "s1_D.tif" in str(error.value) and "s1_suspects.json" in str(error.value)
    assert not (tmp_path / "exchange").exists()


def test_fill_from_suspects_refuses_labels_edited_since_the_last_export(tmp_path):
    labels = _grid_labels()
    repair = _repair(tmp_path, labels)
    _suspects(repair)
    panel = _panel(repair, tmp_path, "top suspects", 3)
    panel._export()                                  # the scored labels: exported
    labels[labels == 2] = 0                          # edited in napari, in place
    with pytest.raises(ValueError) as error:
        panel._export()
    assert "s1_D.tif" in str(error.value) and "s1_suspects.json" in str(error.value)
    assert len(_batches(tmp_path / "exchange")) == 1


def test_kind_options_mirror_the_ranker_kinds():
    import label_suspects as ls

    assert lrp.SUSPECT_KINDS == ls.KINDS


def test_export_panel_does_not_import_the_ranker(tmp_path):
    """Rule 4: the default path (napari selection) needs no ranker code."""
    import subprocess

    src = Path(__file__).resolve().parents[1] / "src"
    code = ("import sys; from pathlib import Path; from types import SimpleNamespace; "
            f"sys.path.insert(0, {str(src)!r}); import label_repair_panel as lrp; "
            "panel = lrp.IpadExportPanel(SimpleNamespace(widget=None), Path('x')); "
            "assert panel.w_fill.value == 'napari selection'; "
            "ranker = ('label_suspects', 'sklearn'); "
            "print(sorted(m for m in ranker if m in sys.modules))")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          cwd=str(tmp_path), timeout=300)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines()[-1] == "[]"


def test_fill_from_suspects_counts_and_random_share(tmp_path):
    repair = _repair(tmp_path, _grid_labels())
    _suspects(repair)
    panel = _panel(repair, tmp_path, "top suspects", 12)
    panel._export()
    info = _batch_info(tmp_path / "exchange")
    roles = [w["role"] for w in info["crops"]]
    assert len(roles) == 12 and roles.count("random") == 1 and roles[9] == "random"
    assert [w["primary_label"] for w in info["crops"][:9]] == list(range(1, 10))
    assert "Exported 12 crops" in panel.report.value


def test_fill_from_suspects_by_kind(tmp_path):
    repair = _repair(tmp_path, _grid_labels())
    _suspects(repair)
    panel = _panel(repair, tmp_path, "top suspects", 4)
    panel.w_kind.value = "merge"
    panel._export()
    info = _batch_info(tmp_path / "exchange")
    assert [w["role"] for w in info["crops"]] == ["suspect"] * 4


def _ledger_for(repair, e_edit=None, id_floor=30):
    """Chain E-auto (the loaded file) -> F: 3 grown, 5 deleted by hand, 7
    masked out in bulk, 30 added; *e_edit* may change F further."""
    import label_ledger as lg
    import label_lineage as ll

    root = repair.widget.current_labels()
    e = root.astype(np.int32)
    e[e == 5] = 0
    e[e == 7] = 0
    e[2:6, 14:38, 14:38][e[2:6, 14:38, 14:38] == 0] = 3
    e[2:6, 240:250, 240:250] = 30
    if e_edit is not None:
        e_edit(e)
    folder = repair.labels_path.parent.parent
    e_path = folder / "F_nuclear_classification" / "s1_F.tif"
    e_path.parent.mkdir(parents=True)
    tifffile.imwrite(e_path, e, photometric="minisblack")
    ll.write(e_path, "F", repair.labels_path, id_floor=id_floor,
             removed={"tissue_mask": [7]}, sample=SAMPLE)
    chain = ll.Chain(SAMPLE, [ll.ChainFile(repair.labels_path, "E-auto"),
                              ll.ChainFile(e_path, "F")])
    ledger = lg.build(chain)
    ledger.save(folder / "label_ledger")
    return ledger


@pytest.mark.filterwarnings("ignore:np.find_common_type:DeprecationWarning")
def test_fill_from_fixes_cuts_best_known(tmp_path):
    repair = _repair(tmp_path, _grid_labels())
    ledger = _ledger_for(repair)
    fixed = ledger.fixed_ids().tolist()
    assert fixed == [3, 30]
    panel = _panel(repair, tmp_path, "ledger fixes", 50)
    panel._export()
    exchange = tmp_path / "exchange"
    info = _batch_info(exchange)
    assert [w["primary_label"] for w in info["crops"]] == fixed
    assert [w["role"] for w in info["crops"]] == ["fix", "fix"]
    [b] = _batches(exchange)
    name = info["crops"][0]["name"]
    masks = tifffile.imread(b["folder"] / "crops" / f"{name}_masks.tif")
    assert 7 in masks and 5 not in masks      # bulk-removed painted back, review-deleted not


@pytest.mark.filterwarnings("ignore:np.find_common_type:DeprecationWarning")
def test_fill_from_fixes_adds_every_tenth_random(tmp_path):
    repair = _repair(tmp_path, _grid_labels())

    def halve(e):                             # 17 more labels reshaped by hand
        for label in range(8, 25):
            mask = e == label
            x = np.nonzero(mask)[2].min() + 6
            mask[:, :, :x] = False
            e[mask] = 0

    ledger = _ledger_for(repair, halve)
    fixed = ledger.fixed_ids().tolist()
    assert len(fixed) == 19
    panel = _panel(repair, tmp_path, "ledger fixes", 19)
    panel._export()
    info = _batch_info(tmp_path / "exchange")
    roles = [w["role"] for w in info["crops"]]
    assert roles.count("fix") == 19 and roles.count("random") == 2
    assert roles[9] == "random" and roles[19] == "random"
    randoms = [w["primary_label"] for w in info["crops"] if w["role"] == "random"]
    assert not set(randoms) & set(fixed)


def test_fill_from_fixes_refuses_without_a_ledger(tmp_path):
    repair = _repair(tmp_path, _grid_labels())
    panel = _panel(repair, tmp_path, "ledger fixes", 5)
    with pytest.raises(ValueError, match="no ledger") as error:
        panel._export()
    assert "s1_D.tif" in str(error.value)


# ------------------------------------------------------------ run record
def test_repair_panel_fills_in_the_files_of_the_last_load(tmp_path, monkeypatch):
    import morphisto_widgets as mw

    monkeypatch.setattr(mw, "_DEFAULTS_DIR", tmp_path)      # no saved defaults
    tifffile.imwrite(tmp_path / "raw.tif", _volume())
    tifffile.imwrite(tmp_path / "labels.tif", (_volume() > 0).astype(np.uint16))
    (tmp_path / f"{lrp.NOTEBOOK}_inputs.json").write_text(json.dumps(
        {"image": str(tmp_path / "raw.tif"), "channel": 2,
         "labels": str(tmp_path / "labels.tif")}))
    panel = lrp.RepairPanel(tmp_path / "crops")
    assert panel.w_image.value == str(tmp_path / "raw.tif")
    assert panel.w_labels.value == str(tmp_path / "labels.tif")
    assert panel.w_channel.value == 2


def _run_record(tmp_path, monkeypatch):
    import builtins

    import morphisto_audit

    monkeypatch.setattr(morphisto_audit, "_CURRENT_AUDIT", None)
    monkeypatch.setattr(builtins, "MORPHISTO_AUDIT", None, raising=False)
    return morphisto_audit.Audit.create(lrp.NOTEBOOK, tmp_path / "data" / lrp.NOTEBOOK)


def test_merge_is_recorded(tmp_path, monkeypatch):
    audit = _run_record(tmp_path, monkeypatch)
    other = tmp_path / "other"
    other.mkdir()
    tifffile.imwrite(other / "repair_1_img.tif", _volume())
    tifffile.imwrite(other / "repair_1_masks.tif", (_volume() > 0).astype(np.uint16))
    panel = lrp.MergePanel(tmp_path / "crops")
    panel.w_source.value = str(other)
    panel._run(False)                                       # a preview changes nothing
    assert not [e for e in audit.events if e["event"] == "merge crops"]
    panel._run(True)
    [event] = [e for e in audit.events if e["event"] == "merge crops"]
    assert event["report"]["added"] == ["repair_1"] and "Merged" in event["text"]


def test_ipad_export_is_recorded(tmp_path, monkeypatch):
    audit = _run_record(tmp_path, monkeypatch)
    repair = _repair(tmp_path, _grid_labels())
    lrp.IpadExportPanel(repair, tmp_path / "exchange")._export()
    [event] = [e for e in audit.events if e["event"] == "ipad export"]
    assert event["crops"] == 1 and event["fill_from"] == "napari selection"


def test_committed_crop_is_recorded(tmp_path, monkeypatch):
    audit = _run_record(tmp_path, monkeypatch)
    rw._record_commit("repair_x", tmp_path / "crops", (4, 224, 224), 7, "D:/data/vol.ims")
    [event] = [e for e in audit.events if e["event"] == "repair crop"]
    assert event["name"] == "repair_x" and event["cells"] == 7
    assert event["shape"] == [4, 224, 224] and event["source_path"] == "D:/data/vol.ims"



# ------------------------------- review and repair in E+ (2026-12-09)
class _Viewer:
    """napari's ViewerModel (layers and their events, no Qt) with a window
    that keeps its docks by name."""

    def __init__(self):
        from napari.components import ViewerModel

        self.model = ViewerModel()
        self.layers = self.model.layers
        self.window = SimpleNamespace(_dock_widgets={}, add_dock_widget=self._add,
                                      remove_dock_widget=self._remove)

    def add_labels(self, data, **kw):
        return self.model.add_labels(data, **kw)

    def _add(self, widget, name=None, area=None):
        self.window._dock_widgets[name] = widget

    def _remove(self, widget):
        for name, docked in list(self.window._dock_widgets.items()):
            if docked is widget:
                del self.window._dock_widgets[name]


class _Navigator:
    """SuspectNavigator stand-in: keeps its list and selection target."""

    def __init__(self, viewer, labels, suspects, spacing, add=None):
        self.suspects, self.add = suspects, add

    def set_add_to_selection(self, add):
        self.add = add


def _loaded(tmp_path, monkeypatch, flows=False, suspects=False):
    """A RepairPanel after Load, napari and the repair widgets faked:
    returns ``(panel, calls)``; *calls* lists the repair widgets made."""
    import morphisto_io as mio
    import morphisto_widgets as mw
    import napari_utils
    import suspect_navigator

    (tmp_path / "defaults").mkdir(exist_ok=True)
    monkeypatch.setattr(mw, "_DEFAULTS_DIR", tmp_path / "defaults")
    labels = _grid_labels()
    data = tmp_path / "workspace"
    (data / lrp.E_FOLDER).mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(data / "s1.tif", np.full(labels.shape, 7, np.uint16))
    labels_path = data / lrp.E_FOLDER / "s1_segmentation_20261209_101010.tif"
    tifffile.imwrite(labels_path, labels, photometric="minisblack")
    if flows:
        np.savez(data / lrp.E_FOLDER / f"s1{lrp.FLOWS_SUFFIX}", dP=np.zeros(1),
                 cellprob=np.full(labels.shape, 2.0, np.float32), signature="{}")
    if suspects:
        _suspects(SimpleNamespace(labels_path=labels_path,
                                  widget=SimpleNamespace(current_labels=lambda: labels)))
    viewers = []
    monkeypatch.setattr(napari_utils, "init_viewer",
                        lambda **kw: viewers.append(_Viewer()))
    monkeypatch.setattr(napari_utils, "get_viewer", lambda: viewers[-1])
    monkeypatch.setattr(napari_utils, "add_image_layer", lambda *a, **kw: None)
    monkeypatch.setattr(napari_utils, "add_labels_layer",
                        lambda data, name, **kw: viewers[-1].add_labels(data, name=name))
    monkeypatch.setattr(suspect_navigator, "SuspectNavigator", _Navigator)
    calls = []
    monkeypatch.setattr(rw, "create_repair_widget",
                        lambda *a, **kw: calls.append(("whole", a, kw)) or SimpleNamespace())
    monkeypatch.setattr(rw, "create_crop_repair_widget",
                        lambda *a, **kw: calls.append(("crops", a, kw))
                        or SimpleNamespace(add_label=lambda label_id: None))
    monkeypatch.setattr(mio, "open_results", lambda notebook, path, inputs=None: (
        data / lrp.NOTEBOOK))
    panel = lrp.RepairPanel(tmp_path / "crops")
    panel.w_image.value, panel.w_labels.value = str(data / "s1.tif"), str(labels_path)
    panel.load()
    return panel, calls


def test_load_opens_napari_and_starts_no_repair(tmp_path, monkeypatch):
    panel, calls = _loaded(tmp_path, monkeypatch)
    assert panel.loaded and "Segmentation" in panel.viewer.layers
    assert calls == [] and panel.widget is None and panel.mode is None
    assert panel.flows_path is None and panel.cellprob() is None


def test_load_finds_the_cellpose_flows_of_e(tmp_path, monkeypatch):
    panel, _ = _loaded(tmp_path, monkeypatch, flows=True)
    assert panel.flows_path.name == f"s1{lrp.FLOWS_SUFFIX}"
    assert panel.cellprob().shape == panel.image.shape


def test_panels_wait_for_the_load_and_follow_each_new_viewer(tmp_path, monkeypatch):
    built = []
    panel, _ = _loaded(tmp_path, monkeypatch)
    waiting = lrp.RepairPanel(tmp_path / "crops")
    lazy = lrp.AfterLoad(waiting, lambda: built.append(waiting.viewer)
                         or SimpleNamespace(panel=lrp.widgets.HTML("ready")))
    assert "LOAD" in lazy.box.children[0].value and built == []
    lazy = lrp.AfterLoad(panel, lambda: built.append(panel.viewer)
                         or SimpleNamespace(panel=lrp.widgets.HTML("ready")))
    assert built == [panel.viewer]                          # loaded: made at once
    first = panel.viewer
    panel.load()
    assert built[-1] is panel.viewer is not first           # made again on the new viewer


def test_repair_starts_on_the_picked_layer_crops_by_default(tmp_path, monkeypatch):
    panel, calls = _loaded(tmp_path, monkeypatch)
    start = lrp.RepairStartPanel(panel)
    refined = panel.labels.copy()
    panel.viewer.add_labels(refined, name="Refined (both)")
    assert start.w_layer.value == "Refined (both)"          # the refined version first
    start.start()
    [(kind, args, kw)] = calls
    assert kind == "crops" and panel.mode == lrp.CROPS
    assert kw["labels_layer_name"] == "Refined (both)" and args[2] is not None
    assert kw["output_dir"] == tmp_path / "crops" and kw["source_range"]


def test_whole_image_repair_commits_into_the_crops_folder(tmp_path, monkeypatch):
    panel, calls = _loaded(tmp_path, monkeypatch)
    start = lrp.RepairStartPanel(panel)
    start.w_mode.value = lrp.WHOLE
    start.start()
    [(kind, _, kw)] = calls
    assert kind == "whole" and panel.mode == lrp.WHOLE
    assert kw["labels_layer_name"] == "Segmentation"
    assert kw["training_dir"] == tmp_path / "crops"


def test_a_new_start_replaces_the_repair_dock(tmp_path, monkeypatch):
    panel, _ = _loaded(tmp_path, monkeypatch)
    docks = panel.viewer.window._dock_widgets
    docks["Training Data Generator"] = object()
    lrp.RepairStartPanel(panel).start()
    assert "Training Data Generator" not in docks


def test_checks_list_the_labels_failing_them(tmp_path, monkeypatch):
    import matplotlib

    matplotlib.use("Agg")
    audit = _run_record(tmp_path, monkeypatch)
    panel, _ = _loaded(tmp_path, monkeypatch)
    labels = panel.labels.copy()
    labels[2:6, 200:212, 200:236] = 25                      # a triple-size label
    labels[3, 250, 250] = 26                                # a one-voxel fragment
    panel.viewer.add_labels(labels, name="Refined (both)")
    checks = lrp.ChecksPanel(panel)
    assert checks.w_layer.value == "Refined (both)"
    assert checks.w_small.value < checks.w_large.value
    checks.list()
    table = panel.navigator.suspects.set_index("label_id")
    assert table.loc[25, "p_split"] > 0 and table.loc[26, "p_deleted"] > 0
    assert (table.loc[1:24, "score"] == 0).all()
    assert lrp.SUSPECTS_DOCK in panel.viewer.window._dock_widgets
    [event] = [e for e in audit.events if e["event"] == "label checks"]
    assert event["small"] == 1 and event["large"] == 1


def test_review_list_connects_to_a_crop_repair_started_later(tmp_path, monkeypatch):
    import matplotlib

    matplotlib.use("Agg")
    panel, _ = _loaded(tmp_path, monkeypatch)
    lrp.ChecksPanel(panel).list()
    assert panel.navigator.add is None                      # no crop repair yet
    start = lrp.RepairStartPanel(panel)
    start.start()
    assert panel.navigator.add is panel.widget.add_label
    start.w_mode.value = lrp.WHOLE
    start.start()
    assert panel.navigator.add is None


def test_suspects_scored_earlier_open_at_the_load(tmp_path, monkeypatch):
    panel, _ = _loaded(tmp_path, monkeypatch, suspects=True)
    assert len(panel.navigator.suspects) == 24
    assert lrp.SUSPECTS_DOCK in panel.viewer.window._dock_widgets


def test_ipad_export_needs_the_crop_repair(tmp_path):
    repair = _repair(tmp_path, _grid_labels())
    repair.mode = lrp.WHOLE
    with pytest.raises(RuntimeError, match="Crops"):
        lrp.IpadExportPanel(repair, tmp_path / "exchange")._export()
    repair.widget = None
    with pytest.raises(RuntimeError, match="REPAIR"):
        lrp.IpadExportPanel(repair, tmp_path / "exchange")._export()


def test_export_needs_the_load(tmp_path):
    waiting = SimpleNamespace(loaded=False, after_load=[])
    with pytest.raises(RuntimeError, match="LOAD"):
        lrp.LabelsExport(waiting).plan("")


def test_export_of_any_version_goes_where_f_looks_for_e_labels(tmp_path, monkeypatch):
    import label_lineage

    panel, _ = _loaded(tmp_path, monkeypatch)
    export = lrp.LabelsExport(panel)
    refined = panel.labels.copy()
    panel.viewer.add_labels(refined, name="Refined (both)")
    assert export.w_layer.value == "Refined (both)"
    paths = export.plan("v2")
    assert paths["labels"].parent == tmp_path / "workspace" / lrp.E_FOLDER
    assert paths["labels"].name.startswith("s1_refined-both-v2_")
    export.write(paths)
    assert np.array_equal(tifffile.imread(paths["labels"]), refined)
    assert label_lineage.read(paths["labels"])["stage"] == "E-auto"


def test_export_of_a_repair_saves_the_labels_it_came_from(tmp_path, monkeypatch):
    import label_lineage

    panel, _ = _loaded(tmp_path, monkeypatch)
    repaired = panel.labels.copy()
    repaired[panel.labels == 2] = 0                         # one nucleus deleted
    panel.viewer.add_labels(repaired, name="Repaired Segmentation",
                            metadata={"repaired_from": "Segmentation"})
    export = lrp.LabelsExport(panel)
    assert export.w_layer.value == "Repaired Segmentation"
    paths = export.plan("")
    assert paths["labels"].name.startswith("s1_repaired_")
    extra = export.write(paths)
    assert np.array_equal(tifffile.imread(paths["labels"]), repaired)
    assert paths["centroids"].is_file()
    assert label_lineage.read(paths["labels"])["stage"] == "E-repair"
    assert np.array_equal(tifffile.imread(extra["ledger root"]), panel.labels)


def test_delete_crops_asks_first_and_is_recorded(tmp_path, monkeypatch):
    audit = _run_record(tmp_path, monkeypatch)
    crops = tmp_path / "crops"
    crops.mkdir()
    for name in ("repair_1", "repair_2"):
        tifffile.imwrite(crops / f"{name}_img.tif", _volume())
        tifffile.imwrite(crops / f"{name}_masks.tif", (_volume() > 0).astype(np.uint16))
    panel = lrp.DeleteCropsPanel(crops)
    panel._ask()
    assert panel.confirm.layout.display == "flex" and "2" in panel.note.value
    panel._cancel()
    assert len(list(crops.glob("*_img.tif"))) == 2          # cancel deletes nothing
    panel._ask()
    panel._delete()
    assert not list(crops.glob("*.tif"))
    [event] = [e for e in audit.events if e["event"] == "deleted crops"]
    assert event["crops"] == 2
