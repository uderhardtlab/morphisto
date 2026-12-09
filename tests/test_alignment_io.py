"""
tests/test_alignment_io.py
Notebook A's reading and writing (src/alignment_io.py) and the voxel size in
the TIFFs of ibex_aligner: the shared settings file (with the file of earlier
versions as fallback), remembered lists of rounds, the question before a run
writes into a folder that holds results, the run's log and record, and the
per-channel export of a stitched IMS.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT / "src"), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ipywidgets as widgets  # noqa: E402
import tifffile  # noqa: E402

import alignment_io as aio  # noqa: E402
import morphisto_io as mio  # noqa: E402
import morphisto_widgets as mw  # noqa: E402
from ims_writer import write_ims  # noqa: E402

VOXEL = (2.0, 0.5, 0.25)          # z, y, x in um


@pytest.fixture
def settings_files(tmp_path, monkeypatch):
    new, legacy = tmp_path / "A_alignment_defaults.json", tmp_path / "old" / "shared.json"
    legacy.parent.mkdir()
    monkeypatch.setattr(aio, "DEFAULTS_PATH", new)
    monkeypatch.setattr(aio, "LEGACY_DEFAULTS", (legacy,))
    return new, legacy


def _calibration(path):
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        num, den = page.tags["XResolution"].value
        return tif.imagej_metadata, den / num          # um per pixel in X


def test_settings_from_the_old_file_saved_to_the_new_one_keeping_the_other_panel(
        settings_files):
    new, legacy = settings_files
    legacy.write_text(json.dumps({"brightness": 60.0, "nuclear_name": "Ch1-T3",
                                  "bspline_shrink": [4, 2, 1], "level": 99}))
    brightness = widgets.FloatSlider(value=70.0, min=50.0, max=99.5)
    shrink = widgets.Dropdown(options=[("Fast", [4, 2]), ("Balanced", [4, 2, 1])], value=[4, 2])
    level = widgets.IntSlider(value=0, min=0, max=5)
    panel = {"brightness": brightness, "bspline_shrink": shrink, "level": level}

    assert aio.apply_defaults(panel) == legacy
    assert brightness.value == 60.0 and shrink.value == [4, 2, 1]
    assert level.value in (0, 5)              # out of range: clipped or kept, never fails
    brightness.value = 65.0
    assert aio.save_defaults(panel) == new
    saved = json.loads(new.read_text())
    assert saved["brightness"] == 65.0 and saved["nuclear_name"] == "Ch1-T3"   # kept
    assert json.loads(legacy.read_text())["brightness"] == 60.0                 # untouched
    assert aio.defaults_source() == new


def test_the_rounds_are_remembered_like_file_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(mw, "_DEFAULTS_DIR", tmp_path)
    rounds = [tmp_path / f"r{i}.ims" for i in (2, 3)]
    for p in rounds:
        p.write_bytes(b"x")
    moving, _ = mw.multi_file_row("Moving:")
    moving.value = "\n".join(map(str, rounds))
    folders = widgets.Select(options=[str(tmp_path)])
    mio.Remembered("A_test", {"moving": aio.PathList(moving),
                              "folders": aio.PathList(folders)}).save()
    rounds[1].unlink()                         # gone since

    moving2, _ = mw.multi_file_row("Moving:")
    folders2 = widgets.Select(options=[])
    assert mio.Remembered("A_test", {"moving": aio.PathList(moving2),
                                     "folders": aio.PathList(folders2)}).fill() == 2
    assert aio.PathList(moving2).value == [str(rounds[0])]
    assert list(folders2.options) == [str(tmp_path)]
    filled, _ = mw.multi_file_row("Moving:", default="mine.ims")
    mio.Remembered("A_test", {"moving": aio.PathList(filled)}).fill()
    assert filled.value == "mine.ims"           # a filled list keeps its paths


def test_a_run_asks_before_it_writes_into_a_folder_with_results(tmp_path):
    out = widgets.Output()
    ask = mio.AskName(out)
    runs = []
    folder = tmp_path / "ibex_aligned"
    assert aio.ask_before_run(folder, runs.append, ask) and runs == [folder]
    folder.mkdir()
    (folder / "round2_ch0_DAPI.tif").write_bytes(b"x")
    assert not aio.ask_before_run(folder, runs.append, ask)
    assert runs == [folder] and ask.box.layout.display == "flex"
    ask.write_new()
    assert runs[-1] == tmp_path / "ibex_aligned_new"
    aio.ask_before_run(folder, runs.append, ask)
    ask.overwrite()
    assert runs[-1] == folder


def test_the_run_log_and_record(tmp_path, monkeypatch):
    recorded = []
    monkeypatch.setattr(mio, "record", lambda event, **data: recorded.append((event, data)))
    folder = tmp_path / "run"
    folder.mkdir()
    old = folder / "old.tif"
    old.write_bytes(b"x")
    import os
    os.utime(old, (1, 1))
    import time
    t0 = time.time()
    with aio.log_to(folder) as log:
        logging.getLogger("ibex_aligner.pipeline").info("round 2 aligned")
        (folder / "round2_ch0_DAPI.tif").write_bytes(b"xy")
    assert "round 2 aligned" in log.read_text(encoding="utf-8")
    assert not any(isinstance(h, logging.FileHandler)
                   for h in logging.getLogger("ibex_aligner").handlers)
    files = aio.record_run("whole volume", folder, {"method": "rigid"}, t0)
    assert set(files) == {"round2_ch0_DAPI.tif", "ibex_alignment.log"}
    event, data = recorded[0]
    assert event == "export" and data["settings"] == {"run": "whole volume", "method": "rigid"}


def test_a_stitched_ims_exported_per_channel_with_the_voxel_size(tmp_path):
    vol = np.random.default_rng(0).random((2, 6, 32, 40)).astype(np.float32)
    ims = tmp_path / "stitched.ims"
    write_ims(ims, vol, voxel_um=VOXEL, channel_names=["DAPI", "CD45/AF488"],
              build_pyramid=False, compression=None)
    info = aio.ims_summary(ims, 0)
    assert info["names"] == ["DAPI", "CD45/AF488"] and info["shape"] == (6, 32, 40)
    assert "2 channels" in aio.ims_summary_html(info)
    with pytest.raises(ValueError):
        aio.channel_paths({}, [0])
    stitched = {**info, "out_dir": tmp_path / "A_alignment"}
    paths = aio.channel_paths(stitched, [1, 0], "v2")
    assert [p.name for p in paths.values()] == ["stitched_ch0_DAPI_v2.tif",
                                                "stitched_ch1_CD45_AF488_v2.tif"]
    assert all(p.parent.name == aio.CHANNELS_DIR for p in paths.values())
    aio.export_channels(ims, paths, 0, compress=True, show_progress=False)
    first = paths["Ch 0: DAPI"]
    data = tifffile.imread(first)
    assert data.shape == (6, 32, 40) and data.dtype == np.uint16 and data.max() == 65535
    meta, x_um = _calibration(first)
    assert meta["spacing"] == pytest.approx(VOXEL[0]) and x_um == pytest.approx(VOXEL[2])


def test_ibex_aligner_tiffs_carry_the_voxel_size(tmp_path):
    from ibex_aligner.pipeline import IBEXAligner, PipelineConfig, imagej_calibration
    from ibex_aligner.tile_pipeline import TileAligner, TileConfig

    assert imagej_calibration(None, {"axes": "ZYX"}) == ((1.0, 1.0), {"axes": "ZYX"})
    vol = np.random.default_rng(1).integers(0, 200, (2, 6, 32, 40)).astype(np.uint16)
    ref, mov = tmp_path / "r1.ims", tmp_path / "r2.ims"
    for p in (ref, mov):
        write_ims(p, vol, voxel_um=VOXEL, channel_names=["DAPI", "CD3"],
                  build_pyramid=False, compression=None)
    aligner = IBEXAligner(ref, [mov], PipelineConfig(output_dir=str(tmp_path / "out"),
                                                     log_to_file=False))
    assert not (tmp_path / "out" / "ibex_alignment.log").exists()
    channel = aligner._save_channel(vol[0].astype(np.float32), 2, 0, "DAPI", 0)
    merged = aligner._save_merged(vol.astype(np.float32), ["DAPI", "CD3"], 2, level=0)
    for path in (channel, merged):
        meta, x_um = _calibration(path)
        assert meta["spacing"] == pytest.approx(VOXEL[0]) and meta["unit"] == "um"
        assert x_um == pytest.approx(VOXEL[2])

    tiles = TileAligner(tmp_path, [tmp_path], TileConfig(output_dir=str(tmp_path / "tiles"),
                                                        pyramid_level=0))
    voxel = tiles._output_voxel_size(ref)
    assert voxel == pytest.approx(VOXEL)
    tiles._save_tile(vol.astype(np.float32), ["DAPI", "CD3"], "Image_01_merged",
                     voxel_size_zyx=voxel)
    meta, x_um = _calibration(tmp_path / "tiles" / "Image_01_merged.tif")
    assert meta["spacing"] == pytest.approx(VOXEL[0]) and meta["Labels"] == ["DAPI", "CD3"]
    assert x_um == pytest.approx(VOXEL[2])
