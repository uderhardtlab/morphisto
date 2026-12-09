"""
micro-sam 2 segmentation of 3D volumes (src/microsam2, notebook
X_microsam2_segmentation).

- volume: an .ims channel is read at any pyramid level and crop, in its native
  dtype, with the voxel size of that level and the physical origin of the
  crop, so that an exported result lies on the original in Imaris; ImageJ
  TIFFs bring their voxel size; bad channels, levels and crops are refused;
- prompts: every positive click starts an object, a negative click corrects
  the object whose positive click is nearest in micrometres; the automatic
  prompt lands inside the largest object; prompted objects are matched to
  the automatic ones by overlap;
- segment: the object table measures volumes and Z extents; the parameters
  are micro-sam's defaults for model and engine; with a GPU, the automatic
  segmentation finds blobs and a click propagates through Z;
- export: labels as ImageJ TIFF and as .ims at the position of the source,
  object tables as CSV;
- widgets: the load panel lists the channels and levels of the file and
  turns its crop sliders into a crop; the segmentation panel offers the
  parameters of the chosen engine.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import tifffile  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from ims_writer import read_geometry  # noqa: E402
from microsam2 import export, prompts, segment, volume  # noqa: E402
from microsam2_synth import (  # noqa: E402
    CHANNEL_COLORS,
    CHANNEL_NAMES,
    ORIGIN_XYZ,
    VOXEL_UM,
    blob_image,
    blob_labels,
    write_imagej_tiff,
    write_synthetic_ims,
)

try:
    import micro_sam  # noqa: F401

    HAS_MICRO_SAM = True
except ImportError:
    HAS_MICRO_SAM = False

try:
    import torch

    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    HAS_CUDA = False

needs_micro_sam = pytest.mark.skipif(not HAS_MICRO_SAM, reason="micro_sam missing")
needs_gpu = pytest.mark.skipif(
    not (HAS_MICRO_SAM and HAS_CUDA), reason="micro_sam with CUDA missing"
)


@pytest.fixture(scope="module")
def ims_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("ims") / "synthetic.ims"
    data = write_synthetic_ims(path)
    return path, data


# ----------------------------------------------------------------------
# volume
# ----------------------------------------------------------------------
def test_file_info_reads_channels_levels_and_voxels(ims_file):
    path, data = ims_file
    info = volume.file_info(path)
    assert info.channel_names == CHANNEL_NAMES
    assert [tuple(c) for c in info.channel_colors] == CHANNEL_COLORS
    assert info.level_shapes[0] == data.shape[1:]
    assert len(info.level_shapes) >= 2
    assert np.allclose(info.level_voxels[0], VOXEL_UM)
    assert info.dtype == np.uint16
    assert info.n_timepoints == 1


def test_a_crop_is_the_block_of_the_file_and_moves_the_origin(ims_file):
    path, data = ims_file
    vol = volume.read_volume(
        path, channel=1, level=0, crop=((2, 10), (30, 130), (40, 90))
    )
    assert vol.data.dtype == np.uint16
    assert np.array_equal(vol.data, data[1, 2:10, 30:130, 40:90])
    assert vol.offset == (2, 30, 40)
    assert vol.channel_name == "Iba1"
    expected_origin = (
        ORIGIN_XYZ[2] + 2 * VOXEL_UM[0],
        ORIGIN_XYZ[1] + 30 * VOXEL_UM[1],
        ORIGIN_XYZ[0] + 40 * VOXEL_UM[2],
    )
    assert np.allclose(vol.origin_um, expected_origin)
    geometry = vol.geometry()
    assert geometry.shape_zyx == (8, 100, 50)
    assert np.allclose(geometry.ext_min, expected_origin[::-1])


def test_a_coarser_level_has_its_own_shape_and_voxel(ims_file):
    path, _ = ims_file
    info = volume.file_info(path)
    vol = volume.read_volume(path, channel=0, level=1)
    assert vol.data.shape == info.level_shapes[1]
    assert np.allclose(vol.voxel_um, info.level_voxels[1])
    assert vol.voxel_um[1] == pytest.approx(2 * VOXEL_UM[1], rel=0.02)
    assert np.allclose(vol.origin_um, ORIGIN_XYZ[::-1])


def test_the_tag_names_channel_level_and_crop(ims_file):
    path, _ = ims_file
    assert volume.read_volume(path, channel=1, level=1).tag == "c1_r1"
    cropped = volume.read_volume(path, channel=0, crop=((0, 4), (0, 64), (8, 72)))
    assert cropped.tag == "c0_r0_z0-4_y0-64_x8-72"


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(channel=2),
        dict(level=9),
        dict(crop=((0, 4), (0, 400), (0, 10))),
        dict(crop=((5, 5), (0, 10), (0, 10))),
    ],
)
def test_bad_channel_level_or_crop_is_refused(ims_file, kwargs):
    path, _ = ims_file
    with pytest.raises(ValueError):
        volume.read_volume(path, **kwargs)


def test_an_imagej_tiff_brings_its_voxel_size(tmp_path):
    data = np.arange(6 * 32 * 40, dtype=np.uint16).reshape(6, 32, 40)
    path = tmp_path / "stack.tif"
    write_imagej_tiff(path, data)
    info = volume.file_info(path)
    assert info.level_shapes == [(6, 32, 40)]
    assert np.allclose(info.level_voxels[0], VOXEL_UM, rtol=1e-4)
    vol = volume.read_volume(path, crop=((1, 5), (0, 32), (10, 30)))
    assert np.array_equal(vol.data, data[1:5, :, 10:30])
    assert np.allclose(vol.voxel_um, VOXEL_UM, rtol=1e-4)


def test_a_centre_crop_keeps_z_and_moves_the_offset(ims_file):
    path, _ = ims_file
    vol = volume.read_volume(path)
    centre = volume.centre_crop(vol, 128)
    assert centre.data.shape == (12, 128, 128)
    assert centre.offset == (0, 128, 96)
    assert np.array_equal(centre.data, vol.data[:, 128:256, 96:224])
    assert volume.centre_crop(vol, 0) is vol


# ----------------------------------------------------------------------
# prompts
# ----------------------------------------------------------------------
def test_each_positive_click_starts_an_object():
    objects = prompts.group_prompts([[3, 10, 10], [5.4, 50, 60]], [])
    assert [o.object_id for o in objects] == [1, 2]
    assert objects[1].frames.tolist() == [5]
    assert objects[1].points_yx.tolist() == [[50, 60]]
    assert objects[1].labels.tolist() == [1]


def test_a_negative_click_corrects_the_nearest_object_in_micrometres():
    # object 1: 12 px away in x = 3 um; object 2: 7 slices away in z = 3.5 um.
    # In voxels object 2 is nearer, in micrometres object 1 is.
    positive = [[0, 10, 10], [7, 10, 22]]
    negative = [[0, 10, 22]]
    objects = prompts.group_prompts(positive, negative, voxel_um=VOXEL_UM)
    assert objects[0].labels.tolist() == [1, 0]
    assert objects[0].frames.tolist() == [0, 0]
    assert objects[1].labels.tolist() == [1]


def test_no_positive_click_is_refused():
    with pytest.raises(ValueError):
        prompts.group_prompts([], [[1, 2, 3]])


def test_the_auto_prompt_lies_inside_the_largest_object():
    labels = blob_labels((16, 64, 64), [(8, 20, 20), (8, 44, 44)], [2.0, 4.0])
    label_id, (z, y, x) = prompts.auto_prompt(labels)
    assert label_id == 2
    assert labels[z, y, x] == 2
    assert z == 8
    assert prompts.auto_prompt(np.zeros((4, 8, 8), np.uint32)) is None


def test_without_clicks_the_largest_automatic_object_is_clicked():
    automatic = blob_labels((16, 64, 64), [(8, 20, 20), (8, 44, 44)], [2.0, 4.0])
    clicked, note = prompts.prompts_from_clicks([[3, 10, 10]], [], VOXEL_UM, automatic)
    assert len(clicked) == 1 and clicked[0].frames.tolist() == [3]
    assert note == ""
    auto, note = prompts.prompts_from_clicks([], [], VOXEL_UM, automatic)
    z, y, x = auto[0].frames[0], *auto[0].points_yx[0].astype(int)
    assert automatic[z, y, x] == 2
    assert "automatic object 2" in note
    with pytest.raises(ValueError):
        prompts.prompts_from_clicks([], [], VOXEL_UM, None)


def test_prompted_objects_are_matched_to_the_automatic_ones():
    automatic = blob_labels((16, 64, 64), [(8, 20, 20), (8, 44, 44)], [2.0, 4.0])
    prompted = np.zeros_like(automatic)
    prompted[automatic == 2] = 1
    prompted[:, :2, :2] = 2  # an object with no automatic partner
    table = prompts.match_objects(prompted, automatic)
    assert table["object"].tolist() == [1, 2]
    assert table.loc[0, "best_label"] == 2
    assert table.loc[0, "iou"] == pytest.approx(1.0)
    assert table.loc[1, "best_label"] == 0
    assert table.loc[1, "iou"] == 0.0


# ----------------------------------------------------------------------
# segment
# ----------------------------------------------------------------------
def test_the_object_table_measures_volume_and_z_extent():
    labels = np.zeros((10, 20, 20), dtype=np.uint32)
    labels[2:6, 5:9, 5:7] = 3  # 4 x 4 x 2 voxels
    labels[0, 0:2, 0:2] = 7  # a single-slice object at the border
    table = segment.object_table(labels, VOXEL_UM)
    assert table["label"].tolist() == [3, 7]
    row = table.set_index("label").loc[3]
    assert row["voxels"] == 32
    assert row["volume_um3"] == pytest.approx(32 * np.prod(VOXEL_UM))
    assert (row["z_first"], row["z_last"], row["z_extent"]) == (2, 5, 4)
    assert not row["touches_border"]
    assert table.set_index("label").loc[7, "touches_border"]
    assert segment.object_table(np.zeros((2, 3, 3), np.uint32), VOXEL_UM).empty


def test_the_summary_names_count_size_and_single_slice_share():
    labels = np.zeros((10, 20, 20), dtype=np.uint32)
    labels[2:6, 5:9, 5:7] = 1
    labels[4, 12:15, 12:15] = 2
    line = segment.summary_line(segment.object_table(labels, VOXEL_UM))
    assert "2 objects" in line
    assert "single-slice 50%" in line


@needs_micro_sam
def test_parameters_are_micro_sams_defaults_for_model_and_engine():
    from micro_sam.v2.postprocessing import default_postprocessing

    ais = segment.default_parameters("hvit_b_cells", "ais")
    full = default_postprocessing("hvit_b_cells", mode="sparse", is_volume=True)
    assert set(ais) == set(segment.EXPOSED_PARAMETERS["ais"])
    assert all(ais[key] == full[key] for key in ais)
    apg = segment.default_parameters("hvit_b_cells", "apg")
    assert set(apg) == set(segment.EXPOSED_PARAMETERS["apg"])
    with pytest.raises(ValueError):
        segment.default_parameters("hvit_b_cells", "amg")


@pytest.mark.slow
@needs_gpu
def test_automatic_segmentation_finds_blobs_and_a_click_propagates(tmp_path):
    centres = [(8, 40, 40), (8, 40, 110), (8, 110, 40), (8, 110, 110)]
    truth = blob_labels((16, 160, 160), centres, [3.0] * 4)
    vol = volume.Volume(
        data=blob_image(truth),
        voxel_um=VOXEL_UM,
        origin_um=(0.0, 0.0, 0.0),
        offset=(0, 0, 0),
        level=0,
        channel=0,
        channel_name="blobs",
        channel_color=(1.0, 1.0, 1.0),
        source=tmp_path / "blobs.ims",
    )
    cache = tmp_path / "blobs.zarr"
    calls = []
    labels = segment.segment_volume(
        vol, "hvit_t_cells", "ais", cache, progress=lambda d, t: calls.append((d, t))
    )
    assert calls and calls[-1][0] == calls[-1][1]
    table = segment.object_table(labels, vol.voxel_um)
    assert 3 <= len(table) <= 6
    objects = prompts.group_prompts([[8, 40, 110]], [])
    prompted = prompts.propagate(vol, "hvit_t_cells", cache, objects)
    match = prompts.match_objects(prompted, truth)
    assert match.loc[0, "best_label"] == 2
    assert match.loc[0, "iou"] > 0.6
    assert match.loc[0, "z_last"] - match.loc[0, "z_first"] >= 6


# ----------------------------------------------------------------------
# export
# ----------------------------------------------------------------------
def test_export_writes_tiff_ims_and_csv_at_the_source_position(ims_file, tmp_path):
    path, _ = ims_file
    vol = volume.read_volume(path, channel=0, crop=((2, 10), (30, 130), (40, 90)))
    labels = np.zeros(vol.data.shape, dtype=np.uint32)
    labels[1:4, 10:20, 10:20] = 5
    table = segment.object_table(labels, vol.voxel_um)
    written = export.export_results(
        tmp_path, vol, {"automatic": labels}, {"automatic": table}, raw=True
    )
    names = sorted(p.name for p in written)
    stem = f"{path.stem}_{vol.tag}"
    assert names == sorted(
        [
            f"{stem}_automatic.tif",
            f"{stem}_automatic.ims",
            f"{stem}_automatic.csv",
            f"{stem}_raw.tif",
        ]
    )
    tif = tmp_path / f"{stem}_automatic.tif"
    assert np.array_equal(tifffile.imread(tif), labels.astype(np.uint16))
    geometry = read_geometry(tmp_path / f"{stem}_automatic.ims")
    assert geometry.shape_zyx == labels.shape
    assert np.allclose(geometry.ext_min, vol.geometry().ext_min)
    assert np.allclose(geometry.voxel_um, vol.voxel_um)
    assert pd.read_csv(tmp_path / f"{stem}_automatic.csv")["label"].tolist() == [5]


def test_more_labels_than_uint16_go_to_float32(tmp_path, ims_file):
    path, _ = ims_file
    vol = volume.read_volume(path, crop=((0, 2), (0, 8), (0, 8)))
    labels = np.zeros(vol.data.shape, dtype=np.uint32)
    labels[0, 0, 0] = 70000
    written = export.export_results(tmp_path, vol, {"big": labels}, csv=False)
    assert tifffile.imread(written[0]).dtype == np.float32
    assert tifffile.imread(written[0])[0, 0, 0] == 70000


# ----------------------------------------------------------------------
# widgets
# ----------------------------------------------------------------------
def test_the_load_panel_lists_channels_levels_and_crops(ims_file):
    from microsam2 import widgets as panels

    path, data = ims_file
    panel = panels.LoadPanel(defaults=False)
    panel.file.value = str(path)
    assert [label for label, _ in panel.channel.options] == [
        f"{i}: {name}" for i, name in enumerate(CHANNEL_NAMES)
    ]
    assert len(panel.level.options) == len(volume.file_info(path).level_shapes)
    assert panel.inputs().crop is None
    panel.channel.value = 1
    panel.crop_y.value = (10, 109)
    inputs = panel.inputs()
    assert inputs.path == path
    assert inputs.channel == 1
    assert inputs.crop == ((0, data.shape[1]), (10, 110), (0, data.shape[3]))
    panel.level.value = 1
    assert panel.crop_y.max == volume.file_info(path).level_shapes[1][1] - 1
    assert panel.inputs().crop is None


@needs_micro_sam
def test_the_segment_panel_offers_the_parameters_of_its_engine():
    from microsam2 import widgets as panels

    panel = panels.SegmentPanel(defaults=False)
    panel.model.value = "hvit_b_cells"
    panel.engine.value = "apg"
    settings = panel.settings()
    assert settings.engine == "apg"
    assert set(settings.params) == set(segment.EXPOSED_PARAMETERS["apg"])
    assert settings.params == segment.default_parameters("hvit_b_cells", "apg")
