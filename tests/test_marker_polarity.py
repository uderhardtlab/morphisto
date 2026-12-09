"""
tests/test_marker_polarity.py
Where each marker sits inside each cell (src/marker_polarity.py): the offset
of its intensity-weighted centre from the cell's geometric centre along the
tissue normal (over the cell's height) and sideways, its shell-to-core ratio,
read with the image's anisotropic voxels; the depth-attenuation and
Hoechst-against-nucleus controls.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import marker_polarity as mp  # noqa: E402

UP = np.array([1.0, 0.0, 0.0])           # (z, y, x): towards higher z
CONFOCAL = (2.0, 0.4613, 0.4613)        # Z 2 um, XY 0.46 um, as on the LSM 880


def _measure(mask, intensity, spacing, up=UP, shell_um=1.0, attenuation=0.0):
    geometry = mp.cell_geometry(mask, spacing, up, shell_um)
    values = mp.marker_polarity(geometry, intensity, attenuation)
    return dict(zip(mp.MEASURES, values))


def _box(planes, rows, columns):
    """A cuboid cell filling its array: the surface lies on its outer faces."""
    return np.ones((planes, rows, columns), np.uint8)


def _plane_values(mask, values):
    """An intensity that is constant in every z plane of *mask*."""
    return np.asarray(values, float)[:, None, None] * mask


def _ball(radius, spacing):
    """A ball sampled on voxel centres that avoid the planes through its centre,
    and the (z, y, x) position in um of every voxel."""
    axes = [(np.arange(-np.ceil((radius + 2) / s), np.ceil((radius + 2) / s)) + 0.5) * s
            for s in spacing]
    q = np.stack(np.meshgrid(*axes, indexing="ij"))
    return (np.sum(q ** 2, axis=0) <= radius ** 2).astype(np.uint8), q


# --------------------------------------------------------------------------
# Offset of the intensity-weighted centre along the tissue normal
# --------------------------------------------------------------------------

def test_a_marker_in_the_upper_half_sits_a_quarter_height_above_the_centre():
    # Six 2 um planes: heights -5 .. 5 um from the centre, 12 um from face to
    # face; the upper three planes centre on 3 um
    cell = _box(6, 12, 12)
    apical = _measure(cell, _plane_values(cell, [0, 0, 0, 1, 1, 1]), CONFOCAL)
    basal = _measure(cell, _plane_values(cell, [1, 1, 1, 0, 0, 0]), CONFOCAL)
    uniform = _measure(cell, _plane_values(cell, [7, 7, 7, 7, 7, 7]), CONFOCAL)
    assert apical["offset_up"] == pytest.approx(0.25)
    assert basal["offset_up"] == pytest.approx(-0.25)
    assert uniform["offset_up"] == pytest.approx(0.0, abs=1e-12)


def test_the_offset_is_signed_towards_the_tissue_surface():
    cell = _box(6, 12, 12)
    upper = _plane_values(cell, [0, 0, 0, 1, 1, 1])
    assert _measure(cell, upper, CONFOCAL, up=-UP)["offset_up"] == pytest.approx(-0.25)


def test_a_tilted_normal_mixes_the_z_step_and_the_pixel():
    # up 30 degrees from z towards x.  Heights z cos30 + x sin30 with z in
    # -5 .. 5 um and x in +-2.537 um (12 pixels of 0.4613): the outermost
    # voxel centres at +-5.599 um, the faces another 0.981 um out (half a voxel
    # along up), 13.160 um in all; the upper three planes centre on 3 cos30
    cell = _box(6, 12, 12)
    up = np.array([np.cos(np.pi / 6), 0.0, np.sin(np.pi / 6)])
    found = _measure(cell, _plane_values(cell, [0, 0, 0, 1, 1, 1]), CONFOCAL, up=up)
    assert found["offset_up"] == pytest.approx(3 * np.cos(np.pi / 6) / 13.160, abs=1e-3)


def test_a_marker_on_one_side_is_offset_sideways_only():
    # 4 planes of 10 x 20 pixels; the marker in the 10 columns of higher x,
    # centred 5 pixels (2.3065 um) beside the axis; lateral RMS spread
    # sqrt(0.4613^2 ((20^2 - 1) + (10^2 - 1)) / 12) = 2.9717 um
    cell = _box(4, 10, 20)
    side = cell * (np.arange(20) >= 10)[None, None, :]
    found = _measure(cell, side.astype(float), CONFOCAL)
    assert found["offset_up"] == pytest.approx(0.0, abs=1e-12)
    assert found["offset_lateral"] == pytest.approx(2.3065 / 2.9717, abs=1e-3)


def test_a_half_ball_marker_sits_three_eighths_of_the_radius_up():
    # Ball of radius 5 um: the upper half centres 3R/8 = 1.875 um above the
    # middle; voxel centres reach 4.875 um either way, the faces 5 um
    spacing = (0.25, 0.25, 0.25)
    ball, q = _ball(5.0, spacing)
    found = _measure(ball, (q[0] > 0) * 1.0, spacing)
    assert found["offset_up"] == pytest.approx(1.875 / 10.0, abs=0.003)
    assert found["offset_lateral"] == pytest.approx(0.0, abs=1e-9)


def test_a_marker_without_signal_has_no_position():
    cell = _box(6, 12, 12)
    found = _measure(cell, np.zeros(cell.shape), CONFOCAL)
    assert np.isnan(found["offset_up"]) and np.isnan(found["offset_lateral"])
    assert np.isnan(found["shell_core"])


# --------------------------------------------------------------------------
# Depth attenuation along the normal
# --------------------------------------------------------------------------

def test_attenuation_brightens_the_upper_cell_and_its_correction_undoes_it():
    # A uniform marker seen through exp(-0.1 per um of depth): plane weights
    # exp(0.1 z), z = -5 .. 5 um, centre on 1.1389 um -- 0.0949 of the height
    cell = _box(6, 12, 12)
    z = np.array([-5.0, -3.0, -1.0, 1.0, 3.0, 5.0])
    seen = _plane_values(cell, np.exp(0.1 * z))
    assert _measure(cell, seen, CONFOCAL)["offset_up"] == pytest.approx(0.0949, abs=1e-4)
    assert _measure(cell, seen, CONFOCAL, attenuation=0.1)["offset_up"] == pytest.approx(
        0.0, abs=1e-12)
    apical = _plane_values(cell, np.exp(0.1 * z) * [0, 0, 0, 1, 1, 1])
    assert _measure(cell, apical, CONFOCAL, attenuation=0.1)["offset_up"] == pytest.approx(0.25)


# --------------------------------------------------------------------------
# Shell (within 1 um of the surface) against core
# --------------------------------------------------------------------------

def _shell_and_core(cell, rim):
    """3 in the outer planes and the *rim* outermost pixels of the inner
    planes, 1 elsewhere."""
    values = np.ones(cell.shape)
    values[[0, -1]] = 3.0
    values[1:-1, :rim] = values[1:-1, -rim:] = 3.0
    values[1:-1, :, :rim] = values[1:-1, :, -rim:] = 3.0
    return values


def test_the_shell_holds_the_outer_planes_and_a_micron_of_the_sides():
    # Z 2 um: the outermost planes' centres lie 1 um below the faces -- in the
    # shell; the 2nd plane 3 um.  XY 0.4613: pixel centres 0.23, 0.69 and
    # 1.15 um in -- two pixels of the sides are shell
    cell = _box(6, 20, 20)
    found = _measure(cell, _shell_and_core(cell, rim=2), CONFOCAL)
    assert found["shell_core"] == pytest.approx(3.0)


def test_the_shell_depth_is_measured_to_the_voxel_faces():
    # XY 0.4 um: pixel centres 0.2, 0.6 and 1.0 um inside the side faces --
    # three pixels of shell (to the outside pixel centres they would lie 0.4,
    # 0.8 and 1.2 um away: two)
    spacing = (2.0, 0.4, 0.4)
    cell = _box(6, 20, 20)
    found = _measure(cell, _shell_and_core(cell, rim=3), spacing)
    assert found["shell_core"] == pytest.approx(3.0)


def test_the_outermost_voxel_layer_is_shell_whatever_the_z_step():
    # Z 2.5 um: the outer planes' centres are 1.25 um deep, yet they hold the
    # top and bottom membrane; XY 0.5: pixels 0.25 and 0.75 um in are shell
    spacing = (2.5, 0.5, 0.5)
    cell = _box(6, 20, 20)
    found = _measure(cell, _shell_and_core(cell, rim=2), spacing)
    assert found["shell_core"] == pytest.approx(3.0)


def test_a_uniform_marker_is_as_bright_in_the_shell_as_in_the_core():
    cell = _box(6, 20, 20)
    assert _measure(cell, 5.0 * cell, CONFOCAL)["shell_core"] == pytest.approx(1.0)


def test_membrane_and_core_markers_of_a_ball():
    spacing = (0.5, 0.5, 0.5)
    ball, q = _ball(6.0, spacing)
    r = np.sqrt(np.sum(q ** 2, axis=0))
    assert _measure(ball, (r > 5.5) * 1.0, spacing)["shell_core"] == np.inf
    assert _measure(ball, (r < 3.0) * 1.0, spacing)["shell_core"] == 0.0


def test_a_cell_too_thin_for_a_core_has_no_shell_core_ratio():
    cell = _box(2, 20, 20)
    found = _measure(cell, 5.0 * cell, CONFOCAL)
    assert np.isnan(found["shell_core"])
    assert found["offset_up"] == pytest.approx(0.0, abs=1e-12)


# --------------------------------------------------------------------------
# A dataset: the channels of an .ims on the masks as extracted
# --------------------------------------------------------------------------

def _dataset(tmp_path):
    """Two cuboid cells in a (12, 30, 30) volume of 2 x 0.5 x 0.5 um voxels:
    cell 4 in planes 3-6, cell 9 in planes 2-7.  Iba1 fills them evenly; CD44
    is 20 in the upper half of each cell, 5 in the lower."""
    from ims_writer import write_ims

    labels = np.zeros((12, 30, 30), np.uint16)
    labels[3:7, 5:15, 5:15] = 4
    labels[2:8, 18:28, 16:26] = 9
    iba1 = (labels > 0) * 10
    cd44 = np.zeros(labels.shape)
    cd44[3:5][labels[3:5] == 4] = 5
    cd44[5:7][labels[5:7] == 4] = 20
    cd44[2:5][labels[2:5] == 9] = 5
    cd44[5:8][labels[5:8] == 9] = 20
    path = tmp_path / "img.ims"
    write_ims(path, np.stack([iba1, cd44]).astype(np.uint16), voxel_um=(2.0, 0.5, 0.5),
              channel_names=["Iba1", "CD44"], build_pyramid=False)
    return path, labels


def _pipeline(labels):
    from morphology_config import create_default_config
    from morphology_inputs import apply_voxel_spacing
    from morphology_pipeline_v2 import MorphologyPipeline

    pipeline = MorphologyPipeline(create_default_config())
    pipeline.labels = labels
    pipeline.extract_individual_masks(labels)
    apply_voxel_spacing(pipeline, (2.0, 0.5, 0.5))
    return pipeline


def test_measure_reads_every_entry_of_the_channel_field(tmp_path):
    path, labels = _dataset(tmp_path)
    cells = _pipeline(labels).individual_masks
    table, notes = mp.measure_marker_polarity(path, "0, 1, c0+c1", cells, (2.0, 0.5, 0.5),
                                              np.tile(UP, (2, 1)), labels.shape)
    assert list(table["label_id"]) == [4, 9]
    rows = table.set_index("label_id")
    # Iba1 even: no offset, shell as bright as core.  CD44: upper planes 4x
    # the lower -- cell 4 (heights -3 .. 3 um, 8 um tall) centres on 1.2 um,
    # cell 9 (-5 .. 5 um, 12 um) on 1.8 um: 0.15 of the height in both.
    # Iba1 + CD44 (15 and 30): 1/12 in both
    np.testing.assert_allclose(rows["Iba1_offset_up"], 0.0, atol=1e-12)
    np.testing.assert_allclose(rows["Iba1_shell_core"], 1.0)
    np.testing.assert_allclose(rows["CD44_offset_up"], 0.15)
    np.testing.assert_allclose(rows["CD44_offset_lateral"], 0.0, atol=1e-12)
    np.testing.assert_allclose(rows["c0+c1_offset_up"], 1 / 12)
    assert len(notes) == 3 and notes[1].startswith("CD44")


def test_measure_corrects_the_named_markers_for_depth_attenuation(tmp_path):
    path, labels = _dataset(tmp_path)
    cells = _pipeline(labels).individual_masks
    table, notes = mp.measure_marker_polarity(path, "0, 1", cells, (2.0, 0.5, 0.5),
                                              np.tile(UP, (2, 1)), labels.shape,
                                              attenuation={"Iba1": 0.1})
    rows = table.set_index("label_id")
    # An even marker weighted by exp(-0.1 h): cell 4 (h = -3 .. 3 um) centres
    # 0.494 um low, -0.0618 of 8 um; cell 9 (-5 .. 5) -0.0949 of 12 um
    np.testing.assert_allclose(rows["Iba1_offset_up"], [-0.0618, -0.0949], atol=1e-4)
    np.testing.assert_allclose(rows["CD44_offset_up"], 0.15)


def test_measure_places_each_nucleus_inside_its_cell(tmp_path):
    path, labels = _dataset(tmp_path)
    cells = _pipeline(labels).individual_masks
    nuclei = np.zeros(labels.shape, np.uint16)
    nuclei[6, 8:12, 8:12] = 4              # top plane of cell 4: 3 um up of 8
    nuclei[7, 9, 9] = 4                    # outside cell 4: not counted
    nuclei[2:4, 20:24, 19:23] = 9          # two lowest planes of cell 9: -4 um of 12
    table, notes = mp.measure_marker_polarity(path, "0", cells, (2.0, 0.5, 0.5),
                                              np.tile(UP, (2, 1)), labels.shape,
                                              nuclei=nuclei)
    rows = table.set_index("label_id")
    np.testing.assert_allclose(rows["nucleus_offset_up"], [0.375, -1 / 3])
    assert notes[-1].startswith("nucleus")


def test_measure_weights_the_nuclear_marker_within_its_nucleus(tmp_path):
    # Cell 9's nucleus spans its planes 4 and 5 (heights -1 and 1 um): the
    # label centres on 0; CD44 there is 5 and 20, so the CD44-weighted centre
    # within the nucleus lies 0.6 um up, 0.05 of 12 um
    path, labels = _dataset(tmp_path)
    cells = _pipeline(labels).individual_masks
    nuclei = np.zeros(labels.shape, np.uint16)
    nuclei[4:6, 20:24, 19:23] = 9
    table, _ = mp.measure_marker_polarity(path, "0, 1", cells, (2.0, 0.5, 0.5),
                                          np.tile(UP, (2, 1)), labels.shape,
                                          nuclei=nuclei, nuclear_marker="CD44")
    row = table.set_index("label_id").loc[9]
    assert row["nucleus_offset_up"] == pytest.approx(0.0, abs=1e-12)
    assert row["CD44_in_nucleus_offset_up"] == pytest.approx(0.05)
    assert "Iba1_in_nucleus_offset_up" not in table.columns


def test_measure_skips_an_image_of_another_shape(tmp_path):
    path, labels = _dataset(tmp_path)
    cells = _pipeline(labels).individual_masks
    table, notes = mp.measure_marker_polarity(path, "0", cells, (2.0, 0.5, 0.5),
                                              np.tile(UP, (2, 1)), (12, 30, 31))
    assert list(table.columns) == ["label_id"] and "shape" in notes[0]


# --------------------------------------------------------------------------
# Chromatic Z offsets: every channel moved into one frame before it is read
# --------------------------------------------------------------------------

def _planted(tmp_path, shift_um):
    """Cells 4 (planes 4-9) and 9 (planes 2-7) in a (16, 30, 30) volume of
    2 x 0.5 x 0.5 um voxels.  Iba1 fills them evenly; Truth is smooth along Z
    over each cell's columns, a Gaussian of 3 um centred 2 um above the cell's
    centre that reaches past the top of its box; Planted is Truth moved
    *shift_um* towards higher z."""
    from channel_zshift import plant_z_shift
    from ims_writer import write_ims

    labels = np.zeros((16, 30, 30), np.uint16)
    labels[4:10, 5:15, 5:15] = 4
    labels[2:8, 18:28, 16:26] = 9
    truth = np.zeros(labels.shape)
    for label, centre in ((4, 7.5), (9, 5.5)):
        profile = np.exp(-0.5 * ((np.arange(16) - centre) / 1.5) ** 2)
        truth += 20000.0 * profile[:, None, None] * (labels == label).any(axis=0)
    planted = plant_z_shift(truth, shift_um, 2.0)
    channels = np.stack([(labels > 0) * 1000.0, truth, planted])
    path = tmp_path / "planted.ims"
    write_ims(path, np.round(channels).astype(np.uint16), voxel_um=(2.0, 0.5, 0.5),
              channel_names=["Iba1", "Truth", "Planted"], build_pyramid=False)
    return path, labels


def _cut_in_z(cells):
    """The cells with their boxes cut to their masks along Z (the pipeline pads
    them by 5 voxels): what moves into a box along Z comes from beyond it."""
    cut = []
    for label_id, mask, bbox in cells:
        planes = np.flatnonzero(mask.any(axis=(1, 2)))
        start, stop = int(planes[0]), int(planes[-1]) + 1
        cut.append((label_id, mask[start:stop],
                    (bbox[0] + start, bbox[0] + stop) + tuple(bbox[2:])))
    return cut


def test_a_marker_planted_one_um_up_reads_its_unshifted_offset_after_correction(tmp_path):
    path, labels = _planted(tmp_path, 1.0)
    cells = _cut_in_z(_pipeline(labels).individual_masks)
    read = dict(cells=cells, spacing=(2.0, 0.5, 0.5), normals=np.tile(UP, (2, 1)),
                shape=labels.shape)
    raw, _ = mp.measure_marker_polarity(path, "0, 1, 2", **read)
    moved, notes = mp.measure_marker_polarity(path, "0, 1, 2", z_offsets_um={"Planted": 1.0},
                                              **read)
    # 1 um in cells 12 um tall, part of it moved out of the mask
    assert (raw["Planted_offset_up"] - raw["Truth_offset_up"] > 0.03).all()
    np.testing.assert_allclose(moved["Planted_offset_up"], moved["Truth_offset_up"], atol=1e-3)
    # A marker without an offset is read as before
    np.testing.assert_array_equal(moved["Iba1_offset_up"], raw["Iba1_offset_up"])
    assert "-1 um along Z" in notes[2]


def test_a_nuclear_stain_and_its_labels_move_back_together(tmp_path):
    # Hoechst and the nucleus labels both one plane (2 um) above where they
    # belong; cell 9's planted nucleus reaches a plane above the cell's box
    path, labels = _dataset(tmp_path)
    cells = _cut_in_z(_pipeline(labels).individual_masks)
    true_nuclei = np.zeros(labels.shape, np.uint16)
    true_nuclei[4:6, 8:12, 8:12] = 4
    true_nuclei[6:8, 20:24, 19:23] = 9
    planted_nuclei = np.roll(true_nuclei, 1, axis=0)
    read = dict(cells=cells, spacing=(2.0, 0.5, 0.5), normals=np.tile(UP, (2, 1)),
                shape=labels.shape, nuclear_marker="CD44")
    truth, _ = mp.measure_marker_polarity(path, "1", nuclei=true_nuclei, **read)
    planted, _ = mp.measure_marker_polarity(path, "1", nuclei=planted_nuclei, **read)
    moved, _ = mp.measure_marker_polarity(path, "1", nuclei=planted_nuclei,
                                          z_offsets_um={"nucleus": 2.0}, **read)
    assert (planted["nucleus_offset_up"] > truth["nucleus_offset_up"] + 0.05).all()
    np.testing.assert_allclose(moved["nucleus_offset_up"], truth["nucleus_offset_up"],
                               atol=1e-6)
    # The stain within the moved label: CD44 as recorded, weighted by where
    # the nucleus belongs
    np.testing.assert_allclose(moved["CD44_in_nucleus_offset_up"],
                               truth["CD44_in_nucleus_offset_up"], atol=1e-6)


def test_a_nuclear_stain_moved_with_its_labels_keeps_its_place_within_them(tmp_path):
    # Truth peaks near the top of each nucleus label and reaches past it; the
    # stain and the labels moved together by 0.6 um (0.3 plane) keep the
    # stain's centre within the label against the label's -- the registration
    # control -- while both move down
    path, labels = _planted(tmp_path, 0.0)
    cells = _cut_in_z(_pipeline(labels).individual_masks)
    nuclei = np.zeros(labels.shape, np.uint16)
    nuclei[5:8, 8:12, 8:12] = 4
    nuclei[3:6, 20:24, 19:23] = 9
    read = dict(cells=cells, spacing=(2.0, 0.5, 0.5), normals=np.tile(UP, (2, 1)),
                shape=labels.shape, nuclei=nuclei, nuclear_marker="Truth")
    still, _ = mp.measure_marker_polarity(path, "1", **read)
    moved, _ = mp.measure_marker_polarity(path, "1", z_offsets_um={"Truth": 0.6, "nucleus": 0.6},
                                          **read)
    control = still["Truth_in_nucleus_offset_up"] - still["nucleus_offset_up"]
    assert (moved["nucleus_offset_up"] < still["nucleus_offset_up"] - 0.04).all()
    np.testing.assert_allclose(moved["Truth_in_nucleus_offset_up"] - moved["nucleus_offset_up"],
                               control, atol=1e-3)


def test_cells_are_measured_on_threads_with_single_threaded_blas():
    # OpenBLAS entered from several threads, with threads of its own, kills the
    # interpreter (pipeline v2's map_cells); the workers see one BLAS thread
    from threadpoolctl import threadpool_info

    def blas_threads(_):
        return [pool["num_threads"] for pool in threadpool_info() if pool["user_api"] == "blas"]

    seen = mp._map(blas_threads, range(8), n_jobs=-1)
    assert all(seen) and all(n == 1 for threads in seen for n in threads)


def test_the_cells_in_the_image_are_the_masks_as_extracted(tmp_path):
    # Mask preprocessing resamples the masks onto 1 um cubes; the markers are
    # read on the image's grid, with the masks as extracted
    _path, labels = _dataset(tmp_path)
    pipeline = _pipeline(labels)
    extracted = [(item[0], item[1].copy(), item[2]) for item in pipeline.individual_masks]
    with pytest.raises(ValueError, match="polarity"):
        mp.cells_in_image(pipeline)
    pipeline.preprocess_masks(target_spacing=1.0, smooth_sigma=0.0, n_jobs=1)
    pipeline.compute_cell_polarity(None, toward="+z", n_jobs=1)
    cells, spacing, normals = mp.cells_in_image(pipeline)
    assert spacing == (2.0, 0.5, 0.5)
    assert [c[0] for c in cells] == [4, 9] and [c[2] for c in cells] == [e[2] for e in extracted]
    for (_, mask, _), (_, expected, _) in zip(cells, extracted):
        np.testing.assert_array_equal(mask, expected)
    np.testing.assert_allclose(normals, pipeline.tissue_normals)


# --------------------------------------------------------------------------
# Controls: depth attenuation, the Hoechst centre against the nucleus label
# --------------------------------------------------------------------------

def test_depth_attenuation_is_the_loss_per_um_of_the_cell_means():
    rng = np.random.default_rng(3)
    depth = rng.uniform(2.0, 25.0, 800)
    expression = rng.lognormal(0.0, 0.5, 800)
    table = pd.DataFrame({"layer_depth_um": depth,
                          "A_mean": 50 * expression * np.exp(-0.04 * depth),
                          "B_mean": 50 * expression,
                          "C_mean": 50 * expression * np.exp(0.03 * depth)})
    table.loc[:39, "A_mean"] = 0.0          # negative cells: no depth signal, left out
    found = mp.depth_attenuation(table, ["A", "B", "C"])
    assert found.loc["A", "per_um"] == pytest.approx(0.04, abs=0.01)
    assert found.loc["A", "low"] < found.loc["A", "per_um"] < found.loc["A", "high"]
    assert found.loc["A", "high"] - found.loc["A", "low"] < 0.03
    assert found.loc["A", "n"] == 760
    assert abs(found.loc["B", "per_um"]) < 0.01
    assert found.loc["C", "per_um"] == pytest.approx(-0.03, abs=0.01)   # brighter deeper


def _summary_table(n=400, seed=0):
    """Markers A (0.12 of the height up), B (none), C (0.02: real but smaller
    than the 0.04 by which the Hoechst centre misses the nucleus label) and
    the reference Iba1 (0.03)."""
    rng = np.random.default_rng(seed)
    nucleus = rng.normal(-0.10, 0.08, n)
    table = {"nucleus_offset_up": nucleus,
             "Hoechst_offset_up": nucleus + 0.04 + rng.normal(0.0, 0.01, n)}
    for name, centre, ratio in (("A", 0.12, 1.6), ("B", 0.0, 0.9), ("C", 0.02, 1.0),
                                ("Iba1", 0.03, 1.0)):
        table[f"{name}_offset_up"] = rng.normal(centre, 0.05, n)
        table[f"{name}_offset_lateral"] = np.abs(rng.normal(0.0, 0.1, n))
        table[f"{name}_shell_core"] = rng.lognormal(np.log(ratio), 0.2, n)
    return pd.DataFrame(table)


def test_summary_marks_markers_whose_offset_exceeds_the_hoechst_error():
    found = mp.polarity_summary(_summary_table(), ["A", "B", "C"], reference="Iba1")
    control = found.loc["Hoechst - nucleus"]
    assert control["offset_up"] == pytest.approx(0.04, abs=0.003)
    assert found.loc["A", "offset_up"] == pytest.approx(0.12, abs=0.01)
    assert found.loc["A", "vs_Iba1"] == pytest.approx(0.09, abs=0.015)
    assert found.loc["A", "shell_core"] == pytest.approx(1.6, abs=0.05)
    assert found.loc["B", "shell_core"] == pytest.approx(0.9, abs=0.05)
    # C is shifted (p tiny) but by less than the measure misses a nucleus
    assert found.loc["C", "q"] < 1e-4
    assert list(found.loc[["A", "B", "C"], "beyond"]) == [True, False, False]


def test_summary_leaves_out_the_cells_a_marker_does_not_stain():
    # 60 stained cells sit 0.2 up; 40 unstained ones read noise around 0
    rng = np.random.default_rng(4)
    stained = np.r_[np.ones(60, bool), np.zeros(40, bool)]
    table = pd.DataFrame({"V_offset_up": np.where(stained, 0.2, rng.normal(0, 0.05, 100)),
                          "V_mean": np.where(stained, 50.0, 2.0)})
    row = mp.polarity_summary(table, ["V"], minimum_mean=10.0).loc["V"]
    assert row["n"] == 60 and row["offset_up"] == pytest.approx(0.2)


def test_summary_gives_the_median_with_its_order_statistic_interval():
    # n = 100: the 95% interval of the median runs from the 40th to the 61st value
    table = pd.DataFrame({"X_offset_up": np.arange(1.0, 101.0)})
    row = mp.polarity_summary(table, ["X"]).loc["X"]
    assert (row["offset_up"], row["offset_low"], row["offset_high"]) == (50.5, 40.0, 61.0)
    assert row["apical"] == 1.0 and row["n"] == 100


def test_relations_rank_correlate_and_can_hold_a_confounder_fixed():
    rng = np.random.default_rng(1)
    depth = rng.normal(size=300)
    table = pd.DataFrame({"A_offset_up": depth + rng.normal(0, 0.5, 300),
                          "pol_taper": depth + rng.normal(0, 0.5, 300),
                          "archetype_1_weight": rng.uniform(size=300),
                          "layer_depth_um": depth})
    plain = mp.polarity_relations(table, ["A"], ["pol_taper", "archetype_1_weight"],
                                  measures=("offset_up",)).set_index("column")
    # Both are depth plus noise of half its spread: rank correlation ~0.78
    assert plain.loc["pol_taper", "rho"] == pytest.approx(0.78, abs=0.06)
    assert plain.loc["pol_taper", "q"] < 1e-6
    assert plain.loc["archetype_1_weight", "q"] > 0.05
    held = mp.polarity_relations(table, ["A"], ["pol_taper"], measures=("offset_up",),
                                 given=["layer_depth_um"]).set_index("column")
    assert abs(held.loc["pol_taper", "rho"]) < 0.15


def test_relations_leave_out_the_cells_a_marker_does_not_stain():
    # Stained cells: offset follows taper exactly; unstained ones: unrelated noise
    rng = np.random.default_rng(2)
    taper = rng.uniform(0.5, 1.5, 200)
    stained = np.arange(200) < 120
    table = pd.DataFrame({"V_offset_up": np.where(stained, taper, rng.normal(0, 1, 200)),
                          "V_mean": np.where(stained, 40.0, 1.0), "pol_taper": taper})
    found = mp.polarity_relations(table, ["V"], ["pol_taper"], measures=("offset_up",),
                                  minimum_mean=10.0).iloc[0]
    assert found["n"] == 120 and found["rho"] == pytest.approx(1.0)


# --------------------------------------------------------------------------
# The whole chain on a synthetic tissue
# --------------------------------------------------------------------------

def _tissue(tmp_path):
    """Twelve ellipsoidal cells (semi-axes z 6, y 5.5, x 5.5 um) 14 to 26 um
    below a tissue surface at z = 46 um, imaged with 2 x 0.5 x 0.5 um voxels
    through exp(-0.03 per um of depth), with Poisson noise.  Markers: U even,
    A in the upper half of each cell, B in the lower half, M within 1 um of
    the surface (10x the inside), Hoechst in the nucleus -- a ball of 2.5 um
    radius 2.5 um below the cell's centre, also given as nucleus labels."""
    from ims_writer import write_ims

    rng = np.random.default_rng(11)
    z, y, x = np.meshgrid(np.arange(24) * 2.0, np.arange(56) * 0.5, np.arange(160) * 0.5,
                          indexing="ij")
    labels = np.zeros(z.shape, np.uint16)
    nuclei = np.zeros(z.shape, np.uint16)
    truth = {name: np.zeros(z.shape) for name in ("U", "A", "B", "M", "Hoechst")}
    centres = [(zc, yc, xc) for yc in (7.0, 21.0)
               for zc, xc in zip((20, 24, 28, 32, 26, 22), (7.0, 20.0, 33.0, 46.0, 59.0, 72.0))]
    for label, (zc, yc, xc) in enumerate(centres, start=1):
        level = ((z - zc) / 6.0) ** 2 + ((y - yc) / 5.5) ** 2 + ((x - xc) / 5.5) ** 2
        cell = level <= 1
        labels[cell] = label
        nucleus = cell & ((z - zc + 2.5) ** 2 + (y - yc) ** 2 + (x - xc) ** 2 <= 2.5 ** 2)
        nuclei[nucleus] = label
        truth["U"][cell] = 100
        truth["A"][cell & (z > zc)] = 100
        truth["B"][cell & (z < zc)] = 100
        truth["M"][cell] = np.where(level[cell] > 0.67, 100, 10)
        truth["Hoechst"][nucleus] = 200
    seen = np.exp(-0.03 * (46.0 - z))
    channels = [rng.poisson(truth[name] * seen) for name in truth]
    path = tmp_path / "tissue.ims"
    write_ims(path, np.stack(channels).clip(0, 255).astype(np.uint8), voxel_um=(2.0, 0.5, 0.5),
              channel_names=list(truth), build_pyramid=False)
    depth = 46.0 - np.array([c[0] for c in centres])
    return path, labels, nuclei, depth


def test_planted_markers_come_through_the_whole_chain(tmp_path):
    from morphology_inputs import measure_channels

    path, labels, nuclei, depth = _tissue(tmp_path)
    cells = _pipeline(labels).individual_masks
    up = np.tile(UP, (len(cells), 1))
    field = "0, 1, 2, 3, 4"
    means, _ = measure_channels(path, field, labels, [c[0] for c in cells])
    attenuation = mp.depth_attenuation(means.assign(layer_depth_um=depth), ["U"])
    assert attenuation.loc["U", "per_um"] == pytest.approx(0.03, abs=0.003)

    loss = float(attenuation.loc["U", "per_um"])
    raw, _ = mp.measure_marker_polarity(path, field, cells, (2.0, 0.5, 0.5), up,
                                        labels.shape, nuclei=nuclei)
    corrected, _ = mp.measure_marker_polarity(
        path, field, cells, (2.0, 0.5, 0.5), up, labels.shape, nuclei=nuclei,
        attenuation={name: loss for name in ("U", "A", "B", "M", "Hoechst")})
    # The even marker reads the attenuation as an upward offset until corrected
    assert np.median(raw["U_offset_up"]) > 0.01
    assert abs(np.median(corrected["U_offset_up"])) < 0.005

    summary = mp.polarity_summary(corrected, ["U", "A", "B", "M"])
    assert summary.loc["Hoechst - nucleus", "bound"] < 0.01
    assert 0.15 < summary.loc["A", "offset_up"] < 0.25
    assert -0.25 < summary.loc["B", "offset_up"] < -0.15
    assert summary.loc["A", "beyond"] and summary.loc["B", "beyond"]
    assert abs(summary.loc["M", "offset_up"]) < 0.02
    assert summary.loc["M", "shell_core"] > 2 * summary.loc["U", "shell_core"]
    assert summary.loc["U", "shell_core"] == pytest.approx(1.0, abs=0.05)
