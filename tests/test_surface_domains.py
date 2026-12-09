"""
tests/test_surface_domains.py
Surface domains of touching cells (src/surface_domains.py): every voxel face
between two labels counted once, by its physical area and outward direction,
read in Z chunks; the free surface split by the tissue normal into apical,
lateral and basal; the lining projected along its normal, its gaps and every
cell's distance to the nearest gap.  Checked on boxes whose areas are known
exactly.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import surface_domains as sdm  # noqa: E402

# Z, Y, X um, binary-exact: a Z face is 0.125 um2, a Y face 0.5, an X face 1.0
SPACING = (2.0, 0.5, 0.25)
Z_FACE, Y_FACE, X_FACE = 0.125, 0.5, 1.0
UP = (1.0, 0.0, 0.0)


def _volume(shape, boxes, dtype=np.uint16):
    """Label image with *boxes*: (label, (z0, z1, y0, y1, x0, x1)), later on top."""
    labels = np.zeros(shape, dtype)
    for label, (z0, z1, y0, y1, x0, x1) in boxes:
        labels[z0:z1, y0:y1, x0:x1] = label
    return labels


def _direction(name):
    return sdm.DIRECTION_NAMES.index(name)


def _row(faces, label):
    return int(np.searchsorted(faces.labels, label))


def _pair(faces, a, b):
    hit = np.flatnonzero((faces.pairs[:, 0] == a) & (faces.pairs[:, 1] == b))
    assert len(hit) == 1
    return int(hit[0])


def _by_label(table):
    return table.set_index("label_id")


def _reference_faces(labels, spacing):
    """Brute force, face by face: free, edge and contact areas by direction."""
    dz, dy, dx = spacing
    area = (dy * dx, dz * dx, dz * dy)
    free = defaultdict(lambda: np.zeros(6))
    edge = defaultdict(lambda: np.zeros(6))
    contact = defaultdict(lambda: np.zeros(6))
    shape = labels.shape
    for index in np.ndindex(*shape):
        here = int(labels[index])
        for axis in range(3):
            for sign, d in ((1, 2 * axis), (-1, 2 * axis + 1)):
                there_index = list(index)
                there_index[axis] += sign
                if not 0 <= there_index[axis] < shape[axis]:
                    if here:
                        edge[here][d] += area[axis]
                    continue
                there = int(labels[tuple(there_index)])
                if here == there or here == 0:
                    continue
                if there == 0:
                    free[here][d] += area[axis]
                elif here < there:
                    contact[(here, there)][d] += area[axis]
    return free, edge, contact


# --------------------------------------------------------------------------
# Faces: free, contact and edge areas by outward direction
# --------------------------------------------------------------------------

def test_lone_box_shows_all_its_faces_as_free_surface():
    labels = _volume((6, 8, 10), [(1, (1, 4, 2, 5, 3, 8))])     # 3 x 3 x 5 voxels
    faces = sdm.cell_faces(labels, SPACING)
    assert faces.labels.tolist() == [1]
    free = faces.free_um2[0]
    assert free[_direction("+z")] == pytest.approx(3 * 5 * Z_FACE)
    assert free[_direction("-z")] == pytest.approx(3 * 5 * Z_FACE)
    assert free[_direction("+y")] == pytest.approx(3 * 5 * Y_FACE)
    assert free[_direction("-y")] == pytest.approx(3 * 5 * Y_FACE)
    assert free[_direction("+x")] == pytest.approx(3 * 3 * X_FACE)
    assert free[_direction("-x")] == pytest.approx(3 * 3 * X_FACE)
    assert faces.edge_um2.sum() == 0
    assert len(faces.pairs) == 0
    assert faces.voxels.tolist() == [45]
    assert faces.centroids_um[0] == pytest.approx([4.0, 1.5, 1.25])


def test_boxes_side_by_side_share_one_face_of_known_area():
    labels = _volume((5, 6, 12), [(1, (1, 3, 1, 4, 2, 5)), (2, (1, 3, 1, 4, 5, 9))])
    faces = sdm.cell_faces(labels, SPACING)
    assert faces.pairs.tolist() == [[1, 2]]
    shared = faces.contact_um2[0]
    assert shared[_direction("+x")] == pytest.approx(2 * 3 * X_FACE)   # outward of label 1
    assert shared.sum() == pytest.approx(2 * 3 * X_FACE)
    assert faces.free_um2[_row(faces, 1), _direction("+x")] == 0
    assert faces.free_um2[_row(faces, 2), _direction("-x")] == 0
    assert faces.free_um2[_row(faces, 2), _direction("+x")] == pytest.approx(6 * X_FACE)


def test_stacked_boxes_share_only_their_overlap():
    labels = _volume((7, 9, 9), [(1, (1, 3, 1, 5, 1, 5)), (2, (3, 5, 3, 7, 2, 4))])
    faces = sdm.cell_faces(labels, SPACING)
    shared = faces.contact_um2[_pair(faces, 1, 2)]
    assert shared[_direction("+z")] == pytest.approx(2 * 2 * Z_FACE)
    assert shared.sum() == pytest.approx(2 * 2 * Z_FACE)
    top_of_1 = faces.free_um2[_row(faces, 1), _direction("+z")]
    assert top_of_1 == pytest.approx((4 * 4 - 2 * 2) * Z_FACE)


def test_faces_on_the_image_boundary_are_edge_not_free():
    labels = _volume((4, 6, 8), [(3, (2, 4, 1, 3, 0, 2))])      # at x = 0 and the last z
    faces = sdm.cell_faces(labels, SPACING)
    edge, free = faces.edge_um2[0], faces.free_um2[0]
    assert edge[_direction("-x")] == pytest.approx(2 * 2 * X_FACE)
    assert edge[_direction("+z")] == pytest.approx(2 * 2 * Z_FACE)
    assert edge.sum() == pytest.approx(2 * 2 * X_FACE + 2 * 2 * Z_FACE)
    assert free[_direction("-x")] == 0 and free[_direction("+z")] == 0
    assert free[_direction("+x")] == pytest.approx(2 * 2 * X_FACE)


def test_faces_match_a_face_by_face_count():
    labels = np.random.default_rng(3).integers(0, 5, (6, 7, 8)).astype(np.uint16)
    faces = sdm.cell_faces(labels, SPACING, chunk_z=4)
    free, edge, contact = _reference_faces(labels, SPACING)
    for row, label in enumerate(faces.labels.tolist()):
        assert faces.free_um2[row] == pytest.approx(free[label])
        assert faces.edge_um2[row] == pytest.approx(edge[label])
    assert {tuple(p) for p in faces.pairs.tolist()} == set(contact)
    for k, (a, b) in enumerate(faces.pairs.tolist()):
        assert faces.contact_um2[k] == pytest.approx(contact[(a, b)])


@pytest.mark.parametrize("chunk_z", [1, 2, 3, 5, 9])
def test_z_chunks_do_not_change_the_count(chunk_z):
    labels = np.random.default_rng(7).integers(0, 6, (9, 10, 11)).astype(np.uint16)
    whole = sdm.cell_faces(labels, SPACING, chunk_z=labels.shape[0])
    chunked = sdm.cell_faces(labels, SPACING, chunk_z=chunk_z)
    np.testing.assert_array_equal(chunked.labels, whole.labels)
    np.testing.assert_array_equal(chunked.voxels, whole.voxels)
    np.testing.assert_allclose(chunked.centroids_um, whole.centroids_um)
    np.testing.assert_allclose(chunked.free_um2, whole.free_um2)
    np.testing.assert_allclose(chunked.edge_um2, whole.edge_um2)
    np.testing.assert_array_equal(chunked.pairs, whole.pairs)
    np.testing.assert_allclose(chunked.contact_um2, whole.contact_um2)


class _SlabOnly:
    """Array stand-in that hands out Z slabs of at most *limit* planes."""

    def __init__(self, data, limit):
        self.data, self.limit = data, limit
        self.shape, self.dtype = data.shape, data.dtype

    def __getitem__(self, key):
        if not isinstance(key, slice):
            raise TypeError("only Z slabs")
        start, stop, _step = key.indices(self.shape[0])
        if stop - start > self.limit:
            raise MemoryError(f"asked for {stop - start} planes")
        return self.data[key]


def test_volume_is_read_slab_by_slab():
    labels = np.random.default_rng(1).integers(0, 4, (10, 6, 7)).astype(np.uint16)
    faces = sdm.cell_faces(_SlabOnly(labels, 3), SPACING, chunk_z=3)
    reference = sdm.cell_faces(labels, SPACING, chunk_z=10)
    np.testing.assert_allclose(faces.free_um2, reference.free_um2)
    np.testing.assert_allclose(faces.contact_um2, reference.contact_um2)


def test_large_sparse_label_ids_are_kept():
    labels = _volume((4, 5, 9), [(7, (1, 3, 1, 4, 1, 4)), (70000, (1, 3, 1, 4, 4, 7))],
                     dtype=np.uint32)
    faces = sdm.cell_faces(labels, SPACING)
    assert faces.labels.tolist() == [7, 70000]
    assert faces.pairs.tolist() == [[7, 70000]]
    assert faces.contact_um2[0].sum() == pytest.approx(2 * 3 * X_FACE)


# --------------------------------------------------------------------------
# Domains: apical, lateral and basal along the tissue normal
# --------------------------------------------------------------------------

def _stack():
    """Cell 1 below cell 2, same footprint (3 x 4 voxels), 2 planes each."""
    return _volume((7, 6, 7), [(1, (1, 3, 1, 4, 1, 5)), (2, (3, 5, 1, 4, 1, 5))])


TOP = 3 * 4 * Z_FACE                                  # one cell's top: 1.5 um2
SIDES = 2 * (2 * 4 * Y_FACE + 2 * 3 * X_FACE)         # its four sides: 20 um2


def test_free_surface_splits_into_apical_lateral_basal():
    faces = sdm.cell_faces(_stack(), SPACING)
    table = _by_label(sdm.surface_domains(faces, UP))
    lower, upper = table.loc[1], table.loc[2]
    assert lower["apical_um2"] == pytest.approx(TOP)
    assert lower["apical_free_um2"] == 0
    assert lower["apical_exposure"] == 0
    assert lower["basal_free_um2"] == pytest.approx(TOP)
    assert lower["basal_exposure"] == 1
    assert lower["lateral_free_um2"] == pytest.approx(SIDES)
    assert lower["lateral_exposure"] == 1
    assert upper["apical_exposure"] == 1 and upper["basal_exposure"] == 0


def test_contact_fraction_and_partners_of_stacked_cells():
    faces = sdm.cell_faces(_stack(), SPACING)
    table = _by_label(sdm.surface_domains(faces, UP))
    for label in (1, 2):
        cell = table.loc[label]
        assert cell["contact_um2"] == pytest.approx(TOP)
        assert cell["free_um2"] == pytest.approx(TOP + SIDES)
        assert cell["faces_um2"] == pytest.approx(2 * TOP + SIDES)
        assert cell["contact_fraction"] == pytest.approx(TOP / (2 * TOP + SIDES))
        assert cell["n_partners"] == 1


def test_free_facing_up_reads_which_way_the_free_surface_points():
    faces = sdm.cell_faces(_stack(), SPACING)
    table = _by_label(sdm.surface_domains(faces, UP))
    assert table.loc[1, "free_facing_up"] == pytest.approx(-TOP / (TOP + SIDES))
    assert table.loc[2, "free_facing_up"] == pytest.approx(TOP / (TOP + SIDES))
    lone = sdm.cell_faces(_volume((5, 6, 7), [(1, (1, 3, 1, 4, 1, 5))]), SPACING)
    assert sdm.surface_domains(lone, UP)["free_facing_up"].iloc[0] == pytest.approx(0.0)


def test_surface_facing_lower_z_turns_apical_into_basal():
    faces = sdm.cell_faces(_stack(), SPACING)
    table = _by_label(sdm.surface_domains(faces, (-1.0, 0.0, 0.0)))
    assert table.loc[1, "apical_exposure"] == 1     # nothing beneath cell 1 any more
    assert table.loc[1, "basal_exposure"] == 0      # cell 2 is now under it
    assert table.loc[2, "apical_exposure"] == 0


def test_per_cell_normals_follow_the_label_order():
    faces = sdm.cell_faces(_stack(), SPACING)
    normals = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])        # labels 1, 2
    table = _by_label(sdm.surface_domains(faces, normals))
    assert table.loc[1, "apical_free_um2"] == 0                     # covered by 2
    assert table.loc[2, "apical_free_um2"] == pytest.approx(0.0)    # its "up" is 1


def test_normals_given_by_label_id():
    import pandas as pd
    faces = sdm.cell_faces(_stack(), SPACING)
    normals = pd.DataFrame([[1.0, 0.0, 0.0]], index=[1])          # label 2 has none
    table = _by_label(sdm.surface_domains(faces, normals))
    assert table.loc[1, "apical_exposure"] == 0
    assert np.isnan(table.loc[2, "apical_exposure"])
    assert table.loc[2, "contact_um2"] == pytest.approx(TOP)        # contacts need no normal
    pairs = sdm.contact_table(faces, normals)
    assert np.isnan(pairs["stacked_share"].iloc[0])                 # one side unknown


def test_tilted_normal_classifies_faces_by_their_angle():
    faces = sdm.cell_faces(_volume((6, 8, 10), [(1, (1, 4, 2, 5, 3, 8))]), SPACING)
    for tilt, apical in ((30.0, 3 * 5 * Z_FACE), (60.0, 3 * 3 * X_FACE)):
        t = np.radians(tilt)
        normal = (np.cos(t), 0.0, np.sin(t))          # from +z towards +x
        cell = sdm.surface_domains(faces, normal, apical_angle_deg=45.0).iloc[0]
        assert cell["apical_free_um2"] == pytest.approx(apical)
        assert cell["basal_free_um2"] == pytest.approx(apical)


def test_partners_need_the_minimum_contact():
    labels = _volume((6, 8, 10), [(1, (1, 3, 1, 4, 1, 5)), (2, (1, 3, 1, 4, 5, 8)),
                                  (3, (3, 4, 1, 2, 1, 2))])        # 3 on one voxel of 1
    faces = sdm.cell_faces(labels, SPACING)
    loose = _by_label(sdm.surface_domains(faces, UP, min_contact_um2=0.0))
    strict = _by_label(sdm.surface_domains(faces, UP, min_contact_um2=0.5))
    assert loose.loc[1, "n_partners"] == 2
    assert strict.loc[1, "n_partners"] == 1
    assert strict.loc[3, "n_partners"] == 0
    assert strict.loc[1, "contact_um2"] == pytest.approx(2 * 3 * X_FACE + Z_FACE)


def test_edge_faces_stay_out_of_the_contact_fraction():
    labels = _volume((4, 6, 8), [(1, (1, 3, 1, 4, 0, 3)), (2, (1, 3, 1, 4, 3, 6))])
    faces = sdm.cell_faces(labels, SPACING)
    cell = _by_label(sdm.surface_domains(faces, UP)).loc[1]
    contact = 2 * 3 * X_FACE
    assert cell["edge_um2"] == pytest.approx(2 * 3 * X_FACE)
    assert cell["contact_fraction"] == pytest.approx(
        contact / (cell["faces_um2"] - cell["edge_um2"]))


def test_contact_table_lists_each_pair_with_its_orientation():
    labels = _volume((7, 6, 10), [(1, (1, 3, 1, 4, 1, 5)), (2, (3, 5, 1, 4, 1, 5)),
                                  (3, (1, 3, 1, 4, 5, 8))])
    faces = sdm.cell_faces(labels, SPACING)
    table = sdm.contact_table(faces, UP).set_index(["label_a", "label_b"])
    assert table.loc[(1, 2), "area_um2"] == pytest.approx(TOP)
    assert table.loc[(1, 2), "stacked_share"] == pytest.approx(1.0)
    assert table.loc[(1, 3), "area_um2"] == pytest.approx(2 * 3 * X_FACE)
    assert table.loc[(1, 3), "stacked_share"] == pytest.approx(0.0)
    assert "stacked_share" not in sdm.contact_table(faces).columns


def test_mean_direction_of_normals():
    normals = np.array([[1.0, 0.1, 0.0], [1.0, -0.1, 0.0], [np.nan, np.nan, np.nan]])
    assert sdm.mean_direction(normals) == pytest.approx([1.0, 0.0, 0.0])


# --------------------------------------------------------------------------
# Lining: coverage along the normal, gaps, distance to the nearest gap
# --------------------------------------------------------------------------

# In-plane voxels of 0.5 um: along +z every pixel of the projection is a voxel column
SHEET_SPACING = (2.0, 0.5, 0.5)
PIXEL_AREA = 0.25


def _sheet(hole=None, notch=False, below=False):
    """A lining of four cells (quadrants of 20 x 20 voxels, 2 planes thick) in a
    32 x 32 image; *hole* (y0, y1, x0, x1) emptied; *notch*: a bay cut in from
    the sheet's edge; *below*: cell 9 under the hole, one plane lower."""
    labels = np.zeros((6, 32, 32), np.uint16)
    for label, (y0, x0) in enumerate(((6, 6), (6, 16), (16, 6), (16, 16)), start=1):
        labels[3:5, y0:y0 + 10, x0:x0 + 10] = label
    if hole is not None:
        y0, y1, x0, x1 = hole
        labels[3:5, y0:y1, x0:x1] = 0
        if below:
            labels[1:3, y0 - 1:y1 + 1, x0 - 1:x1 + 1] = 9
    if notch:
        labels[3:5, 6:9, 14:18] = 0
    return labels


def _project(labels, cells=None, normal=UP):
    return sdm.project_cells(labels, SHEET_SPACING, normal, cells=cells)


def test_hole_inside_the_lining_is_a_gap_of_its_area():
    projection = _project(_sheet(hole=(12, 15, 12, 14)))
    gaps = sdm.lining_gaps(projection)
    assert len(gaps.table) == 1
    assert gaps.table["area_um2"].iloc[0] == pytest.approx(3 * 2 * PIXEL_AREA)
    assert gaps.table["y_um"].iloc[0] == pytest.approx(13 * 0.5)     # rows 12-14
    assert gaps.table["x_um"].iloc[0] == pytest.approx(12.5 * 0.5)   # columns 12-13
    assert gaps.footprint_um2 == pytest.approx(20 * 20 * PIXEL_AREA)
    assert gaps.coverage == pytest.approx(1 - 6 / 400)


def test_bay_open_to_the_outside_is_not_a_gap():
    gaps = sdm.lining_gaps(_project(_sheet(notch=True)))
    assert len(gaps.table) == 0
    assert gaps.coverage == pytest.approx(1.0)


def test_cell_beneath_a_hole_covers_it_unless_left_out():
    labels = _sheet(hole=(12, 15, 12, 14), below=True)
    assert len(sdm.lining_gaps(_project(labels)).table) == 0
    lining_only = sdm.lining_gaps(_project(labels, cells=[1, 2, 3, 4]))
    assert lining_only.table["area_um2"].iloc[0] == pytest.approx(6 * PIXEL_AREA)


def test_pinholes_below_the_minimum_count_as_covered():
    gaps = sdm.lining_gaps(_project(_sheet(hole=(12, 13, 12, 13))), min_gap_um2=0.5)
    assert len(gaps.table) == 0
    assert gaps.coverage == pytest.approx(1.0)
    assert not gaps.gaps.any()


def test_distance_from_every_cell_to_the_nearest_gap():
    labels = _sheet(hole=(8, 10, 8, 10))           # 2 x 2 pixels inside cell 1
    projection = _project(labels)
    gaps = sdm.lining_gaps(projection)
    table = sdm.gap_distances(projection, gaps).set_index("label_id")
    distance = table["gap_distance_um"]
    # pixel centres 7 apart less one pixel: 6 pixels lie between gap and cell
    assert distance.loc[1] == pytest.approx(0.0)                 # the gap is in it
    assert distance.loc[2] == pytest.approx(6 * 0.5)
    assert distance.loc[3] == pytest.approx(6 * 0.5)
    assert distance.loc[4] == pytest.approx((np.hypot(7, 7) - 1) * 0.5)
    np.testing.assert_allclose(table["nearest_gap_um2"], 4 * PIXEL_AREA)


def test_distance_beyond_the_image_edge_is_censored():
    labels = _sheet(hole=(8, 10, 8, 10))
    projection = _project(labels)
    table = sdm.gap_distances(projection, sdm.lining_gaps(projection)).set_index("label_id")
    # cell 4 lies 6 pixels from the image edge but 8.9 from the gap: a nearer
    # gap could lie outside the image
    assert table.loc[4, "gap_distance_censored"]
    assert not table.loc[1, "gap_distance_censored"]


def test_without_gaps_the_distance_is_unknown():
    projection = _project(_sheet())
    distance = sdm.gap_distances(projection, sdm.lining_gaps(projection))
    assert distance["gap_distance_um"].isna().all()


def test_thickness_along_the_normal_of_a_flat_sheet():
    projection = _project(_sheet())
    inside = projection.covered
    assert projection.thickness_um[inside] == pytest.approx(2 * 2.0)   # two planes


def test_summary_lines_name_the_counts():
    faces = sdm.cell_faces(_stack(), SPACING)
    table = sdm.surface_domains(faces, UP)
    pairs = sdm.contact_table(faces, UP)
    projection = _project(_sheet(hole=(12, 15, 12, 14)))
    lines = sdm.surface_summary(table, pairs, sdm.lining_gaps(projection, min_gap_um2=1.0))
    assert set(lines) == {"Contacts", "Domains", "Coverage"}
    assert "1 touching pair" in lines["Contacts"]
    assert "100% of the contact area stacked" in lines["Contacts"]
    assert "1 gap of >= 1 um2" in lines["Coverage"]
    assert "98.5%" in lines["Coverage"]
    assert set(sdm.surface_summary(table)) == {"Contacts", "Domains"}


def _panels(fig):
    return {ax.get_title(): ax for ax in fig.axes if ax.get_title()}


def test_gap_map_shows_the_gaps_where_they_are():
    import matplotlib
    matplotlib.use("Agg")
    projection = _project(_sheet(hole=(8, 10, 8, 10)))
    gaps = sdm.lining_gaps(projection)
    distances = sdm.gap_distances(projection, gaps)
    panels = _panels(sdm.plot_gap_map(projection, gaps, distances))
    shown = panels["Coverage and gaps"].get_images()[1].get_array()
    np.testing.assert_array_equal(~np.ma.getmaskarray(shown), gaps.gaps > 0)
    by_cell = panels["Distance to the nearest gap (um)"].get_images()[0].get_array()
    footprint_2 = projection.cell_pixels[projection.cell_labels == 2]
    np.testing.assert_allclose(by_cell.ravel()[footprint_2], 6 * 0.5)
    assert len(_panels(sdm.plot_gap_map(projection, gaps))) == 1


def test_surface_distributions_show_every_measure():
    import matplotlib
    matplotlib.use("Agg")
    faces = sdm.cell_faces(_volume((6, 8, 10), [(1, (1, 3, 1, 4, 1, 5)), (2, (1, 3, 1, 4, 5, 8)),
                                                (3, (3, 4, 1, 2, 1, 2))]), SPACING)
    table = sdm.surface_domains(faces, UP, min_contact_um2=0.5)
    panels = _panels(sdm.plot_surface_distributions(table))
    assert set(panels) == {"Contact fraction", "Partners", "Apical exposure",
                           "Lateral exposure", "Basal exposure", "Free surface facing up"}
    bars = {round(p.get_x() + p.get_width() / 2): p.get_height()
            for p in panels["Partners"].patches}
    assert bars == {0: 1, 1: 2}                    # cell 3 alone, cells 1 and 2 paired


def test_projection_on_a_fine_lattice_shows_no_aliasing():
    labels = np.zeros((6, 50, 50), np.uint16)
    labels[2:5] = 1                                   # a slab three planes thick
    projection = sdm.project_cells(labels, (2.0, 0.4613, 0.4613), UP)
    assert projection.covered.sum() == 50 * 50
    np.testing.assert_allclose(projection.thickness_um[projection.covered], 3 * 2.0)


def test_tilted_projection_of_a_slab_leaves_no_holes():
    labels = np.zeros((10, 60, 60), np.uint16)
    labels[3:7, :, :] = 1
    tilt = np.radians(25.0)
    normal = (np.cos(tilt), 0.0, np.sin(tilt))
    projection = sdm.project_cells(labels, SHEET_SPACING, normal)
    gaps = sdm.lining_gaps(projection)
    assert len(gaps.table) == 0
    layer = 2.0 / np.cos(tilt)                        # one plane, crossed along the normal
    thickness = projection.thickness_um[projection.covered]
    np.testing.assert_allclose(np.unique(np.round(thickness / layer, 9)), [1, 2, 3, 4])
    assert np.mean(np.isclose(thickness, 4 * layer)) > 0.75
    assert projection.pixel_area_um2 == pytest.approx(0.25 * np.cos(tilt))
