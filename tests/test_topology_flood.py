"""Watershed whose cells never close a loop (src/topology_flood.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import numpy.testing as npt
import pytest
from scipy import ndimage
from skimage.measure import euler_number
from skimage.segmentation import watershed as sk_watershed

import topology_flood as tf


def _loop_free(cell: np.ndarray) -> bool:
    """One piece without tunnels or cavities (6-connected, outside 26)."""
    return ndimage.label(cell)[1] == 1 and euler_number(cell, connectivity=1) == 1


def _around_an_obstacle(shape):
    """A free box with an obstacle in its middle (through every plane)."""
    mask = np.ones(shape, bool)
    mask[..., 8:13, 8:13] = False
    zz = np.indices(shape)[-1]
    return mask, np.abs(zz - 2).astype(np.float32)          # floods away from x = 2


def test_a_cell_does_not_close_a_ring_around_an_obstacle():
    mask, landscape = _around_an_obstacle((21, 21))
    seeds = np.zeros(mask.shape, np.int32)
    seeds[10, 2] = 1
    assert not _loop_free(sk_watershed(landscape, seeds, mask=mask) == 1)   # a ring
    cells = tf.watershed(landscape, seeds, mask)
    assert cells.shape == mask.shape and _loop_free(cells == 1)
    seam = mask & (cells == 0)                            # where the fronts met:
    assert 0 < seam.sum() <= 8                            # one row to the border


def test_a_cell_does_not_tunnel_around_a_pillar():
    mask, landscape = _around_an_obstacle((7, 21, 21))
    seeds = np.zeros(mask.shape, np.int32)
    seeds[3, 10, 2] = 1
    assert not _loop_free(sk_watershed(landscape, seeds, mask=mask, connectivity=1) == 1)
    cells = tf.watershed(landscape, seeds, mask)
    assert _loop_free(cells == 1)
    assert (mask & (cells == 0)).sum() <= 7 * 8           # a slit, no more


def test_two_cells_meet_around_an_obstacle_without_a_gap():
    mask, landscape = _around_an_obstacle((7, 21, 21))
    seeds = np.zeros(mask.shape, np.int32)
    seeds[3, 10, 2], seeds[3, 10, 18] = 1, 2
    cells = tf.watershed(np.abs(np.indices(mask.shape)[-1] - 10).astype(np.float32) * -1,
                         seeds, mask)
    assert not (mask & (cells == 0)).any()
    assert _loop_free(cells == 1) and _loop_free(cells == 2)


def test_without_loops_it_floods_like_skimage():
    rng = np.random.default_rng(0)
    mask = np.zeros((10, 40, 50), bool)
    mask[1:9, 4:36, 4:46] = True
    seeds = np.zeros(mask.shape, np.int32)
    for lid, (z, y, x) in enumerate([(4, 10, 10), (5, 25, 30), (3, 30, 12)], 1):
        seeds[z - 1:z + 1, y - 1:y + 2, x - 1:x + 2] = lid
    distance = ndimage.distance_transform_edt(seeds == 0)
    landscape = (distance + rng.random(mask.shape) * 0.01).astype(np.float32)
    npt.assert_array_equal(tf.watershed(landscape, seeds, mask),
                           sk_watershed(landscape, seeds, mask=mask, connectivity=1))


def test_seeds_outside_the_mask_and_unreachable_voxels_stay_empty():
    mask = np.zeros((5, 12, 12), bool)
    mask[1:4, 1:5, 1:5] = mask[1:4, 7:11, 7:11] = True   # two separate boxes
    seeds = np.zeros(mask.shape, np.int32)
    seeds[2, 2, 2] = 1
    seeds[0, 0, 0] = 2                                    # outside the mask
    cells = tf.watershed(np.zeros(mask.shape, np.float32), seeds, mask)
    assert (cells[1:4, 1:5, 1:5] == 1).all()
    assert not cells[~mask].any() and not cells[1:4, 7:11, 7:11].any()


def test_a_cavity_of_a_seed_is_filled():
    """A nucleus mask with a hole inside: filling it closes no loop."""
    mask = np.ones((7, 9, 9), bool)
    seeds = np.zeros(mask.shape, np.int32)
    seeds[2:5, 3:6, 3:6] = 1
    seeds[3, 4, 4] = 0                                    # the cavity
    cells = tf.watershed(np.zeros(mask.shape, np.float32), seeds, mask)
    assert cells[3, 4, 4] == 1 and (cells == 1).all()


@pytest.mark.parametrize("dtype", [np.uint16, np.int64])
def test_any_label_type_is_taken(dtype):
    mask, landscape = _around_an_obstacle((5, 21, 21))
    seeds = np.zeros(mask.shape, dtype)
    seeds[2, 10, 2] = 7
    cells = tf.watershed(landscape, seeds, mask)
    assert cells.dtype == np.int32 and set(np.unique(cells)) == {0, 7}


def test_a_cell_resegmented_on_its_nuclei_closes_no_loop():
    import cell_segmentation as cs

    shape = (5, 30, 30)
    _, yy, xx = np.indices(shape)
    radius = np.hypot(yy - 15, xx - 15)
    cells = np.zeros(shape, np.int32)
    cells[1:4][(radius[1:4] >= 6) & (radius[1:4] <= 11)] = 7     # a ring of a cell
    nuclei = np.zeros(shape, np.int32)
    nuclei[2, 14:17, 5:8] = 3                                    # one nucleus in it
    box = ndimage.find_objects(cells)[6]
    assert cs.local_watershed_resegment(cells, nuclei, 7, box, (1.0, 1.0, 1.0)) == [3]
    assert _loop_free(cells == 3) and not (cells == 7).any()


def test_every_watershed_of_notebook_g_keeps_its_cells_loop_free():
    """The rule holds everywhere G makes or edits cells: the crop preview and
    the full volume (watershed_inputs.flood), the small-label resegmentation,
    the large-label split and the per-cell resegmentation."""
    import inspect
    import json

    import cell_segmentation as cs
    import watershed_inputs as wi

    root = Path(__file__).resolve().parent.parent
    notebook = json.loads((root / "notebooks" / "morphisto" / "G_cell_segmentation.ipynb")
                          .read_text(encoding="utf-8"))
    code = "\n".join("".join(c["source"]) for c in notebook["cells"]
                     if c["cell_type"] == "code")
    sources = [code] + [inspect.getsource(f) for f in (
        wi.flood, cs.local_watershed_resegment, cs.SmallLabelReviewer._resegment_pair)]
    for source in sources:
        plain = source.replace("topology_flood.watershed(", "")
        assert "sk_seg.watershed(" not in plain and "segmentation.watershed(" not in plain


# ----------------------------------------------------------------------------
# Rules, each optional
# ----------------------------------------------------------------------------

def test_without_the_loop_rule_it_floods_as_skimage_does():
    mask, landscape = _around_an_obstacle((21, 21))
    seeds = np.zeros(mask.shape, np.int32)
    seeds[10, 2] = 1
    cells = tf.watershed(landscape, seeds, mask, loop_free=False)
    npt.assert_array_equal(cells, sk_watershed(landscape, seeds, mask=mask))
    assert not _loop_free(cells == 1)                     # the ring closes


def _corridor():
    """A bright cell (x < 10), a dim gap (x 10 - 12), a bright unseeded
    neighbour beyond; its nucleus (x 2 - 4) dim, as Cellpose has it."""
    shape = (3, 9, 30)
    signal = np.full(shape, 0.9, np.float32)
    signal[..., 10:13] = 0.3
    nucleus = np.zeros(shape, np.int32)
    nucleus[:, 3:6, 2:5] = 1
    signal[nucleus > 0] = 0.1
    seeds = nucleus.copy()
    landscape = (1.0 - signal).astype(np.float32)
    return signal, nucleus, seeds, landscape, np.ones(shape, bool)


def test_a_cell_stops_where_its_signal_falls_below_its_own_level():
    signal, nucleus, seeds, landscape, mask = _corridor()
    free = tf.watershed(landscape, seeds, mask)
    assert (free[..., 20:] == 1).all()                     # floods the neighbour
    rules = tf.CellRules(signal=signal, floor=np.array([0.0, 0.45]), own=nucleus)
    held = tf.watershed(landscape, seeds, mask, rules=rules)
    assert (held[..., :10] == 1).all()                     # its own nucleus included
    assert not (held[..., 10:] == 1).any()                 # not across the dim gap


def _elongated(strength, elongation):
    shape = (1, 61, 61)
    signal = np.full(shape, 0.8, np.float32)
    seeds = np.zeros(shape, np.int32)
    seeds[0, 30, 25:36] = 1                                # along x
    rules = tf.CellRules(signal=signal, floor=np.array([0.0, 0.5]),
                         centre=np.array([[0.0, 0.0], [30.0, 30.0]]),
                         axis=np.array([[0.0, 0.0], [0.0, 1.0]]),
                         elongation=np.array([0.0, elongation]), strength=strength,
                         spacing=(1.0, 1.0, 1.0))
    return tf.watershed(np.zeros(shape, np.float32), seeds, np.ones(shape, bool),
                        rules=rules)[0]


def test_an_elongated_nucleus_reaches_further_along_its_axis():
    # signal x exp(-d / 10 um) >= floor: d <= 10 ln(0.8 / 0.5) um, the distance
    # from the nucleus counted (1 - elongation) along its axis, fully across
    reach = 10.0 * np.log(0.8 / 0.5)
    cell = _elongated(strength=1.0, elongation=0.8) == 1
    rows, columns = np.flatnonzero(cell.any(axis=1)), np.flatnonzero(cell.any(axis=0))
    assert abs((rows.max() - 30) - reach) <= 1 and abs((30 - rows.min()) - reach) <= 1
    assert abs((columns.max() - 30) - min(reach / 0.2, 30)) <= 1
    assert (_elongated(strength=0.0, elongation=0.8) == 1).all()   # rule off


def test_a_round_nucleus_reaches_alike_all_around_and_no_further():
    # no cell is free of the rule: a round one would else flood around the others
    reach = 10.0 * np.log(0.8 / 0.5)
    cell = _elongated(strength=1.0, elongation=0.0) == 1
    cell[30, 25:36] = False                                # the seed: a line, given
    yy, xx = np.nonzero(cell)
    assert np.hypot(yy - 30, xx - 30).max() <= reach + 1
    assert abs(np.abs(yy - 30).max() - reach) <= 1


def test_the_rules_hold_in_planes_at_their_place_in_the_stack():
    shape = (2, 41, 41)
    signal = np.full(shape, 0.8, np.float32)
    seeds = np.zeros(shape, np.int32)
    seeds[:, 20, 15:26] = 1
    rules = tf.CellRules(signal=signal, floor=np.array([0.0, 0.5]),
                         centre=np.array([[0.0, 0.0], [20.0, 20.0]]),
                         axis=np.array([[0.0, 0.0], [0.0, 1.0]]),
                         elongation=np.array([0.0, 0.8]), strength=1.0,
                         spacing=(1.0, 1.0, 1.0))
    whole = tf.watershed(np.zeros(shape, np.float32), seeds, np.ones(shape, bool),
                         rules=rules)
    plane = tf.watershed(np.zeros(shape[1:], np.float32), seeds[1], np.ones(shape[1:], bool),
                         rules=rules.plane(1))
    npt.assert_array_equal(plane, whole[1])
    # a crop: the same cells where it lies
    crop = (slice(0, 2), slice(5, 41), slice(3, 41))
    part = tf.watershed(np.zeros(shape, np.float32)[crop], seeds[crop],
                        np.ones(shape, bool)[crop], rules=rules.crop(crop))
    npt.assert_array_equal(part == 1, (whole == 1)[crop])


def test_a_cell_floods_its_own_flow_basins_first():
    # two basins (Cellpose cells) parted along a curved line; on a flat
    # landscape the plain border is the straight midline
    shape = (1, 41, 61)
    yy, xx = np.indices(shape[1:])
    left = xx < 30 + 6 * np.sin(2 * np.pi * yy / 41)
    basins = np.where(left, 1, 2)[None].astype(np.int32)
    seeds = np.zeros(shape, np.int32)
    seeds[0, 18:23, 8:13], seeds[0, 18:23, 48:53] = 1, 2
    flat, mask = np.zeros(shape, np.float32), np.ones(shape, bool)
    plain = tf.watershed(flat, seeds, mask)[0]
    rules = tf.CellRules(basins=basins, basin_keys=np.array([1 * 3 + 1, 2 * 3 + 2]),
                         basin_count=3, follow_flows=1.0)
    followed = tf.watershed(flat, seeds, mask, rules=rules)[0]
    truth = np.where(left, 1, 2)
    assert (plain == truth).mean() < 0.95
    assert (followed == truth).mean() > 0.98
