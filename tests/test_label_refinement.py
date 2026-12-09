"""Tests for label_refinement: connect split labels, fill labels to the nucleus."""
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pytest
from scipy import ndimage as ndi

import label_refinement as lr

ISO = (1.0, 1.0, 1.0)


def _n_pieces(labels, lid):
    return ndi.label(labels == lid)[1]


def _ball(shape, centre, radius, spacing=ISO):
    grids = np.ogrid[tuple(slice(0, n) for n in shape)]
    d2 = sum(((g - c) * s) ** 2 for g, c, s in zip(grids, centre, spacing))
    return d2 <= radius ** 2


class TestConnect:
    def test_gap_is_bridged(self):
        labels = np.zeros((9, 20, 30), np.uint16)
        labels[3:6, 8:12, 4:10] = 1
        labels[3:6, 8:12, 14:20] = 1                       # same id, 4-voxel gap
        out = labels.copy()
        res = lr.connect_components(out, ISO, bridge_radius_um=0.0)
        assert _n_pieces(out, 1) == 1
        assert res.split == [1] and res.unconnected == []
        assert 1 <= res.voxels <= 6                        # a direct line, no detour
        assert len(res.bridges) == 1 and res.bridges[0][0] == 1

    def test_diagonal_contact_counts_as_split(self):
        labels = np.zeros((5, 10, 10), np.uint16)
        labels[2, 3, 3] = 1
        labels[2, 4, 4] = 1                                # edge contact only
        res = lr.connect_components(labels, ISO, bridge_radius_um=0.0)
        assert res.split == [1] and _n_pieces(labels, 1) == 1

    def test_bridge_routes_around_other_labels(self):
        labels = np.zeros((7, 20, 20), np.uint16)
        labels[:, 5:15, 9:11] = 2                          # wall of label 2
        labels[2:5, 8:12, 3:6] = 1
        labels[2:5, 8:12, 14:17] = 1
        wall = labels == 2
        res = lr.connect_components(labels, ISO, bridge_radius_um=0.0)
        assert _n_pieces(labels, 1) == 1
        assert np.array_equal(labels == 2, wall)           # label 2 untouched
        assert res.unconnected == []

    def test_unreachable_piece_is_removed(self):
        labels = np.zeros((9, 15, 15), np.uint16)
        labels[1:8, 2:13, 2:13] = 2
        labels[3:6, 5:10, 5:10] = 0
        labels[4, 7, 7] = 1                                # enclosed in label 2
        labels[0, 0, 0:3] = 1
        expected = labels.copy()
        expected[4, 7, 7] = 0                              # largest piece stays
        res = lr.connect_components(labels, ISO, bridge_radius_um=0.0)
        assert res.unconnected == [1] and res.removed == 1
        assert np.array_equal(labels, expected)

    def test_tube_stays_on_the_path_side_of_a_wall(self):
        labels = np.zeros((5, 20, 20), np.uint16)
        labels[:, :, 10] = 2                               # one-voxel wall
        labels[2, 2, 8] = labels[2, 17, 8] = 1             # path runs along x = 8
        res = lr.connect_components(labels, ISO, bridge_radius_um=3.0)
        assert _n_pieces(labels, 1) == 1 and res.unconnected == []
        assert not (labels[:, :, 11:] == 1).any()          # nothing beyond the wall

    def test_tube_radius_respects_anisotropy(self):
        labels = np.zeros((9, 21, 31), np.uint16)
        labels[4, 10, 5:10] = 1
        labels[4, 10, 20:25] = 1
        lr.connect_components(labels, (2.0, 1.0, 1.0), bridge_radius_um=2.0)
        mid = labels[:, :, 15] == 1
        assert mid[4].sum() == 5                           # +-2 voxels in Y
        assert mid[:, 10].sum() == 3                       # +-1 plane in Z


class TestFill:
    def test_cellprob_fills_nucleus_within_reach(self):
        shape = (21, 41, 41)
        nucleus = _ball(shape, (10, 20, 20), 8)
        cellprob = np.where(nucleus, 3.0, -5.0).astype(np.float32)
        labels = (_ball(shape, (10, 20, 20), 4) * 1).astype(np.uint16)
        out = lr.fill_labels(labels, ISO, 'cellprob', max_grow_um=8.0,
                             cellprob=cellprob, cellprob_threshold=0.0)
        assert np.array_equal(out == 1, nucleus)

    def test_growth_is_limited(self):
        shape = (21, 41, 41)
        cellprob = np.full(shape, 3.0, np.float32)
        labels = np.zeros(shape, np.uint16)
        labels[10, 20, 20] = 1
        out = lr.fill_labels(labels, (2.0, 1.0, 1.0), 'cellprob', max_grow_um=4.0,
                             cellprob=cellprob, cellprob_threshold=0.0)
        zz, yy, xx = np.nonzero(out == 1)
        assert yy.min() == 16 and yy.max() == 24           # 4 um = 4 voxels in Y
        assert zz.min() == 8 and zz.max() == 12            # 4 um = 2 planes in Z

    def test_z_step_reached_when_xy_steps_round_down(self):
        # 2 um = 4.3 XY steps of 0.46 um, rounded to 4 (1.85 um); Z must still
        # grow by its one 2 um plane
        cellprob = np.full((7, 21, 21), 3.0, np.float32)
        labels = np.zeros(cellprob.shape, np.uint16)
        labels[3, 10, 10] = 1
        out = lr.fill_labels(labels, (2.0, 0.461, 0.461), 'cellprob', max_grow_um=2.0,
                             cellprob=cellprob, cellprob_threshold=0.0)
        zz = np.nonzero(out == 1)[0]
        assert zz.min() == 2 and zz.max() == 4
        out = lr.fill_labels(labels, (2.0, 0.461, 0.461), 'cellprob', max_grow_um=1.9,
                             cellprob=cellprob, cellprob_threshold=0.0)
        assert (np.nonzero(out == 1)[0] == 3).all()

    def test_neighbours_are_not_overwritten_and_compete(self):
        shape = (5, 20, 40)
        cellprob = np.full(shape, 3.0, np.float32)
        labels = np.zeros(shape, np.uint16)
        labels[:, :, 10] = 1
        labels[:, :, 20] = 2
        out = lr.fill_labels(labels, ISO, 'cellprob', max_grow_um=20.0,
                             cellprob=cellprob, cellprob_threshold=0.0)
        assert (out[:, :, 10] == 1).all() and (out[:, :, 20] == 2).all()
        assert (out[:, :, 11:15] == 1).all() and (out[:, :, 16:20] == 2).all()

    def test_stain_half_way_between_background_and_nucleus(self):
        shape = (21, 41, 41)
        image = np.full(shape, 100.0, np.float32)
        image[_ball(shape, (10, 20, 20), 8)] = 300.0       # nucleus
        image[_ball(shape, (10, 20, 20), 3)] = 1000.0      # bright core
        labels = _ball(shape, (10, 20, 20), 3).astype(np.uint16)
        # mean 1000, background 100 -> level 0.5 needs 550: no growth;
        # level 0.15 needs 235: fills the nucleus
        out_strict = lr.fill_labels(labels, ISO, 'intensity', 10.0, image=image,
                                    stain_level=0.5, smooth=0)
        out_loose = lr.fill_labels(labels, ISO, 'intensity', 10.0, image=image,
                                   stain_level=0.15, smooth=0)
        assert np.array_equal(out_strict, labels)
        nucleus = _ball(shape, (10, 20, 20), 8)
        overlap = (out_loose == 1) & nucleus
        assert overlap.sum() >= 0.97 * nucleus.sum()
        assert not ((out_loose == 1) & ~nucleus).any()

    def test_both_needs_agreement(self):
        shape = (11, 30, 30)
        image = np.full(shape, 100.0, np.float32)
        image[:, :, :10] = 500.0                           # stained left third
        cellprob = np.full(shape, -5.0, np.float32)
        cellprob[:, :20, :] = 3.0                          # probable top part
        labels = np.zeros(shape, np.uint16)
        labels[5, 10, 5] = 1
        out = lr.fill_labels(labels, ISO, 'both', 30.0, cellprob=cellprob,
                             cellprob_threshold=0.0, image=image, stain_level=0.5)
        grown = out == 1
        assert grown.any()
        assert not grown[:, :, 10:].any() and not grown[:, 20:, :].any()

    def test_slab_size_does_not_change_result(self):
        rng = np.random.default_rng(3)
        shape = (40, 30, 30)
        cellprob = ndi.gaussian_filter(rng.normal(size=shape), 2).astype(np.float32)
        labels = np.zeros(shape, np.uint16)
        for lid in range(1, 30):
            labels[tuple(rng.integers(0, n) for n in shape)] = lid
        kw = dict(spacing=(2.0, 1.0, 1.0), signal='cellprob', max_grow_um=6.0,
                  cellprob=cellprob, cellprob_threshold=-0.05)
        a = lr.fill_labels(labels, slab=4, **kw)
        b = lr.fill_labels(labels, slab=64, **kw)
        assert np.array_equal(a, b)


def _missing_planes(n=6, seed=0):
    """Nuclei whose labels lack the central plane (two pieces each), like
    anisotropic Cellpose output; cellprob covers the whole nucleus."""
    rng = np.random.default_rng(seed)
    shape = (15, 60, 90)
    labels = np.zeros(shape, np.uint16)
    nucleus = np.zeros(shape, bool)
    for lid in range(1, n + 1):
        c = (7, 12 + 18 * ((lid - 1) // 4), 12 + 22 * ((lid - 1) % 4))
        ball = _ball(shape, c, 8, spacing=(2.0, 1.0, 1.0))
        nucleus |= ball
        piece = ball.copy()
        piece[c[0]] = False                                # central plane missing
        labels[piece] = lid
    cellprob = np.where(nucleus, 3.0, -3.0).astype(np.float32)
    image = (np.where(nucleus, 400.0, 100.0) + rng.normal(0, 5, shape)).astype(np.float32)
    return labels, cellprob, image


GPU = lr.gpu_available()


@pytest.mark.skipif(not GPU, reason='no usable GPU')
@pytest.mark.parametrize('signal', lr.SIGNALS)
def test_gpu_fill_matches_cpu(signal):
    rng = np.random.default_rng(5)
    shape = (30, 40, 50)
    cellprob = ndi.gaussian_filter(rng.normal(size=shape), 2).astype(np.float32)
    image = (ndi.gaussian_filter(rng.random(shape), 1.5) * 1000).astype(np.uint16)
    labels = np.zeros(shape, np.uint16)
    for lid in range(1, 40):
        labels[tuple(rng.integers(0, n) for n in shape)] = lid
    kw = dict(spacing=(2.0, 0.5, 0.5), signal=signal, max_grow_um=2.0, cellprob=cellprob,
              cellprob_threshold=-0.05, image=image, stain_level=0.3, smooth=0)
    assert np.array_equal(lr.fill_labels(labels, gpu=False, **kw),
                          lr.fill_labels(labels, gpu=True, **kw))
    kw['smooth'] = 1.0                                     # float rounding may differ
    differ = lr.fill_labels(labels, gpu=False, **kw) != lr.fill_labels(labels, gpu=True, **kw)
    assert differ.mean() < 1e-3


def test_parallel_matches_sequential():
    labels, cellprob, image = _missing_planes()
    labels[5, 12, 34] = 1                                  # stray voxel inside label 2
    kw = dict(spacing=(2.0, 1.0, 1.0), signal='both', max_grow_um=2.0, cellprob=cellprob,
              cellprob_threshold=0.0, image=image)
    seq, rep_seq = lr.refine_labels(labels, processes=1, **kw)
    par, rep_par = lr.refine_labels(labels, processes=2, **kw)
    assert np.array_equal(seq, par)
    assert rep_seq.split == rep_par.split == list(range(1, 7))
    assert '2 processes' in rep_par.engine and 'connect' in rep_par.timings
    # one object per label: same ids, each in one piece; the stray voxel went
    # to the label around it
    assert np.array_equal(np.unique(par), np.unique(labels))
    assert lr.find_split_labels(par) == []
    assert rep_par.unconnected == [1] and par[5, 12, 34] == 2
    assert 'removed' in rep_par.summary()


def test_parallel_bridges_that_collide_are_redone():
    labels = np.zeros((5, 11, 11), np.uint16)
    labels[2, 5, 4] = labels[2, 5, 6] = 1                  # both need voxel (2, 5, 5)
    labels[2, 4, 5] = labels[2, 6, 5] = 2
    res = lr.connect_components(labels, ISO, 0.0, pool=lr._process_pool(2))
    assert res.split == [1, 2] and res.unconnected == []
    assert lr.find_split_labels(labels) == []


class TestRefine:
    def test_split_and_underfilled_label(self):
        shape = (21, 41, 41)
        nucleus = _ball(shape, (10, 20, 20), 8)
        cellprob = np.where(nucleus, 3.0, -5.0).astype(np.float32)
        labels = np.zeros(shape, np.uint16)
        labels[_ball(shape, (10, 20, 15), 2)] = 1
        labels[_ball(shape, (10, 20, 25), 2)] = 1          # same nucleus, two pieces
        refined, report = lr.refine_labels(labels, ISO, 'cellprob', max_grow_um=14.0,
                                           cellprob=cellprob, cellprob_threshold=0.0)
        assert _n_pieces(refined, 1) == 1
        assert ((refined == 1) & nucleus).sum() >= 0.97 * nucleus.sum()
        assert report.split == [1] and report.unconnected == []
        assert report.voxels_grown > 0 and report.n_grown == 1
        assert labels.max() == 1 and _n_pieces(labels, 1) == 2   # input untouched
        assert 'split' in report.summary()

    def test_holes_are_filled_but_not_pockets_with_other_labels(self):
        labels = np.zeros((7, 20, 20), np.uint16)
        labels[1:6, 3:12, 3:12] = 1
        labels[2:5, 6:9, 6:9] = 0                          # hole
        labels[1:6, 13:18, 3:12] = 1
        labels[2:5, 14:17, 5:9] = 0
        labels[2:5, 15, 6] = 2                             # pocket holding label 2
        cellprob = np.full(labels.shape, -5.0, np.float32)
        refined, report = lr.refine_labels(labels, ISO, 'cellprob', max_grow_um=1.0,
                                           cellprob=cellprob, cellprob_threshold=0.0,
                                           bridge_radius_um=0.0)
        assert (refined[2:5, 6:9, 6:9] == 1).all()
        assert (refined[2:5, 14:17, 5:9] != 1).all()
        assert report.voxels_holes == 27

    def test_tidy_leaves_one_piece_per_label(self):
        reference = np.zeros((5, 12, 20), np.uint16)
        reference[1:4, 2:6, 2:8] = 1                       # main body
        reference[2, 3, 14:16] = 1                         # separate piece, kept before
        grown = reference.copy()
        grown[2, 9, 9] = 1                                 # cut-off growth
        holes, dropped = lr._tidy(grown, reference)
        assert np.unique(grown).tolist() == [0, 1]
        assert _n_pieces(grown, 1) == 1 and dropped == 3
        assert (grown == 1).sum() == 4 * 6 * 3

    def test_rejects_missing_signal(self):
        labels = np.zeros((3, 5, 5), np.uint16)
        with pytest.raises(ValueError):
            lr.refine_labels(labels, ISO, 'cellprob')
        with pytest.raises(ValueError):
            lr.refine_labels(labels, ISO, 'intensity', cellprob=np.zeros(labels.shape))
