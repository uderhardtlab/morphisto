"""Tests for src/cellpose_network.py: the Cellpose network pass notebooks F
and G share, and its output saved next to the image for either to reuse.

The network is replaced by a stand-in whose output at a voxel depends on that
voxel alone, so Z chunks (2D) and XY tiles (3D) must reassemble to exactly the
whole-volume result.
"""
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import numpy.testing as npt
import pytest

import cellpose_network as cn


class LocalModel:
    """Stands in for ``CellposeModel``: cell probability = channel 0 minus
    channel 1, flow component i = (i + 1) * channel 0 -- voxel-local, and
    squeezed like Cellpose's own output."""

    def __init__(self):
        self.calls = []

    def eval(self, x, channel_axis=None, z_axis=None, do_3D=False, normalize=True,
             compute_masks=True, **kwargs):
        import logging
        self.calls.append(dict(shape=x.shape, channel_axis=channel_axis, z_axis=z_axis,
                               do_3D=do_3D, normalize=normalize,
                               compute_masks=compute_masks,
                               log_level=logging.getLogger('cellpose').getEffectiveLevel(),
                               **kwargs))
        img = np.moveaxis(np.asarray(x, np.float32), channel_axis, 0)
        cellprob = img[0] - img[1]
        flows = np.stack([img[0] * (i + 1) for i in range(3 if do_3D else 2)])
        return np.zeros(0), [None, flows.squeeze(), cellprob.squeeze()], None


def _volumes(shape=(7, 40, 52), seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 1000, shape).astype(np.uint16),
            rng.integers(0, 500, shape).astype(np.uint16)]


def _reference(volumes, ranges, n_flows):
    norm = [(v.astype(np.float32) - lo) / (hi - lo) for v, (lo, hi) in zip(volumes, ranges)]
    flows = np.stack([norm[0] * (i + 1) for i in range(n_flows)])
    return norm[0] - norm[1], flows


# ----------------------------------------------------------------------------
# Network input
# ----------------------------------------------------------------------------

def test_network_input_scales_each_channel_and_pads_to_three():
    volumes = _volumes()
    ranges = [(100.0, 900.0), (0.0, 400.0)]
    x = cn.network_input(volumes, ranges, (slice(2, 5),))
    assert x.shape == (3, 3, 40, 52) and x.dtype == np.float32
    npt.assert_allclose(x[:, 0], (volumes[0][2:5] - 100.0) / 800.0, rtol=1e-6)
    npt.assert_allclose(x[:, 1], volumes[1][2:5] / 400.0, rtol=1e-6)
    assert not x[:, 2].any()


def test_more_than_three_inputs_are_rejected():
    volumes = _volumes() * 2
    with pytest.raises(ValueError, match='at most 3'):
        cn.network_input(volumes, [(0.0, 1.0)] * 4, (slice(0, 1),))


def test_input_ranges_are_the_tissue_ranges():
    from normalization import tissue_range
    volumes = _volumes()
    assert cn.input_ranges(volumes) == [tissue_range(v) for v in volumes]


# ----------------------------------------------------------------------------
# Network pass: 2D slices and 3D tiles
# ----------------------------------------------------------------------------

@pytest.mark.parametrize('budget_gb', [1e-9, 1.0])      # one slice / all at once
def test_2d_pass_reassembles_the_volume(budget_gb):
    volumes = _volumes()
    ranges = cn.input_ranges(volumes)
    model = LocalModel()
    cellprob, flows = cn.run_network(model, volumes, ranges, mode='2d',
                                      budget_gb=budget_gb)
    ref_prob, ref_flows = _reference(volumes, ranges, 2)
    assert cellprob.dtype == flows.dtype == np.float16
    assert flows.shape == (2, 7, 40, 52)
    npt.assert_allclose(cellprob, ref_prob, rtol=2e-3, atol=2e-3)
    npt.assert_allclose(flows, ref_flows, rtol=2e-3, atol=2e-3)
    call = model.calls[0]
    assert (call['do_3D'], call['channel_axis'], call['z_axis'], call['normalize'],
            call['compute_masks'], call['tile_overlap']) == (False, 1, None, False, False,
                                                             cn.TILE_OVERLAP)
    assert len(model.calls) == (7 if budget_gb < 1e-3 else 1)


def test_tile_overlap_defaults_to_half_a_tile():
    assert cn.TILE_OVERLAP == 0.5


def test_2d_pass_names_its_slice_batches_when_there_are_several():
    volumes = _volumes(shape=(3, 8, 8))
    ranges = cn.input_ranges(volumes)
    lines = []
    cn.run_network(LocalModel(), volumes, ranges, mode='2d', budget_gb=1e-9,
                    log=lines.append)
    assert lines == ['Slices 1-1 of 3', 'Slices 2-2 of 3', 'Slices 3-3 of 3']
    lines.clear()
    cn.run_network(LocalModel(), volumes, ranges, mode='2d', budget_gb=1.0,
                    log=lines.append)
    assert lines == []                       # one call: Cellpose's own log says it all


def test_without_a_budget_the_pass_takes_its_share_of_the_available_ram(monkeypatch):
    volumes = _volumes(shape=(3, 8, 8))
    ranges = cn.input_ranges(volumes)
    output_gb = (1 + 2) * 2 * 3 * 8 * 8 / 1e9           # float16 cellprob, 2 flows
    slice_gb = cn.BYTES_PER_VOXEL_2D * 8 * 8 / 1e9
    available = (output_gb + 2.5 * slice_gb) / cn.RAM_SHARE     # two slices fit
    monkeypatch.setattr(cn, 'available_ram_gb', lambda: available)
    model = LocalModel()
    lines = []
    cn.run_network(model, volumes, ranges, mode='2d', log=lines.append)
    assert [c['shape'][0] for c in model.calls] == [2, 1]
    assert lines[0].startswith('RAM budget') and 'available' in lines[0]
    assert lines[1:] == ['Slices 1-2 of 3', 'Slices 3-3 of 3']


def test_with_almost_no_ram_available_the_pass_runs_in_its_smallest_pieces(monkeypatch):
    monkeypatch.setattr(cn, 'available_ram_gb', lambda: 0.0)
    volumes = _volumes(shape=(3, 8, 8))
    model = LocalModel()
    cn.run_network(model, volumes, cn.input_ranges(volumes), mode='2d')
    assert [c['shape'][0] for c in model.calls] == [1, 1, 1]


def test_cellpose_logs_its_progress_during_the_pass():
    """As in notebook E: Cellpose's INFO log (planes, tqdm counts) is shown
    while the network runs; the logger's level is restored afterwards."""
    import logging
    log = logging.getLogger('cellpose')
    log.setLevel(logging.WARNING)
    volumes = _volumes(shape=(2, 8, 8))
    model = LocalModel()
    for mode in ('2d', '3d'):
        cn.run_network(model, volumes, cn.input_ranges(volumes), mode=mode)
    assert all(c['log_level'] == logging.INFO for c in model.calls)
    assert log.level == logging.WARNING


def test_3d_pass_reassembles_the_volume_from_tiles():
    volumes = _volumes(shape=(4, 300, 520))
    ranges = cn.input_ranges(volumes)
    model = LocalModel()
    lines = []
    cellprob, flows = cn.run_network(model, volumes, ranges, mode='3d',
                                      anisotropy=2.0, diameter=15.0, budget_gb=1e-9,
                                      tile_overlap=0.3, log=lines.append)
    assert all(c['tile_overlap'] == 0.3 for c in model.calls)
    assert lines and 'XY tiles' in lines[0]
    assert lines[1:] == [f'Tile {k}/{len(model.calls)}: ' + span for k, span in enumerate(
        [f'Y {y0}-{y1}, X {x0}-{x1}' for y0, y1 in cn.plan_tiles_3d(
            (4, 300, 520), 2.0, 15.0, 1.0)[0] for x0, x1 in cn.plan_tiles_3d(
            (4, 300, 520), 2.0, 15.0, 1.0)[1]], 1)]
    ref_prob, ref_flows = _reference(volumes, ranges, 3)
    assert flows.shape == (3, 4, 300, 520)
    npt.assert_allclose(cellprob, ref_prob, rtol=2e-3, atol=2e-3)
    npt.assert_allclose(flows, ref_flows, rtol=2e-3, atol=2e-3)
    assert len(model.calls) > 1                              # tiled
    call = model.calls[0]
    assert (call['do_3D'], call['channel_axis'], call['z_axis'], call['anisotropy'],
            call['diameter']) == (True, 1, 0, 2.0, 15.0)
    assert all(c['shape'][0] == 4 for c in model.calls)     # full Z per tile


def test_kept_spans_split_overlaps_at_their_middle():
    crops = [(0, 256), (128, 384), (244, 500)]
    spans = cn.kept_spans(crops, 500)
    assert spans == [(0, 192), (192, 314), (314, 500)]
    for (a, b), (s, e) in zip(spans, crops):
        assert s <= a < b <= e


def _tiles(y_crops, x_crops):
    return [(b - a, d - c) for a, b in y_crops for c, d in x_crops]


@pytest.mark.parametrize('budget', [8e9, 32e9, 64e9])
def test_3d_tiles_fit_the_ram_budget_and_overlap_minimally(budget):
    shape, aniso = (134, 1382, 2692), 4.3
    y_crops, x_crops = cn.plan_tiles_3d(shape, aniso, 0.0, budget)
    assert all(cn.estimate_3d_bytes((shape[0], ty, tx), aniso, 0.0) <= budget
               for ty, tx in _tiles(y_crops, x_crops))
    for crops, n in ((y_crops, shape[1]), (x_crops, shape[2])):
        assert crops[0][0] == 0 and crops[-1][1] == n
        for (_, end), (start, _) in zip(crops, crops[1:]):
            assert cn.OVERLAP <= end - start <= cn.OVERLAP + 2


def test_3d_tiles_are_fewer_for_a_larger_budget():
    shape, aniso = (134, 1382, 2692), 4.3
    counts = [len(_tiles(*cn.plan_tiles_3d(shape, aniso, 0.0, b)))
              for b in (8e9, 32e9, 64e9, 200e9)]
    assert counts == sorted(counts, reverse=True) and counts[0] > counts[-1] == 1


def test_3d_tiles_shrink_to_the_smallest_for_a_tiny_budget():
    y_crops, x_crops = cn.plan_tiles_3d((134, 1382, 2692), 4.3, 0.0, 1.0)
    assert all(ty <= cn.MIN_TILE and tx <= cn.MIN_TILE
               for ty, tx in _tiles(y_crops, x_crops))


# ----------------------------------------------------------------------------
# Saved output, shared by the notebooks
# ----------------------------------------------------------------------------

def _source(tmp_path, name='stack.ims'):
    path = tmp_path / name
    path.write_bytes(b'image')
    return path


def _loader(loads):
    def load(name):
        loads.append(name)
        return LocalModel()
    return load


def test_output_is_saved_next_to_the_image_and_reused(tmp_path):
    source = _source(tmp_path)
    volumes = dict(zip(['c0', 'c2'], _volumes()))
    loads, lines = [], []
    first = cn.network_output(volumes, source, mode='2d', budget_gb=1.0,
                              loader=_loader(loads), log=lines.append)
    assert (tmp_path / 'cellpose_network' / 'stack_cp2d_c0,c2.npz').is_file()
    assert loads == ['cpsam'] and first[0].dtype == first[1].dtype == np.float16
    lines.clear()
    # the other notebook, with the path spelled its way
    again = cn.network_output(volumes, str(source).replace('\\', '/'), mode='2d',
                              loader=_loader(loads), log=lines.append)
    assert loads == ['cpsam']                                # network skipped
    assert any('skipped' in line for line in lines)
    for a, b in zip(again, first):
        npt.assert_array_equal(a, b)


@pytest.mark.parametrize('change', [dict(mode='2d'), dict(model='cpsam_v2'),
                                    dict(diameter=17.0), dict(tile_overlap=0.1),
                                    dict(anisotropy=2.0)])
def test_other_settings_compute_again(tmp_path, change):
    source = _source(tmp_path)
    volumes = dict(zip(['c0', 'c2'], _volumes()))
    loads = []
    base = dict(mode='3d', anisotropy=4.0, budget_gb=1.0, loader=_loader(loads))
    cn.network_output(volumes, source, **base)
    cn.network_output(volumes, source, **base)
    assert len(loads) == 1
    cn.network_output(volumes, source, **{**base, **change})
    assert len(loads) == 2


def test_other_input_data_computes_again(tmp_path):
    source = _source(tmp_path)
    volumes = dict(zip(['c0', 'c2'], _volumes()))
    loads = []
    cn.network_output(volumes, source, budget_gb=1.0, loader=_loader(loads))
    brighter = {name: v + 300 for name, v in volumes.items()}
    cn.network_output(brighter, source, budget_gb=1.0, loader=_loader(loads))
    assert len(loads) == 2


def test_given_ranges_scale_the_input_and_sign_the_output(tmp_path):
    source = _source(tmp_path)
    volumes = {'c0': _volumes()[0]}
    loads = []
    cellprob, _ = cn.network_output(volumes, source, ranges=[(0.0, 1000.0)],
                                    budget_gb=1.0, loader=_loader(loads))
    npt.assert_allclose(cellprob, volumes['c0'] / 1000.0, rtol=2e-3, atol=2e-3)
    cn.network_output(volumes, source, budget_gb=1.0, loader=_loader(loads))
    assert len(loads) == 2                                   # own ranges: other output


def test_without_reuse_nothing_is_read_or_saved(tmp_path):
    source = _source(tmp_path)
    volumes = {'c0': _volumes()[0]}
    loads = []
    cn.network_output(volumes, source, reuse=False, budget_gb=1.0, loader=_loader(loads))
    assert not (tmp_path / 'cellpose_network').exists()
    cn.network_output(volumes, source, budget_gb=1.0, loader=_loader(loads))
    cn.network_output(volumes, source, reuse=False, budget_gb=1.0, loader=_loader(loads))
    assert len(loads) == 3


def test_saved_output_is_found_by_its_signature(tmp_path):
    source = _source(tmp_path)
    volumes = {'c0': _volumes()[0]}
    options = dict(mode='3d', model='cpsam', diameter=0.0, anisotropy=4.0,
                   tile_overlap=cn.TILE_OVERLAP)
    signature = cn.signature(source, ['c0'], cn.input_ranges(list(volumes.values())),
                             volumes['c0'].shape, **options)
    assert cn.load_saved(source, ['c0'], '3d', signature) is None
    cellprob, flows = cn.network_output(volumes, source, budget_gb=1.0,
                                        loader=_loader([]), **options)
    found = cn.load_saved(source, ['c0'], '3d', signature)
    npt.assert_array_equal(found[0], cellprob)
    npt.assert_array_equal(found[1], flows)


def test_signature_ignores_how_paths_are_spelled(tmp_path):
    source = _source(tmp_path)
    weights = _source(tmp_path, 'mine')
    settings = dict(inputs=['c0'], ranges=[(0.0, 1.0)], shape=(2, 3, 4), mode='3d',
                    diameter=0.0, anisotropy=4.0, tile_overlap=0.5)
    mine = cn.signature(source, model=str(weights), **settings)
    assert mine == cn.signature(str(source).replace('\\', '/'),
                                model=str(weights).replace('\\', '/'), **settings)
    assert cn.signature(source, model='cpsam_v2', **settings) != mine


def test_anisotropy_comes_from_the_voxel_size_of_the_file(tmp_path):
    from ims_writer import write_ims
    path = tmp_path / 'stack.ims'
    write_ims(path, np.zeros((1, 4, 8, 8), np.uint16), voxel_um=(2.0, 0.46126, 0.46126),
              build_pyramid=False)
    assert cn.file_anisotropy(path) == 4.336
    assert cn.file_anisotropy(path, spacing=(2.0, 0.5, 0.5)) == 4.336    # the file wins
    assert cn.file_anisotropy(tmp_path / 'other.tif', spacing=(2.0, 0.5, 0.5)) == 4.0
    assert cn.file_anisotropy(None, spacing=(2.0, 0.5, 0.5)) == 4.0
    assert cn.file_anisotropy(tmp_path / 'other.tif') == 1.0
