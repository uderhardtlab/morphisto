"""Tests for src/classifier_cellpose.py: Cellpose cell probability and flow
convergence as marker volumes of the nucleus classifier (F).

The network is replaced by a stand-in whose output at a voxel depends on that
voxel alone, so Z chunks (2D) and XY tiles (3D) must reassemble to exactly the
whole-volume result.  One test runs the real cpsam network on GPU.
"""
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root), str(_root / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import numpy.testing as npt
import pytest

import cellpose_network as cn
import classifier_cellpose as ccp
from test_cellpose_network import LocalModel, _reference, _volumes
from interactive_classifier import InteractiveCellClassifier


def _radial_flow(shape, centre, spacing=(1.0, 1.0, 1.0), inward=True, reach=np.inf):
    """Unit flows (Z, Y, X components, um-like units) pointing at *centre*."""
    grids = np.indices(shape).astype(np.float64)
    offset = np.stack([(g - c) * s for g, c, s in zip(grids, centre, spacing)])
    r = np.sqrt((offset ** 2).sum(axis=0))
    unit = np.where(r > 0, offset / np.maximum(r, 1e-9), 0.0)
    unit[:, r > reach] = 0.0
    return (-unit if inward else unit), r


# ----------------------------------------------------------------------------
# Flow convergence and cell probability
# ----------------------------------------------------------------------------

def test_convergence_of_inward_flow_in_a_plane_is_one_over_r():
    flow, r = _radial_flow((1, 41, 41), (0, 20, 20))
    conv = ccp.flow_convergence(flow[1:].astype(np.float16))     # (dY, dX): 2D
    ring = (r > 7.5) & (r < 8.5)
    npt.assert_allclose(conv[ring].mean(), 1 / 8, rtol=0.05)
    outward = ccp.flow_convergence(-flow[1:])
    npt.assert_allclose(outward[ring].mean(), -1 / 8, rtol=0.05)


def test_convergence_of_uniform_flow_is_zero():
    flow = np.ones((2, 3, 20, 20), np.float32)
    npt.assert_allclose(ccp.flow_convergence(flow), 0.0, atol=1e-6)


def test_convergence_in_3d_steps_z_by_the_anisotropy():
    # Flow sampled on a grid whose Z step is 2.5 XY pixels: in 3D the
    # convergence of a unit inward field is 2 / r
    flow, r = _radial_flow((25, 41, 41), (12, 20, 20), spacing=(2.5, 1.0, 1.0))
    conv = ccp.flow_convergence(flow.astype(np.float32), anisotropy=2.5)
    shell = (r > 7.5) & (r < 8.5)
    npt.assert_allclose(conv[shell].mean(), 2 / 8, rtol=0.05)


def test_convergence_by_slabs_equals_whole():
    flow = np.random.default_rng(1).normal(size=(3, 11, 16, 18)).astype(np.float32)
    whole = ccp.flow_convergence(flow, anisotropy=2.0, slab=64)
    npt.assert_allclose(ccp.flow_convergence(flow, anisotropy=2.0, slab=3), whole,
                        atol=1e-6)


def test_cell_probability_is_the_sigmoid_of_the_network_output():
    logits = np.array([[-20.0, 0.0, 3.0]], np.float16)
    prob = ccp.cell_probability(logits)
    assert prob.dtype == np.float32
    npt.assert_allclose(prob, 1 / (1 + np.exp(-logits.astype(np.float64))), atol=1e-6)


# ----------------------------------------------------------------------------
# Markers and names
# ----------------------------------------------------------------------------

def test_marker_names_carry_mode_and_inputs():
    assert ccp.marker_names(['c2', 'c0+c3'], '2d') == ('cp2d_prob[c2,c0+c3]',
                                                       'cp2d_flow[c2,c0+c3]')
    assert ccp.marker_names(['c1'], '3d') == ('cp3d_prob[c1]', 'cp3d_flow[c1]')


def test_markers_reuse_the_saved_network_output(tmp_path):
    source = tmp_path / 'x.ims'
    source.write_bytes(b'image')
    volumes = dict(zip(['c0', 'c2'], _volumes()))
    loads = []

    def loader(name):
        loads.append(name)
        return LocalModel()

    kwargs = dict(source=source, mode='2d', model='cpsam', loader=loader)
    lines = []
    first = ccp.cellpose_markers(volumes, log=lines.append, **kwargs)
    assert list(first) == ['cp2d_prob[c0,c2]', 'cp2d_flow[c0,c2]']
    assert all(v.dtype == np.float32 and v.shape == (7, 40, 52) for v in first.values())
    assert len(loads) == 1
    assert any('Loading model cpsam' in line for line in lines)
    assert (tmp_path / 'cellpose_network').is_dir()          # next to the image

    lines.clear()
    again = ccp.cellpose_markers(volumes, log=lines.append, **kwargs)
    assert len(loads) == 1                                   # network skipped
    assert any('skipped' in line for line in lines)
    for name in first:
        npt.assert_array_equal(again[name], first[name])

    ccp.cellpose_markers(volumes, **{**kwargs, 'diameter': 17.0})
    assert len(loads) == 2                                   # other settings: rerun


def test_flow_marker_ranks_nuclei_at_the_cell_centre_first():
    """Positive nuclei sit at the sink of their cell's flows; negative ones
    inside a cell, but 5 px off its centre."""
    shape = (9, 60, 60)
    labels = np.zeros(shape, np.int32)
    flows = np.zeros((2,) + shape, np.float32)
    zz, yy, xx = np.indices(shape)
    lid = 0
    for i, cy in enumerate((15, 45)):
        for j, cx in enumerate((15, 45)):
            lid += 1
            labels[(zz - 4) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2 <= 9] = lid
            centre = (4, cy, cx) if lid % 2 else (4, cy + 5, cx)
            flow, _ = _radial_flow(shape, centre, reach=9)
            flows += 5 * flow[1:]
    cellprob = np.zeros(shape, np.float16)
    markers = ccp.markers_from_network(cellprob, flows.astype(np.float16), ['c1'], '2d')
    clf = InteractiveCellClassifier(None, labels, markers, (1.0, 1.0, 1.0))
    X, _ = clf.get_features_for_training([1, 2, 3, 4], 'ring',
                                         ['cp2d_flow[c1]:nuc_mean'])
    positive, negative = X[[0, 2], 0], X[[1, 3], 0]
    assert positive.min() > 2 * negative.max()


# ----------------------------------------------------------------------------
# Notebook panel
# ----------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _no_saved_defaults(monkeypatch):
    """Panels start from their own defaults, not the user's saved ones."""
    monkeypatch.setattr(ccp.CellposePanel, 'DEFAULTS', '_test_no_saved_cellpose_defaults')


def _panel(tmp_path, markers, shape=(4, 24, 32), models=None):
    from ims_writer import write_ims
    rng = np.random.default_rng(3)
    vol = rng.integers(0, 3000, (3,) + shape).astype(np.uint16)
    path = tmp_path / 'stack.ims'
    write_ims(path, vol, voxel_um=(2.0, 0.5, 0.5), channel_names=['Hoechst', 'CD34', 'CD45'],
              build_pyramid=False)
    file_info = {'intensity_path': str(path), 'voxel_spacing': (2.0, 0.5, 0.5)}
    models = [] if models is None else models

    def loader(name):
        models.append(LocalModel())
        return models[-1]

    return ccp.CellposePanel(markers, shape, file_info, loader=loader)


def test_panel_passes_its_tile_overlap_to_the_network(tmp_path):
    models = []
    panel = _panel(tmp_path, {}, models=models)
    assert (panel.tile_overlap.min, panel.tile_overlap.max) == (0.05, 0.5)
    panel.channels.value = '1'
    panel.tile_overlap.value = 0.25
    panel.run_button.click()
    assert models and all(c['tile_overlap'] == 0.25 for c in models[-1].calls)


def test_panel_sizes_the_pass_to_the_ram_available(tmp_path, monkeypatch):
    reads = []
    monkeypatch.setattr(cn, 'available_ram_gb', lambda: reads.append(1) or 64.0)
    panel = _panel(tmp_path, {})
    panel.channels.value = '1'
    panel.run_button.click()
    assert reads and not hasattr(panel, 'budget')


def test_panel_adds_markers_and_replaces_its_previous_ones(tmp_path):
    markers = {'intensity_c0': np.zeros((4, 24, 32), np.uint16)}
    panel = _panel(tmp_path, markers)
    panel.channels.value = 'c1, c2'
    panel.run_button.click()
    assert list(markers) == ['intensity_c0', 'cp2d_prob[c1,c2]', 'cp2d_flow[c1,c2]']
    panel.channels.value = 'c0+c1'
    panel.mode.value = '3d'
    panel.run_button.click()
    assert list(markers) == ['intensity_c0', 'cp3d_prob[c0+c1]', 'cp3d_flow[c0+c1]']
    assert (tmp_path / 'cellpose_network').is_dir()        # next to the image


def test_panel_refuses_more_than_three_inputs(tmp_path):
    markers = {'intensity_c0': np.zeros((4, 24, 32), np.uint16)}
    panel = _panel(tmp_path, markers)
    panel.channels.value = '0, 1, 2, c0+c1'
    panel.run_button.click()
    assert list(markers) == ['intensity_c0']
    assert panel.run_button.button_style == 'danger'


def test_panel_refuses_inputs_of_another_shape(tmp_path):
    markers = {'intensity_c0': np.zeros((4, 24, 32), np.uint16)}
    panel = _panel(tmp_path, markers)
    panel.shape = (4, 24, 30)
    panel.channels.value = '1'
    panel.run_button.click()
    assert list(markers) == ['intensity_c0']
    assert 'shape' in panel.run_button.tooltip


def test_panel_greys_out_what_the_mode_and_model_do_not_use(tmp_path):
    panel = _panel(tmp_path, {})
    panel.mode.value = '2d'
    assert panel.anisotropy.disabled
    panel.mode.value = '3d'
    assert not panel.anisotropy.disabled
    assert panel.anisotropy.value == pytest.approx(4.0)       # Z 2.0 / XY 0.5 um
    panel.model.value = 'cpsam'
    assert panel.model_file.disabled
    panel.model.value = 'custom'
    assert not panel.model_file.disabled


def test_panel_names_the_channels_of_the_file(tmp_path):
    panel = _panel(tmp_path, {})
    assert all(name in panel.channel_names.value for name in ('Hoechst', 'CD34', 'CD45'))


def test_panel_takes_the_anisotropy_from_the_input_file(tmp_path):
    from ims_writer import write_ims
    other = tmp_path / 'other.ims'
    write_ims(other, np.zeros((1, 4, 24, 32), np.uint16), voxel_um=(3.0, 0.5, 0.5),
              build_pyramid=False)
    panel = _panel(tmp_path, {})                     # stack.ims: Z 2.0 / XY 0.5 um
    assert panel.anisotropy.value == pytest.approx(4.0)
    panel.file.value = str(other)                    # as notebook G reads it
    assert panel.anisotropy.value == pytest.approx(6.0)


# ----------------------------------------------------------------------------
# Real network (GPU)
# ----------------------------------------------------------------------------

def _gpu_available():
    try:
        import torch
        import cellpose  # noqa: F401
        return torch.cuda.is_available()
    except ImportError:
        return False


@pytest.mark.skipif(not _gpu_available(), reason='needs cellpose and a CUDA GPU')
@pytest.mark.parametrize('mode', ['2d', '3d'])
def test_cpsam_sees_cells_and_their_centres(tmp_path, mode):
    shape = (6, 192, 192)
    rng = np.random.default_rng(2)
    cyto = rng.normal(60, 10, shape)
    zz, yy, xx = np.indices(shape)
    centres = [(48, 48), (48, 140), (140, 60), (136, 140)]
    inside = np.zeros(shape, bool)
    for cy, cx in centres:
        inside |= (yy - cy) ** 2 + (xx - cx) ** 2 <= 16 ** 2
    cyto[inside] += 800
    volumes = {'c0': np.clip(cyto, 0, None).astype(np.uint16)}
    source = tmp_path / 'synthetic.tif'
    source.write_bytes(b'image')
    markers = ccp.cellpose_markers(volumes, source=source,
                                   mode=mode, anisotropy=1.0)
    prob, conv = markers.values()
    assert prob[inside].mean() > 0.5 > prob[~inside].mean()
    centre = np.zeros(shape, bool)
    for cy, cx in centres:
        centre |= (yy - cy) ** 2 + (xx - cx) ** 2 <= 5 ** 2
    rim = inside & ~centre
    assert conv[centre].mean() > conv[rim].mean()
