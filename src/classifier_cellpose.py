"""Cellpose cell probability and flow convergence as classifier markers.

One Cellpose network pass (:mod:`cellpose_network`, shared with notebook G)
over up to three channels, stacked as its input, gives every voxel a cell
probability and a flow that points toward the centre of the cell the voxel
belongs to.  Both become marker volumes of the nucleus classifier (notebook
F), so every nucleus, ring, sphere, background and territory statistic
applies to them unchanged:

* ``cp<mode>_prob[<inputs>]`` -- the cell probability, 0..1.
* ``cp<mode>_flow[<inputs>]`` -- the flow convergence, minus the divergence
  of the flow field.  By the divergence theorem its mean over a region is the
  net flow into the region through its outline: the ``nuc_mean`` of a nucleus
  at the centre of a cell is high, that of a nucleus beside one is near zero,
  cell borders are negative.

The network output is saved next to the image and reused -- also by G --
while file, inputs, model and settings are unchanged.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Sequence, Tuple

import numpy as np
from scipy.special import expit

import cellpose_network as cn
import nuclei_segmentation as ns

logger = logging.getLogger(__name__)

MODES = (('2D slices', '2d'), ('3D', '3d'))


# ----------------------------------------------------------------------------
# Names
# ----------------------------------------------------------------------------

def marker_names(inputs: Sequence[str], mode: str) -> Tuple[str, str]:
    """Probability and flow marker names, e.g. ``cp2d_prob[c2,c0+c3]``.

    The inputs are part of the name, so a session trained on other inputs
    does not restore its model onto these.
    """
    tag = f"cp{mode}"
    joined = ','.join(inputs)
    return f'{tag}_prob[{joined}]', f'{tag}_flow[{joined}]'


def is_cellpose_marker(name: str) -> bool:
    """True for a marker made here (any mode)."""
    return any(name.startswith(f'cp{mode}_') for _, mode in MODES)


# ----------------------------------------------------------------------------
# Marker volumes
# ----------------------------------------------------------------------------

def cell_probability(cellprob: np.ndarray, slab: int = 16) -> np.ndarray:
    """The network's cell probability logit as a probability, float32."""
    out = np.empty(cellprob.shape, np.float32)
    for z0 in range(0, cellprob.shape[0], slab):
        out[z0:z0 + slab] = expit(cellprob[z0:z0 + slab].astype(np.float32))
    return out


def flow_convergence(flows: np.ndarray, anisotropy: float = 1.0,
                     slab: int = 16) -> np.ndarray:
    """Minus the divergence of the flow field, float32 ``(Z, Y, X)``.

    Two components (Y, X) are the flows of single slices: the divergence is
    taken in each slice.  Three (Z, Y, X) are a 3D field whose Z step is
    *anisotropy* XY pixels.  Central differences, one-sided at the edges;
    computed in Z slabs (with a one-plane halo in 3D) to bound memory.

    A unit flow toward a point converges by 1 / r in a slice and 2 / r in 3D.
    """
    k = flows.shape[0]
    spacing = (anisotropy, 1.0, 1.0)[-k:]
    nz = flows.shape[1]
    halo = 1 if k == 3 else 0
    out = np.empty(flows.shape[1:], np.float32)
    for z0 in range(0, nz, slab):
        z1 = min(nz, z0 + slab)
        a, b = max(0, z0 - halo), min(nz, z1 + halo)
        block = flows[:, a:b].astype(np.float32)
        divergence = np.zeros(block.shape[1:], np.float32)
        for i in range(k):
            axis = 3 - k + i
            if block.shape[1 + axis] > 1:
                divergence += np.gradient(block[i], spacing[i], axis=axis)
        out[z0:z1] = -divergence[z0 - a:z1 - a]
    return out


def markers_from_network(cellprob: np.ndarray, flows: np.ndarray, inputs: Sequence[str],
                         mode: str, anisotropy: float = 1.0) -> Dict[str, np.ndarray]:
    """``{probability name: probability, flow name: convergence}``."""
    prob_name, flow_name = marker_names(inputs, mode)
    return {prob_name: cell_probability(cellprob),
            flow_name: flow_convergence(flows, anisotropy)}


def cellpose_markers(volumes: Dict[str, np.ndarray], source, mode: str = '2d',
                     model: str = 'cpsam', diameter: float = 0.0,
                     anisotropy: float = 1.0, budget_gb: float | None = None,
                     tile_overlap: float = cn.TILE_OVERLAP,
                     loader: Callable[[str], Any] = None,
                     log: Callable[[str], None] = logger.info) -> Dict[str, np.ndarray]:
    """Probability and flow-convergence markers of one network pass
    (:func:`cellpose_network.network_output`: the output saved next to
    *source* stands in for the network when it matches).

    Parameters
    ----------
    volumes : dict
        ``{input label: (Z, Y, X) volume}``, one to three, in channel order
        (labels as the ``Ch:`` entries, e.g. ``c2`` or ``c0+c3``).
    source : str or Path
        File the inputs come from.
    mode, model, diameter, anisotropy, budget_gb, tile_overlap, loader, log
        See :func:`cellpose_network.network_output`.

    Returns
    -------
    dict
        ``{cp<mode>_prob[...]: probability, cp<mode>_flow[...]: convergence}``,
        float32 volumes.
    """
    cellprob, flows = cn.network_output(
        volumes, source, mode=mode, model=model, diameter=diameter, anisotropy=anisotropy,
        budget_gb=budget_gb, tile_overlap=tile_overlap, loader=loader, log=log)
    return markers_from_network(cellprob, flows, list(volumes), mode, anisotropy)


# ----------------------------------------------------------------------------
# Notebook panel
# ----------------------------------------------------------------------------

class CellposePanel:
    """Panel of notebook F: Cellpose inputs and settings; *Run* adds the
    probability and flow markers to the notebook's ``markers`` (replacing
    those of an earlier run) for *Initialize classifier* to use.

    Parameters
    ----------
    markers : dict
        The notebook's ``{name: volume}`` markers, updated in place.
    shape : tuple of int
        Shape of the labels the inputs must match.
    file_info : dict
        From ``ClassifierWidgets.get_file_paths()``: the intensity file is
        the default input file; the anisotropy comes from the voxel size of
        the input file (:func:`cellpose_network.file_anisotropy`), as in G,
        else from the voxel spacing.
    loader : callable, optional
        ``loader(model) -> CellposeModel``
        (:func:`cellpose_network.load_model` by default).
    """

    DEFAULTS = 'E_cellpose'

    def __init__(self, markers: Dict[str, np.ndarray], shape: Tuple[int, ...],
                 file_info: Dict[str, Any], loader=None):
        import ipywidgets as widgets
        import morphisto_widgets as mw

        self.markers, self.shape = markers, tuple(shape)
        self.loader = loader
        self.spacing = file_info.get('voxel_spacing')

        self.file, file_row = mw.file_row(
            'File:', default=file_info.get('intensity_path') or '',
            filetypes=[('Image files', '*.ims *.tif *.tiff'), ('All files', '*.*')])
        self.channels = mw.text_input(
            'Ch:', '0', placeholder='up to 3: c2, c0+c3',
            tooltip='One to three entries, the network input channels in order: '
                    'a channel (2) or an expression (c0+c3, max(c1,c4))')
        self.channel_names = widgets.HTML()
        self.mode = mw.toggle('Mode:', list(MODES), '2d', tooltips=[
            'Network on each Z slice: flows in the slice',
            'Cellpose 3D: XY, ZY and ZX planes, flows in 3D'])
        self.model = mw.dropdown('Model:', [(m, m) for m in ns.PRETRAINED_MODELS]
                                 + [('Fine-tuned file', 'custom')], 'cpsam')
        self.model_file, model_row = mw.file_row('Model file:', filetypes=mw.ALL_TYPES)
        self.diameter = mw.float_input(
            'Diameter (px):', 0.0,
            tooltip='Cell diameter the network rescales to 30 px; 0 keeps the size')
        self.anisotropy = mw.float_input(
            'Anisotropy:', 1.0,
            tooltip='Z step in XY pixels (3D); from the voxel size of the file, as in '
                    'notebook G, so both can reuse the saved network output')
        self.tile_overlap = mw.slider(
            'Tile overlap:', cn.TILE_OVERLAP, 0.05, 0.5, step=0.05,
            tooltip="Overlap of Cellpose's 256 px network tiles (fraction). 0.5: every "
                    'pixel averaged over 2 tiles per axis, less dependence on where '
                    'tiles fall; Cellpose default 0.1')
        self.run_button = mw.render_button('Run')
        self.out = mw.output_area()

        mw.enable_when(self.mode, {self.anisotropy: lambda m: m == '3d'})
        mw.enable_when(self.model, {self.model_file: lambda m: m == 'custom',
                                    model_row.children[1]: lambda m: m == 'custom'})
        self.file.observe(self._file_changed, names='value')
        self._file_changed()
        settings = {'channels': self.channels, 'mode': self.mode, 'model': self.model,
                    'model_file': self.model_file, 'diameter': self.diameter,
                    'tile_overlap': self.tile_overlap}
        mw.load_defaults(settings, self.DEFAULTS)
        self.run_button.on_click(mw.handler(self.out, self.run_button,
                                            busy='Running...')(self._run))
        self.widget = widgets.VBox([
            file_row, widgets.HBox([self.channels, self.channel_names]),
            self.mode, widgets.HBox([self.model, model_row]),
            widgets.HBox([self.diameter, self.anisotropy]),
            self.tile_overlap,
            widgets.HBox([self.run_button,
                          mw.save_defaults_button(settings, self.DEFAULTS)]),
            self.out])

    def _file_changed(self, _=None) -> None:
        """Channel names and anisotropy of the input file."""
        from preprocessing import get_imaris_metadata

        self.anisotropy.value = cn.file_anisotropy(self.file.value.strip(), self.spacing)
        names = get_imaris_metadata(self.file.value).get('channel_names') or []
        self.channel_names.value = '&nbsp;&nbsp;' + ', '.join(
            f'c{i} {name}' if name else f'c{i}' for i, name in enumerate(names))

    def _run(self, _=None) -> None:
        import time

        import morphisto_widgets as mw
        from channel_expression import load_specs, parse_channel_specs
        from interactive_classifier import load_volume

        specs = parse_channel_specs(self.channels.value)
        if len(specs) > cn.MAX_INPUTS:
            raise ValueError(f'cpsam takes at most {cn.MAX_INPUTS} input channels, '
                             f'got {len(specs)}: {[s.label for s in specs]}')
        path = self.file.value.strip()
        if not path:
            raise ValueError('Select the file with the input channels')
        volumes = load_specs(specs, lambda ch: load_volume(path, ch))
        for label, vol in volumes.items():
            if vol.shape != self.shape:
                raise ValueError(f'{label} shape {vol.shape} != labels shape {self.shape}')
        model = self.model_file.value.strip() if self.model.value == 'custom' \
            else self.model.value
        t0 = time.time()
        new = cellpose_markers(
            volumes, path, mode=self.mode.value, model=model, diameter=self.diameter.value, anisotropy=self.anisotropy.value,
            tile_overlap=self.tile_overlap.value, loader=self.loader, log=print)
        for name in [n for n in self.markers if is_cellpose_marker(n)]:
            del self.markers[name]
        self.markers.update(new)
        print(f'Done in {mw.format_duration(time.time() - t0)}. Markers: {list(self.markers)}')
        print('(Re)run "Initialize classifier" to use them.')

    def display(self) -> None:
        from IPython.display import display
        display(self.widget)
