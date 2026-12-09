"""
src/label_refinement_panel.py
Notebook panel for :mod:`label_refinement`: refine a labels layer -- connect
labels split into pieces, fill every label out to its nucleus -- and add the
result to napari as a new layer, next to the original.

Used by ``notebooks/morphisto/E+_repair_labels.ipynb`` (2. REFINE).
"""

from __future__ import annotations

import time
from typing import Optional, Sequence

import ipywidgets as widgets
import numpy as np
from IPython.display import display

import morphisto_widgets as mw
from label_layers import labels_layer_picker
from label_refinement import refine_labels

NOTEBOOK = 'D_label_refinement'
SIGNALS = [('Cell probability', 'cellprob'), ('Nuclear stain', 'intensity'),
           ('Both', 'both')]
BRIDGES = 'Bridges'

_TIPS = {
    'signal': 'What counts as nucleus when a label grows: Cellpose cell probability, '
              'the nuclear stain, or both at once (most conservative).',
    'cellprob_threshold': 'Cell probability above which a voxel is nucleus. '
                          'Lower: labels grow further.',
    'stain_level': 'Stain a voxel needs, from 0 (background) to 1 (the nucleus\'s own '
                   'mean stain). 0.5 = half way. Lower: labels grow further.',
    'max_grow_um': 'Largest growth of a label (um). Limits spreading into stained '
                   'tissue without a label of its own.',
    'bridge_radius_um': 'Thickness of the connection between the pieces of a split '
                        'label: radius (um) of the tube along the shortest path. Not a '
                        'distance limit -- every piece is connected (pieces enclosed by '
                        'other labels are removed); the fill then grows out from the '
                        'bridge.',
}


class RefinementPanel:
    """Refine a labels layer and show the result as ``Refined (<signal>)``.

    Parameters
    ----------
    viewer : napari.Viewer
    image : np.ndarray
        Nuclear stain ``(Z, Y, X)``.
    scale : sequence of float
        Voxel size ``(z, y, x)`` in um.
    cellprob : np.ndarray, optional
        Cellpose cell probability; without it only the stain is offered.
    cellprob_threshold : float
        Starting value (the threshold used for the masks).
    """

    def __init__(self, viewer, image: np.ndarray, scale: Sequence[float],
                 cellprob: Optional[np.ndarray] = None,
                 cellprob_threshold: float = 0.0) -> None:
        self.viewer, self.image = viewer, image
        self.scale = tuple(float(s) for s in scale)
        has_cp = cellprob is not None and cellprob.shape == image.shape
        self.cellprob = cellprob if has_cp else None

        self.w_source = labels_layer_picker(viewer, 'Refine:', prefer=('Segmentation',))
        self.w_signal = mw.toggle('Fill by:', SIGNALS if has_cp else SIGNALS[1:2],
                                  value='both' if has_cp else 'intensity')
        self.w_cellprob = mw.slider('Cellprob >', float(cellprob_threshold), -6.0, 6.0, 0.25)
        self.w_stain = mw.slider('Stain level:', 0.5, 0.1, 0.9, 0.05)
        # at least one Z plane: a missing plane is the commonest gap in 3D labels
        self.w_grow = mw.slider('Max growth (um):', round(max(1.5, self.scale[0]), 1),
                                0.2, 5.0, 0.1)
        self.w_bridge = mw.slider('Bridge radius (um):', 0.3, 0.0, 2.0, 0.05)
        self.settings = {'signal': self.w_signal, 'cellprob_threshold': self.w_cellprob,
                         'stain_level': self.w_stain, 'max_grow_um': self.w_grow,
                         'bridge_radius_um': self.w_bridge}
        for key, w in self.settings.items():
            w.tooltip = _TIPS[key]
            w.style.description_width = '140px'       # 'Bridge radius (um):' in full
            if key != 'signal':
                w.layout.width = '380px'
        mw.load_defaults(self.settings, NOTEBOOK)
        mw.enable_when(self.w_signal, {
            self.w_cellprob: lambda v: v in ('cellprob', 'both'),
            self.w_stain: lambda v: v in ('intensity', 'both')})

        self.out = mw.output_area()
        button = mw.action_button('Refine', style='success')
        button.on_click(mw.handler(self.out, button, busy='Refining...')(
            lambda _: self.run()))
        self.panel = widgets.VBox([
            self.w_source, self.w_signal, self.w_cellprob, self.w_stain,
            self.w_grow, self.w_bridge,
            widgets.HBox([button, mw.save_defaults_button(self.settings, NOTEBOOK)]),
            self.out])
        self.refined: Optional[np.ndarray] = None
        self.report = None

    def run(self) -> str:
        """Refine the picked layer; returns the name of the layer added."""
        name = self.w_source.value
        if not name:
            raise ValueError('No labels layer to refine')
        labels = np.asarray(self.viewer.layers[name].data)
        if labels.shape != self.image.shape:
            raise ValueError(f"'{name}' {labels.shape} does not match the stain "
                             f'{self.image.shape}')
        signal = self.w_signal.value
        print(f"Refining '{name}', fill by {signal} ...")
        if self.w_grow.value < self.scale[0]:
            print(f'  Note: max growth {self.w_grow.value:g} um is below the Z spacing '
                  f'({self.scale[0]:g} um) -- labels cannot grow into missing planes.')
        start = time.time()
        refined, report = refine_labels(
            labels, self.scale, signal, max_grow_um=self.w_grow.value,
            bridge_radius_um=self.w_bridge.value, cellprob=self.cellprob,
            cellprob_threshold=self.w_cellprob.value, image=self.image,
            stain_level=self.w_stain.value)
        layer_name = f'Refined ({signal})'
        self._show(layer_name, refined, report)
        print(report.summary())
        print(f"\nAdded layer '{layer_name}' ({time.time() - start:.0f} s); "
              f"orange rings in '{BRIDGES}' mark the bridges.")
        print('Review (3.), repair (4.) and export (5.) the version to keep.')
        self.refined, self.report = refined, report
        return layer_name

    def _show(self, layer_name: str, refined: np.ndarray, report) -> None:
        if layer_name in self.viewer.layers:
            self.viewer.layers[layer_name].data = refined
        else:
            self.viewer.add_labels(refined, name=layer_name, scale=self.scale,
                                   opacity=0.7)
        points = np.array([p for _, p in report.bridges], float).reshape(-1, 3)
        if BRIDGES in self.viewer.layers:
            self.viewer.layers[BRIDGES].data = points
        elif len(points):
            self.viewer.add_points(points, name=BRIDGES, scale=self.scale, size=8,
                                   symbol='ring', face_color='transparent',
                                   border_color='orange')

    def display(self) -> None:
        display(self.panel)
