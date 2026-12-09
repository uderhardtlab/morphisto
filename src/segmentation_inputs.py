"""Inputs of the cell segmentation (G notebook): the cell mask and the seeds.

The cell mask comes from the channels of the source IMS: a binary mask
channel taken as is (> 0), or intensity channels thresholded -- Otsu, Li,
triangle, Yen or a manual value.  The channel field reads like the F
notebook's: ``3``, ``0, 2`` (each entry thresholded on its own, then
combined) or an expression such as ``c0+c2+c3`` (thresholded once).

The watershed seeds are the (classified) nuclei masks or spheres at their
centroids (:mod:`centroid_spheres`), easier to trust where masks are ragged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage

from centroid_spheres import label_centroids, paint_spheres
from channel_expression import load_specs, parse_channel_specs

THRESHOLD_METHODS = [('Mask channel (> 0)', 'mask'), ('Otsu', 'otsu'), ('Li', 'li'),
                     ('Triangle', 'triangle'), ('Yen', 'yen'), ('Manual value', 'manual')]
SEED_MODES = [('Nuclei masks', 'masks'), ('Centroid spheres', 'spheres')]

# Automatic thresholds are computed on a regular subsample of at most this
# many voxels: the histogram of a 500 M voxel stack needs no more
_SAMPLE_VOXELS = 16_000_000


def threshold_volume(volume: np.ndarray, method: str,
                     value: Optional[float] = None) -> Tuple[np.ndarray, Optional[float]]:
    """Foreground of one volume.

    Parameters
    ----------
    volume : np.ndarray
    method : str
        'mask' (> 0, for a binary mask channel), 'otsu', 'li', 'triangle',
        'yen' or 'manual'.
    value : float, optional
        The threshold for 'manual'.

    Returns
    -------
    mask : np.ndarray of bool
        ``volume > threshold``.
    threshold : float or None
        None for 'mask'.
    """
    level = _level(volume, method, value)
    return (volume > 0 if level is None else volume > level), level


def _sample(volume: np.ndarray) -> np.ndarray:
    """Every n-th voxel, at most ``_SAMPLE_VOXELS`` (the same voxels for
    volumes of one shape)."""
    flat = volume.reshape(-1)
    return flat[::max(1, flat.size // _SAMPLE_VOXELS)]


def _level(volume: np.ndarray, method: str, value: Optional[float]) -> Optional[float]:
    """Threshold of *method* for *volume*; None for 'mask' (> 0)."""
    if method == 'mask':
        return None
    if method == 'manual':
        if value is None:
            raise ValueError("A manual threshold needs a value")
        return float(value)
    from skimage import filters

    functions = {'otsu': filters.threshold_otsu, 'li': filters.threshold_li,
                 'triangle': filters.threshold_triangle, 'yen': filters.threshold_yen}
    if method not in functions:
        raise ValueError(f"Unknown threshold method '{method}' -- use one of "
                         f"{[m for _, m in THRESHOLD_METHODS]}")
    return float(functions[method](_sample(volume)))


def _combine(volumes: Dict[str, np.ndarray], method: str, value: Optional[float]
             ) -> Tuple[np.ndarray, Dict[str, Optional[float]]]:
    """Union of the entries' foregrounds (0/1) and each entry's threshold."""
    mask, thresholds = None, {}
    for label, volume in volumes.items():
        foreground, thresholds[label] = threshold_volume(volume, method, value)
        mask = foreground if mask is None else mask | foreground
    return mask.astype(np.uint8), thresholds


def threshold_options(volumes: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    """Every automatic choice for the entries side by side: per method its
    threshold per entry and the foreground fraction of the combined mask
    (on the regular subsample).

    Returns
    -------
    list of dict
        ``method``, ``label``, ``levels`` ({entry: threshold}) and
        ``fraction``, in the order of :data:`THRESHOLD_METHODS` without
        'manual'.
    """
    samples = {label: _sample(volume) for label, volume in volumes.items()}
    options = []
    for label, method in THRESHOLD_METHODS:
        if method == 'manual':
            continue
        levels = {entry: _level(volume, method, None) for entry, volume in volumes.items()}
        foreground = np.zeros(len(next(iter(samples.values()))), bool)
        for entry, sample in samples.items():
            foreground |= sample > (0 if levels[entry] is None else levels[entry])
        options.append({'method': method, 'label': label, 'levels': levels,
                        'fraction': float(foreground.mean())})
    return options


def mask_from_channels(text: str, load: Callable[[int], np.ndarray], method: str,
                       value: Optional[float] = None
                       ) -> Tuple[np.ndarray, Dict[str, Optional[float]]]:
    """The cell mask from the entries of a channel field.

    Parameters
    ----------
    text : str
        Comma-separated channels and channel expressions (``3``, ``0, 2``,
        ``c0+c2+c3``).
    load : callable
        ``load(channel) -> ndarray``; each channel is read once.
    method, value
        See :func:`threshold_volume`; every entry gets its own threshold.

    Returns
    -------
    mask : np.ndarray of uint8
        0/1, the union of the entries' foregrounds.
    thresholds : dict
        ``{entry: threshold}`` (None for 'mask').
    """
    return _combine(load_specs(parse_channel_specs(text), load), method, value)


def ims_loader(ims_path: Union[str, Path]) -> Callable[[int], np.ndarray]:
    """``load(channel) -> volume`` for the channels of an IMS file."""
    from preprocessing import load_imaris_stack

    return lambda channel: load_imaris_stack(ims_path, channel=channel)[0]


def mask_from_ims(ims_path: Union[str, Path], text: str, method: str,
                  value: Optional[float] = None
                  ) -> Tuple[np.ndarray, Dict[str, Optional[float]]]:
    """:func:`mask_from_channels` on the channels of an IMS file."""
    return mask_from_channels(text, ims_loader(ims_path), method, value)


def intensity_from_channels(text: str, load: Callable[[int], np.ndarray]) -> np.ndarray:
    """The intensity image: one channel (``4``, read unchanged) or one
    expression over channels (``c0+c2+c3``, ``max(c0,c2,c3)``, float32)."""
    specs = parse_channel_specs(text)
    if len(specs) != 1:
        raise ValueError(f"Intensity '{text}': give one channel or one expression "
                         "such as c0+c2+c3 or max(c0,c2,c3), not a list")
    return next(iter(load_specs(specs, load).values()))


def intensity_from_ims(ims_path: Union[str, Path], text: str) -> Tuple[np.ndarray, Any]:
    """:func:`intensity_from_channels` on an IMS file, with the metadata of
    the first channel read (voxel spacing)."""
    from preprocessing import load_imaris_stack

    meta = {}

    def load(channel: int) -> np.ndarray:
        volume, info = load_imaris_stack(ims_path, channel=channel)
        meta.setdefault('info', info)
        return volume

    return intensity_from_channels(text, load), meta.get('info')


def seed_labels(nuclei: np.ndarray, spacing, mode: str, radius_um: float = 2.5,
                z_radius_um: Optional[float] = None,
                centroids: Optional[Dict[int, Sequence[float]]] = None) -> np.ndarray:
    """Watershed seeds: the nuclei masks themselves, or a sphere at every
    nucleus centroid carrying its id (see :func:`centroid_spheres.paint_spheres`).

    Parameters
    ----------
    nuclei : np.ndarray
        Nucleus labels, already filtered by class.
    spacing : sequence of float
        Voxel size (z, y, x) in um.
    mode : str
        'masks' or 'spheres'.
    radius_um, z_radius_um : float
        Sphere radius; along Z apart if given.
    centroids : dict, optional
        ``{label id: (z, y, x)}`` voxel centres to use instead of the centre
        of mass -- nuclei split in F at the centres placed there
        (:func:`split_centres`); ids not in *nuclei* are ignored.
    """
    if mode == 'masks':
        return nuclei
    if mode != 'spheres':
        raise ValueError(f"Unknown seed mode '{mode}' -- use 'masks' or 'spheres'")
    centres = label_centroids(nuclei)
    centres.update({lid: c for lid, c in (centroids or {}).items() if lid in centres})
    return paint_spheres(nuclei.shape, centres, spacing, radius_um, z_radius_um,
                         dtype=nuclei.dtype)


def split_centres(classification) -> Dict[int, np.ndarray]:
    """Centres placed in notebook F for the nuclei split there.

    Parameters
    ----------
    classification : pandas.DataFrame or None
        F's ``_classification.csv``: rows with ``split_from`` > 0 are pieces
        of a split nucleus, their ``centroid_z/y/x`` where they were placed.

    Returns
    -------
    dict
        ``{label id: (z, y, x)}``; empty without those columns.
    """
    columns = ['label_id', 'split_from', 'centroid_z', 'centroid_y', 'centroid_x']
    if classification is None or not set(columns) <= set(classification.columns):
        return {}
    rows = classification.loc[classification['split_from'] > 0, columns].dropna()
    return {int(row[0]): np.asarray(row[2:], float) for row in rows.to_numpy()}


def latest_inputs(folders: Sequence[Optional[Path]]
                  ) -> Tuple[Optional[Path], Optional[Path]]:
    """The newest nuclei labels with their classification in any of
    *folders* (notebook G's exports and notebook F's): a
    ``<prefix>_repaired_nuclei.tif`` with the ``<prefix>_classification.csv``
    beside it, the newest TIFF of all.

    Returns
    -------
    tuple
        (nuclei TIFF, classification CSV), or (None, None).
    """
    suffix = '_repaired_nuclei.tif'
    pairs = []
    for folder in folders:
        if folder is None or not Path(folder).is_dir():
            continue
        for tiff in Path(folder).glob(f'*{suffix}'):
            table = tiff.with_name(tiff.name[:-len(suffix)] + '_classification.csv')
            if table.is_file():
                pairs.append((tiff.stat().st_mtime, tiff, table))
    if not pairs:
        return None, None
    _, tiff, table = max(pairs, key=lambda pair: pair[0])
    return tiff, table


def split_nuclei_missing(classification, nuclei: np.ndarray) -> List[int]:
    """Nuclei split in notebook F that *nuclei* does not hold: pieces whose
    placed centre lies on no voxel of their own id -- the labels are not F's
    ``_repaired_nuclei.tif`` (E's still have the unsplit nucleus there)."""
    missing = []
    for label, centre in split_centres(classification).items():
        z, y, x = (int(round(c)) for c in centre)
        inside = all(0 <= v < n for v, n in zip((z, y, x), nuclei.shape))
        if not inside or nuclei[z, y, x] != label:
            missing.append(label)
    return missing


def competing_seeds(seeds: np.ndarray, nuclei: np.ndarray) -> np.ndarray:
    """Seeds of every nucleus for neighbours competing: the selected class's
    *seeds* (masks or spheres, see :func:`seed_labels`) and every other
    nucleus of *nuclei* as its mask; where they overlap, the seed.

    A sphere at another nucleus would let the selected cell flood around it
    and, once the other classes are dropped, leave a round hole there; its
    mask leaves a hole of the nucleus's own shape -- where that nucleus is.
    """
    selected = np.zeros(int(nuclei.max()) + 1, bool)
    ids = np.flatnonzero(np.bincount(seeds.ravel()))
    selected[ids[(ids > 0) & (ids < selected.size)]] = True
    others = np.where(selected[nuclei], 0, nuclei)
    return np.where(seeds > 0, seeds, others).astype(seeds.dtype, copy=False)


def input_widgets(mask_channels: str = '3', intensity_channels: str = '4',
                  nucleus_channel: str = '') -> Tuple[Any, Dict[str, Any]]:
    """Rows for the intensity (a channel or an expression) and the nuclei
    channel, the cell mask (channels -- or 'Same as intensity' -- and
    threshold) and the seeds (masks or centroid spheres with their size);
    settings that do not apply are greyed out.  Read them with
    :func:`input_values`."""
    import ipywidgets as widgets

    narrow = {'description_width': '70px'}
    w = {
        'intensity_channels': widgets.Text(
            value=intensity_channels, description='Intensity:',
            placeholder='4 or c0+c2+c3', style={'description_width': '100px'},
            layout=widgets.Layout(width='300px'),
            tooltip='One IMS channel (4) or one expression over channels: c0+c2+c3, '
                    'max(c0,c2,c3), mean(c0,c2)'),
        'nucleus_channel': widgets.Text(
            value=nucleus_channel, description='Nuclei channel:', placeholder='5',
            style={'description_width': '100px'}, layout=widgets.Layout(width='200px'),
            tooltip='The channel the nuclei were segmented on: the tissue mask '
                    'starts on it'),
        'mask_channels': widgets.Text(
            value=mask_channels, description='Cell mask:', placeholder='3 or c0+c2+c3',
            style={'description_width': '100px'}, layout=widgets.Layout(width='300px'),
            tooltip='IMS channels: 3 (mask channel), 0, 2 (each thresholded, then '
                    'combined) or an expression such as c0+c2+c3'),
        'mask_same': widgets.Checkbox(
            value=False, description='Same as intensity', indent=False,
            layout=widgets.Layout(width='140px'),
            tooltip='The cell mask from the intensity selection, thresholded'),
        'mask_method': widgets.Dropdown(
            options=THRESHOLD_METHODS, value='mask', description='Threshold:',
            style=narrow, layout=widgets.Layout(width='240px')),
        'mask_value': widgets.FloatText(
            value=0.0, description='Value:', style={'description_width': '45px'},
            layout=widgets.Layout(width='150px')),
        'seed_mode': widgets.ToggleButtons(
            options=SEED_MODES, value='masks', description='Seeds:',
            style={'description_width': '100px'},
            tooltips=['The classified nuclei masks',
                      'A sphere at each classified nucleus centroid']),
        'seed_radius': widgets.FloatText(
            value=2.5, description='Sphere (um):', style={'description_width': '80px'},
            layout=widgets.Layout(width='160px')),
        'seed_z_radius': widgets.FloatText(
            value=2.5, description='Z (um):', style={'description_width': '50px'},
            layout=widgets.Layout(width='130px')),
        'seed_round': widgets.Checkbox(
            value=True, description='Round', indent=False,
            layout=widgets.Layout(width='80px')),
    }

    def grey_out(_=None) -> None:
        w['mask_value'].disabled = w['mask_method'].value != 'manual'
        no_sphere = w['seed_mode'].value != 'spheres'
        w['seed_radius'].disabled = w['seed_round'].disabled = no_sphere
        w['seed_z_radius'].disabled = no_sphere or w['seed_round'].value

    own_mask = {'channels': mask_channels}       # kept while 'Same' is ticked

    def follow_intensity(_=None) -> None:
        if w['mask_same'].value:
            w['mask_channels'].value = w['intensity_channels'].value

    def same_toggled(change) -> None:
        if change['new']:
            own_mask['channels'] = w['mask_channels'].value
            follow_intensity()
        else:
            w['mask_channels'].value = own_mask['channels']
        w['mask_channels'].disabled = change['new']

    for name in ('mask_method', 'seed_mode', 'seed_round'):
        w[name].observe(grey_out, names='value')
    w['mask_same'].observe(same_toggled, names='value')
    w['intensity_channels'].observe(follow_intensity, names='value')
    grey_out()
    box = widgets.VBox([
        widgets.HBox([w['intensity_channels'], w['nucleus_channel']]),
        widgets.HBox([w['mask_channels'], w['mask_same'], w['mask_method'],
                      w['mask_value']]),
        widgets.HBox([w['seed_mode'], w['seed_radius'], w['seed_z_radius'],
                      w['seed_round']]),
    ])
    return box, w


def input_values(w: Dict[str, Any]) -> Dict[str, Any]:
    """Settings of :func:`input_widgets`: intensity, nuclei channel ('' if
    none), mask channels, threshold method and value (None unless manual),
    seed mode, sphere radius and Z radius (None while round)."""
    manual = w['mask_method'].value == 'manual'
    return {
        'intensity_channels': w['intensity_channels'].value,
        'nucleus_channel': w['nucleus_channel'].value.strip(),
        'mask_channels': w['mask_channels'].value,
        'mask_method': w['mask_method'].value,
        'mask_value': w['mask_value'].value if manual else None,
        'seed_mode': w['seed_mode'].value,
        'seed_radius_um': w['seed_radius'].value,
        'seed_z_radius_um': None if w['seed_round'].value else w['seed_z_radius'].value,
    }


class MaskChooser:
    """Napari dock panel to choose the cell mask by eye.

    For the channels typed (as in :func:`mask_from_channels`) every
    threshold method is listed with its threshold and the share of the
    volume it keeps; clicking one draws that mask in the ``cell_mask`` layer,
    and 'Manual value' takes a threshold of your own.  :attr:`mask` is the
    current choice (uint8 0/1), :attr:`channels`, :attr:`method` and
    :attr:`levels` say how it was made.

    Parameters
    ----------
    viewer : napari.Viewer
    load : callable
        ``load(channel) -> volume`` (see :func:`ims_loader`); each channel is
        read once per panel.
    channels, method, value
        The starting choice.
    scale : tuple of float, optional
        Voxel size for a new mask layer.
    title, layer : str
        The panel's title (and dock name) and the mask layer's name -- a
        cell mask by default; notebook I chooses its nucleus mask with it.
    """

    LAYER = 'cell_mask'

    def __init__(self, viewer, load: Callable[[int], np.ndarray], channels: str = '3',
                 method: str = 'mask', value: Optional[float] = None, scale=None,
                 title: str = 'Cell mask', layer: str = LAYER):
        from qtpy.QtWidgets import (QButtonGroup, QDoubleSpinBox, QHBoxLayout, QLabel,
                                    QLineEdit, QPushButton, QRadioButton, QVBoxLayout,
                                    QWidget)

        self.viewer, self._scale, self._read = viewer, scale, load
        self.title, self.layer = title, layer
        self._cache: Dict[int, np.ndarray] = {}
        self.mask: Optional[np.ndarray] = None
        self.method, self.levels, self.channels = method, {}, channels

        self.widget = QWidget()
        layout = QVBoxLayout(self.widget)
        title = QLabel(title)
        title.setStyleSheet("font-weight: bold; font-size: 14px;")
        layout.addWidget(title)
        row = QHBoxLayout()
        row.addWidget(QLabel("Channels:"))
        self._channels = QLineEdit(channels)
        self._channels.setToolTip("3 (mask channel), 0, 2 (each thresholded, then "
                                  "combined) or an expression such as c0+c2+c3")
        self._channels.returnPressed.connect(self._apply_channels)
        row.addWidget(self._channels)
        apply = QPushButton("Load")
        apply.clicked.connect(self._apply_channels)
        row.addWidget(apply)
        layout.addLayout(row)

        self._group = QButtonGroup(self.widget)
        self._radios = {}
        for label, name in THRESHOLD_METHODS:
            radio = QRadioButton(label)
            self._group.addButton(radio)
            self._radios[name] = radio
            if name == 'manual':
                manual = QHBoxLayout()
                manual.addWidget(radio)
                self._value = QDoubleSpinBox()
                self._value.setRange(-1e9, 1e9)
                self._value.setDecimals(3)
                self._value.editingFinished.connect(self._value_changed)
                manual.addWidget(self._value)
                layout.addLayout(manual)
            else:
                layout.addWidget(radio)
            radio.toggled.connect(lambda on, name=name: on and self._show(name))
        self._status = QLabel("")
        self._status.setWordWrap(True)
        layout.addWidget(self._status)
        layout.addStretch()

        if value is not None:
            self._value.setValue(value)
        self._apply_channels(first_method=method)

    def _load(self, channel: int) -> np.ndarray:
        """One channel, read once per panel."""
        if channel not in self._cache:
            self._cache[channel] = self._read(channel)
        return self._cache[channel]

    def _apply_channels(self, first_method: Optional[str] = None) -> None:
        """Read the typed channels, list every method for them, redraw."""
        from qtpy.QtWidgets import QApplication

        self._status.setText("Loading channels ...")
        QApplication.processEvents()
        self.channels = self._channels.text().strip()
        self._volumes = load_specs(parse_channel_specs(self.channels), self._load)
        for option in threshold_options(self._volumes):
            levels = ', '.join(f'{e} > {v:.4g}' for e, v in option['levels'].items()
                               if v is not None)
            self._radios[option['method']].setText(
                f"{option['label']}  {levels + '  ' if levels else ''}"
                f"({option['fraction'] * 100:.1f}%)")
            if option['method'] == 'otsu' and self._value.value() == 0:
                self._value.setValue(next(iter(option['levels'].values())))
        method = first_method or self.method
        if self._radios[method].isChecked():
            self._show(method)
        else:
            self._radios[method].setChecked(True)     # draws via toggled

    def _value_changed(self) -> None:
        if self._radios['manual'].isChecked():
            self._show('manual')

    def _show(self, method: str) -> None:
        """Draw the mask of *method* and make it the choice."""
        value = self._value.value() if method == 'manual' else None
        self.mask, self.levels = _combine(self._volumes, method, value)
        self.method = method
        if self.layer in self.viewer.layers:
            layer = self.viewer.layers[self.layer]
            layer.data = self.mask
            layer.contrast_limits = (0, 1)
        else:
            self.viewer.add_image(self.mask, name=self.layer, colormap='magenta',
                                  opacity=0.3, blending='additive', contrast_limits=(0, 1),
                                  scale=self._scale)
        label = {name: text for text, name in THRESHOLD_METHODS}[method]
        rule = ', '.join('> 0' if v is None else f'{e} > {v:.4g}'
                         for e, v in self.levels.items())
        self._status.setText(f"Chosen: {self.channels}, {label} ({rule}), "
                             f"{self.mask.mean() * 100:.1f}% of the volume. "
                             "The next cell uses it.")

    def add_to_viewer(self, area: str = 'right'):
        """Dock the panel in the viewer."""
        self.viewer.window.add_dock_widget(self.widget, name=self.title, area=area)
        return self.widget
