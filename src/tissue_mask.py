"""Tissue mask of notebook F: the upper layer of the tissue, from the top of
its signal down to a chosen depth.

In every XY column the tissue top is the first voxel, counted from the top
side of the stack (its first or its last Z slice), where the signal --
smoothed in XY over about a nucleus -- exceeds a threshold.  Between nuclei a
column finds it too deep, so each column takes the highest top within its
surroundings (:data:`NEIGHBOURHOOD_UM`), smoothed.  The mask is the band
from there a depth down along Z, and a safety zone above it, so the nuclei
at the very surface are not cut off.  A nucleus is classified when its
centroid lies in the mask.

The panel never changes the notebook's labels: it keeps the labels inside
the mask, and :func:`labels_to_classify` hands them to *Initialize
classifier* when the mask was made for those very labels.  F's export
records the settings of the mask applied (:func:`save_record`) next to the
classification; notebook G's panel (:class:`SegmentationMaskPanel`) starts
from that record and cuts the watershed with the same mask.
"""

from __future__ import annotations

import io
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)

TOP_SIDES = (('First Z', 'first'), ('Last Z', 'last'))
SMOOTH_UM = 3.0              # XY Gaussian sigma of the signal: about a nucleus radius
NEIGHBOURHOOD_UM = 20.0      # a column takes the highest top within this XY window
DEFAULT_DEPTH_UM = 30.0
DEFAULT_SAFETY_UM = 5.0      # above the top: about a nucleus radius
SLAB_UM = 20.0               # Preview: an XZ slab this thick in the middle of Y
NUCLEUS_REACH_UM = 30.0      # a nucleus centred in the slab lies within this of it

BAND, SAFETY = 1, 2          # mask values: below the tissue top, above it
MASK_COLOURS = {BAND: (0.0, 0.85, 1.0, 1.0), SAFETY: (1.0, 0.55, 0.0, 1.0)}
MASK_LAYER, SIGNAL_LAYER = 'tissue_mask', 'tissue signal'
RECORD_SUFFIX = '_tissue_mask.json'   # next to F's <stem>_classification.csv
_SETTINGS = ('file', 'channels', 'top', 'auto', 'threshold', 'blur', 'surface', 'keep',
             'depth', 'safety', 'rows')
KEEP_MODES = (('Depth band', 'band'), ('Surface rows', 'rows'), ('Both', 'both'))
JOINT_COLOUR = (0.25, 0.4, 1.0, 1.0)       # Preview: the joint space (surface rows)
ROW_COLOURS = ('#ffd23f', '#00d0ff', '#ff66ff')   # rows 1, 2, deeper; not kept grey
GAP_COLOUR = '#ff8c00'                    # nuclei at gap columns: for removal
THREADS = min(32, os.cpu_count() or 1)   # slices at a time; ndimage, numpy free the GIL


# ----------------------------------------------------------------------------
# Tissue top
# ----------------------------------------------------------------------------

def _sign(top: str) -> int:
    """+1 when the tissue top faces the first Z slice, -1 for the last."""
    if top not in ('first', 'last'):
        raise ValueError(f"top must be 'first' or 'last', got {top!r}")
    return 1 if top == 'first' else -1


def _each_slice(fn: Callable[[int], None], nz: int) -> None:
    """``fn(z)`` for every z, in threads."""
    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(fn, range(nz)))


def _smoothed_slices(signal: np.ndarray, spacing: Sequence[float], top: str,
                     smooth_um: float = SMOOTH_UM, step: int = 1,
                     workers: int = THREADS) -> Iterator[np.ndarray]:
    """The slices of *signal* from the top side on, each smoothed in XY
    (float32), in order; smoothed *workers* at a time, in threads."""
    sigma = [smooth_um / v for v in spacing[1:]]
    planes = signal[::_sign(top)][::step]

    def smooth(plane: np.ndarray) -> np.ndarray:
        return ndimage.gaussian_filter(plane.astype(np.float32), sigma)

    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(planes), workers):
            yield from pool.map(smooth, planes[start:start + workers])


def auto_threshold(signal: np.ndarray, spacing: Sequence[float],
                   smooth_um: float = SMOOTH_UM, max_slices: int = 16) -> float:
    """ISODATA threshold of the XY-smoothed signal, midway between the mean
    of the nuclei and that of the background (up to *max_slices* slices
    sampled).  On NA13 within a grey level of Otsu's, which with two cleanly
    separated levels returns any value between them (skimage: the lowest)."""
    from skimage.filters import threshold_isodata

    step = max(1, -(-signal.shape[0] // max_slices))
    sample = np.stack([plane[::2, ::2] for plane in
                       _smoothed_slices(signal, spacing, 'first', smooth_um, step)])
    return float(threshold_isodata(sample))


def _smooth_map(values: np.ndarray, sigma: Sequence[float]) -> np.ndarray:
    """Gaussian smoothing of a map over its finite values; NaN elsewhere."""
    valid = np.isfinite(values)
    weight = ndimage.gaussian_filter(valid.astype(np.float64), sigma, mode='nearest')
    total = ndimage.gaussian_filter(np.where(valid, values, 0.0), sigma, mode='nearest')
    out = np.full(values.shape, np.nan)
    out[valid] = total[valid] / weight[valid]
    return out


def slab_rows(ny: int, spacing_y: float, slab_um: float = SLAB_UM) -> slice:
    """The Y rows of the preview's slab: *slab_um* thick, in the middle."""
    n = min(ny, max(1, int(round(slab_um / spacing_y))))
    start = (ny - n) // 2
    return slice(start, start + n)


def _reach(spacing_y: float, smooth_um: float, neighbourhood_um: float) -> int:
    """Rows beyond which the signal no longer changes the tissue top of a
    row: the signal blur, the neighbourhood window and the smoothing of the
    map, one after the other (ndimage cuts a Gaussian at 4 sigma)."""
    def gaussian(sigma_um: float) -> int:
        return int(4.0 * sigma_um / spacing_y + 0.5)

    window = max(1, int(round(neighbourhood_um / spacing_y)))
    return gaussian(smooth_um) + window // 2 + gaussian(neighbourhood_um / 4)


def tissue_top(signal: np.ndarray, spacing: Sequence[float], threshold: float,
               top: str = 'first', smooth_um: float = SMOOTH_UM,
               neighbourhood_um: float = NEIGHBOURHOOD_UM,
               rows: Optional[slice] = None) -> np.ndarray:
    """Stack z of the tissue top in every (y, x) column.

    Parameters
    ----------
    signal : np.ndarray
        ``(Z, Y, X)`` signal whose first appearance is the tissue top.
    spacing : sequence of float
        Voxel size (z, y, x) in um.
    threshold : float
        Smoothed signal above which a voxel counts as tissue
        (:func:`auto_threshold`).
    top : {'first', 'last'}
        The Z slice the tissue top faces.
    smooth_um : float
        XY Gaussian sigma of the signal.
    neighbourhood_um : float
        Each column takes the highest top within this XY window, and the
        result is smoothed over a quarter of it.
    rows : slice, optional
        Only these Y rows (:func:`slab_rows`), from them and the rows within
        reach of the smoothing: the values of the whole volume there.

    Returns
    -------
    np.ndarray
        ``(Y, X)`` float -- ``(rows, X)`` -- z in slices of the stack; NaN
        where no column within the neighbourhood reaches the threshold.
    """
    if rows is None:
        return _tissue_top(signal, spacing, threshold, top, smooth_um, neighbourhood_um)
    start, stop, _ = rows.indices(signal.shape[1])
    reach = _reach(spacing[1], smooth_um, neighbourhood_um)
    low, high = max(0, start - reach), min(signal.shape[1], stop + reach)
    part = _tissue_top(signal[:, low:high], spacing, threshold, top, smooth_um,
                       neighbourhood_um)
    return part[start - low:stop - low]


def _tissue_top(signal: np.ndarray, spacing: Sequence[float], threshold: float,
                top: str, smooth_um: float, neighbourhood_um: float) -> np.ndarray:
    nz = signal.shape[0]
    depth = np.full(signal.shape[1:], np.inf)          # slices below the top side
    for d, plane in enumerate(_smoothed_slices(signal, spacing, top, smooth_um)):
        missing = np.isinf(depth)
        if not missing.any():
            break
        depth[missing & (plane > threshold)] = d
    size = [max(1, int(round(neighbourhood_um / v))) for v in spacing[1:]]
    depth = ndimage.minimum_filter(depth, size=size, mode='nearest')
    depth = _smooth_map(depth, [neighbourhood_um / 4 / v for v in spacing[1:]])
    return depth if top == 'first' else nz - 1 - depth


# ----------------------------------------------------------------------------
# The band and the nuclei in it
# ----------------------------------------------------------------------------

def _zones(below: np.ndarray, depth_um: float, safety_um: float,
           spacing: Sequence[float]) -> np.ndarray:
    """Mask values for positions *below* slices below the tissue top:
    :data:`BAND` down to *depth_um*, :data:`SAFETY` up to *safety_um* above
    it, 0 elsewhere and where there is no top (NaN)."""
    zone = np.zeros(np.shape(below), np.uint8)
    zone[(below >= 0) & (below < depth_um / spacing[0])] = BAND
    zone[(below < 0) & (below >= -safety_um / spacing[0])] = SAFETY
    return zone


def inside(centroids: np.ndarray, top_z: np.ndarray, depth_um: float,
           spacing: Sequence[float], top: str = 'first',
           safety_um: float = 0.0) -> np.ndarray:
    """Whether each centroid (``(n, 3)``, voxels) lies in the mask: at most
    *safety_um* above the tissue top of its column and less than *depth_um*
    below it."""
    z, y, x = np.asarray(centroids, float).reshape(-1, 3).T
    yi = np.clip(np.rint(y).astype(int), 0, top_z.shape[0] - 1)
    xi = np.clip(np.rint(x).astype(int), 0, top_z.shape[1] - 1)
    below = _sign(top) * (z - top_z[yi, xi])          # slices below the top
    return _zones(below, depth_um, safety_um, spacing) > 0


def mask_volume(top_z: np.ndarray, depth_um: float, spacing: Sequence[float], nz: int,
                top: str = 'first', safety_um: float = 0.0) -> np.ndarray:
    """The mask, ``(nz, Y, X)`` uint8: :data:`BAND` from the tissue top down
    *depth_um*, :data:`SAFETY` the *safety_um* above it."""
    sign = _sign(top)
    out = np.empty((nz,) + top_z.shape, np.uint8)

    def fill(z: int) -> None:
        out[z] = _zones(sign * (z - top_z), depth_um, safety_um, spacing)

    _each_slice(fill, nz)
    return out


def mask_projection(top_z: np.ndarray, depth_um: float, spacing: Sequence[float],
                    nz: int, top: str = 'first',
                    safety_um: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """The mask as seen in an XZ projection: the share of the Y extent in
    the band and in the safety zone at every (z, x), two ``(nz, X)`` floats."""
    sign = _sign(top)
    band, safety = np.empty((2, nz, top_z.shape[1]))

    def fill(z: int) -> None:
        zone = _zones(sign * (z - top_z), depth_um, safety_um, spacing)
        band[z], safety[z] = (zone == BAND).mean(axis=0), (zone == SAFETY).mean(axis=0)

    _each_slice(fill, nz)
    return band, safety


def label_centroids(labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Ids of the labels present and their centroids (``(n, 3)``, voxels):
    the voxels of every label counted and their coordinates summed, slice by
    slice in threads, from the labelled voxels alone."""
    n = int(labels.max(initial=0)) + 1
    nx = labels.shape[2]

    def sums(z: int) -> np.ndarray:
        flat = labels[z].ravel()
        where = np.flatnonzero(flat)
        ids = flat[where].astype(np.intp)
        count = np.bincount(ids, minlength=n).astype(float)
        return np.stack([count, z * count, np.bincount(ids, where // nx, n),
                         np.bincount(ids, where % nx, n)])

    with ThreadPoolExecutor(THREADS) as pool:
        total = sum(pool.map(sums, range(labels.shape[0])), np.zeros((4, n)))
    ids = np.flatnonzero(total[0, 1:]) + 1
    return ids, (total[1:, ids] / total[0, ids]).T


def restrict(labels: np.ndarray, keep: Sequence[int]) -> np.ndarray:
    """Copy of *labels* with only the ids in *keep*."""
    lut = np.zeros(int(labels.max()) + 1, labels.dtype)
    keep = np.asarray(keep, int)
    lut[keep] = keep
    return lut[labels]


def labels_to_classify(labels: np.ndarray, panel: 'TissueMaskPanel' = None) -> np.ndarray:
    """*labels*, or the nuclei inside the tissue mask when *panel* applied
    one to these very labels (not to labels loaded before)."""
    if panel is None or panel.labels is panel.source:
        return labels
    if panel.source is not labels:
        logger.warning('The tissue mask was made for labels loaded before: not applied. '
                       'Re-run the Tissue mask cell to use it.')
        return labels
    return panel.labels


def add_surface_rows(results: 'pd.DataFrame', panel: 'TissueMaskPanel' = None,
                     labels: np.ndarray = None) -> 'pd.DataFrame':
    """*results* (F's classification table) with the row of every nucleus
    from the tissue surface (``surface_row``, 0: none) and whether it lies at
    a gap column in the tissue (``at_gap``: leave it out of analyses)
    when *panel* kept surface rows of these very labels; the pieces of a
    split nucleus take its row.  Else *results* as they are."""
    rows = getattr(panel, 'applied_rows', None)
    if rows is None or panel.source is not labels:
        return results
    origin = results['label_id']
    if 'split_from' in results:
        origin = results['split_from'].where(results['split_from'] > 0, origin)
    out = results.copy()
    out['surface_row'] = origin.map(rows).fillna(0).astype(int)
    out['at_gap'] = origin.isin(getattr(panel, 'applied_at_gap', None) or ())
    return out


# ----------------------------------------------------------------------------
# The record of F's mask, for notebook G
# ----------------------------------------------------------------------------

def record_applies(panel: 'TissueMaskPanel' = None, labels: np.ndarray = None) -> bool:
    """Whether *panel* applied a mask to these very *labels* (then
    :func:`save_record` writes a record)."""
    return (panel is not None and panel.applied_settings is not None
            and panel.source is labels)


def save_record(path: Union[str, Path], panel: 'TissueMaskPanel' = None,
                labels: np.ndarray = None) -> Optional[Path]:
    """Write the settings of the mask *panel* applied to *labels* -- signal
    file and channel, top side, threshold, blur, surface, depth, safety -- to
    *path* (JSON); None and nothing written when no mask was applied to
    these labels."""
    if not record_applies(panel, labels):
        return None
    path = Path(path)
    path.write_text(json.dumps(panel.applied_settings, indent=2))
    return path


def load_record(path: Union[str, Path]) -> Dict[str, Any]:
    """The settings :func:`save_record` wrote."""
    return json.loads(Path(path).read_text())


def find_record(classification_csv: Optional[Union[str, Path]]) -> Optional[Path]:
    """F's record of its tissue mask next to its ``<stem>_classification.csv``,
    or None."""
    if not classification_csv:
        return None
    csv = Path(classification_csv)
    if not csv.name.endswith('_classification.csv'):
        return None
    path = csv.with_name(csv.name[:-len('_classification.csv')] + RECORD_SUFFIX)
    return path if path.is_file() else None


# ----------------------------------------------------------------------------
# Preview
# ----------------------------------------------------------------------------

def preview_png(projection: np.ndarray, spacing: Sequence[float], top: str, title: str,
                overlays: Sequence[Tuple[np.ndarray, Sequence[float]]] = (),
                points: Sequence[Tuple[np.ndarray, str]] = ()) -> bytes:
    """PNG of the XZ projection (tissue top up, Z to scale), tinted by the
    *overlays* -- (share of each (z, x) in [0, 1], RGBA) -- with the nuclei
    centroids of *points* -- (centroids ``(n, 3)``, colour) -- on top."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    vz, _, vx = spacing
    nz, nx = projection.shape
    sign = _sign(top)
    projection = projection[::sign]
    extent = (0, nx * vx, nz * vz, 0)
    width = 9.0
    height = float(np.clip(width * nz * vz / (nx * vx), 1.5, 9.0)) + 0.8
    fig = Figure(figsize=(width, height))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    ax.imshow(projection, cmap='gray', extent=extent, interpolation='nearest',
              vmin=float(projection.min()), vmax=float(np.percentile(projection, 99.5)))
    for share, colour in overlays:
        overlay = np.zeros(share.shape + (4,))
        overlay[..., :3] = colour[:3]
        overlay[..., 3] = 0.4 * share[::sign]
        ax.imshow(overlay, extent=extent, interpolation='nearest')
    for centroids, colour in points:
        if len(centroids):
            z = centroids[:, 0] if sign > 0 else nz - 1 - centroids[:, 0]
            ax.scatter((centroids[:, 2] + 0.5) * vx, (z + 0.5) * vz, s=3, c=colour,
                       linewidths=0)
    ax.set_xlim(0, nx * vx)
    ax.set_ylim(nz * vz, 0)
    ax.set_xlabel('X (um)')
    ax.set_ylabel('Depth (um)')
    ax.set_title(title)
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=90, bbox_inches='tight')
    return buffer.getvalue()


def show_mask(viewer, mask: np.ndarray, scale: Sequence[float], name: str = MASK_LAYER):
    """Add *mask* (:func:`mask_volume`) to *viewer* as a labels layer -- band
    cyan, safety zone orange -- or replace the data of the layer there."""
    from napari.utils import DirectLabelColormap

    if name in viewer.layers:
        viewer.layers[name].data = mask
        return viewer.layers[name]
    colormap = DirectLabelColormap(color_dict={None: (0.0, 0.0, 0.0, 0.0),
                                               0: (0.0, 0.0, 0.0, 0.0), **MASK_COLOURS})
    return viewer.add_labels(mask, name=name, scale=tuple(scale), opacity=0.35,
                             colormap=colormap)


# ----------------------------------------------------------------------------
# Notebook panel
# ----------------------------------------------------------------------------

class TissueMaskPanel:
    """Panel of notebook F: the tissue mask's signal, top side, threshold,
    smoothing and what it keeps -- a depth band below the tissue top (depth,
    safety zone), or the first rows of nuclei from the surface
    (:mod:`surface_rows`; their rows as :attr:`applied_rows`, for the
    export: :func:`add_surface_rows`).  *Preview* shows the mask in an XZ
    slab of :data:`SLAB_UM` in the middle of Y, computed for that slab only
    (the threshold from the whole signal); *Show in napari* adds the signal
    and the mask of the whole volume to the viewer.  Both follow every change
    of the settings, the signal's too.  *Apply*
    keeps the nuclei inside for the classifier (:func:`labels_to_classify`,
    the mask as :attr:`applied_mask`, its settings as
    :attr:`applied_settings`) and follows every later change until *Remove*
    takes all of them in again; :meth:`on_change` hears of each.

    Parameters
    ----------
    labels : np.ndarray
        The notebook's labels; never modified.
    file_info : dict
        From ``ClassifierWidgets.get_file_paths()``: the nucleus channel
        (else the intensity file) is the default signal, the voxel spacing
        gives the um.
    record : dict, optional
        Settings to start from (:func:`load_record`) instead of the saved
        defaults.
    """

    DEFAULTS = 'E_tissue_mask'
    NOT_APPLIED = 'No mask applied: all nuclei will be classified.'
    APPLIED = ('<b>Mask applied</b> ({settings}): {kept} of {total} nuclei will be '
               'classified. Re-run "Initialize classifier".')
    REMOVED = 'No mask applied: all nuclei will be classified. Re-run "Initialize classifier".'

    def __init__(self, labels: np.ndarray, file_info: Dict[str, Any],
                 record: Optional[Dict[str, Any]] = None):
        import ipywidgets as widgets
        import morphisto_widgets as mw

        self.source = self.labels = labels
        self.applied_mask = self.applied_settings = None
        self.applied_rows = self.applied_at_gap = None
        self.spacing = tuple(float(v) for v in
                             file_info.get('voxel_spacing') or (1.0, 1.0, 1.0))
        nuclei = file_info.get('nuclei_path')
        specs = file_info.get('nuclei_specs') if nuclei else None

        self.file, file_row = mw.file_row(
            'File:', default=nuclei or file_info.get('intensity_path') or '',
            filetypes=[('Image files', '*.ims *.tif *.tiff'), ('All files', '*.*')])
        self.channels = mw.text_input(
            'Ch:', specs[0].label if specs else file_info.get('nuclei_channel') or '0',
            placeholder='5 or c0+c5',
            tooltip='The signal whose first appearance is the tissue top: a channel '
                    '(5) or an expression (c0+c5, max(c1,c4))')
        self.channel_names = widgets.HTML()
        self.top = mw.toggle('Top:', list(TOP_SIDES), 'first', tooltips=[
            'The tissue top faces the first Z slice',
            'The tissue top faces the last Z slice'])
        self.auto = mw.checkbox('Auto', True)
        self.threshold = mw.float_input(
            'Threshold:', 0.0,
            tooltip='Blurred signal above which a voxel counts as tissue. Auto: midway '
                    'between the mean nucleus and background signal (ISODATA)')
        self.blur = mw.float_input(
            'Signal blur (um):', SMOOTH_UM,
            tooltip='XY blur of the signal before the threshold (Gaussian sigma). More '
                    'bridges dim gaps, but loses thin tops')
        self.surface = mw.float_input(
            'Gap bridging (um):', NEIGHBOURHOOD_UM,
            tooltip='Width of the XY window in which each column takes the highest top '
                    'found, smoothed over a quarter of it: dim gaps between nuclei up '
                    'to about this wide do not let the top drop. Larger: flatter top, '
                    'but it follows real steps of the tissue less. Surface rows: gaps '
                    'in the tissue up to this wide are closed (in 3D)')
        self.keep = mw.toggle('Keep:', list(KEEP_MODES), 'band', tooltips=[
            'The nuclei within a depth below the tissue top',
            'The first rows of nuclei from the surface: row 1 lines it, row 2 lies '
            'beneath, ... counted in 3D, into folds and under overhangs',
            'The first rows of nuclei that also lie in the depth band'])
        self.rows = mw.int_input('Rows:', 2,
                                 tooltip='Keep rows 1 to this: 1 = the lining only')
        extent = labels.shape[0] * self.spacing[0]
        self.depth = mw.slider('Depth (um):', min(DEFAULT_DEPTH_UM, extent), 0.0, extent,
                               step=1.0, continuous_update=False)
        self.safety = mw.slider('Safety (um):', min(DEFAULT_SAFETY_UM, extent), 0.0, extent,
                                step=1.0, continuous_update=False,
                                tooltip='Zone above the tissue top that belongs to the '
                                        'mask too, so nuclei at the very surface are kept')
        self.preview_button = mw.render_button('Preview')
        self.napari_button = mw.action_button('Show in napari', style='info')
        self.apply_button = mw.action_button('Apply', style='success')
        self.remove_button = mw.action_button('Remove', style='warning')
        self.status = widgets.HTML()
        self.image = widgets.Image(format='png', layout=widgets.Layout(max_width='100%'))
        self.out = mw.output_area()

        self._signal = self._signal_key = self._projection = None
        self._auto_key = self._auto_value = None
        self._slab = slab_rows(labels.shape[1], self.spacing[1])
        self._slab_top = self._slab_key = None       # Preview: the slab's tissue top
        self._top_z = self._top_key = None           # Apply, napari: the whole volume's
        self._slab_rows = self._slab_rows_key = None     # the same for surface rows
        self._whole_rows_result = self._whole_rows_key = None
        self._centroids = self._slab_nuclei = None
        self._viewer = None
        self._listeners: List[Callable[[], None]] = []
        self._origin_line = ''
        self._preview_line = 'Press Preview to find the tissue top.'
        self._applied_line = self.NOT_APPLIED
        self._update_status()

        mw.enable_when(self.auto, {self.threshold: lambda auto: not auto})
        mw.enable_when(self.keep, {self.depth: lambda keep: keep != 'rows',
                                   self.safety: lambda keep: keep != 'rows',
                                   self.rows: lambda keep: keep != 'band'})
        self.file.continuous_update = self.channels.continuous_update = False
        self.file.observe(self._name_channels, names='value')
        self._name_channels()
        settings = {'top': self.top, 'auto': self.auto, 'threshold': self.threshold,
                    'blur': self.blur, 'surface': self.surface, 'keep': self.keep,
                    'depth': self.depth, 'safety': self.safety, 'rows': self.rows}
        self._widgets = dict(settings, file=self.file, channels=self.channels)
        if record is None:
            mw.load_defaults(settings, self.DEFAULTS)
        else:
            self.use_record(record)
        # a change computes at once, a Preview pressed meanwhile waits for it:
        # both show on the Preview button
        busy = mw.handler(self.out, self.preview_button, busy='Computing...')
        self.preview_button.on_click(busy(self._preview))
        self.napari_button.on_click(mw.handler(self.out, self.napari_button)(self._to_napari))
        self.apply_button.on_click(mw.handler(self.out, self.apply_button,
                                              busy='Applying...')(self._apply))
        self.remove_button.on_click(mw.handler(self.out, self.remove_button)(self._remove))
        reload = busy(self._signal_changed)
        self.file.observe(reload, names='value')
        self.channels.observe(reload, names='value')
        recompute = busy(self._recompute)
        for w in (self.top, self.auto, self.blur, self.surface, self.keep):
            w.observe(recompute, names='value')
        # set by Auto while it is ticked: computed there already
        self.threshold.observe(lambda _: None if self.auto.value else recompute(),
                               names='value')
        show = busy(self._show)
        for w in (self.depth, self.safety, self.rows):
            w.observe(show, names='value')
        self.widget = widgets.VBox([
            file_row, widgets.HBox([self.channels, self.channel_names]),
            self.top, widgets.HBox([self.auto, self.threshold]),
            widgets.HBox([self.blur, self.surface]),
            widgets.HBox([self.keep, self.rows]),
            self.depth, self.safety,
            widgets.HBox([self.preview_button, self.napari_button, self.apply_button,
                          self.remove_button,
                          mw.save_defaults_button(settings, self.DEFAULTS)]),
            self.status, self.image, self.out])

    def _name_channels(self, _=None) -> None:
        from preprocessing import get_imaris_metadata

        path = self.file.value.strip()
        names = (get_imaris_metadata(path).get('channel_names') or []
                 if path.lower().endswith('.ims') else [])
        self.channel_names.value = '&nbsp;&nbsp;' + ', '.join(
            f'c{i} {name}' if name else f'c{i}' for i, name in enumerate(names))

    def _load_signal(self) -> None:
        """The signal of the File and Ch: fields, read again only when they
        changed."""
        from channel_expression import load_specs, parse_channel_specs
        from interactive_classifier import load_volume

        path = self.file.value.strip()
        key = (path, self.channels.value.strip())
        if key == self._signal_key:
            return
        if not path:
            raise ValueError('Select the file with the tissue signal')
        specs = parse_channel_specs(self.channels.value)
        if len(specs) != 1:
            raise ValueError('Enter one channel or expression for the tissue signal, '
                             f'got {[s.label for s in specs]}')
        signal = next(iter(load_specs(specs, lambda ch: load_volume(path, ch)).values()))
        if signal.shape != self.source.shape:
            raise ValueError(f'{specs[0].label} shape {signal.shape} != labels shape '
                             f'{self.source.shape}')
        self._signal, self._signal_key = signal, key
        self._projection = signal[:, self._slab].max(axis=1)

    def _preview(self, _=None) -> None:
        self._load_signal()
        self._recompute()

    def _signal_changed(self, _=None) -> None:
        """Another file or channel: read once a preview was made."""
        if self._signal is not None:
            self._preview()

    def _recompute(self, _=None) -> None:
        """The slab's tissue top -- or surface rows -- for the current top
        side, threshold and smoothing, then the views."""
        if self._signal is None:
            return
        blur, surface = self.blur.value, self.surface.value
        if blur < 0 or surface < 0:
            raise ValueError('Signal blur and surface must be >= 0 um')
        if self.auto.value:
            if self._auto_key != (self._signal_key, blur):
                self._auto_value = round(auto_threshold(self._signal, self.spacing,
                                                        smooth_um=blur), 3)
                self._auto_key = (self._signal_key, blur)
            self.threshold.value = self._auto_value
        if self._uses_rows() and self._top_settings() != self._slab_rows_key:
            self._slab_rows = self._surface_rows(rows=self._slab)
            self._slab_rows_key = self._top_settings()
        if self._uses_band() and self._top_settings() != self._slab_key:
            self._slab_top = self._tissue_top(rows=self._slab)
            self._slab_key = self._top_settings()
        self._show()

    def _uses_band(self) -> bool:
        return self.keep.value in ('band', 'both')

    def _uses_rows(self) -> bool:
        return self.keep.value in ('rows', 'both')

    def _top_settings(self) -> tuple:
        return (self._signal_key, self.top.value, self.threshold.value, self.blur.value,
                self.surface.value)

    def _tissue_top(self, rows: Optional[slice] = None) -> np.ndarray:
        return tissue_top(self._signal, self.spacing, self.threshold.value,
                          self.top.value, smooth_um=self.blur.value,
                          neighbourhood_um=self.surface.value, rows=rows)

    def _whole_top(self) -> np.ndarray:
        """The tissue top of the whole volume for the current settings."""
        if self._top_settings() != self._top_key:
            self._top_z = self._tissue_top()
            self._top_key = self._top_settings()
        return self._top_z

    def _surface_rows(self, rows: Optional[slice] = None):
        from surface_rows import surface_rows

        return surface_rows(self._signal, self.source, self.spacing,
                            self.threshold.value, self.top.value,
                            smooth_um=self.blur.value, gap_um=self.surface.value,
                            rows=rows, territories=rows is None)

    def _whole_rows(self):
        """Surface rows of the whole volume, with the territories, for the
        current settings."""
        if self._top_settings() != self._whole_rows_key:
            self._whole_rows_result = self._surface_rows()
            self._whole_rows_key = self._top_settings()
        return self._whole_rows_result

    def _max_row(self) -> int:
        if self.rows.value < 1:
            raise ValueError('Rows must be 1 or more')
        return int(self.rows.value)

    def _inside(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ids, centroids and whether each lies in the current mask, of the
        whole volume."""
        if self._centroids is None:
            self._centroids = label_centroids(self.source)
        ids, centroids = self._centroids
        return ids, centroids, inside(centroids, self._whole_top(), self.depth.value,
                                      self.spacing, self.top.value, self.safety.value)

    def _nuclei_in_slab(self) -> Tuple[np.ndarray, np.ndarray]:
        """Ids and centroids of the nuclei centred in the slab, y from its
        first row (from the labels within :data:`NUCLEUS_REACH_UM` of it)."""
        if self._slab_nuclei is None:
            start, stop = self._slab.start, self._slab.stop
            reach = int(np.ceil(NUCLEUS_REACH_UM / self.spacing[1]))
            low = max(0, start - reach)
            ids, centroids = label_centroids(self.source[:, low:stop + reach])
            centroids[:, 1] += low - start
            row = np.rint(centroids[:, 1])
            within = (row >= 0) & (row < stop - start)
            self._slab_nuclei = ids[within], centroids[within]
        return self._slab_nuclei

    def _mask_volume(self) -> np.ndarray:
        volume = BAND
        if self._uses_band():
            volume = mask_volume(self._whole_top(), self.depth.value, self.spacing,
                                 self.source.shape[0], self.top.value,
                                 self.safety.value)
        if self._uses_rows():                    # the tissue nearest to kept nuclei
            from surface_rows import kept_territory

            kept = kept_territory(self._whole_rows(), self._max_row(),
                                  self.source.shape)
            volume = np.where(kept, volume, 0).astype(np.uint8)
        return volume

    def _settings_text(self) -> str:
        parts = []
        if self._uses_rows():
            last = self._max_row()
            parts.append('row 1' if last == 1 else f'rows 1-{last}')
        if self._uses_band():
            parts.append(f'depth {self.depth.value:g} um, '
                         f'safety {self.safety.value:g} um')
        return ', '.join(parts)

    def _show(self, _=None) -> None:
        """Preview, status, the applied and the napari mask for the current
        settings."""
        if ((self._uses_band() and self._slab_top is None)
                or (self._uses_rows() and self._slab_rows is None)):
            return
        thickness = (self._slab.stop - self._slab.start) * self.spacing[1]
        title, detail, overlays, points = self._preview_slab(
            f'({thickness:.0f} um XZ slice, mid Y)')
        self.image.value = preview_png(self._projection, self.spacing, self.top.value,
                                       title, overlays, points)
        self._preview_line = f'{title}; {detail}, threshold {self.threshold.value:g}'
        if self.applied_mask is not None:                # applied: follows the settings
            self._apply()
        self._update_status()
        self._update_napari()

    def _preview_slab(self, where: str) -> tuple:
        """Title, details, overlays and points of the slab's preview."""
        ids, centroids = self._nuclei_in_slab()
        kept = np.ones(len(ids), bool)
        overlays, details = [], []
        if self._uses_rows():
            result = self._slab_rows
            found = dict(zip(result.ids.tolist(), result.rows.tolist()))
            row = np.array([found.get(i, 0) for i in ids.tolist()], int)
            flagged = set(result.ids[result.at_gap].tolist())
            gap = np.array([i in flagged for i in ids.tolist()], bool)
            kept &= (row >= 1) & (row <= self._max_row())
            details.append(f'row 1: {(row == 1).sum()}, row 2: {(row == 2).sum()}, '
                           f'deeper: {(row > 2).sum()}, none: {(row == 0).sum()}; '
                           f'at gap columns, for removal (orange): {gap.sum()}')
            if not self._uses_band():
                overlays.append((self._joint_in_slab(), JOINT_COLOUR))
        if self._uses_band():
            kept &= inside(centroids, self._slab_top, self.depth.value, self.spacing,
                           self.top.value, self.safety.value)
            band, safety = mask_projection(self._slab_top, self.depth.value,
                                           self.spacing, self.source.shape[0],
                                           self.top.value, self.safety.value)
            overlays += [(band, MASK_COLOURS[BAND]), (safety, MASK_COLOURS[SAFETY])]
            found = 100 * np.isfinite(self._slab_top).mean()
            details.append(f'tissue top found in {found:.0f} % of its columns')
        verb = 'inside' if self.keep.value == 'band' else 'kept'
        title = (f'{self._settings_text().capitalize()}: {int(kept.sum())} of '
                 f'{len(ids)} nuclei {verb} {where}')
        points = [(centroids[~kept], '#9a9a9a')]
        if self._uses_rows():
            for colour, chosen in zip(ROW_COLOURS, (row == 1, row == 2, row > 2)):
                points.append((centroids[kept & chosen & ~gap], colour))
            points.append((centroids[kept & gap], GAP_COLOUR))
        else:
            points.append((centroids[kept], '#ffd23f'))
        return title, '; '.join(details), overlays, points

    def _joint_in_slab(self) -> np.ndarray:
        """The joint space's share of the slab's rows, on the stack's X."""
        result = self._slab_rows
        factor = result.factor
        first = (self._slab.start - result.start) // factor
        last = -(-(self._slab.stop - result.start) // factor)
        joint = result.joint[:, first:last].mean(axis=1)
        return np.repeat(joint, factor, axis=1)[:, :self.source.shape[2]]

    def _update_status(self) -> None:
        lines = (self._origin_line, self._preview_line, self._applied_line)
        self.status.value = '<br>'.join(line for line in lines if line)

    def settings(self) -> Dict[str, Any]:
        """The current settings, as :func:`save_record` writes them."""
        return {key: self._widgets[key].value for key in _SETTINGS}

    def use_record(self, record: Dict[str, Any]) -> None:
        """Set the widgets to recorded settings (:func:`load_record`)."""
        for key in _SETTINGS:
            if key in record:
                self._widgets[key].value = record[key]
        self._origin_line = "Settings of notebook F's run."
        self._update_status()

    def show_in(self, viewer) -> None:
        """The signal and the mask as layers of *viewer*; the mask follows
        the settings while that viewer is the current one."""
        if self._signal is None:
            raise ValueError('Press Preview first')
        if SIGNAL_LAYER in viewer.layers:
            viewer.layers[SIGNAL_LAYER].data = self._signal
        else:
            viewer.add_image(self._signal, name=SIGNAL_LAYER, colormap='gray',
                             blending='additive', scale=self.spacing)
        show_mask(viewer, self._mask_volume(), self.spacing)
        self._viewer = viewer

    def _update_napari(self) -> None:
        import napari

        if self._viewer is None:
            return
        if napari.current_viewer() is not self._viewer:   # closed or replaced
            self._viewer = None
            return
        show_mask(self._viewer, self._mask_volume(), self.spacing)

    def _to_napari(self, _=None) -> None:
        from napari_utils import get_viewer, init_viewer

        if self._signal is None:
            self._preview()
        viewer = get_viewer()
        if viewer is None:
            init_viewer(title='Tissue mask')
            viewer = get_viewer()
        self.show_in(viewer)

    def _apply(self, _=None) -> None:
        if self._signal is None:
            raise ValueError('Press Preview first')
        self.applied_rows = self.applied_at_gap = None
        if self._uses_band():
            ids, _, kept = self._inside()
        if self._uses_rows():
            result = self._whole_rows()
            in_rows = (result.rows >= 1) & (result.rows <= self._max_row())
            if self._uses_band():                              # rows within the band
                kept = kept & np.isin(ids, result.ids[in_rows])
            else:
                ids, kept = result.ids, in_rows
            self.applied_rows = dict(zip(result.ids.tolist(), result.rows.tolist()))
            self.applied_at_gap = set(result.ids[result.at_gap].tolist())
        self.labels = restrict(self.source, ids[kept])
        self.applied_mask = self._mask_volume()
        self.applied_settings = self.settings()
        self._applied_line = self.APPLIED.format(settings=self._settings_text(),
                                                 kept=int(kept.sum()), total=len(ids))
        self._update_status()
        self._changed()

    def _remove(self, _=None) -> None:
        self.labels, self.applied_mask, self.applied_settings = self.source, None, None
        self.applied_rows = self.applied_at_gap = None
        self._applied_line = self.REMOVED
        self._update_status()
        self._changed()

    def on_change(self, callback: Callable[[], None]) -> None:
        """Call *callback* whenever the applied mask changes: Apply, a
        setting changed while applied, Remove."""
        self._listeners.append(callback)

    def _changed(self) -> None:
        for callback in self._listeners:
            callback()

    def display(self) -> None:
        from IPython.display import display
        display(self.widget)


class SegmentationMaskPanel(TissueMaskPanel):
    """The tissue mask panel in notebook G: the same mask and defaults as
    notebook F, started from F's record of its run when there is one
    (:func:`find_record`).  *Apply* hands the mask (:attr:`applied_mask`) to
    the watershed, which floods only inside it -- the cells are cut where it
    ends; *labels* (the nuclei, for the preview) are not used further."""

    NOT_APPLIED = 'No mask applied: the watershed floods the whole cell mask.'
    APPLIED = ('<b>Mask applied</b> ({settings}), following the settings: the watershed '
               'floods only inside it -- the crop preview at once, the full volume after '
               're-running its landscape and watershed cells. {kept} of {total} '
               'nuclei lie in it.')
    REMOVED = ('No mask applied: the watershed floods the whole cell mask. Re-run the '
               'full-volume landscape and watershed cells.')

    def __init__(self, labels: np.ndarray, file_info: Dict[str, Any],
                 record: Optional[Dict[str, Any]] = None):
        super().__init__(labels, file_info, record)
        if record is None:
            self._origin_line = ("Notebook F's default settings: no record of its run "
                                 'next to the classification.')
            self._update_status()
