"""
src/label_repair_panel.py
Review and repair of a nuclei segmentation -- all of it; notebook E only
segments.  The panels of ``notebooks/morphisto/E+_repair_labels.ipynb``:

1. :class:`RepairPanel` (LOAD) -- raw image and segmentation from files into
   napari; finds E's Cellpose flows of the image; suspects scored earlier for
   these labels open in the review dock.
2. REFINE -- ``label_refinement_panel.RefinementPanel`` (built after the load,
   :class:`AfterLoad`): connect split labels, grow labels to their nucleus.
3. REVIEW -- :class:`ChecksPanel` (small / large / duplicate labels, cut-offs on
   a volume histogram) and :func:`suspects_panel` (the ranker of
   X_label_feedback); both lists are walked in one dock (``suspect_navigator``).
4. :class:`RepairStartPanel` (REPAIR) -- crop by crop for training data, or in
   the whole volume (``repair_widget``); the review dock's *Add to crop
   selection* feeds the crop repair.
5. :class:`LabelsExport` (EXPORT) -- the version to keep into
   ``<data folder>/E_nuclear_segmentation/``, where F and G look for E's labels.

Then iPad batches (:class:`IpadExportPanel`, :class:`IpadImportPanel`),
crops of other machines (:class:`MergePanel`) and :class:`DeleteCropsPanel`.

The load starts the notebook's run record (``<data folder>/E+_repair_labels/``,
``morphisto_io.open_results``); checks, repair starts, exports, merges, iPad
batches and deletions are recorded in it.  The crops go to the training crops
folder, the iPad batches to the Drive folder and the exported labels to E's
folder -- not to the results folder.
"""

from __future__ import annotations

import html
import json
import platform
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import ipywidgets as widgets
import numpy as np
import tifffile
from IPython.display import display

import morphisto_widgets as mw

NOTEBOOK = 'E+_repair_labels'
CROPS = 'Crops (training data)'
WHOLE = 'Whole image'
MODES = (CROPS, WHOLE)
SUSPECTS_DOCK = 'Suspects'
E_FOLDER = 'E_nuclear_segmentation'      # where F and G look for E's labels
FLOWS_SUFFIX = '_flows_checkpoint.npz'   # E's Cellpose network output
IMAGE_TYPES = [('Images', '*.ims *.tif *.tiff *.h5 *.hdf5'), ('All files', '*.*')]
LABEL_TYPES = [('Label images', '*.tif *.tiff *.h5 *.hdf5'), ('All files', '*.*')]


# ------------------------------------------------------------------ helpers
def repair_source(path: Path, dtype) -> str:
    """Dataset label recorded with every crop: file name and data type."""
    return f'{Path(path).name} ({np.dtype(dtype)})'


def file_voxel_size(path: Path) -> Optional[Tuple[float, float]]:
    """``(z, yx)`` voxel size in micrometres from the file's metadata, or None."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == '.ims':
        from preprocessing import get_imaris_metadata
        meta = get_imaris_metadata(path)
        if 'z_spacing' in meta and 'y_spacing' in meta:
            return float(meta['z_spacing']), float(meta['y_spacing'])
        return None
    if suffix in ('.tif', '.tiff'):
        with tifffile.TiffFile(path) as tf:
            spacing = (tf.imagej_metadata or {}).get('spacing')
            res = tf.pages[0].tags.get('XResolution')
            if spacing is None or res is None or not res.value[0]:
                return None
            pixels, unit = res.value                  # pixels per unit length
            return float(spacing), unit / pixels
    return None


def load_repair_data(intensity_path: Path, labels_path: Path,
                     channel: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Raw image and segmentation, checked against each other.

    Raises
    ------
    ValueError
        The segmentation is not an integer label image, or its shape differs
        from the image's.
    """
    from preprocessing import load_volume

    image = np.asarray(load_volume(str(intensity_path), channel=channel)[0])
    labels = np.asarray(load_volume(str(labels_path))[0])
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f'the segmentation must be an integer label image, '
                         f'got {labels.dtype}: {Path(labels_path).name}')
    if image.shape != labels.shape:
        raise ValueError(f'shape mismatch: image {image.shape} vs segmentation '
                         f'{labels.shape}')
    return image, labels


def source_range(intensity_path: Path, channel: int, image: np.ndarray,
                 whole: bool = True) -> Tuple[float, float]:
    """Tissue range crops of this dataset are normalized with: that of the
    file (:func:`normalization.dataset_range`, stored next to it -- the range
    inference uses).  *whole*: *image* is the file's whole volume, so the file
    is not read again; otherwise the file is read.  The tissue range of
    *image* when the file cannot be read."""
    from normalization import dataset_range, tissue_range

    try:
        info = dataset_range(intensity_path, channel, volume=image if whole else None)
        return tuple(info['lowhigh'])
    except (OSError, KeyError, ValueError):       # unreadable header: the loaded data
        return tissue_range(image)


def repair_provenance(image: np.ndarray, path: Path, channel: int = 0,
                      original: Optional[Path] = None,
                      original_channel: Optional[int] = None) -> Dict[str, Any]:
    """What every crop cut from *image* records, as repair-widget arguments.

    Parameters
    ----------
    image : np.ndarray
        The intensities being repaired, loaded whole from *path*.
    path : Path
        File *image* was loaded from: the crops' source and the file their
        position in the volume refers to.
    channel : int
        Channel of *image* in the file.
    original : Path, optional
        Uncropped dataset *path* was cut from; its range normalizes the
        crops, as inference preselects it.
    original_channel : int, optional
        Nuclei channel of *original* (a single-channel crop of a
        multi-channel original has them elsewhere); *channel* when None.

    Returns
    -------
    dict
        ``source``, ``source_path`` and ``source_range``.
    """
    path = Path(path)
    if original and Path(original) != path:
        if original_channel is None:
            original_channel = channel
        low_high = source_range(original, original_channel, image, whole=False)
    else:
        low_high = source_range(path, channel, image)
    return {'source': repair_source(path, image.dtype),
            'source_path': str(path.resolve()), 'source_range': low_high}


def crops_summary(crops_dir: Path) -> str:
    """One line: how many crops the folder holds, how many were committed on
    this machine (``host`` of the sidecar), and the newest."""
    crops_dir = Path(crops_dir)
    crops = sorted(crops_dir.glob('*_img.tif'))
    host, mine = platform.node(), 0
    for img in crops:
        meta = img.with_name(img.name.replace('_img.tif', '_meta.json'))
        try:
            mine += json.loads(meta.read_text()).get('host') == host
        except (OSError, ValueError):
            pass
    text = f'{crops_dir}: {len(crops)} crops, {mine} committed on this machine ({host})'
    return text + (f', newest {crops[-1].name[:-8]}' if crops else '')


def _record(event: str, **data) -> None:
    """Add *event* to the notebook's run record (none before the load)."""
    import morphisto_io

    morphisto_io.record(event, **data)


# ------------------------------------------------------------------ panels
class RepairPanel:
    """1. LOAD: raw image, channel, segmentation, voxel size and the crops
    folder; **Load** reads both files, checks them against each other and
    opens them in napari (``Nuclei``, ``Segmentation``).  The later parts
    bind to that viewer through :attr:`after_load` (REFINE, REVIEW, REPAIR,
    EXPORT); E's Cellpose flows of the image are found when they exist
    (:attr:`flows_path`), and suspects scored earlier for these labels open
    in the review dock.

    Blank file fields get the files of the last load (``Set as default``
    values first); the load makes the image's data folder the workspace and
    starts the run record in ``<data folder>/E+_repair_labels/``.

    Parameters
    ----------
    crops_dir : Path
        Default crops folder (commits go here).
    """

    def __init__(self, crops_dir: Path) -> None:
        self.w_image, row_image = mw.file_row('Raw image:', filetypes=IMAGE_TYPES)
        self.w_channel = mw.int_input('Channel:', 0)
        self.w_labels, row_labels = mw.file_row('Segmentation:', filetypes=LABEL_TYPES)
        self.w_vz = mw.float_input('Voxel Z (um):', 0.3)
        self.w_vyx = mw.float_input('Voxel XY (um):', 0.116)
        self.w_crops, row_crops = mw.dir_row('Crops folder:', default=str(crops_dir))
        self.voxel_note = widgets.HTML()
        self.status = widgets.HTML()
        self.out = mw.output_area()
        self.btn = mw.action_button('Load', style='success', width='160px')
        self.btn.on_click(mw.handler(self.out, self.btn, busy='loading...')(self.load))
        self.w_image.observe(lambda _: self._voxel_from_file(), names='value')
        self.settings = {'image': self.w_image, 'channel': self.w_channel,
                         'labels': self.w_labels, 'voxel_z': self.w_vz,
                         'voxel_xy': self.w_vyx, 'crops_dir': self.w_crops}
        mw.load_defaults(self.settings, NOTEBOOK)
        import morphisto_io
        self.inputs = morphisto_io.Remembered(NOTEBOOK, {
            'image': self.w_image, 'channel': self.w_channel, 'labels': self.w_labels})
        self.inputs.fill()                 # blank fields: the files of the last load
        self.panel = widgets.VBox([
            row_image, self.w_channel, row_labels,
            widgets.HBox([self.w_vz, self.w_vyx, self.voxel_note]),
            row_crops,
            widgets.HBox([self.btn, mw.save_defaults_button(self.settings, NOTEBOOK)]),
            self.status, self.out,
        ])
        self.image = self.labels = self.widget = self.viewer = self.navigator = None
        self.provenance = self.voxel_um = self.labels_path = self.image_path = None
        self.results: Optional[Path] = None
        self.flows_path: Optional[Path] = None
        self.crops_dir: Optional[Path] = None
        self.channel = 0
        self.mode: Optional[str] = None          # set by 4. REPAIR
        self._cellprob: Any = None
        self.after_load: List[Callable[[], None]] = []

    def _voxel_from_file(self) -> None:
        path = Path(self.w_image.value.strip().strip('"'))
        try:
            size = file_voxel_size(path) if path.is_file() else None
        except (OSError, KeyError, ValueError):
            size = None
        if size:
            self.w_vz.value, self.w_vyx.value = round(size[0], 4), round(size[1], 4)
            self.voxel_note.value = '<span style="color:#2a7f2a; font-size:11px">from the file</span>'
        else:
            self.voxel_note.value = ('<span style="color:#666; font-size:11px">'
                                     'not in the file -- check</span>')

    @property
    def loaded(self) -> bool:
        return self.viewer is not None

    @property
    def stem(self) -> str:
        """The image's file stem: the sample name of exports and suspects."""
        return Path(self.image_path).stem

    def load(self, _=None) -> None:
        """Read both files and open them in a new napari viewer."""
        import napari_utils

        image_path = Path(self.w_image.value.strip().strip('"'))
        labels_path = Path(self.w_labels.value.strip().strip('"'))
        crops_dir = Path(self.w_crops.value.strip().strip('"'))
        for what, p in (('raw image', image_path), ('segmentation', labels_path)):
            if not p.is_file():
                raise FileNotFoundError(f'{what} not found: {p}')
        import morphisto_io as mio

        self.image, self.labels = load_repair_data(image_path, labels_path,
                                                   self.w_channel.value)
        # the image's data folder: workspace and results folder, run record
        self.results = mio.open_results(NOTEBOOK, image_path, {
            'image': image_path, 'labels': labels_path, 'crops folder': crops_dir})
        self.inputs.save()
        mio.line('Image', f'{image_path.name} (channel {self.w_channel.value}): '
                          f'{self.image.shape} {self.image.dtype}')
        mio.line('Labels', f'{labels_path.name}: {int(self.labels.max())} labels')
        provenance = repair_provenance(self.image, image_path, self.w_channel.value)
        low, high = provenance['source_range']
        mio.line('Range', f'dataset tissue range {low:.4g} - {high:.4g} (recorded with '
                          'every crop)')
        scale = (self.w_vz.value, self.w_vyx.value, self.w_vyx.value)
        self.provenance, self.voxel_um = provenance, scale
        self.labels_path, self.image_path = labels_path, image_path
        self.channel, self.crops_dir = int(self.w_channel.value), crops_dir
        self.widget, self.mode, self.navigator, self._cellprob = None, None, None, None
        flows = self.results.parent / E_FOLDER / f'{image_path.stem}{FLOWS_SUFFIX}'
        self.flows_path = flows if flows.is_file() else None
        mio.line('Flows', f'{flows.name} of E_nuclear_segmentation (cell probability for '
                          'REFINE, Cellpose features for the suspects)' if self.flows_path
                 else 'no Cellpose flows of E for this image -- REFINE fills by the stain, '
                      'the suspects rank without Cellpose features')
        napari_utils.init_viewer(title=f'Label Repair - {image_path.name}', force_new=True)
        sample = self.image[::4, ::4, ::4]
        napari_utils.add_image_layer(
            self.image, name='Nuclei', colormap='gray', opacity=1.0, scale=scale,
            contrast_limits=[float(sample.min()), float(np.percentile(sample, 99.9))])
        napari_utils.add_labels_layer(self.labels, name='Segmentation', opacity=0.7,
                                      scale=scale)
        self.viewer = napari_utils.get_viewer()
        crops_dir.mkdir(parents=True, exist_ok=True)
        self.status.value = f'<b>Commits go to</b> {crops_summary(crops_dir)}'
        self._dock_suspects()
        for hook in self.after_load:
            hook()
        mio.line('Next', 'refine (2.), review (3.) and repair (4.) the labels in napari, '
                         'then export the version to keep (5.)')

    def cellprob(self) -> Optional[np.ndarray]:
        """Cellpose cell probability of E's flows checkpoint (read once), when
        it has the image's shape; else None."""
        if self._cellprob is None and self.flows_path is not None:
            try:
                with np.load(str(self.flows_path), allow_pickle=False) as z:
                    cellprob = z['cellprob']
            except (OSError, ValueError, KeyError):
                cellprob = None
            self._cellprob = (cellprob if cellprob is not None
                              and cellprob.shape == self.image.shape else False)
        return self._cellprob if self._cellprob is not False else None

    def dock_review(self, table, labels: np.ndarray, what: str) -> None:
        """Walk *table* (suspects format) in the review dock, in place of the
        list before; *Add to crop selection* works while the crop repair runs."""
        import morphisto_io as mio
        import suspect_navigator

        window = self.viewer.window
        docks = getattr(window, '_dock_widgets', {})
        if SUSPECTS_DOCK in docks:
            window.remove_dock_widget(docks[SUSPECTS_DOCK])
        self.navigator = suspect_navigator.SuspectNavigator(
            self.viewer, labels, table, self.voxel_um, self._add_to_selection())
        window.add_dock_widget(self.navigator, name=SUSPECTS_DOCK, area='right')
        mio.line('Review', f'{what} -- Previous / Next in the {SUSPECTS_DOCK} dock'
                           + (', "Add to crop selection" picks one'
                              if self._add_to_selection() else ''))

    def _add_to_selection(self) -> Optional[Callable[[int], None]]:
        return getattr(self.widget, 'add_label', None) if self.mode == CROPS else None

    def connect_review(self) -> None:
        """Point the review dock's *Add to crop selection* at the crop repair
        (or disconnect it): after 4. REPAIR starts, and after scoring."""
        navigator = review_navigator(self.viewer)
        if navigator is not None:
            navigator.set_add_to_selection(self._add_to_selection())

    def _dock_suspects(self) -> None:
        """Dock the suspects scored earlier for the loaded labels (the same
        labels SHA-1 finds them in the label ledger)."""
        from label_lineage import labels_sha1

        try:
            suspects, _ = find_suspects(self.labels_path, labels_sha1(self.labels))
        except ValueError:
            return
        self.dock_review(suspects, self.labels,
                         f'{len(suspects)} labels ranked earlier for these labels')

    def display(self) -> None:
        display(self.panel)


def review_navigator(viewer) -> Optional[Any]:
    """The suspect navigator docked in *viewer* (review dock), if any."""
    from suspect_navigator import SuspectNavigator

    for dock in list(getattr(viewer.window, '_dock_widgets', {}).values()):
        inner = dock.widget() if callable(getattr(dock, 'widget', None)) else dock
        for candidate in (dock, inner):
            if isinstance(candidate, SuspectNavigator):
                return candidate
    return None


class AfterLoad:
    """A panel made only once the data are loaded -- it needs the viewer --
    and made again at every load (a new viewer).  Until then it says so.

    Parameters
    ----------
    repair : RepairPanel
    build : callable
        ``build() -> object`` with a ``panel`` widget.
    """

    def __init__(self, repair: 'RepairPanel', build: Callable[[], Any]) -> None:
        self.repair, self.build = repair, build
        self.current: Any = None
        self.box = widgets.VBox([widgets.HTML(
            '<span style="color:#666"><i>load the data in 1. LOAD first</i></span>')])
        repair.after_load.append(self._make)
        if repair.loaded:
            self._make()

    def _make(self) -> None:
        self.current = self.build()
        self.box.children = [self.current.panel]

    def display(self) -> None:
        display(self.box)


REVIEW_PREFER = ('Refined (both)', 'Refined (cellprob)', 'Refined (intensity)',
                 'Segmentation')


class ChecksPanel:
    """3. REVIEW, checks: every label's volume on a histogram with the
    *small* and *large* cut-offs as sliders, and the largest centroid
    distance of a duplicate pair; **List** puts the labels that fail a check
    into the review dock (:func:`label_checks.check_labels`).

    Parameters
    ----------
    repair : RepairPanel
        Loaded: viewer, voxel size.
    """

    def __init__(self, repair: 'RepairPanel') -> None:
        import label_checks
        from label_layers import bind_layer_picker

        self.repair = repair
        self.w_layer = mw.dropdown('Labels:', options=[])
        bind_layer_picker(self.w_layer, repair.viewer, prefer=REVIEW_PREFER,
                          follow_new=True)
        self.w_small = widgets.FloatLogSlider(description='Small below (um3):', base=10,
                                              min=-1, max=4, step=0.02, value=10,
                                              continuous_update=False,
                                              style={'description_width': '140px'},
                                              layout=widgets.Layout(width='480px'))
        self.w_large = widgets.FloatLogSlider(description='Large above (um3):', base=10,
                                              min=-1, max=4, step=0.02, value=1000,
                                              continuous_update=False,
                                              style={'description_width': '140px'},
                                              layout=widgets.Layout(width='480px'))
        self.w_duplicate = mw.slider('Duplicates closer than (um):',
                                     label_checks.DUPLICATE_UM, 0.0, 6.0, 0.25)
        self.w_duplicate.style.description_width = '180px'
        self.w_small.tooltip = ('Labels smaller than this are listed (fragments, debris: '
                                'delete them or merge them into their nucleus).')
        self.w_large.tooltip = ('Labels larger than this are listed (two or more nuclei as '
                                'one: split them).')
        self.w_duplicate.tooltip = ('Touching labels whose centres lie closer than this are '
                                    'listed (one nucleus divided between ids: merge them). '
                                    '0 = off.')
        self.plot = widgets.Output()
        self.out = mw.output_area()
        self.btn = mw.action_button('List', style='success', width='120px')
        self.btn.on_click(mw.handler(self.out, self.btn, busy='checking...')(self.list))
        self.table = None
        self._table_layer: Optional[str] = None
        self.checks = None
        self.w_layer.observe(lambda _: self._measure(), names='value')
        for w in (self.w_small, self.w_large):
            w.observe(lambda _: self._draw(), names='value')
        self.panel = widgets.VBox([self.w_layer, self.plot, self.w_small, self.w_large,
                                   self.w_duplicate, self.btn, self.out])
        self._measure()

    def _labels(self) -> np.ndarray:
        name = self.w_layer.value
        if not name:
            raise RuntimeError('no labels layer in napari')
        return np.asarray(self.repair.viewer.layers[name].data)

    def _measure(self) -> None:
        """Volumes of the picked layer; cut-offs reset around its median."""
        import label_checks

        if not self.w_layer.value:
            return
        self.table = label_checks.label_table(self._labels(), self.repair.voxel_um)
        self._table_layer = self.w_layer.value
        volumes = self.table['volume_um3'].to_numpy()
        if len(volumes):
            low = float(np.log10(max(volumes.min(), 1e-3)))
            high = float(np.log10(volumes.max()))
            for w in (self.w_small, self.w_large):
                w.min, w.max = np.floor(low * 10) / 10, np.ceil(high * 10) / 10 + 0.1
            small, large = label_checks.default_cutoffs(volumes)
            self.w_small.value, self.w_large.value = max(small, 10 ** self.w_small.min), large
        self._draw()

    def _draw(self) -> None:
        import matplotlib.pyplot as plt

        self.plot.clear_output(wait=True)
        if self.table is None or self.table.empty:
            return
        volumes = self.table['volume_um3'].to_numpy()
        with self.plot:
            fig, ax = plt.subplots(figsize=(6.4, 2.2))
            bins = np.logspace(np.log10(max(volumes.min(), 1e-3)),
                               np.log10(volumes.max()) + 1e-6, 80)
            ax.hist(volumes, bins=bins, color='#8a9ba8')
            ax.set_xscale('log')
            for value, colour, text in ((self.w_small.value, '#b35c00', 'small'),
                                        (self.w_large.value, '#7b2cbf', 'large')):
                ax.axvline(value, color=colour, lw=1.5)
                ax.text(value, ax.get_ylim()[1] * 0.9, f' {text}', color=colour,
                        fontsize=9, va='top')
            n_small = int((volumes < self.w_small.value).sum())
            n_large = int((volumes > self.w_large.value).sum())
            ax.set_title(f'{len(volumes)} labels: {n_small} small, {n_large} large',
                         fontsize=10)
            ax.set_xlabel('volume (um3)')
            ax.set_yticks([])
            for side in ('top', 'right', 'left'):
                ax.spines[side].set_visible(False)
            plt.tight_layout()
            plt.show()

    def list(self, _=None) -> None:
        """Run the checks and walk the labels that fail one."""
        import label_checks

        import morphisto_io as mio

        labels = self._labels()
        if self._table_layer != self.w_layer.value:
            self._measure()
        self.checks = label_checks.check_labels(
            labels, self.repair.voxel_um, self.table, self.w_small.value,
            self.w_large.value, self.w_duplicate.value)
        n = label_checks.counts(self.checks)
        flagged = int((self.checks['score'] > 0).sum())
        _record('label checks', layer=self.w_layer.value, small_um3=self.w_small.value,
                large_um3=self.w_large.value, duplicate_um=self.w_duplicate.value,
                **n)
        mio.line('Checks', f"{n['small']} small, {n['large']} large, {n['duplicate']} "
                           f'in duplicate groups ({flagged} labels of {len(self.checks)})')
        self.repair.dock_review(self.checks, labels,
                                f"'{self.w_layer.value}': {flagged} labels to look at")


def suspects_panel(repair: 'RepairPanel'):
    """3. REVIEW, suspects: notebook X_label_feedback's ranker on a labels
    layer (``label_feedback_panels.SuspectScorePanel``), with E's flows and
    the image's dataset range; its list goes into the review dock."""
    from label_feedback_panels import SuspectScorePanel

    # it docks under SUSPECTS_DOCK, wired to a crop repair already running;
    # 4. REPAIR connects one started later (RepairPanel.connect_review)
    return SuspectScorePanel(
        repair.viewer, 'Refined', repair.image, repair.voxel_um, sample=repair.stem,
        flows_path=repair.flows_path, range_from=(repair.image_path, repair.channel))


class RepairStartPanel:
    """4. REPAIR: the labels layer to repair and how -- crop by crop
    (``Crops (training data)``) or in the whole volume (``Whole image``) --
    then **Start repair** docks the repair widget.  A new start replaces
    the widget docked before.

    Parameters
    ----------
    repair : RepairPanel
    """

    DOCKS = ('Label Repair', 'Training Data Generator')

    def __init__(self, repair: 'RepairPanel') -> None:
        self.repair = repair
        self.w_layer = mw.dropdown('Repair:', options=[])
        self.w_mode = mw.dropdown('Mode:', list(MODES), CROPS)
        self.w_mode.tooltip = ('Crops: pick masks, repair them crop by crop, commit each as '
                               'training data. Whole image: repair in the whole volume '
                               '(Preview + Commit saves training crops too), then export '
                               'the repaired labels (5. EXPORT).')
        self.note = widgets.HTML()
        self.out = mw.output_area()
        self.btn = mw.action_button('Start repair', style='success', width='160px')
        self.btn.on_click(mw.handler(self.out, self.btn, busy='starting...')(self.start))
        self.w_layer.observe(lambda _: self._note(), names='value')
        self.panel = widgets.VBox([widgets.HBox([self.w_layer, self.w_mode]), self.note,
                                   self.btn, self.out])
        repair.after_load.append(self._bind)
        if repair.loaded:
            self._bind()

    def _bind(self) -> None:
        from label_layers import REPAIRED, bind_layer_picker

        bind_layer_picker(self.w_layer, self.repair.viewer,
                          prefer=(REPAIRED, *REVIEW_PREFER), follow_new=True)

    def _note(self) -> None:
        from label_layers import repair_note

        r = self.repair
        self.note.value = (html.escape(repair_note(r.viewer, self.w_layer.value))
                           if r.loaded and self.w_layer.value else '')

    def start(self, _=None) -> None:
        import morphisto_io as mio
        import repair_widget

        r = self.repair
        if not r.loaded:
            raise RuntimeError('load the data in 1. LOAD first')
        name = self.w_layer.value
        if not name:
            raise RuntimeError('no labels layer to repair')
        window = r.viewer.window
        docks = getattr(window, '_dock_widgets', {})
        for dock in self.DOCKS:
            if dock in docks:
                window.remove_dock_widget(docks[dock])
        r.mode = self.w_mode.value
        if r.mode == WHOLE:
            r.widget = repair_widget.create_repair_widget(
                r.viewer, r.image, r.voxel_um, labels_layer_name=name,
                training_dir=r.crops_dir, **r.provenance)
        else:
            r.widget = repair_widget.create_crop_repair_widget(
                r.viewer, r.image, np.asarray(r.viewer.layers[name].data), r.voxel_um,
                labels_layer_name=name, output_dir=r.crops_dir, **r.provenance)
        r.connect_review()
        _record('repair started', layer=name, mode=r.mode)
        mio.line('Repair', f"'{name}', {r.mode.lower()}")
        if r.mode == WHOLE:
            mio.line('Next', 'repair with the tools of the Label Repair dock (the edits go '
                             'into "Repaired Segmentation"); Preview + Commit saves a region '
                             'as training crop; export the repaired labels in 5. EXPORT')
        else:
            mio.line('Next', '"Select Mode" -> click masks (or "Add to crop selection" in '
                             'the review dock) -> "Generate Crops" -> "Open Next Crop" -> '
                             'repair -> Commit -> close the crop viewer -> next')

    def display(self) -> None:
        display(self.panel)


class MergePanel:
    """Merge a crops folder from another machine into the training crops
    folder (:func:`crop_merge.merge_repair_crops`): preview, then merge.

    Parameters
    ----------
    target_dir : Path
        Default target: the training crops folder.
    """

    def __init__(self, target_dir: Path) -> None:
        self.w_source, row_source = mw.dir_row('Merge from:')
        self.w_target, row_target = mw.dir_row('Into:', default=str(target_dir))
        # a text box: the report can be selected and copied in every frontend
        self.report = widgets.Textarea(
            layout=widgets.Layout(width='100%', height='220px', display='none'))
        self.out = mw.output_area()
        self.btn_preview = mw.action_button('Preview')
        self.btn_merge = mw.action_button('Merge', style='warning')
        self.btn_preview.on_click(
            mw.handler(self.out, self.btn_preview, busy='checking...')(lambda _: self._run(False)))
        self.btn_merge.on_click(
            mw.handler(self.out, self.btn_merge, busy='merging...')(lambda _: self._run(True)))
        self.panel = widgets.VBox([row_source, row_target,
                                   widgets.HBox([self.btn_preview, self.btn_merge]),
                                   self.report, self.out])

    def _run(self, apply: bool) -> None:
        from crop_merge import format_merge_report, merge_repair_crops

        source = Path(self.w_source.value.strip().strip('"'))
        target = Path(self.w_target.value.strip().strip('"'))
        report = merge_repair_crops(source, target, apply=apply)
        text = format_merge_report(report, applied=apply)
        if apply:
            text += f'\n\n{crops_summary(target)}'
            _record('merge crops', source=str(source), target=str(target),
                    report=report, text=text)
        self.report.value = text
        self.report.layout.display = None

    def display(self) -> None:
        display(self.panel)


def _report_box() -> widgets.Textarea:
    """A copyable report (text in a form field can be selected in every frontend)."""
    return widgets.Textarea(layout=widgets.Layout(width='100%', height='200px', display='none'))


def _show(box: widgets.Textarea, text: str) -> None:
    box.value = text
    box.layout.display = None


FILL_SOURCES = ('napari selection', 'top suspects', 'ledger fixes')
# label_suspects.KINDS, spelt out: the default path imports no ranker code
SUSPECT_KINDS = ('split', 'merge', 'deleted', 'reshaped')


def find_suspects(labels_path: Path, sha1: str):
    """The suspects scored for the labels with SHA-1 *sha1*.

    Looks at the ``*_suspects.json`` files of the ``label_ledger`` folder of
    the workspace of *labels_path*.

    Returns
    -------
    (pd.DataFrame, dict)
        The suspects table and its record (:func:`label_suspects.read_suspects`).

    Raises
    ------
    ValueError
        Naming *labels_path* and the suspects files found when none matches.
    """
    from label_lineage import ledger_dir, sample_workspace
    from label_suspects import read_suspects

    folder = ledger_dir(sample_workspace(labels_path))
    found = sorted(folder.glob('*_suspects.json'))
    for path in found:
        try:
            recorded = json.loads(path.read_text(encoding='utf-8')).get('sha1')
        except (OSError, ValueError):
            continue
        if recorded == sha1:
            return read_suspects(folder, path.name[:-len('_suspects.json')])
    where = (f'suspects files found in {folder}: ' + ', '.join(p.name for p in found)
             if found else f'no suspects files exist in {folder}')
    raise ValueError(f'no suspects belong to the loaded labels {labels_path.name} '
                     f'({where}); score this file in the label feedback notebook first')


def find_ledger(labels_path: Path, sha1: str):
    """The saved ledger whose root labels are *labels_path*: the same file
    (resolved paths), else a root file with the same labels SHA-1.

    Raises
    ------
    ValueError
        Naming *labels_path* when no ledger fits.
    """
    from label_ledger import Ledger
    from label_lineage import Chain, labels_sha1, ledger_dir, sample_workspace

    folder = ledger_dir(sample_workspace(labels_path))
    ledgers = []
    for chain_file in sorted(folder.glob('*_chain.json')):
        try:
            ledgers.append(Ledger.load(folder, Chain.load(chain_file).sample))
        except (OSError, ValueError, KeyError):
            continue
    target = Path(labels_path).resolve()
    for ledger in ledgers:
        if Path(ledger.root_file.path).resolve() == target:
            return ledger
    for ledger in ledgers:
        root_path = Path(ledger.root_file.path)
        if root_path.is_file() and labels_sha1(tifffile.imread(root_path)) == sha1:
            return ledger
    raise ValueError(f'no ledger has the loaded labels {Path(labels_path).name} as its '
                     f'root file (ledgers in {folder}: {len(ledgers)})')


def fixes_with_random(fixed: np.ndarray, present: np.ndarray, count: int,
                      every: int = 10, seed: int = 0) -> Tuple[List[int], Dict[int, str]]:
    """The first *count* ids of *fixed*, with a random id of *present* that is
    not among *fixed* at every *every*-th place (none after the last fix).

    Returns
    -------
    (list of int, dict of int to str)
        The ids in order and their roles (``fix`` / ``random``).
    """
    fixes = [int(i) for i in fixed[:count]]
    free = np.random.default_rng(seed).permutation(np.setdiff1d(present, fixed))
    ids: List[int] = []
    roles: Dict[int, str] = {}
    n_fix = n_random = 0
    while n_fix < len(fixes):
        if (len(ids) + 1) % every == 0 and n_random < len(free):
            ids.append(int(free[n_random]))
            roles[ids[-1]] = 'random'
            n_random += 1
        else:
            ids.append(fixes[n_fix])
            roles[ids[-1]] = 'fix'
            n_fix += 1
    return ids, roles


class IpadExportPanel:
    """Export a batch for the iPad app (:func:`ipad_batches.export_batch`),
    into the Drive exchange folder.

    ``Fill from`` chooses the masks: the ones selected in napari, the top
    suspects of the ranker, or the corrections the ledger found, to check
    them (with every tenth window a random mask).

    Parameters
    ----------
    repair : RepairPanel
        The loaded data and its crop repair widget (selection, crop size).
    exchange_dir : Path
        Default exchange folder (``G:/My Drive/MORPHISTO repair``).
    """

    def __init__(self, repair: 'RepairPanel', exchange_dir: Path) -> None:
        self.repair = repair
        self.w_exchange, row = mw.dir_row('Drive folder:', default=str(exchange_dir))
        self.w_fill = mw.dropdown('Fill from:', list(FILL_SOURCES), FILL_SOURCES[0])
        self.w_count = mw.int_input('Count:', 50)
        self.w_kind = mw.dropdown('Kind:', ['all', *SUSPECT_KINDS], 'all')
        mw.enable_when(self.w_fill, {self.w_count: lambda v: v != FILL_SOURCES[0],
                                     self.w_kind: lambda v: v == FILL_SOURCES[1]})
        self.report = _report_box()
        self.out = mw.output_area()
        self.btn = mw.action_button('Export batch', style='success', width='170px')
        self.btn.on_click(mw.handler(self.out, self.btn, busy='exporting...')(self._export))
        self.panel = widgets.VBox([row, widgets.HBox([self.w_fill, self.w_count, self.w_kind]),
                                   self.btn, self.report, self.out])

    # The suspects and ledger paths hash the labels as they are now, on every
    # export: napari edits them in place, so a hash kept from an earlier
    # export would let windows be cut from labels the ids were not scored on.
    def _from_suspects(self):
        """``(labels, ids, roles)`` of the top suspects of the loaded labels."""
        from label_lineage import labels_sha1
        from label_suspects import ranked_with_random

        r = self.repair
        labels = r.widget.current_labels()
        suspects, _ = find_suspects(Path(r.labels_path), labels_sha1(labels))
        kind = None if self.w_kind.value == 'all' else self.w_kind.value
        ranked = ranked_with_random(suspects, kind=kind).head(self.w_count.value)
        ids = [int(i) for i in ranked['label_id']]
        return labels, ids, dict(zip(ids, ranked['role']))

    def _from_fixes(self):
        """``(best known labels, ids, roles)`` of the ledger's corrections."""
        from label_ledger import _present_ids, best_known
        from label_lineage import id_floor_of, labels_sha1

        r = self.repair
        sha1 = labels_sha1(r.widget.current_labels())
        ledger = find_ledger(Path(r.labels_path), sha1)
        last_path = Path(ledger.chain.files[-1].path)
        last = tifffile.imread(last_path)
        labels = best_known(ledger, tifffile.imread(ledger.root_file.path), last,
                            id_floor_of(last_path, last))
        ids, roles = fixes_with_random(ledger.fixed_ids(), _present_ids(labels),
                                       self.w_count.value)
        return labels, ids, roles

    def _export(self, _=None) -> None:
        from ipad_batches import export_batch, format_batches, list_batches

        r = self.repair
        if r.widget is None or getattr(r, 'mode', None) == WHOLE:
            raise RuntimeError(f'the iPad export cuts crop windows: start the repair in '
                               f'4. REPAIR with Mode: {CROPS}')
        source, roles = self.w_fill.value, None
        if source == FILL_SOURCES[1]:
            labels, selected, roles = self._from_suspects()
        elif source == FILL_SOURCES[2]:
            labels, selected, roles = self._from_fixes()
        else:
            labels, selected = r.widget.current_labels(), r.widget.selected_labels
            if not selected:
                raise RuntimeError('no masks selected: in napari click "Select Mode", then '
                                   'the masks to repair')
        exchange = Path(self.w_exchange.value.strip().strip('"'))
        folder = export_batch(r.image, labels, selected, r.provenance, r.voxel_um,
                              exchange_dir=exchange, crop_size=r.widget.crop_size,
                              include_connected=r.widget.include_connected, roles=roles)
        n = len(json.loads((folder / 'batch.json').read_text())['crops'])
        _record('ipad export', folder=str(folder), crops=n, fill_from=source,
                labels=str(getattr(r, 'labels_path', None) or ''))
        _show(self.report, f'Exported {n} crops for the iPad ({source}):\n  {folder}\n\n'
                           f'{format_batches(list_batches(exchange))}')

    def display(self) -> None:
        display(self.panel)


class LabelsExport:
    """5. EXPORT: the labels version to keep -- the loaded *Segmentation*, a
    *Refined (...)* layer or the *Repaired Segmentation* of a whole-image
    repair -- named as notebook E names its exports:
    ``<image>_<version>_<date>_<time>.tif`` (with the centroids if ticked
    and the lineage) in ``<data folder>/E_nuclear_segmentation/``, where F
    and G look for E's labels.  A repaired layer saves the labels it was
    repaired from once in the label ledger (``label_layers.ExportPanel``).

    Parameters
    ----------
    repair : RepairPanel
        Its load gives viewer, voxel size, image name and data folder.
    """

    def __init__(self, repair: 'RepairPanel') -> None:
        self.repair = repair
        self.w_layer = mw.dropdown('Export:', options=[])
        self.w_centroids = mw.checkbox('Centroids (CSV)', True)
        self.w_centroids.tooltip = ('Also save label id, centroid (voxels and um) and '
                                    'volume of every label of the exported layer.')
        repair.after_load.append(self._bind)
        if repair.loaded:
            self._bind()

    def _bind(self) -> None:
        from label_layers import REPAIRED, bind_layer_picker

        bind_layer_picker(self.w_layer, self.repair.viewer,
                          prefer=(REPAIRED, *REVIEW_PREFER), follow_new=True)

    def folder(self) -> Path:
        """``<data folder>/E_nuclear_segmentation`` of the loaded image."""
        return Path(self.repair.results).parent / E_FOLDER

    def plan(self, addition: str = '') -> Dict[str, Path]:
        """The files the export writes (``label_layers.export_paths``)."""
        from label_layers import export_paths

        r = self.repair
        if not r.loaded:
            raise RuntimeError('load the data in 1. LOAD first')
        if not self.w_layer.value:
            raise RuntimeError('no labels layer in napari')
        return export_paths(self.folder(), r.stem, self.w_layer.value, addition,
                            centroids=self.w_centroids.value)

    def write(self, paths: Dict[str, Path]) -> Dict[str, Path]:
        """Write *paths* (:meth:`plan`) from the picked layer; returns the
        ledger files written beside them."""
        from label_layers import ExportPanel

        r = self.repair
        export = ExportPanel(r.viewer, r.voxel_um, r.stem)
        export.w_layer.value = self.w_layer.value
        export.w_centroids.value = self.w_centroids.value
        return export.write(paths)

    def settings(self) -> Dict[str, object]:
        """What the run record keeps of an export."""
        r = self.repair
        return {'layer': self.w_layer.value, 'centroids': bool(self.w_centroids.value),
                'voxel_um': list(r.voxel_um or ()), 'loaded': str(r.labels_path or '')}


class DeleteCropsPanel:
    """*Delete all crops* of the training crops folder: asks first (how many,
    where), then deletes each crop's image, masks, sidecar and masks before
    the repair (``crop_merge.delete_crops``); the crop list and the
    train/test split stay.  Recorded in the run record.

    Parameters
    ----------
    crops_dir : Path
        The training crops folder.
    """

    def __init__(self, crops_dir: Path) -> None:
        self.crops_dir = Path(crops_dir)
        self.status = widgets.HTML()
        self.note = widgets.HTML()
        self.out = mw.output_area()
        self.btn = mw.action_button('Delete all crops', style='danger', width='160px',
                                    tooltip='Delete every saved training crop (asks first)')
        yes = mw.action_button('Delete them', style='danger', width='140px')
        no = mw.action_button('Cancel', style='', width='100px')
        self.confirm = widgets.VBox(
            [self.note, widgets.HBox([yes, no])],
            layout=widgets.Layout(display='none', border='1px solid #e0a040',
                                  padding='4px 8px', margin='4px 0'))
        self.btn.on_click(mw.handler(self.out, self.btn)(self._ask))
        yes.on_click(mw.handler(self.out, yes, busy='deleting...')(self._delete))
        no.on_click(mw.handler(self.out, no)(self._cancel))
        self.panel = widgets.VBox([self.status, self.btn, self.confirm, self.out])
        self._status()

    def _status(self) -> None:
        import crop_merge

        self.status.value = (f'<b>Training crops</b>: '
                             f'{len(crop_merge.crop_files(self.crops_dir))} in '
                             f'<code>{self.crops_dir}</code>')

    def _ask(self, _=None) -> None:
        import crop_merge
        import morphisto_io as mio

        n = len(crop_merge.crop_files(self.crops_dir))
        if not n:
            mio.line('Crops', 'none to delete')
            return
        self.note.value = (f'<span style="color:#b35c00">Delete all <b>{n}</b> crops of '
                           f'{self.crops_dir} -- image, masks, sidecar and masks before the '
                           'repair? This cannot be undone.</span>')
        self.confirm.layout.display = 'flex'

    def _delete(self, _=None) -> None:
        import crop_merge
        import morphisto_io as mio

        self.confirm.layout.display = 'none'
        n = crop_merge.delete_crops(self.crops_dir)
        _record('deleted crops', folder=str(self.crops_dir), crops=n)
        mio.line('Deleted', f'{n} crops')
        self._status()

    def _cancel(self, _=None) -> None:
        import morphisto_io as mio

        self.confirm.layout.display = 'none'
        mio.line('Crops', 'nothing deleted')

    def display(self) -> None:
        display(self.panel)


class IpadImportPanel:
    """Bring the crops committed on the iPad into the training crops
    (:func:`ipad_batches.import_repaired`): list, preview, import.

    Parameters
    ----------
    crops_dir : Path
        Default target: the training crops folder.
    exchange_dir : Path
        Default exchange folder.
    """

    def __init__(self, crops_dir: Path, exchange_dir: Path) -> None:
        self.w_exchange, row_ex = mw.dir_row('Drive folder:', default=str(exchange_dir))
        self.w_target, row_target = mw.dir_row('Into:', default=str(crops_dir))
        self.report = _report_box()
        self.out = mw.output_area()
        buttons = []
        for label, apply, style in (('Preview', False, 'primary'), ('Import', True, 'warning')):
            b = mw.action_button(label, style=style)
            b.on_click(mw.handler(self.out, b, busy='...')(
                lambda _, apply=apply: self._run(apply)))
            buttons.append(b)
        self.panel = widgets.VBox([row_ex, row_target, widgets.HBox(buttons), self.report,
                                   self.out])

    def _run(self, apply: bool) -> None:
        from crop_merge import format_merge_report
        from ipad_batches import format_batches, import_repaired, list_batches

        exchange = Path(self.w_exchange.value.strip().strip('"'))
        target = Path(self.w_target.value.strip().strip('"'))
        parts = [format_batches(list_batches(exchange)), '']
        reports = import_repaired(exchange, target, apply=apply)
        if not reports:
            parts.append('Nothing committed on the iPad yet.')
        for name, report in reports.items():
            parts += [name, format_merge_report(report, applied=apply), '']
        if apply:
            parts.append(crops_summary(target))
            _record('ipad import', exchange=str(exchange), target=str(target),
                    reports=reports, text='\n'.join(parts))
        _show(self.report, '\n'.join(parts))

    def display(self) -> None:
        display(self.panel)
