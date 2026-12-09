"""
src/morphology_inputs.py
Inputs of notebook H (morphology analysis), on the helpers notebooks F and G
share: notebook G's exports in the workspace, the Load data panel and loader
(cells, table, image, voxel size of the image the cells were segmented on),
marker intensities per cell (channel fields as in F and G: ``1``, ``c0+c2``),
anatomical structure masks, and the subpopulation filter fed by the napari
UMAP selector.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from channel_expression import ChannelSpec, evaluate_spec, parse_channel_specs

SEGMENTATION_DIR = 'G_cell_segmentation'
ANALYSIS_DIR = 'H_morphology_analysis'
# The results folders of notebook H and of H v2 (both save an .h5ad)
ANALYSIS_DIRS = (ANALYSIS_DIR, 'H_morphology_analysis_v2')
_LABEL_SUFFIXES = ('_mac-labels.tif', '_cell_labels.tif')
_TABLE_SUFFIXES = ('_mac-features.csv', '_cell_features.csv')
_UNNAMED = '(name not specified)'
IMAGE_TYPES = [('Images', '*.ims *.tif *.tiff'), ('All files', '*.*')]
INTENSITY_STATS = ('mean', 'sum', 'max', 'median', 'std', 'vol_frac')
# Per-cell measures the intensity steps relate to the markers, where present:
# the pipeline's and notebook G's (volume, nuclear volume, N/C ratio)
CELL_MEASURES = ('volume', 'surface_area', 'sphericity', 'elongation',
                 'lambda1', 'lambda2', 'lambda3', 'cell_volume_um3',
                 'nuclear_volume_um3', 'nc_ratio', 'cell_extent')


# ======================================================================
# Notebook G's exports
# ======================================================================

@dataclass(frozen=True)
class SegmentationFiles:
    """Notebook G's export of one dataset: the cell labels, the per-cell
    table beside them and the image they were segmented on (None where
    missing)."""

    labels: Optional[Path] = None
    features: Optional[Path] = None
    image: Optional[Path] = None


def latest_segmentation(working_dir) -> SegmentationFiles:
    """The newest cell labels notebook G exported into the workspace.

    Parameters
    ----------
    working_dir : str, Path or None
        The workspace (the folder of the image).

    Returns
    -------
    SegmentationFiles
        ``<stem>_mac-labels.tif`` from ``G_cell_segmentation``, the
        ``<stem>_mac-features.csv`` beside it and ``<stem>.ims`` in the
        workspace -- or its one ``.ims`` when G named the labels otherwise.
    """
    if working_dir is None:
        return SegmentationFiles()
    folder = Path(working_dir) / SEGMENTATION_DIR
    found = [(p.stat().st_mtime, p, suffix)
             for suffix in _LABEL_SUFFIXES if folder.is_dir()
             for p in folder.glob(f'*{suffix}')]
    if not found:
        return SegmentationFiles()
    _, labels, suffix = max(found, key=lambda entry: entry[0])
    stem = labels.name[:-len(suffix)]
    tables = [folder / f'{stem}{s}' for s in _TABLE_SUFFIXES]
    table = next((t for t in tables if t.is_file()), None)
    image = Path(working_dir) / f'{stem}.ims'
    if not image.is_file():
        images = list(Path(working_dir).glob('*.ims'))
        image = images[0] if len(images) == 1 else None
    return SegmentationFiles(labels, table, image)


def latest_analysis(working_dir, folders: Sequence[str] = ANALYSIS_DIRS) -> Optional[Path]:
    """The newest ``.h5ad`` notebook H or H v2 saved in the workspace, or None.

    Parameters
    ----------
    working_dir : str, Path or None
        The workspace (the data folder).
    folders : sequence of str
        Results folders searched: both H notebooks' by default; one of them
        for a notebook's own Resume.
    """
    if working_dir is None:
        return None
    saved = [p for name in folders if (Path(working_dir) / name).is_dir()
             for p in (Path(working_dir) / name).glob('*.h5ad')]
    return max(saved, key=lambda p: p.stat().st_mtime) if saved else None


RESULTS_NAME = 'cell_morphology_results.csv'      # morphology_export.RESULTS_NAME
_NUCLEI_RE = re.compile(r'^(?P<stem>.+)_\d{8}_\d{4}(?:_(?P<add>.+))?_repaired_nuclei\.tif$')


def nuclei_beside(cell_labels) -> Optional[Path]:
    """The nuclei notebook G exported with *cell_labels*, or None.

    G writes ``<image>[_<addition>]_mac-labels.tif`` and, in the same export,
    ``<image>_<YYYYmmdd_HHMM>[_<addition>]_repaired_nuclei.tif`` beside it
    (``cell_export.export_paths``); of several exports the newest is taken.
    ``<image>_nuclei-labels.tif`` (earlier versions) is found as well.
    """
    cell_labels = Path(cell_labels)
    suffix = next((s for s in _LABEL_SUFFIXES if cell_labels.name.endswith(s)), None)
    if suffix is None or not cell_labels.parent.is_dir():
        return None
    plain = cell_labels.name[:-len(suffix)]
    found = []
    for path in cell_labels.parent.glob('*_repaired_nuclei.tif'):
        match = _NUCLEI_RE.match(path.name)
        if match and '_'.join(filter(None, (match['stem'], match['add']))) == plain:
            found.append(path)
    legacy = cell_labels.parent / f'{plain}_nuclei-labels.tif'
    if legacy.is_file():
        found.append(legacy)
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def latest_results(working_dir, folders: Sequence[str] = ANALYSIS_DIRS) -> Optional[Path]:
    """The newest results table (``cell_morphology_results[_<addition>].csv``)
    notebook H or H v2 exported into the workspace, or None."""
    if working_dir is None:
        return None
    stem = RESULTS_NAME[:-len('.csv')]
    saved = [p for name in folders if (Path(working_dir) / name).is_dir()
             for p in (Path(working_dir) / name).glob(f'{stem}*.csv')]
    return max(saved, key=lambda p: p.stat().st_mtime) if saved else None


# ======================================================================
# Voxel size
# ======================================================================

def image_voxel_spacing(meta) -> Optional[Tuple[float, float, float]]:
    """(z, y, x) voxel size in um from IMS metadata, or None."""
    keys = ('z_spacing', 'y_spacing', 'x_spacing')
    if not isinstance(meta, dict):
        return None
    try:
        spacing = tuple(float(meta[k]) for k in keys)
    except (KeyError, TypeError, ValueError):
        return None
    return spacing if all(v > 0 for v in spacing) else None


def file_voxel_spacing(path) -> Optional[Tuple[float, float, float]]:
    """(z, y, x) voxel size in um an ``.ims`` file records, or None (no
    file, another format, or none recorded)."""
    if not path or Path(path).suffix.lower() != '.ims' or not Path(path).is_file():
        return None
    from preprocessing import get_imaris_metadata
    try:
        return image_voxel_spacing(get_imaris_metadata(str(path)))
    except Exception:
        return None


def format_spacing(spacing: Sequence[float]) -> str:
    """``Z 2, Y 0.4613, X 0.4613 um``."""
    z, y, x = spacing
    return f'Z {z:.4g}, Y {y:.4g}, X {x:.4g} um'


def spacing_source(spacing: Sequence[float],
                   image_spacing: Optional[Sequence[float]]) -> str:
    """Where the voxel size in the panel comes from, in a few words.

    Parameters
    ----------
    spacing : sequence of float
        (z, y, x) in the panel; a value <= 0 means not given.
    image_spacing : sequence of float or None
        (z, y, x) the image records.
    """
    if not all(v > 0 for v in spacing):
        return ('not in the image -- enter it' if image_spacing is None
                else 'enter all three')
    if image_spacing is None:
        return 'entered (the image records none)'
    if np.allclose(spacing, image_spacing, rtol=1e-3):
        return 'from the image'
    return f"entered -- the image's is {format_spacing(image_spacing)}"


def _record(event: str, **data) -> None:
    """Add a read to the notebook's run record (nothing without one)."""
    try:
        import morphisto_io
    except ImportError:
        return
    morphisto_io.record(event, **data)


def apply_voxel_spacing(pipeline, spacing: Sequence[float]) -> None:
    """Give *pipeline* the voxel size and the Z anisotropy it scales cell
    positions by (napari scale, spatial graph, hotspots)."""
    z, y, x = (float(v) for v in spacing)
    pipeline.original_voxel_spacing = (z, y, x)
    pipeline.original_anisotropy = z / x


# ======================================================================
# Load data
# ======================================================================

@dataclass(frozen=True)
class Dataset:
    """Cell labels of one dataset, its per-cell table (or None), its name."""

    labels: Path
    table: Optional[Path] = None
    name: str = ''


@dataclass(frozen=True)
class LoadInputs:
    """What notebook H loads -- see :class:`LoadPanel`.

    *joint*: the cells of several datasets analysed together, their ids
    prefixed with the dataset names.  *spacing_note*: where the voxel size
    came from.
    """

    datasets: Tuple[Dataset, ...]
    image: Optional[Path]
    channel: int
    spacing: Tuple[float, float, float]
    joint: bool = False
    spacing_note: str = ''

    @property
    def labels(self) -> Path:
        """The (first) cell labels -- the workspace follows them."""
        return self.datasets[0].labels

    def files(self) -> Dict[str, str]:
        """``{name: path}`` of every file chosen -- for the run record
        (``morphisto_io.open_results``)."""
        files = {}
        for dataset in self.datasets:
            prefix = f'{dataset.name} ' if self.joint else ''
            files[f'{prefix}labels'] = str(dataset.labels)
            if dataset.table:
                files[f'{prefix}table'] = str(dataset.table)
        if self.image:
            files['image'] = str(self.image)
        return files


def check_inputs(datasets: Sequence[Dataset], image, channel: int,
                 spacing: Sequence[float], joint: bool = False) -> LoadInputs:
    """The inputs of the Load data panel, checked before anything is read.

    Raises
    ------
    FileNotFoundError
        A chosen file does not exist.
    ValueError
        No cell labels, datasets without distinct names, or no voxel size.
    """
    if not datasets:
        raise ValueError("No cell labels -- choose notebook G's _mac-labels.tif")
    for dataset in datasets:
        if not Path(dataset.labels).is_file():
            raise FileNotFoundError(f"Cell labels not found: '{dataset.labels}' -- "
                                    "choose notebook G's _mac-labels.tif")
        if dataset.table is not None and not Path(dataset.table).is_file():
            raise FileNotFoundError(f"Cell table not found: '{dataset.table}' -- "
                                    "choose notebook G's _mac-features.csv, or leave "
                                    "it blank")
    names = [dataset.name for dataset in datasets]
    if joint and (not all(names) or len(set(names)) != len(names)):
        raise ValueError(f'Give every dataset its own name: {names}')
    image = Path(image) if image else None
    if image is not None and not image.is_file():
        raise FileNotFoundError(f"Image not found: '{image}' -- choose the image "
                                "the cells were segmented on, or leave it blank")
    spacing = tuple(float(v) for v in spacing)
    if not all(v > 0 for v in spacing):
        raise ValueError('Voxel size unknown -- choose the image the cells were '
                         "segmented on (.ims), or enter Z, Y and X under 'Voxel'")
    note = spacing_source(spacing, file_voxel_spacing(image))
    return LoadInputs(tuple(datasets), image, int(channel or 0), spacing, joint, note)


@dataclass
class LoadedData:
    """What :func:`load_data` read besides the pipeline's cells."""

    metadata: Optional[pd.DataFrame]
    image: Optional[np.ndarray]
    channel_name: str = ''


def _read_image(path: Path, channel: int) -> np.ndarray:
    if path.suffix.lower() == '.ims':
        from preprocessing import load_imaris_stack
        return load_imaris_stack(str(path), channel=channel, verbose=False)[0]
    import tifffile
    volume = tifffile.imread(str(path))
    return volume if volume.ndim == 3 else volume[channel]


def load_data(pipeline, inputs: LoadInputs, viewer=None) -> LoadedData:
    """Load *inputs* into *pipeline* and napari, then print one line each.

    The cell labels and their masks (one pass), the per-cell table, the voxel
    size; the image channel as the napari layer 'intensity' over
    'cell_labels' (one dataset).  Several datasets: their cells together,
    each label file a napari layer, no image.

    Parameters
    ----------
    pipeline : MorphologyPipeline
        Receives the labels, masks, table and voxel size.
    inputs : LoadInputs
        From :meth:`LoadPanel.inputs`.
    viewer : napari.Viewer or None
        Gets the layers when given.

    Returns
    -------
    LoadedData
        The table (``metadata`` of the later steps) and the image channel.
    """
    from morphology_pipeline import report

    if inputs.joint:
        result = pipeline.load_multi_dataset_masks(
            [{'mask_path': str(d.labels), 'dataset_label': d.name,
              'metadata_path': str(d.table) if d.table else None,
              'load_in_napari': True} for d in inputs.datasets],
            napari_viewer=viewer)
        apply_voxel_spacing(pipeline, inputs.spacing)
        counts = ', '.join(f"{info['label']} {info['n_cells']}"
                           for info in result['dataset_info'])
        report('Datasets', f"{len(inputs.datasets)}, {result['n_cells']} cells: {counts}")
        report('Voxel size', f'{format_spacing(inputs.spacing)}, {inputs.spacing_note}')
        if viewer is not None:
            report('napari', ', '.join(f'{d.name}_labels' for d in inputs.datasets))
        return LoadedData(result['metadata'], None)

    dataset = inputs.datasets[0]
    labels = pipeline.load_masks(str(dataset.labels))
    apply_voxel_spacing(pipeline, inputs.spacing)
    pipeline.extract_individual_masks()
    n_cells = len(pipeline.individual_masks)
    metadata = pipeline.load_metadata(str(dataset.table) if dataset.table else None)
    image, channel_name = None, ''
    if inputs.image is not None:
        image = _read_image(inputs.image, inputs.channel)
        pipeline.intensity_img = image
        names = image_channel_names(inputs.image)
        channel_name = names[inputs.channel] if inputs.channel < len(names) else ''

    report('Cells', f"{n_cells} in {' x '.join(str(n) for n in labels.shape)} "
                    f'voxels -- {dataset.labels.name}')
    if metadata is None:
        report('Cell table', "none -- notebook G's volumes and N/C ratio are not joined")
    else:
        rows = '' if len(metadata) == n_cells else f', {len(metadata)} rows'
        report('Cell table', f'{metadata.shape[1]} columns{rows} -- {dataset.table.name}')
    if inputs.image is None:
        report('Image', 'none')
    else:
        named = f' ({channel_name})' if channel_name and channel_name != _UNNAMED else ''
        report('Image', f'channel {inputs.channel}{named} -- {inputs.image.name}')
    z, y, x = inputs.spacing
    report('Voxel size', f'{format_spacing(inputs.spacing)}, {inputs.spacing_note}'
                         + (f' (Z {z / x:.2f}x XY)' if not np.isclose(z, x) else ''))
    if image is not None and image.shape != labels.shape:
        print(f'             image {image.shape} and labels {labels.shape} differ in size')

    if viewer is not None:
        scale = pipeline.get_napari_scale()
        layers = []
        for name in ('intensity', 'cell_labels'):
            if name in viewer.layers:
                viewer.layers.remove(name)
        if image is not None:
            viewer.add_image(image, name='intensity', colormap='gray', opacity=0.5,
                             scale=scale)
            layers.append('intensity')
        layer = viewer.add_labels(labels, name='cell_labels', opacity=0.7, scale=scale)
        layer.brush_size = 2
        layer._update_thumbnail = lambda: None     # napari 3D thumbnail bug
        layers.append('cell_labels')
        report('napari', ', '.join(layers))
    return LoadedData(metadata, image, channel_name)


class LoadPanel:
    """The Load data panel of notebook H, laid out as in notebooks F and G.

    Notebook G's cell labels and per-cell table, the image the cells were
    segmented on with the channel shown in napari, and the voxel size --
    read from the image whenever the image changes, editable, its source
    named beside it.  *Several datasets* analyses the cells of more label
    files together.

    Parameters
    ----------
    files : SegmentationFiles
        Pre-fill: notebook G's newest export in the workspace.
    options : sequence of widgets
        Shown under Options (e.g. the summary toggle of MorphologyWidgets).
    results : str
        The notebook's results folder, named in the panel's note
        (``H_morphology_analysis_v2`` for H v2).
    """

    def __init__(self, files: SegmentationFiles = SegmentationFiles(),
                 options: Sequence = (), results: str = ANALYSIS_DIR) -> None:
        import ipywidgets as widgets
        import morphisto_widgets as mw

        def text(path):
            return str(path) if path else ''

        def note(html):
            return widgets.HTML(f'<span style="color:#888; font-size:11px;">{html}</span>')

        def title(text):
            return widgets.HTML(f'<b style="display:block; margin-top:8px;">{text}</b>')

        self.labels, labels_row = mw.file_row(
            'Cell labels:', text(files.labels), '..._mac-labels.tif (notebook G)',
            mw.TIF_TYPES)
        self.table, table_row = mw.file_row(
            'Cell table:', text(files.features), '..._mac-features.csv (optional)',
            mw.CSV_TYPES)
        self.image, image_row = mw.file_row(
            'Image:', text(files.image), '.ims the cells were segmented on', IMAGE_TYPES)
        self.channel = widgets.Dropdown(
            options=[], description='Ch:', style={'description_width': '30px'},
            layout=widgets.Layout(width='220px'))
        self.voxel = (
            widgets.FloatText(value=0.0, description='Voxel (um) Z:',
                              style=mw._style(), layout=widgets.Layout(width='180px')),
            widgets.FloatText(value=0.0, description='Y:',
                              style={'description_width': '20px'},
                              layout=widgets.Layout(width='100px')),
            widgets.FloatText(value=0.0, description='X:',
                              style={'description_width': '20px'},
                              layout=widgets.Layout(width='100px')))
        self.voxel_note = widgets.HTML()
        self.joint = widgets.Checkbox(
            value=False, description='Several datasets, their cells analysed together',
            indent=False, layout=widgets.Layout(width='360px'))
        self._image_spacing = None

        # Several datasets: rows of labels, table and name
        self.dataset_rows: List[dict] = []
        self._dataset_box = widgets.VBox()
        add = widgets.Button(description='+ Add dataset', button_style='info',
                             layout=widgets.Layout(width='120px'))
        add.on_click(lambda _: self.add_dataset())
        self._joint_box = widgets.VBox([self._dataset_box, add])
        self._single_box = widgets.VBox([labels_row, table_row])

        source = (note(f"Pre-filled with notebook G's newest export in "
                       f'{Path(files.labels).parent}') if files.labels is not None
                  else note("No export of notebook G in the workspace -- Browse for "
                            'the cell labels'))
        self._source = source
        self._cells_box = widgets.VBox()
        self.widget = widgets.VBox([
            title('Cells'), source, self._cells_box,
            title('Image'),
            widgets.HBox([image_row, self.channel]),
            widgets.HBox([*self.voxel, self.voxel_note]),
            note('The image gives the voxel size (the labels carry none) and the '
                 'napari layer; type the voxel size only for an image without one.'),
            title('Options'),
            self.joint, *options,
            note(f'Results go to {results} in the workspace, the folder '
                 'of the image the cell labels belong to.')])

        self.image.observe(lambda _change: self._read_image(), names='value')
        for field in self.voxel:
            field.observe(lambda _change: self._show_source(), names='value')
        self.joint.observe(lambda _change: self._show_cells(), names='value')
        self._read_image()
        self._show_cells()

    # ------------------------------------------------------------------
    def add_dataset(self, labels: str = '', table: str = '', name: str = '') -> dict:
        """Append a dataset row; returns its widgets."""
        import ipywidgets as widgets
        import morphisto_widgets as mw

        labels_w, labels_row = mw.file_row('Cell labels:', labels, '..._mac-labels.tif',
                                           mw.TIF_TYPES)
        table_w, table_row = mw.file_row('Cell table:', table, '..._mac-features.csv '
                                         '(optional)', mw.CSV_TYPES)
        name_w = widgets.Text(value=name or f'Dataset_{len(self.dataset_rows) + 1}',
                              description='Name:', style={'description_width': '45px'},
                              layout=widgets.Layout(width='220px'))
        remove = widgets.Button(description='Remove', layout=widgets.Layout(width='75px'))
        row = {'labels': labels_w, 'table': table_w, 'name': name_w}
        row['box'] = widgets.VBox(
            [widgets.HBox([labels_row, name_w, remove]), table_row],
            layout=widgets.Layout(border_left='3px solid #7a9033', padding='0 0 0 6px',
                                  margin='2px 0'))
        remove.on_click(lambda _: self._remove_dataset(row))
        self.dataset_rows.append(row)
        self._dataset_box.children = [r['box'] for r in self.dataset_rows]
        return row

    def _remove_dataset(self, row: dict) -> None:
        self.dataset_rows.remove(row)
        self._dataset_box.children = [r['box'] for r in self.dataset_rows]

    def _show_cells(self) -> None:
        if self.joint.value and not self.dataset_rows:
            self.add_dataset(self.labels.value.strip(), self.table.value.strip())
        self._cells_box.children = [self._joint_box if self.joint.value
                                    else self._single_box]

    def _read_image(self) -> None:
        """Channels and voxel size of the image now chosen."""
        path = self.image.value.strip()
        names = image_channel_names(path)
        previous = self.channel.value
        if names:
            self.channel.options = [(f'{i}: {n}', i) for i, n in enumerate(names)]
        elif path and Path(path).suffix.lower() in ('.tif', '.tiff'):
            self.channel.options = [('0', 0)]
        else:
            self.channel.options = []
        # ipywidgets 8 keeps no selection when the options are replaced
        values = [value for _, value in self.channel.options]
        self.channel.value = (previous if previous in values
                              else values[0] if values else None)
        self.channel.disabled = len(values) < 2
        self._image_spacing = file_voxel_spacing(path)
        if self._image_spacing is not None:
            for field, value in zip(self.voxel, self._image_spacing):
                field.value = round(float(value), 6)
        self._show_source()

    def _show_source(self) -> None:
        spacing = tuple(field.value for field in self.voxel)
        source = spacing_source(spacing, self._image_spacing)
        colour = '#888' if all(v > 0 for v in spacing) else '#d97706'
        self.voxel_note.value = (f'<span style="color:{colour}; font-size:11px; '
                                 f'margin-left:8px;">{source}</span>')

    # ------------------------------------------------------------------
    def remember(self, notebook: str):
        """The panel's files kept between sessions, in
        ``src/<notebook>_inputs.json`` (:class:`morphisto_io.Remembered`).

        ``fill()`` puts the files of the last load into the blank fields --
        only when the cell labels are blank or the same as then, so a table
        or an image of other cells never joins notebook G's newest labels;
        ``save()`` once a load succeeded.  One dataset; *Several datasets*
        is not remembered.
        """
        import morphisto_io as mio

        panel = self

        class _Files(mio.Remembered):
            def fill(self) -> int:
                labels = panel.labels.value.strip()
                if labels and self.read().get('labels', '') not in ('', labels):
                    return 0                 # G's newest export: other cells
                n = super().fill()
                if not labels and panel.labels.value.strip():
                    panel._source.value = ('<span style="color:#888; font-size:11px;">'
                                           'The files of the last load (no export of '
                                           'notebook G in the workspace) -- Browse to '
                                           'choose others</span>')
                return n

        return _Files(notebook, {'labels': self.labels, 'table': self.table,
                                 'image': self.image, 'channel': self.channel})

    def inputs(self) -> LoadInputs:
        """The chosen inputs, checked (see :func:`check_inputs`)."""
        if self.joint.value:
            datasets = [Dataset(Path(r['labels'].value.strip()),
                                Path(r['table'].value.strip()) if r['table'].value.strip()
                                else None, r['name'].value.strip())
                        for r in self.dataset_rows if r['labels'].value.strip()]
        else:
            labels = self.labels.value.strip()
            table = self.table.value.strip()
            datasets = [Dataset(Path(labels), Path(table) if table else None)] \
                if labels else []
        return check_inputs(datasets, self.image.value.strip(), self.channel.value,
                            tuple(field.value for field in self.voxel),
                            joint=self.joint.value)


# ======================================================================
# Per-cell tables
# ======================================================================

def merge_cell_table(results: pd.DataFrame, table: Optional[pd.DataFrame],
                     replace: bool = False) -> pd.DataFrame:
    """Join a per-cell *table* onto *results* by label id.

    Parameters
    ----------
    results : DataFrame
        One row per analysed cell with a ``label_id`` column; its row order
        is kept.
    table : DataFrame or None
        Per-cell values keyed by ``label_id`` or ``label`` (notebook G's
        features); without either, joined by position when the lengths match.
    replace : bool
        Columns of *table* replace those of the same name in *results*
        (a re-run measurement); otherwise *results* keeps its own.

    Returns
    -------
    DataFrame
        *results* with the new columns (NaN for cells the table lacks).
    """
    if table is None:
        return results
    id_col = next((c for c in ('label_id', 'label') if c in table.columns), None)
    if id_col is None:
        if len(table) != len(results):
            return results
        table = table.reset_index(drop=True).assign(label_id=results['label_id'].values)
        id_col = 'label_id'
    table = table.rename(columns={id_col: 'label_id'}).drop_duplicates('label_id')
    new = [c for c in table.columns if c != 'label_id']
    if replace:
        results = results.drop(columns=[c for c in new if c in results.columns])
    else:
        new = [c for c in new if c not in results.columns]
    return results.merge(table[['label_id'] + new], on='label_id', how='left')


def measure_intensity(labels: np.ndarray, image: np.ndarray,
                      label_ids: Sequence[int], name: str,
                      threshold: float) -> pd.DataFrame:
    """Intensity statistics of every cell in one pass over the labels.

    Parameters
    ----------
    labels : ndarray
        Cell labels.
    image : ndarray
        Intensity image of the same shape.
    label_ids : sequence of int
        Cells to report, in this order.
    name : str
        Column prefix (the marker).
    threshold : float
        Intensity counted as stained for ``<name>_vol_frac``.

    Returns
    -------
    DataFrame
        ``label_id`` and ``<name>_mean/_sum/_max/_median/_std/_vol_frac``
        (population std); NaN for cells without voxels.
    """
    ids = np.asarray(label_ids, dtype=np.int64)
    table = pd.DataFrame({'label_id': ids})
    stats = INTENSITY_STATS
    inside = labels > 0
    if not inside.any():
        return table.assign(**{f'{name}_{s}': np.nan for s in stats})
    # Voxels sorted by cell, then intensity: every cell is one sorted run
    lab = labels[inside].astype(np.int64)
    val = image[inside].astype(np.float64)
    order = np.lexsort((val, lab))
    lab, val = lab[order], val[order]
    start = np.searchsorted(lab, ids, 'left')
    count = np.searchsorted(lab, ids, 'right') - start
    present = count > 0
    n = np.maximum(count, 1)

    def per_cell(values):
        csum = np.concatenate([[0.0], np.cumsum(values)])
        return csum[start + count] - csum[start]

    total = per_cell(val)
    mean = total / n
    # Deviations from each cell's own mean: no cancellation in the variance
    cell_mean = np.zeros(int(lab[-1]) + 1)
    cell_mean[ids[present]] = mean[present]
    std = np.sqrt(per_cell((val - cell_mean[lab]) ** 2) / n)

    def at(index):
        return val[np.where(present, index, 0)]

    values = {
        'mean': mean, 'sum': total, 'max': at(start + count - 1),
        'median': (at(start + (count - 1) // 2) + at(start + count // 2)) / 2,
        'std': std, 'vol_frac': per_cell(val >= threshold) / n,
    }
    for stat in stats:
        table[f'{name}_{stat}'] = np.where(present, values[stat], np.nan)
    return table


def intensity_markers(results: pd.DataFrame) -> List[str]:
    """Markers measured into *results*: prefixes carrying every statistic of
    :func:`measure_intensity` (so ``curv_mean`` / ``curv_std`` are not one)."""
    columns = set(results.columns)
    prefixes = [c[:-len('_mean')] for c in results.columns if c.endswith('_mean')]
    return [p for p in prefixes
            if all(f'{p}_{stat}' in columns for stat in INTENSITY_STATS)]


def intensity_columns(results: pd.DataFrame) -> List[str]:
    """The intensity columns of *results*, marker by marker."""
    return [f'{marker}_{stat}' for marker in intensity_markers(results)
            for stat in INTENSITY_STATS]


def channel_threshold(image: np.ndarray, method: str, value: float) -> float:
    """Intensity a voxel needs to count as stained.

    Parameters
    ----------
    image : ndarray
        The marker image.
    method : str
        'manual' (*value* itself), 'percentile' (*value* in 0-100 of the
        voxels above 0) or 'otsu' (Otsu of the voxels above 0).
    value : float
        See *method*.
    """
    if method == 'manual':
        return float(value)
    if method not in ('percentile', 'otsu'):
        raise ValueError(f"Unknown threshold method '{method}' -- use otsu, "
                         "percentile or manual")
    positive = image[image > 0]
    if method == 'percentile':
        return float(np.percentile(positive, value)) if positive.size else 0.0
    if positive.size <= 100:
        return 0.0
    from skimage.filters import threshold_otsu
    try:
        return float(threshold_otsu(positive))
    except ValueError:              # one intensity only
        return float(np.percentile(positive, 75))


def image_channel_names(path) -> List[str]:
    """Channel names of an IMS file ([] for other files or unreadable ones)."""
    if path is None or Path(path).suffix.lower() != '.ims':
        return []
    from preprocessing import get_imaris_metadata
    try:
        return list(get_imaris_metadata(path).get('channel_names') or [])
    except Exception:
        return []


def intensity_entries(text: str, names: Sequence[str]
                      ) -> List[Tuple[str, ChannelSpec]]:
    """The entries of a channel field with their column prefixes.

    A plain channel is named after its name in the file (``c<N>`` when the
    file has none), an expression after its text; spaces become ``_``.
    """
    entries, used = [], set()
    for spec in parse_channel_specs(text):
        name = spec.label
        if spec.is_single:
            channel = spec.channels[0]
            known = names[channel].strip() if channel < len(names) else ''
            if known and known != _UNNAMED:
                name = known
        name = name.replace(' ', '_')
        if name in used:
            name = f'{name}_{spec.label}'
        used.add(name)
        entries.append((name, spec))
    return entries


def _channel_loader(path) -> Callable[[int], np.ndarray]:
    path = Path(path)
    if path.suffix.lower() == '.ims':
        from preprocessing import load_imaris_stack
        return lambda channel: load_imaris_stack(str(path), channel=channel,
                                                 verbose=False)[0]
    import tifffile
    volume = tifffile.imread(str(path))
    return lambda channel: volume if volume.ndim == 3 else volume[channel]


def measure_channels(path, text: str, labels: np.ndarray,
                     label_ids: Sequence[int], method: str = 'manual',
                     value: float = 1.0) -> Tuple[pd.DataFrame, List[str]]:
    """Intensity statistics of every cell for each entry of a channel field.

    Parameters
    ----------
    path : str or Path
        Image with the markers (``.ims``; a ``.tif`` is one channel, or
        channels along its first axis).
    text : str
        Channel field: ``0, 3, c0+c2`` -- one marker per entry, read one at a
        time.
    labels : ndarray
        Cell labels; markers of another shape are skipped.
    label_ids : sequence of int
        Cells to report, in this order.
    method, value
        Stained threshold, see :func:`channel_threshold`.

    Returns
    -------
    tuple
        (table with ``label_id`` and the columns of every marker, one line per
        marker for the notebook to print).
    """
    load = _channel_loader(path)
    table = pd.DataFrame({'label_id': np.asarray(label_ids, dtype=np.int64)})
    notes = []
    for name, spec in intensity_entries(text, image_channel_names(path)):
        image = evaluate_spec(spec, load)
        if image.shape != labels.shape:
            notes.append(f'{name}: skipped -- image shape {image.shape} differs '
                         f'from the labels {labels.shape}')
            continue
        threshold = channel_threshold(image, method, value)
        measured = measure_intensity(labels, image, label_ids, name, threshold)
        table = table.merge(measured, on='label_id', how='left')
        n_cells = int(measured[f'{name}_mean'].notna().sum())
        notes.append(f'{name} ({spec.text}): {n_cells} cells, stained above '
                     f'{threshold:.4g} ({method})')
        del image
    _record('read', what='intensity', path=str(path), channels=text, notes=notes)
    return table, notes


# ======================================================================
# Structure masks
# ======================================================================

def load_structure_mask(path, channels: str = '0',
                        threshold: float = 0.0) -> Tuple[np.ndarray, str]:
    """A structure (vessels, nerves, ...) as a boolean mask.

    Parameters
    ----------
    path : str or Path
        Binary mask (``.tif``) or image (``.ims``, ``.tif``).
    channels : str
        One channel or expression of an ``.ims`` (``3``, ``c2+c3``).
    threshold : float
        Applied to a grey image; 0 = Otsu of the voxels above 0.

    Returns
    -------
    tuple
        (mask, a line describing how it was made).
    """
    path = Path(path)
    _record('read', what='structure', path=str(path), channels=channels,
            threshold=threshold)
    if path.suffix.lower() == '.ims':
        specs = parse_channel_specs(channels)
        if len(specs) != 1:
            raise ValueError(f"Structure channel '{channels}': give one channel "
                             "or one expression")
        image = evaluate_spec(specs[0], _channel_loader(path))
        source = f'channel {specs[0].text}'
    else:
        import tifffile
        image = tifffile.imread(str(path))
        source = 'TIF'
    if image.dtype == bool:
        return image, f'{source}: binary mask, {int(image.sum())} voxels'
    positive = image[image > 0]
    if positive.size == 0 or positive.min() == positive.max():
        mask = image > 0
        return mask, f'{source}: binary mask, {int(mask.sum())} voxels'
    if threshold > 0:
        level, how = float(threshold), f'threshold {threshold:g}'
    else:
        level = channel_threshold(image, 'otsu', 0)
        how = f'Otsu threshold {level:.4g}'
    mask = image > level
    return mask, f'{source}: {how}, {int(mask.sum())} voxels ({mask.mean() * 100:.1f}%)'


# ======================================================================
# Panels
# ======================================================================

class IntensityPanel:
    """Image, channel field and stained threshold for the intensity
    profiling -- the ``Ch:`` syntax of notebooks F and G, named after the
    channels of the file."""

    def __init__(self, image_path='', channels: str = '') -> None:
        import ipywidgets as widgets
        import morphisto_widgets as mw

        self.path, path_row = mw.file_row(
            'Image:', str(image_path or ''), '.ims with the markers', IMAGE_TYPES)
        self.channels = widgets.Text(
            value=channels, description='Ch:', placeholder='0, 3, c0+c2',
            style=mw._style(), layout=mw._layout(mw.FILE_WIDTH))
        self.legend = widgets.HTML()
        self.method = widgets.Dropdown(
            options=[('Otsu (automatic)', 'otsu'), ('Percentile', 'percentile'),
                     ('Manual', 'manual')],
            value='manual', description='Threshold:', style=mw._style(),
            layout=mw._layout('280px'))
        self.value = widgets.FloatText(value=1.0, description='Value:',
                                       style={'description_width': '50px'},
                                       layout=widgets.Layout(width='180px'))
        self.log_transform = widgets.Checkbox(
            value=False, description='Log-transform intensity for correlation (log1p)',
            style={'description_width': 'initial'}, layout=widgets.Layout(width='400px'))
        self.path.observe(lambda _change: self._read_channels(), names='value')
        self._read_channels()
        self.widget = widgets.VBox([
            path_row, self.channels, self.legend,
            widgets.HBox([self.method, self.value]),
            widgets.HTML('<span style="color:#888; font-size:11px;">'
                         'One marker per entry: a channel (0) or an expression '
                         '(c0+c2). Threshold -- Otsu: automatic; Percentile: '
                         '0-100; Manual: raw intensity -- gives vol_frac, the '
                         'fraction of the cell above it.</span>'),
            self.log_transform])

    def _read_channels(self) -> None:
        names = image_channel_names(self.path.value.strip())
        self.legend.value = ('<span style="color:#888; font-size:11px;">'
                             + ', '.join(f'{i}: {n}' for i, n in enumerate(names))
                             + '</span>') if names else ''
        if names and not self.channels.value.strip():
            self.channels.value = ', '.join(str(i) for i in range(len(names)))

    def measure(self, labels: np.ndarray, label_ids: Sequence[int]
                ) -> Tuple[pd.DataFrame, List[str]]:
        """:func:`measure_channels` with the panel's settings."""
        path = self.path.value.strip()
        if not path or not Path(path).is_file():
            raise FileNotFoundError(f"Image not found: '{path}' -- choose the "
                                    "image with the markers above")
        return measure_channels(path, self.channels.value, labels, label_ids,
                                self.method.value, self.value.value)


class StructurePanel:
    """Rows of structure masks (file, name, channel, threshold) for the
    anatomical proximity test."""

    def __init__(self) -> None:
        import ipywidgets as widgets

        self.rows: List[dict] = []
        self._container = widgets.VBox()
        add = widgets.Button(description='+ Add structure', button_style='info')
        add.on_click(lambda _: self.add_row())
        self.add_row()
        self.widget = widgets.VBox([
            widgets.HTML('<span style="color:#888; font-size:11px;">'
                         'A binary .tif, or an image with its channel (an .ims: '
                         '3 or c2+c3) and a threshold (0 = Otsu).</span>'),
            add, self._container])

    def add_row(self, path: str = '', name: str = '', channels: str = '0',
                threshold: float = 0.0) -> dict:
        """Append a row; returns its widgets."""
        import ipywidgets as widgets
        import morphisto_widgets as mw

        path_w, path_row = mw.file_row('File:', path, '.tif mask or .ims image',
                                       IMAGE_TYPES, width='430px')
        row = {
            'path': path_w,
            'name': widgets.Text(value=name, placeholder='Structure name',
                                 layout=widgets.Layout(width='150px')),
            'channels': widgets.Text(value=channels, description='Ch:',
                                     style={'description_width': '30px'},
                                     layout=widgets.Layout(width='130px')),
            'threshold': widgets.FloatText(value=threshold, description='Thr:',
                                           style={'description_width': '35px'},
                                           layout=widgets.Layout(width='130px')),
        }

        def _name_from_file(change):
            stem = Path(change['new'].strip()).stem
            if stem and not row['name'].value.strip():
                row['name'].value = stem.split('_')[0]

        path_w.observe(_name_from_file, names='value')
        self.rows.append(row)
        self._container.children = list(self._container.children) + [
            widgets.HBox([path_row, row['name'], row['channels'], row['threshold']])]
        return row

    def structures(self) -> List[dict]:
        """Filled rows: ``{'path', 'name', 'channels', 'threshold'}``."""
        return [{'path': Path(r['path'].value.strip()), 'name': r['name'].value.strip(),
                 'channels': r['channels'].value.strip() or '0',
                 'threshold': float(r['threshold'].value)}
                for r in self.rows
                if r['path'].value.strip() and r['name'].value.strip()]


class SubpopulationFilter:
    """'All cells' or a subpopulation saved in the napari UMAP selector.

    Parameters
    ----------
    selector : callable
        Returns the UMAP selector widget, or None before it exists.
    n_cells : callable
        Returns the number of analysed cells.
    """

    def __init__(self, selector: Callable[[], object],
                 n_cells: Callable[[], int]) -> None:
        import ipywidgets as widgets

        self._selector = selector
        self._n_cells = n_cells
        self.dropdown = widgets.Dropdown(
            options=[('All cells', None)], value=None, description='Subpopulation:',
            style={'description_width': '120px'}, layout=widgets.Layout(width='350px'))
        refresh = widgets.Button(description='Refresh', button_style='info',
                                 layout=widgets.Layout(width='80px'))
        refresh.on_click(lambda _: self.refresh())
        self.widget = widgets.VBox([
            widgets.HBox([self.dropdown, refresh]),
            widgets.HTML('<span style="color:#888; font-size:10px;">Restricts the '
                         'tissue analyses to a subpopulation saved in the UMAP '
                         'Selector (Refresh after saving one there).</span>')])

    def refresh(self) -> None:
        """Offer the subpopulations the UMAP selector holds now."""
        widget = self._selector()
        saved = getattr(widget, 'subpopulations', None) or {}
        current = self.dropdown.value
        self.dropdown.options = [('All cells', None)] + [
            (f'{name} ({len(indices)} cells)', name) for name, indices in saved.items()]
        self.dropdown.value = current if current in saved else None

    def mask(self) -> np.ndarray:
        """Cells of the chosen subpopulation (all cells for 'All cells')."""
        widget = self._selector()
        name = self.dropdown.value
        if name is None or widget is None:
            return np.ones(self._n_cells(), dtype=bool)
        return np.asarray(widget.get_subpopulation_mask(name), dtype=bool)
