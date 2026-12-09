"""
src/cell_export.py
Notebook G's EXPORT: the files it writes and the writing, for the export
panel every pipeline notebook has (``morphisto_io.ExportPanel``).

Into the results folder ``<data folder>/G_cell_segmentation/``:

- the cells, ``<image>_mac-labels.tif`` (uint16 while the ids fit, else
  uint32), and their features, ``<image>_mac-features.csv`` -- measured on
  those cells;
- the nuclei with their classes as edited in G (Seeds box, reviews) and the
  log of the edits, in notebook F's format:
  ``<image>_<YYYYmmdd_HHMM>_repaired_nuclei.tif``, ``..._classification.csv``,
  ``..._review_log.csv`` (:meth:`nucleus_record.NucleusRecord.export`);
- the protrusion dots, when chosen: ``<image>_<YYYYmmdd_HHMM>_dots.csv``,
  ``..._cell_dots.csv`` and ``..._dot_pool.json`` (``dot_panel.DotPanel.export``).

An addition to the names goes before those endings
(``<image>_v2_mac-labels.tif``), not before the extension as
``morphisto_io.with_addition`` puts it: notebooks H and I, and G's own Load
data, find the files by the endings.  :class:`CellExport` therefore suggests
its own free addition and refuses to replace a file the panel did not ask
about.
"""

from __future__ import annotations

import itertools
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

import morphisto_io as mio

CELLS_SUFFIX = '_mac-labels.tif'
FEATURES_SUFFIX = '_mac-features.csv'
CLASSIFICATION_DIR = 'F_nuclear_classification'
CELL_LAYERS = ('cell_labels_edited', 'cell_labels')     # the reviewers' edits first


def named(prefix: str, addition: str = '') -> str:
    """*prefix* followed by ``_<addition>`` (cleaned as
    ``morphisto_io.clean_addition`` cleans it; nothing when it is empty)."""
    add = mio.clean_addition(addition)
    return f'{prefix}_{add}' if add else prefix


def export_paths(out_dir, stem: str, addition: str = '', dots: bool = False,
                 time=None) -> Dict[str, Path]:
    """Every file of G's export in *out_dir*: ``cells``, ``features``,
    ``nuclei``, ``classification``, ``log`` and, with *dots*, ``dots``,
    ``cell_dots``, ``pool`` -- *addition* before each ending.

    Parameters
    ----------
    out_dir : Path
        The results folder.
    stem : str
        The image's name.
    addition : str
        Put into every name (``''``: none).
    dots : bool
        With the protrusion dots.
    time : datetime, optional
        The time in the nuclei's and the dots' names (now).
    """
    import dot_classifier
    import nucleus_record

    out_dir = Path(out_dir)
    stamped = named(f'{stem}_{(time or datetime.now()):%Y%m%d_%H%M}', addition)
    plain = named(stem, addition)
    paths = {'cells': out_dir / f'{plain}{CELLS_SUFFIX}',
             'features': out_dir / f'{plain}{FEATURES_SUFFIX}',
             **nucleus_record.export_paths(out_dir, stamped)}
    if dots:
        paths.update(dot_classifier.export_paths(out_dir, stamped))
    return paths


def image_stem(ns: Mapping[str, Any]) -> str:
    """The image's name, first in every file name: the IMS file of Load
    data, else of Resume / Load, else the nuclei file's."""
    reload = ns.get('reload_widgets')
    for ims in (ns.get('ims_path'), reload['ims_file'].value if reload is not None else None):
        if ims is not None and Path(str(ims).strip()).stem:
            return Path(str(ims).strip()).stem
    nuclei = ns.get('nuclei_path')
    if nuclei is not None and Path(str(nuclei).strip()).stem:
        return Path(str(nuclei)).stem.replace('_nuclei_labels', '').replace('_labels', '')
    return 'segmentation'


def _plain(value):
    """A widget value the run record can keep (tuples as lists)."""
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


class CellExport:
    """Notebook G's export, on the notebook as it is at the click: the
    cells napari shows (the reviewers' edits included), the nucleus record
    (Seeds box, reviews), the small-label merges, the Dots box.

    Parameters
    ----------
    ns : dict
        The notebook's globals: ``viewer``, ``nuclei_record``,
        ``nuclei_labels``, ``voxel_spacing``; ``reviewer``, ``seed_panel``,
        ``dots_box``, ``csv_path`` where they exist.  ``cell_labels`` and
        ``features_df`` are set to what the export wrote.
    out_dir : Path
        The results folder (``morphisto_io.open_results``).
    stem : str
        The image's name (:func:`image_stem`).
    """

    def __init__(self, ns: Dict[str, Any], out_dir, stem: str) -> None:
        import ipywidgets as widgets

        self.ns, self.out_dir, self.stem = ns, Path(out_dir), str(stem)
        self.dots = widgets.Checkbox(
            value=ns.get('dots_box') is not None, indent=False,
            description='Protrusion dots (the Dots box, trained)',
            layout=widgets.Layout(width='420px'))
        self.export_panel: Optional[mio.ExportPanel] = None

    def attach(self, panel: mio.ExportPanel) -> mio.ExportPanel:
        """Use *panel* -- made with :meth:`plan`, :meth:`write`, :attr:`dots`,
        :meth:`settings` and :meth:`suggestion` -- and return it: its *Add to
        names* tells which files it asked about (only those may be replaced)."""
        self.export_panel = panel
        return panel

    # -- what is exported -----------------------------------------------------
    def _cell_layer(self) -> Optional[str]:
        viewer = self.ns.get('viewer')
        if viewer is None:
            return None
        names = [layer.name for layer in viewer.layers]
        return next((name for name in CELL_LAYERS if name in names), None)

    def cells(self) -> np.ndarray:
        """The cells as napari shows them (``cell_labels_edited`` when a
        review made it)."""
        name = self._cell_layer()
        if name is None:
            raise ValueError('No cells in napari yet -- run the watershed (CELL '
                             'SEGMENTATION) or Resume / Load (REVIEW)')
        return self.ns['viewer'].layers[name].data

    def _dots_box(self, cells: np.ndarray):
        box = self.ns.get('dots_box')
        if box is None:
            raise ValueError('No Dots box -- run its cell (PROTRUSION DOTS), or untick '
                             'the dots')
        if box.model is None:
            raise ValueError('The Dots box is not trained yet -- train it, or untick '
                             'the dots')
        if not box.belongs_to(self.stem, cells.shape):     # never another sample's
            raise ValueError('The Dots box is of another sample -- run its cell again, '
                             'or untick the dots')
        return box

    def plan(self, addition: str = '') -> Dict[str, Path]:
        """The files the export writes with *addition* in their names."""
        if self.ns.get('nuclei_record') is None:
            raise ValueError('No nuclei -- run Load data or Resume / Load first')
        cells = self.cells()
        if self.dots.value:
            self._dots_box(cells)
        return export_paths(self.out_dir, self.stem, addition, dots=self.dots.value)

    def _typed(self) -> str:
        return self.export_panel.w_add.value if self.export_panel is not None else ''

    def suggestion(self) -> str:
        """``new``, ``new-2``, ...: the first addition (after the one typed
        in the panel) under which no file of the export exists."""
        typed = self._typed()
        for k in itertools.count(1):
            more = 'new' if k == 1 else f'new-{k}'
            if not any(p.exists() for p in
                       self.plan(mio.join_additions(typed, more)).values()):
                return more

    def unasked(self, paths: Mapping[str, Path]) -> List[Path]:
        """Files of *paths* that exist although the panel did not ask about
        them: its question lists the files of the addition typed in it."""
        asked = set(self.plan(self._typed()).values())
        return [Path(p) for p in paths.values() if Path(p).exists() and Path(p) not in asked]

    # -- the writing ----------------------------------------------------------
    def write(self, paths: Mapping[str, Path]) -> Dict[str, Path]:
        """Write exactly *paths* (:meth:`plan`): the nuclei, their classes
        and the log of the edits; the cells; their features; the dots.

        Returns
        -------
        dict
            The nuclei's lineage (``label_lineage``), when written.
        """
        import tifffile

        import dot_classifier
        import label_lineage
        from cell_segmentation import extract_cell_features, label_tiff_dtype

        paths = {key: Path(p) for key, p in paths.items()}
        clash = self.unasked(paths)
        if clash:
            raise FileExistsError(f'{clash[0].name} exists -- nothing written: export '
                                  'again with another addition')
        ns = self.ns
        record = ns['nuclei_record']
        cells = self.cells()
        box = self._dots_box(cells) if 'dots' in paths else None
        ns['cell_labels'] = cells

        # Small-label merges: the merged nuclei become negative -- edits of the record
        reviewer = ns.get('reviewer')
        merges = reviewer.get_merge_log() if reviewer is not None else []
        present = set(record.ids().tolist())
        merged = [i for i in sorted({src for src, _target in merges})
                  if i in present and record.class_of(i) != 'negative']
        if merged:
            seed_panel = ns.get('seed_panel')
            if getattr(seed_panel, 'record', None) is record:
                seed_panel.set_class(merged, 'negative')
            else:
                record.set_class(merged, 'negative')
        mio.line('Merges', f'{len(merges)} small-label merges, {len(merged)} nuclei '
                 'made negative')

        # Nuclei (every class), their classification and the log of the edits in G
        started = time.time()
        record.export(paths={k: paths[k] for k in ('nuclei', 'classification', 'log')})
        classes = record.table.loc[record.table['label_id'].isin(present),
                                   record.class_column]
        mio.line('Nuclei', f"{int((classes == 'positive').sum())} positive, "
                 f"{int((classes == 'negative').sum())} negative; "
                 f'{len(record.log)} edits in G')

        # Cell labels: uint16 while ids fit, uint32 beyond (a uint16 cast wraps ids)
        dtype = label_tiff_dtype(cells)
        tifffile.imwrite(str(paths['cells']), cells.astype(dtype))

        # Features -- measured on the labels written above, never a stale table
        features = extract_cell_features(cells, ns['nuclei_labels'], ns['voxel_spacing'])
        features.to_csv(paths['features'], index=False)
        ns['features_df'] = features
        mio.line('Cells', f'{len(features)} ({np.dtype(dtype).name}), '
                 f"{int(features['nuclear_voxels'].notna().sum())} with a nucleus")

        # Protrusion dots of the cells written above; the joint space from F's
        # tissue-mask record, for the cavity columns
        if box is not None:
            joint = dot_classifier.find_joint_record(
                ns.get('csv_path'), self.out_dir.parent / CLASSIFICATION_DIR)
            box.export(self.out_dir, self.stem, cells, record.labels, joint,
                       paths={k: paths[k] for k in ('dots', 'cell_dots', 'pool')})
            if box.export_note:
                mio.line('Dots', box.export_note)
            elif joint is None:
                mio.line('Dots', "no tissue-mask record of F: the dots' cavity columns "
                         'are empty')

        lineage = label_lineage.lineage_path(paths['nuclei'])
        if lineage.is_file() and lineage.stat().st_mtime >= started - 1:
            return {'lineage': lineage}
        return {}

    def settings(self) -> Dict[str, Any]:
        """What the run record keeps of an export."""
        ns = self.ns
        record = ns.get('nuclei_record')
        reviewer = ns.get('reviewer')
        mask = ns.get('mask_chooser')
        tissue = ns.get('tissue_panel')
        watershed = ns.get('ws_settings') or {}
        return {
            'image': self.stem,
            'cells': self._cell_layer(),
            'voxel_spacing': [float(v) for v in ns.get('voxel_spacing') or ()],
            'class_filter': ns.get('class_filter'),
            'inputs': ns.get('inputs'),
            'cell_mask': None if mask is None else {
                'channels': mask.channels, 'method': mask.method,
                'levels': _plain(getattr(mask, 'levels', None))},
            'tissue_mask': getattr(tissue, 'applied_mask', None) is not None,
            'watershed': {name: _plain(w.value) for name, w in watershed.items()
                          if hasattr(w, 'value')},
            'nucleus_edits': 0 if record is None else len(record.log),
            'small_label_merges': 0 if reviewer is None else len(reviewer.get_merge_log()),
            'dots': bool(self.dots.value),
        }
