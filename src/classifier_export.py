"""
src/classifier_export.py
The EXPORT step of notebook F (``F_nuclear_classification``).

One export writes, into the results folder, files named
``<sample>_<YYYYMMDD_HHMM>`` + a suffix (:data:`SUFFIXES`): the classification
table, the session (model), the training pool, the tissue-mask record, the
classified label stacks, the repaired nuclei and their lineage.

Later steps find them by name: G and I take the newest
``<prefix>_repaired_nuclei.tif`` with the ``<prefix>_classification.csv``
beside it (``segmentation_inputs.latest_inputs``); the tissue-mask record,
the training pool and the lineage sit beside them the same way.  An addition
to the names therefore goes into the prefix --
``<prefix>_<addition>_classification.csv`` (:func:`add_to_prefix`) -- never
after the suffix, and :class:`ExportPanel` (``morphisto_io.ExportPanel``)
asks with that placement.
"""

from __future__ import annotations

import contextlib
import html
import io
import itertools
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

import label_lineage
import morphisto_io as mio
import tissue_mask
import training_pool

# Every file of an export: its label in the export list and its suffix
SUFFIXES = {
    'classification': label_lineage.CLASSES_SUFFIX,           # _classification.csv
    'tissue mask': tissue_mask.RECORD_SUFFIX,                 # _tissue_mask.json
    'model': '_classifier.joblib',
    'training pool': training_pool.POOL_SUFFIX,               # _training_pool.json
    'classified labels': '_classified_labels.tif',
    'positive labels': '_positive_labels.tif',
    'negative labels': '_negative_labels.tif',
    'positive spheres': '_positive_spheres.tif',
    'negative spheres': '_negative_spheres.tif',
    'repaired nuclei': label_lineage.REPAIRED_SUFFIX + '.tif',
    'lineage': label_lineage.REPAIRED_SUFFIX + label_lineage.LINEAGE_SUFFIX,
}
# Longest first: '_repaired_nuclei_lineage.json' before '_repaired_nuclei.tif'
_BY_LENGTH = sorted(set(SUFFIXES.values()), key=len, reverse=True)


def base_name(labels_path) -> str:
    """The sample in F's file names: the labels file's stem without
    ``_labels`` and ``_nuclei``."""
    return Path(labels_path).stem.replace('_labels', '').replace('_nuclei', '')


def add_to_prefix(path, addition: str) -> Path:
    """*path* with ``_<addition>`` before its F suffix:
    ``s_20261208_1430_classification.csv`` -> ``s_20261208_1430_v2_classification.csv``.

    Unchanged when nothing is left of *addition*
    (``morphisto_io.clean_addition``); a name without an F suffix gets the
    addition before its extension (``morphisto_io.with_addition``).
    """
    path = Path(path)
    add = mio.clean_addition(addition)
    if not add:
        return path
    for suffix in _BY_LENGTH:
        if path.name.endswith(suffix) and len(path.name) > len(suffix):
            return path.with_name(f'{path.name[:-len(suffix)]}_{add}{suffix}')
    return mio.with_addition(path, add)


def free_addition(paths: Sequence, base: str) -> str:
    """*base*, else *base*-2, -3, ...: the first addition (placed by
    :func:`add_to_prefix`) that names no existing file for any of *paths*."""
    base = mio.clean_addition(base) or 'new'
    for k in itertools.count(1):
        add = base if k == 1 else f'{base}-{k}'
        if not any(add_to_prefix(p, add).exists() for p in paths):
            return add


def export_paths(out_dir, base: str, addition: str = '', time=None, *,
                 separate: bool = True, spheres: bool = False, pool: bool = True,
                 tissue: bool = False) -> Dict[str, Path]:
    """The files of one export of notebook F, ``<base>_<YYYYMMDD_HHMM>``
    (+ ``_<addition>``) + the suffix of each (:data:`SUFFIXES`).

    Parameters
    ----------
    out_dir : Path
        The results folder.
    base : str
        The sample (:func:`base_name`).
    addition : str
        Put into every name before its suffix (:func:`add_to_prefix`).
    time : datetime, optional
        The time in the names (now).
    separate, spheres : bool
        Positive / negative nuclei as label stacks of their own; the same
        as centroid spheres.
    pool : bool
        The training pool (written when nuclei were classified by hand).
    tissue : bool
        The tissue-mask record (written when a tissue mask was applied).
    """
    prefix = f'{base}_{(time or datetime.now()):%Y%m%d_%H%M}'
    keys = ['classification', *(['tissue mask'] if tissue else []), 'model',
            *(['training pool'] if pool else []), 'classified labels',
            *(['positive labels', 'negative labels'] if separate else []),
            *(['positive spheres', 'negative spheres'] if spheres else []),
            'repaired nuclei', 'lineage']
    return {k: add_to_prefix(Path(out_dir) / f'{prefix}{SUFFIXES[k]}', addition)
            for k in keys}


# ----------------------------------------------------------------------------
# The question and the panel, with the addition in the prefix
# ----------------------------------------------------------------------------

class _AskName(mio.AskName):
    """``morphisto_io.AskName`` with the addition where F's names take it
    (:func:`add_to_prefix`), so the name shown, the free suggestion and the
    'exists too' check match the files written."""

    def ask(self, paths: Sequence, suggestion: str, write, preview=None) -> None:
        super().ask(paths, free_addition(paths, suggestion), write, preview)

    def _sync(self) -> None:
        if not self._paths:
            return
        add = mio.clean_addition(self.w_add.value)
        new = [add_to_prefix(p, add) for p in self._paths]
        taken = bool(add) and any(p.exists() for p in new)
        more = f' (+{len(new) - 1} more)' if len(new) > 1 else ''
        self.result.value = ('<span style="color:#666;font-size:12px">' + (
            f'-> {html.escape(new[0].name)}{more}' if add else 'type an addition')
            + ('</span> <span style="color:#b35c00">exists too</span>' if taken else '</span>'))
        self.btn_new.disabled = not add or taken


class ExportPanel(mio.ExportPanel):
    """``morphisto_io.ExportPanel`` for F's names: *plan* puts the addition
    into the prefix (:func:`export_paths`), and so does the question asked
    when files exist -- G and I keep finding the export by name."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.ask = _AskName(self.out)


# ----------------------------------------------------------------------------
# The export
# ----------------------------------------------------------------------------

def _quiet(fn, *args, **kwargs):
    """*fn*'s result without its prints (the export prints its own lines)."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


class ClassificationExport:
    """What notebook F's export writes, for :class:`ExportPanel`:
    :meth:`plan` names the files, :meth:`write` writes them, :meth:`settings`
    is kept in the run record; :attr:`options` are its check boxes.

    Writing first takes the napari ``nuclei`` layer as it is ('Repaired
    Segmentation' absorbed) and deletes the nuclei left unclassified from it
    -- in place, as before; the classifier forgets them.

    Parameters
    ----------
    classifier : InteractiveCellClassifier
    viewer : napari.Viewer
        Holds the ``nuclei`` layer (the labels as repaired).
    labels : np.ndarray
        The labels as loaded (the tissue mask refers to them).
    labels_path : str or Path
        Their file: the sample name and the lineage's input.
    out_dir : Path
        The results folder.
    tissue_panel : tissue_mask.TissueMaskPanel, optional
    removals : label_lineage.Removals, optional
        Bulk removals of the session (size filter), for the lineage.
    """

    def __init__(self, classifier, viewer, labels: np.ndarray, labels_path, out_dir,
                 tissue_panel=None, removals=None) -> None:
        import morphisto_widgets as mw

        self.classifier, self.viewer, self.labels = classifier, viewer, labels
        self.labels_path, self.out_dir = Path(labels_path), Path(out_dir)
        self.tissue_panel, self.removals = tissue_panel, removals
        self.w_separate = mw.checkbox(
            'Positive / negative nuclei as separate label stacks (original ids)', True)
        self.w_separate.layout.width = '520px'
        self.w_spheres = mw.checkbox(
            'Classified centroid spheres as positive / negative label stacks (original ids)',
            classifier.config.cell_view == 'spheres')
        self.w_spheres.layout.width = '520px'
        self.results = None                  # the table of the last export
        self.unclassified: List[int] = []    # ids it deleted

    @property
    def options(self) -> list:
        return [self.w_separate, self.w_spheres]

    def plan(self, addition: str = '', time=None) -> Dict[str, Path]:
        """The files the export writes now (:func:`export_paths`); raises
        while nothing is classified."""
        positive, negative = self.classifier.classified_label_ids()
        if not positive and not negative:
            raise ValueError('nothing classified yet -- train and predict first '
                             '(ANNOTATION, TRAINING, PREDICTION)')
        return export_paths(
            self.out_dir, base_name(self.labels_path), addition, time,
            separate=self.w_separate.value, spheres=self.w_spheres.value,
            pool=training_pool.has_pool(self.classifier),
            tissue=tissue_mask.record_applies(self.tissue_panel, self.labels))

    def _take_nuclei_layer(self) -> np.ndarray:
        """The ``nuclei`` layer ('Repaired Segmentation' absorbed), the
        classifier reconciled with it, its unclassified nuclei deleted (in
        place)."""
        layers = self.viewer.layers
        if 'Repaired Segmentation' in layers:
            layers['nuclei'].data = layers['Repaired Segmentation'].data.copy()
            layers.remove('Repaired Segmentation')
            mio.line('Labels', "'Repaired Segmentation' absorbed into 'nuclei'")
        current = layers['nuclei'].data
        clf = self.classifier
        clf.reconcile_with_labels(current)
        self.unclassified = [lid for lid in clf._all_labels
                             if clf.get_label_class(lid) == 'unclassified']
        if self.unclassified:
            lut = np.arange(int(current.max()) + 1, dtype=current.dtype)
            lut[self.unclassified] = 0
            np.take(lut, current, out=current)
            layers['nuclei'].refresh()
            clf.labels = current
            for lid in self.unclassified:
                clf.forget_label(lid)
            mio.line('Deleted', f"{len(self.unclassified)} unclassified nuclei "
                                "(from the 'nuclei' layer too)")
        return current

    def write(self, paths: Dict[str, Path]) -> Dict[str, Path]:
        """Write exactly *paths* (:meth:`plan`); returns no further files."""
        import joblib
        import tifffile

        from cell_segmentation import label_tiff_dtype

        clf = self.classifier
        repaired_labels = self._take_nuclei_layer()

        results = clf.get_results()
        # Row of each nucleus from the tissue surface, when the tissue mask kept rows
        results = tissue_mask.add_surface_rows(results, self.tissue_panel, self.labels)
        counts = results['class'].value_counts()
        mio.line('Classes', f"{int(counts.get('positive', 0))} positive, "
                            f"{int(counts.get('negative', 0))} negative")
        results.to_csv(paths['classification'], index=False)
        self.results = results

        if 'tissue mask' in paths:        # its settings, for notebook G
            tissue_mask.save_record(paths['tissue mask'], self.tissue_panel, self.labels)
        joblib.dump(clf.session_data(), paths['model'])     # classifier + annotations
        mio.line('Session', f'{len(clf._annotations)} annotations, '
                            f'{len(clf._predictions)} predictions')
        if 'training pool' in paths:      # hand-classified nuclei, to train later samples
            training_pool.save_pool(clf, paths['training pool'])

        # Positives renumbered 1..N, negatives N+1..M
        positive, negative = clf.classified_label_ids()
        _quiet(clf.export_classified_labels, paths['classified labels'])
        mio.line('Classified', f'labels 1-{len(positive)} positive, '
                               f'{len(positive) + 1}-{len(positive) + len(negative)} negative')
        if 'positive labels' in paths:    # original ids
            _quiet(clf.export_class_labels, paths['positive labels'], paths['negative labels'])
        if 'positive spheres' in paths:   # the sphere size of the classifier
            _quiet(clf.export_class_labels, paths['positive spheres'],
                   paths['negative spheres'], spheres=True)

        # Repaired nuclei labels (current state from napari)
        tifffile.imwrite(paths['repaired nuclei'],
                         repaired_labels.astype(label_tiff_dtype(repaired_labels)))

        # Which file this one was made from, and what was removed (never fails)
        label_lineage.write_e_export(
            paths['repaired nuclei'], input_path=self.labels_path,
            classes_path=paths['classification'], removals=self.removals,
            tissue_panel=self.tissue_panel, unclassified=self.unclassified,
            id_floor=getattr(clf, 'id_floor', 0), labels=repaired_labels)
        return {}

    def settings(self) -> Dict[str, Any]:
        """What the run record keeps of an export."""
        clf, cfg = self.classifier, self.classifier.config
        positive, negative = clf.classified_label_ids()
        applied = tissue_mask.record_applies(self.tissue_panel, self.labels)
        return {
            'labels': str(self.labels_path),
            'markers': list(clf.marker_names),
            'voxel_spacing': [float(v) for v in clf.voxel_spacing],
            'cell_view': cfg.cell_view, 'feature_mode': cfg.feature_mode,
            'features': list(getattr(clf, '_training_selected_features', None) or []),
            'radii_um': {'ring': cfg.ring_radius_um, 'background': cfg.background_um,
                         'sphere': cfg.centroid_radius_um,
                         'sphere_z': cfg.centroid_z_radius_um},
            'annotations': len(clf._annotations),
            'positive': len(positive), 'negative': len(negative),
            'unclassified_deleted': len(self.unclassified),
            'tissue_mask': self.tissue_panel.applied_settings if applied else None,
            'separate_stacks': self.w_separate.value, 'spheres': self.w_spheres.value,
        }
