"""
src/morphology_export.py
The EXPORT step of notebook H (morphology analysis) and H v2: every file the
export writes is named before anything is written, so the notebook's export
panel (:class:`morphisto_io.ExportPanel`) lists them, asks before replacing
one and logs them in the run record.

The names stay as they were: notebooks I and J read
``cell_morphology_results.csv`` and ``morphology_analysis.h5ad`` from the
results folder.  An addition (the panel's *Add to names*) goes before the
extension of every name.
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

# The export choices of MorphologyWidgets the export follows, as the panel
# names them (the other export widgets of MorphologyWidgets change nothing)
OPTIONS = (
    ('export_features', 'Feature tables (a CSV per feature group)'),
    ('export_pca', 'PCA coordinates (pca_features.csv)'),
    ('export_umap', 'UMAP coordinates (umap_features.csv)'),
    ('export_models', 'PCA and UMAP models (.pkl)'),
    ('export_autoencoder', 'Autoencoder model'),
)
# Feature groups of the pipeline, one table each; groups a pipeline lacks
# (form and pose: H v2 only) or did not compute are left out
FEATURE_TABLES = ('combined_features', 'spectral_features', 'curvature_features',
                  'orientation_features', 'form_features', 'pose_features',
                  'zernike_features', 'spharm_features', 'polarity_features',
                  'autoencoder_embeddings')
RESULTS_NAME = 'cell_morphology_results.csv'
ANALYSIS_NAME = 'morphology_analysis.h5ad'

Writer = Callable[[Path], None]
NOTHING_YET = ('nothing to export yet -- the results table comes with the clusters: '
               'run the clustering, or Resume a saved analysis')


def report(name: str, text: str) -> None:
    """One status line, ``Results    : ...`` (as morphology_pipeline.report)."""
    print(f'{name:<10} : {text}')


def _write_tif(path: Path, values, label_ids, labels: np.ndarray, spacing,
               offset: int = 1, dtype=np.uint16) -> None:
    """A label volume: the voxels of every cell carry its value + *offset*
    (cells with a negative value stay 0), with the voxel size in um."""
    import tifffile

    max_label = int(labels.max()) + 1
    lut = np.zeros(max_label, dtype=dtype)
    for lid, val in zip(label_ids, values):
        if lid < max_label and val >= 0:
            lut[lid] = dtype(int(val) + offset)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        tifffile.imwrite(path, lut[labels], imagej=True,
                         resolution=(1.0 / spacing[2], 1.0 / spacing[1]),
                         metadata={'spacing': spacing[0], 'unit': 'um', 'axes': 'ZYX'})


def _pickle(obj, path: Path) -> None:
    with open(path, 'wb') as f:
        pickle.dump(obj, f)


def _feature_table(features, label_ids, path: Path) -> None:
    df = pd.DataFrame(features)
    df.insert(0, 'label_id', label_ids[:len(df)])
    df.to_csv(path, index=False)


def _proximity_stats(result: Mapping, path: Path) -> None:
    rows = []
    for cid in result['cluster_ids']:
        s = result['cluster_stats'][cid]
        rows.append({'cluster': cid, 'median_distance': s['median_distance'],
                     'mean_distance': s['mean_distance'], 'z_score': s['z_score'],
                     'p_value': s['p_value'], 'n_cells': s['n_cells']})
    pd.DataFrame(rows).to_csv(path, index=False)


def export_items(pipeline, results: Optional[pd.DataFrame], flags: Mapping[str, bool],
                 proximity: Optional[Mapping] = None,
                 tables: Optional[Mapping[str, Optional[pd.DataFrame]]] = None
                 ) -> Dict[str, Tuple[str, Writer]]:
    """Every file the export writes now, in the order written.

    Parameters
    ----------
    pipeline : MorphologyPipeline
        Of ``morphology_pipeline`` or ``morphology_pipeline_v2``.
    results : DataFrame or None
        The notebook's ``results_df`` (None: nothing to export yet).
    flags : mapping
        The choices of :data:`OPTIONS` (``export_features`` etc.).
    proximity : mapping or None
        ``proximity_results`` of the anatomical proximity step.
    tables : mapping or None
        Further tables ``{file name: DataFrame or None}`` (written without
        the index; None = not made).

    Returns
    -------
    dict
        ``{label: (file name, write(path))}``.

    Raises
    ------
    ValueError
        Nothing to export yet.
    """
    if pipeline is None or results is None:
        raise ValueError(NOTHING_YET)
    label_ids = pipeline.get_label_ids()
    items: Dict[str, Tuple[str, Writer]] = {}

    def add(label: str, name: str, write: Writer) -> None:
        items[label] = (name, write)

    def write_results(path: Path) -> None:
        results.to_csv(path, index=False)
        report('Results', f'{len(results)} cells x {results.shape[1]} columns -- {path.name}')

    add('results', RESULTS_NAME, write_results)

    # Feature tables, PCA and UMAP coordinates
    if flags.get('export_features', True):
        for attr in FEATURE_TABLES:
            features = getattr(pipeline, attr, None)
            if features is not None:
                add(attr.replace('_', ' '), f'{attr}.csv',
                    lambda p, f=features: _feature_table(f, label_ids, p))
    if flags.get('export_pca', True) and getattr(pipeline, 'pca_features', None) is not None:
        def write_pca(path: Path) -> None:
            pca = pipeline.pca_features
            df = pd.DataFrame(pca, columns=[f'PC{i + 1}' for i in range(pca.shape[1])])
            df.insert(0, 'label_id', label_ids)
            df.to_csv(path, index=False)
        add('PCA coordinates', 'pca_features.csv', write_pca)
    if flags.get('export_umap', True) and getattr(pipeline, 'umap_features', None) is not None:
        def write_umap(path: Path) -> None:
            df = pd.DataFrame(pipeline.umap_features, columns=['UMAP1', 'UMAP2'])
            df.insert(0, 'label_id', label_ids)
            df.to_csv(path, index=False)
        add('UMAP coordinates', 'umap_features.csv', write_umap)

    # Tissue organisation: enrichment, gradients, proximity
    enrichment = getattr(pipeline, 'enrichment_results', None)
    if enrichment:
        def write_enrichment(path: Path) -> None:
            names = [f'C{c}' for c in enrichment['cluster_ids']]
            pd.DataFrame(enrichment['z_scores'], index=names, columns=names).to_csv(path)
        add('neighbourhood enrichment', 'neighborhood_enrichment_zscores.csv',
            write_enrichment)
    gradients = getattr(pipeline, 'spatial_gradients', None)
    if gradients:
        def write_gradients(path: Path) -> None:
            df = pd.DataFrame({'label_id': label_ids})
            for fi, name in enumerate(gradients['feature_names']):
                df[f'grad_mag_{name}'] = gradients['gradient_magnitude'][:, fi]
                df[f'grad_x_{name}'] = gradients['gradient_vectors'][:, fi, 0]
                df[f'grad_y_{name}'] = gradients['gradient_vectors'][:, fi, 1]
            df.to_csv(path, index=False)
        add('spatial gradients', 'spatial_gradients.csv', write_gradients)
    for struct_name, result in (proximity or {}).items():
        safe = struct_name.replace(' ', '_').lower()
        add(f'proximity {struct_name}', f'proximity_{safe}_stats.csv',
            lambda p, r=result: _proximity_stats(r, p))
    for name, table in (tables or {}).items():
        if table is not None:
            add(Path(name).stem.replace('_', ' '), name,
                lambda p, t=table: t.to_csv(p, index=False))

    # Models
    if flags.get('export_models', True):
        if getattr(pipeline, 'pca_model', None) is not None:
            add('PCA model', 'pca_model.pkl', lambda p: _pickle(pipeline.pca_model, p))
        if getattr(pipeline, 'umap_model', None) is not None:
            add('UMAP model', 'umap_model.pkl', lambda p: _pickle(pipeline.umap_model, p))
    if flags.get('export_autoencoder', True):
        if hasattr(pipeline, 'save_autoencoder'):
            # H v2: with its grid size, latent size and alignment (Frozen model)
            if getattr(pipeline, 'autoencoder_config', None) is not None:
                add('autoencoder', 'autoencoder_model.pt', pipeline.save_autoencoder)
        elif getattr(pipeline, 'autoencoder_model', None) is not None:
            def write_autoencoder(path: Path) -> None:
                import torch
                torch.save(pipeline.autoencoder_model.state_dict(), path)
            add('autoencoder', 'autoencoder_model.pth', write_autoencoder)

    # Volumes: label = value + 1 (clusters, hotspots), 1 / 2 (concordant /
    # discordant), k = Ak (archetype specialists, mixed cells 0; hotspots)
    labels = getattr(pipeline, 'labels', None)
    if labels is not None:
        spacing = getattr(pipeline, 'original_voxel_spacing', (1.0, 1.0, 1.0))
        columns = results.columns
        volumes: List[Tuple[str, str, object, int]] = []
        combined = 'cluster_combined' if 'cluster_combined' in columns else 'cluster'
        if combined in columns:
            volumes.append(('clusters (combined)', 'cluster_combined.tif',
                            results[combined].values, 1))
        if 'cluster_ae' in columns:
            volumes.append(('clusters (AE)', 'cluster_ae.tif', results['cluster_ae'].values, 1))
        if 'cluster_explicit' in columns:
            volumes.append(('clusters (explicit)', 'cluster_explicit.tif',
                            results['cluster_explicit'].values, 1))
        if 'concordant' in columns:
            volumes.append(('concordance', 'concordance.tif',
                            np.where(results['concordant'].values, 0, 1), 1))
        if 'hotspot' in columns:
            volumes.append(('hotspots', 'hotspot_labels.tif', results['hotspot'].values, 1))
        for col, name, label in (('archetype', 'archetype_specialists.tif',
                                  'archetype specialists'),
                                 ('archetype_hotspot', 'archetype_hotspots.tif',
                                  'archetype hotspots')):
            if col in columns:
                volumes.append((label, name, results[col].values, 0))
        for label, name, values, offset in volumes:
            add(f'volume: {label}', name,
                lambda p, v=values, o=offset: _write_tif(p, v, label_ids, labels, spacing, o))

    # Classifier (for the comparative analysis notebook)
    classifier = getattr(pipeline, 'conditional_autoencoder_model', None)
    if classifier is not None:
        def write_classifier(path: Path) -> None:
            import torch
            torch.save(classifier.state_dict(), path)
            report('Classifier', f'{len(pipeline.class_mapping)} classes -- {path.name}')
        add('classifier', 'classifier_model.pth', write_classifier)
        add('class mapping', 'class_mapping.pkl',
            lambda p: _pickle(pipeline.class_mapping, p))

    # The analysis: the complete pipeline state (Resume, notebook J)
    add('analysis', ANALYSIS_NAME,
        lambda p: pipeline.save_anndata(str(p), results_df=results))
    return items


class MorphologyExport:
    """What notebook H's export panel needs: :meth:`plan`, :meth:`write`,
    :meth:`settings` and the :attr:`options` (the export choices of
    MorphologyWidgets the export follows).

    Every argument but *controller* is a callable read at each use, so the
    panel follows a re-run of any step.

    Parameters
    ----------
    controller : MorphologyWidgets
        Holds the export checkboxes (``widgets['export_features']`` ...).
    results_dir, pipeline, results : callable
        The results folder, the pipeline, the notebook's ``results_df``
        (None before the clustering).
    proximity : callable, optional
        ``proximity_results`` of the anatomical proximity step, or None.
    tables : callable, optional
        Further tables ``{file name: DataFrame or None}``.
    """

    def __init__(self, controller, results_dir: Callable[[], Path],
                 pipeline: Callable[[], object],
                 results: Callable[[], Optional[pd.DataFrame]],
                 proximity: Optional[Callable[[], Optional[Mapping]]] = None,
                 tables: Optional[Callable[[], Mapping[str, Optional[pd.DataFrame]]]] = None
                 ) -> None:
        self.controller = controller
        self._results_dir, self._pipeline, self._results = results_dir, pipeline, results
        self._proximity = proximity or (lambda: None)
        self._tables = tables or (lambda: {})
        self.options = []
        for key, description in OPTIONS:
            box = controller.widgets[key]
            box.description = description
            box.indent = False
            box.layout.width = '420px'
            self.options.append(box)

    def flags(self) -> Dict[str, bool]:
        return {key: bool(self.controller.widgets[key].value) for key, _ in OPTIONS}

    def items(self) -> Dict[str, Tuple[str, Writer]]:
        return export_items(self._pipeline(), self._results(), self.flags(),
                            self._proximity(), self._tables())

    def plan(self, addition: str = '') -> Dict[str, Path]:
        """``{label: path}`` of every file the export writes, with *addition*."""
        import morphisto_io as mio

        folder = Path(self._results_dir())
        return {label: mio.with_addition(folder / name, addition)
                for label, (name, _) in self.items().items()}

    def write(self, paths: Mapping[str, Path]) -> None:
        """Write the files of *paths* (as :meth:`plan` named them)."""
        items = self.items()
        for label, path in paths.items():
            if label in items:
                items[label][1](Path(path))

    def settings(self) -> Dict:
        """What the run record keeps with the export."""
        results = self._results()
        return {**self.flags(),
                'cells': None if results is None else int(len(results)),
                'columns': None if results is None else int(results.shape[1])}
