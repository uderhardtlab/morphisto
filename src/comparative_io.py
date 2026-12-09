"""
src/comparative_io.py
What notebook J (comparative analysis) reads and writes, and the cell
preparation its two classify steps share.

- **Classifier** -- :func:`load_classifier` rebuilds a saved checkpoint;
  :func:`checkpoint` holds weights, classes and the architecture as the model
  has it (read from the model, not assumed); :func:`save_classifier` writes
  the files of :func:`classifier_paths` and asks before replacing one
  (``morphisto_io.guarded_write``).
- **Label volumes** -- :func:`read_volume`, :func:`extract_masks` (one crop per
  cell), :func:`prepare_masks` (64^3, as in training), :func:`embed`.
- **Gallery settings** -- :func:`gallery_defaults`: J's own
  (``comparison_gallery_defaults.json``), else H's rotating gallery's -- the
  first that exists, never both mixed.
- **Export** -- :data:`PARTS` (what can be exported), :func:`missing`,
  :func:`export_paths` (the files, for ``morphisto_io.ExportPanel``),
  :func:`export` (writes exactly those), :func:`export_settings`.

The export reads the notebook's variables from a mapping (the notebook passes
``globals()``): ``pipeline``, ``results_df``, ``reference_classified``,
``comparison_data``, ``reference_results``, ``test_results``,
``gallery_gif``, ``summary_figures``, ``cluster_column``,
``classifier_info``.
"""

from __future__ import annotations

import json
import os
import pickle
import shutil
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

NOTEBOOK = 'J_comparative_analysis'
MASK_SIZE = 64                       # cells are resized to 64^3, as for training

Progress = Optional[Callable[[int, int], None]]

_SRC = Path(__file__).resolve().parent
GALLERY_DEFAULTS = _SRC / 'comparison_gallery_defaults.json'   # J's own ('Set as default')
G_GALLERY_DEFAULTS = _SRC / 'rotating_gallery_defaults.json'   # H's rotating gallery


# ----------------------------------------------------------------------------
# Classifier
# ----------------------------------------------------------------------------

CLASSIFIER_FILES = {
    # after training: complete checkpoint + the earlier weights-only files
    'trained': {'checkpoint': 'classifier_checkpoint.pt', 'weights': 'classifier_model.pth',
                'classes': 'class_mapping.pkl'},
    # after Expand reference
    'pooled': {'weights': 'classifier_model_pooled.pth', 'classes': 'class_mapping.pkl'},
    # Save the classifier
    'checkpoint': {'checkpoint': 'classifier_checkpoint.pt'},
}


def classifier_paths(out_dir, which: str = 'trained') -> Dict[str, Path]:
    """The classifier files *which* (:data:`CLASSIFIER_FILES`) in *out_dir*."""
    return {k: Path(out_dir) / v for k, v in CLASSIFIER_FILES[which].items()}


def checkpoint(model, class_mapping: Mapping, n_training_cells: Optional[int] = None,
               accuracy: Optional[float] = None) -> Dict:
    """Everything that rebuilds the classifier: the weights, the classes and
    the architecture the model was built with (``latent_dim``,
    ``embedding_dim``, ``input_size``, ``n_classes``, ``use_film``)."""
    n_classes = getattr(model, 'n_classes', None)
    return {
        'state_dict': model.state_dict(),
        'class_mapping': class_mapping,
        'latent_dim': int(model.latent_dim),
        'embedding_dim': int(model.embedding_dim),
        'input_size': int(model.input_size),
        'n_classes': int(n_classes) if n_classes is not None else len(class_mapping),
        'use_film': bool(getattr(model, 'use_film', True)),
        'n_training_cells': None if n_training_cells is None else int(n_training_cells),
        'accuracy': None if accuracy is None else float(accuracy),
    }


def load_classifier(path) -> Tuple[object, Dict, Dict]:
    """The classifier of a saved checkpoint: ``(model, class_mapping,
    checkpoint)``, the model in eval mode on the CPU."""
    import torch
    from conditional_autoencoder import ConditionalVoxel3DAutoencoder

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {path}')
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model = ConditionalVoxel3DAutoencoder(
        latent_dim=ckpt.get('latent_dim', 32),
        embedding_dim=ckpt.get('embedding_dim', 64),
        n_classes=ckpt.get('n_classes', len(ckpt['class_mapping'])),
        input_size=ckpt.get('input_size', 64),
        use_film=ckpt.get('use_film', True))
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model, ckpt['class_mapping'], ckpt


def write_classifier(paths: Mapping[str, object], model, class_mapping: Mapping,
                     n_training_cells: Optional[int] = None,
                     accuracy: Optional[float] = None) -> Dict[str, Path]:
    """Write the classifier files *paths* (keys ``checkpoint``, ``weights``,
    ``classes``; see :data:`CLASSIFIER_FILES`)."""
    import torch

    paths = {k: Path(str(p)) for k, p in paths.items()}
    for key, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if key == 'checkpoint':
            torch.save(checkpoint(model, class_mapping, n_training_cells, accuracy), path)
        elif key == 'weights':
            torch.save(model.state_dict(), path)
        elif key == 'classes':
            with open(path, 'wb') as f:
                pickle.dump(class_mapping, f)
        else:
            raise KeyError(f'unknown classifier file {key!r}')
    return paths


def save_classifier(paths: Mapping[str, object], ask, model, class_mapping: Mapping,
                    n_training_cells: Optional[int] = None, accuracy: Optional[float] = None,
                    suggestion: str = 'new') -> bool:
    """Write the classifier files *paths* -- at once when none exists, else
    after *ask* (``morphisto_io.AskName``) had the answer: with an addition
    to the names, or overwritten.  The files are listed and logged in the
    run record.  True when written now."""
    import morphisto_io as mio

    paths = {k: Path(str(p)) for k, p in paths.items()}

    def write(addition: str) -> None:
        final = {k: mio.with_addition(p, addition) for k, p in paths.items()}
        write_classifier(final, model, class_mapping, n_training_cells, accuracy)
        folder = next(iter(final.values())).parent
        mio.line('Classifier', f'saved {len(final)} file(s) -> {folder}')
        for p in final.values():
            print(f'{mio.INDENT}{p.name}  ({mio.size_text(p.stat().st_size)})')
        mio.record('export', files=mio.file_rows(final),
                   settings={'classifier': {'classes': [str(v) for v in class_mapping.values()],
                                            'n_training_cells': n_training_cells,
                                            'accuracy': accuracy}})

    return mio.guarded_write(list(paths.values()), write, ask, suggestion)


# ----------------------------------------------------------------------------
# Label volumes: one crop per cell, 64^3, embedded
# ----------------------------------------------------------------------------

def read_volume(path) -> np.ndarray:
    """A 3D label volume: ``.ims`` (its first channel), ``.npy`` or an image
    file (``.tif``)."""
    path = str(path)
    if path.endswith('.ims'):
        import h5py
        with h5py.File(path, 'r') as f:
            for ch in range(10):
                key = f'DataSet/ResolutionLevel 0/TimePoint 0/Channel {ch}/Data'
                if key in f:
                    return f[key][:]
        raise ValueError(f'No channel data in {Path(path).name}')
    if path.endswith('.npy'):
        return np.load(path)
    from skimage import io as skio
    return skio.imread(path)


def _report(progress: Progress, done: int, total: int) -> None:
    every = max(1, total // 100)
    if progress is not None and (done % every == 0 or done == total):
        progress(done, total)


def extract_masks(volume: np.ndarray, progress: Progress = None) -> List[Tuple[int, np.ndarray]]:
    """``[(label id, mask crop)]`` of every cell of *volume* (its bounding box,
    ``uint8``); *progress(done, total)* follows the labels."""
    from scipy import ndimage

    boxes = ndimage.find_objects(volume)
    total = len(boxes)
    masks = []
    for i, slices in enumerate(boxes):
        if slices is not None:
            crop = (volume[slices] == i + 1).astype(np.uint8)
            if crop.sum() > 0:
                masks.append((i + 1, crop))
        _report(progress, i + 1, total)
    return masks


def resize_mask(mask: np.ndarray, size: int = MASK_SIZE) -> np.ndarray:
    """*mask* zoomed to ``size^3`` (linear), scaled to a maximum of 1."""
    from scipy import ndimage

    zoom = [size / s for s in mask.shape]
    resized = ndimage.zoom(mask.astype(np.float32), zoom, order=1)
    out = np.zeros((size,) * 3, dtype=np.float32)
    slc = tuple(slice(0, min(s1, s2)) for s1, s2 in zip(resized.shape, out.shape))
    out[slc] = resized[slc]
    mx = out.max()
    if mx > 0:
        out /= mx
    return out


def prepare_masks(masks: Sequence[Tuple[int, np.ndarray]], size: int = MASK_SIZE,
                  progress: Progress = None) -> np.ndarray:
    """The crops of :func:`extract_masks` as one ``(n, size, size, size)``
    array (:func:`resize_mask`)."""
    total = len(masks)
    out = []
    for i, m in enumerate(masks):
        out.append(resize_mask(m[1], size))
        _report(progress, i + 1, total)
    return np.stack(out, axis=0)


def embed(model, prepared: np.ndarray, device: str, batch_size: int = 32) -> np.ndarray:
    """The classifier's encoding of every prepared mask (batches of
    *batch_size*, to limit the GPU memory)."""
    import torch

    model.eval()
    parts = []
    with torch.no_grad():
        for i in range(0, len(prepared), batch_size):
            batch = torch.FloatTensor(prepared[i:i + batch_size]).unsqueeze(1).to(device)
            parts.append(model.encode(batch).cpu().numpy())
    return np.concatenate(parts, axis=0)


# ----------------------------------------------------------------------------
# Gallery settings
# ----------------------------------------------------------------------------

def gallery_defaults(paths: Optional[Sequence] = None) -> Tuple[Dict, Optional[Path]]:
    """``(settings, file)`` of the first settings file that exists and reads:
    J's own (:data:`GALLERY_DEFAULTS`), else H's (:data:`G_GALLERY_DEFAULTS`)
    -- ``({}, None)`` when there is none."""
    for p in (paths or (GALLERY_DEFAULTS, G_GALLERY_DEFAULTS)):
        p = Path(p)
        if not p.is_file():
            continue
        try:
            return json.loads(p.read_text(encoding='utf-8')), p
        except (OSError, ValueError):
            continue
    return {}, None


def save_gallery_defaults(values: Mapping, path=GALLERY_DEFAULTS) -> Path:
    """Store the gallery's settings (*Set as default*; replaced by design)."""
    path = Path(path)
    path.write_text(json.dumps(dict(values), indent=2), encoding='utf-8')
    return path


def preview_path(name: str) -> Path:
    """A file of this kernel in the temporary folder: what a step renders
    before EXPORT writes it into the results folder."""
    folder = Path(tempfile.gettempdir()) / f'morphisto_I_preview_{os.getpid()}'
    folder.mkdir(parents=True, exist_ok=True)
    return folder / name


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------

def classification_table(label_ids: Sequence, class_mapping: Mapping,
                         classified: Mapping) -> pd.DataFrame:
    """One row per reference cell: ``label_id``, ``true_class`` (the labels
    the classifier was trained on -- only when it was trained here; blank
    for a cell without one, e.g. added by *Expand reference*),
    ``predicted_class``, ``confidence``, ``anomaly_score``, ``is_anomaly``.

    *classified*: the result of ``pipeline.classify_cells`` plus ``truth``
    (the training labels, -1 = none, or None).
    """
    pred = np.asarray(classified['predicted_classes']).astype(int)
    table = {'label_id': list(label_ids)}
    truth = classified.get('truth')
    if truth is not None and len(truth) == len(pred):
        table['true_class'] = [class_mapping[int(c)] if int(c) >= 0 else None for c in truth]
    table['predicted_class'] = [class_mapping[int(c)] for c in pred]
    table['confidence'] = classified['confidences']
    scores = classified.get('anomaly_scores')
    table['anomaly_score'] = scores if scores is not None else np.nan
    flags = classified.get('is_anomaly')
    table['is_anomaly'] = flags if flags is not None else False
    return pd.DataFrame(table)


def comparison_tables(class_mapping: Mapping, comparison: Mapping, reference: Mapping,
                      test: Mapping) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """``(summary, detailed)``: per class the counts, shares, change and
    Fisher p of reference and test; per cell its condition, class and
    confidence."""
    names = [class_mapping[i] for i in range(len(class_mapping))]
    summary = pd.DataFrame({
        'class': names,
        'reference_count': comparison['reference_dist'],
        'reference_pct': comparison['reference_pct'],
        'test_count': comparison['test_dist'],
        'test_pct': comparison['test_pct'],
        'change_pct': comparison['change_pct'],
        'fisher_p': [comparison['class_p_values'].get(n, None) for n in names],
    })
    frames = []
    for res in (reference, test):
        frames.append(pd.DataFrame({
            'condition': res['condition_name'],
            'cell_id': np.arange(len(res['predicted_classes'])),
            'predicted_class': [class_mapping[c] for c in res['predicted_classes']],
            'confidence': res['confidences'],
        }))
    return summary, pd.concat(frames, ignore_index=True)


def reference_h5ad(pipeline, results_df: pd.DataFrame, path) -> Path:
    """H's analysis with the classifier's class and confidence per cell, as
    ``.h5ad`` (``pipeline.save_anndata``)."""
    export_df = results_df.copy()
    if getattr(pipeline, 'predicted_classes', None) is not None:
        export_df['predicted_class'] = [pipeline.class_mapping[c]
                                        for c in pipeline.predicted_classes[:len(export_df)]]
        export_df['confidence'] = pipeline.class_confidences[:len(export_df)]
    pipeline.save_anndata(str(path), results_df=export_df)
    return Path(path)


# ----------------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------------

PARTS = {                            # what EXPORT can write: its tick boxes
    'classification': 'Classification of the reference cells',
    'h5ad': 'Reference with its classification (.h5ad)',
    'comparison': 'Comparison tables (summary, per cell)',
    'gallery': 'Rotating shape gallery (GIF)',
    'figures': 'Summary figures (PNG, 300 dpi)',
}

FILES = {
    'classification': 'classification_results.csv',
    'h5ad': 'reference_with_classification.h5ad',
    'summary': 'comparison_summary.csv',
    'detailed': 'comparison_detailed.csv',
    'gallery': 'comparison_shapes_rotating.gif',
}


def missing(part: str, ns: Mapping) -> Optional[str]:
    """Why *part* (:data:`PARTS`) cannot be exported yet, or None."""
    if part == 'classification':
        return (None if ns.get('reference_classified') is not None else
                'the reference is not classified yet (2. Train, or 3. Classify)')
    if part == 'h5ad':
        return (None if ns.get('pipeline') is not None and ns.get('results_df') is not None
                else 'no reference loaded (1. LOAD DATA)')
    if part == 'comparison':
        have = all(ns.get(k) is not None
                   for k in ('comparison_data', 'reference_results', 'test_results'))
        return None if have else 'no comparison yet (4. ANALYSIS, Comparison data)'
    if part == 'gallery':
        gif = ns.get('gallery_gif')
        return (None if gif and Path(str(gif)).is_file() else
                'no gallery rendered yet (4. ANALYSIS, 3D shape gallery: Render GIF)')
    if part == 'figures':
        return (None if ns.get('summary_figures') else
                'no summary figures yet (4. ANALYSIS, Summary plots)')
    raise KeyError(f'unknown export part {part!r}')


def export_paths(out_dir, ns: Mapping, parts: Sequence[str], addition: str = ''
                 ) -> Dict[str, Path]:
    """The files the export of *parts* writes into *out_dir* (*addition*
    before each extension, see ``morphisto_io.with_addition``).  Raises
    ``ValueError`` naming every chosen part that cannot be exported yet."""
    from morphisto_io import with_addition

    reasons = []
    for part in parts:
        why = missing(part, ns)
        if why:
            reasons.append(f'{PARTS[part]}: {why}')
    if reasons:
        raise ValueError('; '.join(reasons) + ' -- or untick it')
    names = {}
    for part in parts:
        if part == 'comparison':
            names['summary'] = FILES['summary']
            names['detailed'] = FILES['detailed']
        elif part == 'figures':
            for i, stem in enumerate(ns['summary_figures'], 1):
                names[f'figure {i}'] = f'{stem}.png'
        else:
            names[part] = FILES[part]
    out_dir = Path(out_dir)
    return {k: with_addition(out_dir / v, addition) for k, v in names.items()}


def export(paths: Mapping[str, object], ns: Mapping) -> None:
    """Write exactly the files *paths* (as :func:`export_paths` named them)."""
    figures = list((ns.get('summary_figures') or {}).values())
    tables = None
    for key, path in paths.items():
        path = Path(str(path))
        path.parent.mkdir(parents=True, exist_ok=True)
        if key == 'classification':
            pipeline = ns['pipeline']
            classification_table(pipeline.get_label_ids(), pipeline.class_mapping,
                                 ns['reference_classified']).to_csv(path, index=False)
        elif key == 'h5ad':
            reference_h5ad(ns['pipeline'], ns['results_df'], path)
        elif key in ('summary', 'detailed'):
            if tables is None:
                tables = comparison_tables(ns['pipeline'].class_mapping, ns['comparison_data'],
                                           ns['reference_results'], ns['test_results'])
            (tables[0] if key == 'summary' else tables[1]).to_csv(path, index=False)
        elif key == 'gallery':
            shutil.copyfile(str(ns['gallery_gif']), path)
        elif key.startswith('figure '):
            figures[int(key.split()[1]) - 1].savefig(
                path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
        else:
            raise KeyError(f'unknown export file {key!r}')


def export_settings(ns: Mapping) -> Dict:
    """What the export was made from, for the run record."""
    pipeline = ns.get('pipeline')
    mapping = getattr(pipeline, 'class_mapping', None) or {}
    reference = ns.get('reference_results') or {}
    test = ns.get('test_results') or {}
    comparison = ns.get('comparison_data') or {}
    p_value = comparison.get('chi2_p_value')
    return {
        'cluster_column': ns.get('cluster_column'),
        'classes': [str(v) for v in mapping.values()],
        'classifier': ns.get('classifier_info'),
        'reference_cells': len(reference.get('predicted_classes', [])),
        'test_cells': len(test.get('predicted_classes', [])),
        'chi2_p_value': None if p_value is None else float(p_value),
    }
