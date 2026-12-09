"""Protrusion dots, step 2: the user's decisions, the classifier, and what
each cell gets.

The user decides candidates (:mod:`dot_candidates`) one by one -- dot or not
-- in G's Dots box; :class:`DotLabels` keeps them in a CSV next to G's
exports, saved with every decision and found again by position when the
candidates are found again.  Decisions marked *blind* never train: they
score the classifier (:func:`blind_score`).  A random forest learns from
the rest (and from training pools of earlier samples, their features mapped
onto this sample's spread as F's pools are).  Per cell, the called dots give
:func:`cell_measures` -- their number, how many lie towards the joint space
(more than :data:`CAVITY_UM` closer to it than the cell's nucleus) and how
far they reach towards it -- the joint space as F's tissue-mask record
defines it (:func:`joint_depth`).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import ndimage

log = logging.getLogger(__name__)

LABELS_SUFFIX = '_dot_labels.csv'
POOL_SUFFIX = '_dot_pool.json'
MIN_PER_CLASS = 5
CAVITY_UM = 1.0
_COLUMNS = ['z', 'y', 'x', 'label', 'blind', 'channel']
Key = Tuple[int, int, int]


class DotLabels:
    """The user's decisions: candidate position -> 'dot' / 'not', and
    whether it belongs to the blind test set.

    Parameters
    ----------
    path : Path, optional
        The CSV the decisions are saved to on every change.
    channel : str
        The channel the candidates were found in; decisions of other
        channels in the file are kept but not used.
    """

    def __init__(self, path: Optional[Union[str, Path]] = None, channel: str = ''):
        self.path = Path(path) if path is not None else None
        self.channel = channel
        self._labels: Dict[Key, Tuple[str, bool]] = {}
        self._other = pd.DataFrame(columns=_COLUMNS)

    @classmethod
    def load(cls, path: Union[str, Path], channel: str) -> 'DotLabels':
        """The decisions saved in *path* (none when there is no file)."""
        labels = cls(path, channel)
        if labels.path.is_file():
            table = pd.read_csv(labels.path)
            mine = table['channel'].fillna('').astype(str) == channel
            labels._other = table[~mine].reset_index(drop=True)
            for row in table[mine].itertuples():
                labels._labels[(int(row.z), int(row.y), int(row.x))] = (
                    str(row.label), bool(row.blind))
        return labels

    def set(self, key: Key, label: str, blind: bool = False) -> None:
        if label not in ('dot', 'not'):
            raise ValueError(f"A decision is 'dot' or 'not', not {label!r}")
        self._labels[tuple(int(v) for v in key)] = (label, bool(blind))
        self.save()

    def clear(self, key: Key) -> None:
        self._labels.pop(tuple(int(v) for v in key), None)
        self.save()

    def get(self, key: Key) -> Optional[str]:
        entry = self._labels.get(tuple(int(v) for v in key))
        return entry[0] if entry else None

    def is_blind(self, key: Key) -> bool:
        entry = self._labels.get(tuple(int(v) for v in key))
        return bool(entry and entry[1])

    def __len__(self) -> int:
        return len(self._labels)

    def table(self) -> pd.DataFrame:
        rows = [{'z': k[0], 'y': k[1], 'x': k[2], 'label': v[0], 'blind': v[1],
                 'channel': self.channel} for k, v in sorted(self._labels.items())]
        return pd.DataFrame(rows, columns=_COLUMNS)

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        table = self.table()
        if len(self._other):
            table = pd.concat([table, self._other[_COLUMNS]], ignore_index=True)
        table.to_csv(self.path, index=False)

    def attach(self, candidates: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, int]:
        """Each candidate's decision ('' none) and blind flag, and how many
        decisions match no candidate (other settings, another channel)."""
        keys = [tuple(k) for k in candidates[['z', 'y', 'x']].to_numpy(int)]
        found = np.array([self._labels.get(k, ('', False))[0] for k in keys], object)
        blind = np.array([self._labels.get(k, ('', False))[1] for k in keys], bool)
        unmatched = len(set(self._labels) - set(keys))
        if unmatched:
            log.warning('%d dot decisions match no candidate (other channel or settings?)',
                        unmatched)
        return found, blind, unmatched


def training_rows(labels: np.ndarray, blind: np.ndarray) -> np.ndarray:
    """Decided and not blind."""
    labels = np.asarray(labels, object)
    return np.isin(labels, ['dot', 'not']) & ~np.asarray(blind, bool)


def _matrix(features: pd.DataFrame) -> np.ndarray:
    return np.nan_to_num(features.to_numpy(float), nan=-1.0, posinf=-1.0, neginf=-1.0)


def train(features: pd.DataFrame, labels: np.ndarray,
          extra: Optional[Tuple[pd.DataFrame, np.ndarray]] = None):
    """A random forest on decided candidates ('dot' / 'not'), with *extra*
    rows (training pools) when given.

    Raises
    ------
    ValueError
        Fewer than :data:`MIN_PER_CLASS` dots or not-dots.
    """
    from sklearn.ensemble import RandomForestClassifier

    labels = np.asarray(labels, object)
    if extra is not None and len(extra[0]):
        features = pd.concat([features, extra[0][features.columns]], ignore_index=True)
        labels = np.concatenate([labels, np.asarray(extra[1], object)])
    n_dot, n_not = int((labels == 'dot').sum()), int((labels == 'not').sum())
    if n_dot < MIN_PER_CLASS or n_not < MIN_PER_CLASS:
        raise ValueError(f'Decide at least {MIN_PER_CLASS} dots and {MIN_PER_CLASS} '
                         f'not-dots to train (have {n_dot} dots, {n_not} not)')
    model = RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                   class_weight='balanced', random_state=0, n_jobs=-1)
    model.fit(_matrix(features), labels == 'dot')
    model.feature_names_ = list(features.columns)
    return model


def predict(model, features: pd.DataFrame) -> np.ndarray:
    """The probability of 'dot' per row."""
    columns = getattr(model, 'feature_names_', list(features.columns))
    proba = model.predict_proba(_matrix(features[columns]))
    return proba[:, list(model.classes_).index(True)]


def blind_score(truth: np.ndarray, called: np.ndarray) -> Dict[str, float]:
    """Precision, recall and F1 of the calls on the blind test set."""
    truth, called = np.asarray(truth, bool), np.asarray(called, bool)
    tp = int((truth & called).sum())
    precision = tp / max(int(called.sum()), 1)
    recall = tp / max(int(truth.sum()), 1)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'precision': precision, 'recall': recall, 'f1': f1,
            'n_dots': int(truth.sum()), 'n_not': int((~truth).sum())}


def most_uncertain(probability: np.ndarray, labelled: np.ndarray, n: int = 20) -> np.ndarray:
    """The undecided candidates whose probability is nearest 0.5."""
    open_rows = np.flatnonzero(~np.asarray(labelled, bool))
    order = np.argsort(np.abs(np.asarray(probability)[open_rows] - 0.5), kind='stable')
    return open_rows[order[:n]]


# -- the joint space and the measures per cell ----------------------------------------

@dataclass
class JointDepth:
    """Distance (um) to the joint space on :mod:`surface_rows`' grid (XY
    coarsened by *factor*)."""

    distance: np.ndarray
    factor: int

    def at(self, z, y, x) -> np.ndarray:
        """The distance at voxel positions of the stack."""
        z = np.clip(np.round(np.asarray(z, float)).astype(int), 0, self.distance.shape[0] - 1)
        y = np.clip((np.asarray(y, float) // self.factor).astype(int), 0,
                    self.distance.shape[1] - 1)
        x = np.clip((np.asarray(x, float) // self.factor).astype(int), 0,
                    self.distance.shape[2] - 1)
        return self.distance[z, y, x]


def find_joint_record(classification_csv: Optional[Union[str, Path]],
                      e_dir: Optional[Union[str, Path]]) -> Optional[Path]:
    """F's tissue-mask record: next to the classification (F's own), else the
    newest in F's folder (G's exported classification has none)."""
    from tissue_mask import RECORD_SUFFIX, find_record

    record = find_record(classification_csv) if classification_csv else None
    if record is not None:
        return record
    if e_dir is None or not Path(e_dir).is_dir():
        return None
    found = sorted(Path(e_dir).glob(f'*{RECORD_SUFFIX}'), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


def joint_depth(record: Dict[str, Any], nuclei: np.ndarray,
                spacing: Sequence[float]) -> JointDepth:
    """The joint space of F's tissue-mask *record* (its file and channel
    expression, threshold, top, blur, surface)."""
    from channel_expression import load_specs, parse_channel_specs
    from interactive_classifier import load_volume
    from surface_rows import joint_distance

    specs = parse_channel_specs(record['channels'])
    signal = next(iter(load_specs(specs, lambda ch: load_volume(record['file'], ch))
                       .values()))
    if signal.shape != nuclei.shape:
        raise ValueError(f'Tissue signal {signal.shape} and nuclei {nuclei.shape} differ')
    distance, factor = joint_distance(signal, nuclei, spacing, float(record['threshold']),
                                      record.get('top', 'first'),
                                      float(record.get('blur', 3.0)),
                                      float(record.get('surface', 20.0)))
    return JointDepth(distance, factor)


def nucleus_centres(nuclei: np.ndarray, ids: Sequence[int]) -> pd.DataFrame:
    """Voxel centroids (``z, y, x``) of the nuclei *ids* (index the id)."""
    ids = [int(i) for i in ids]
    centres = ndimage.center_of_mass(np.ones(nuclei.shape, np.uint8), nuclei, ids)
    return pd.DataFrame(np.asarray(centres, float).reshape(-1, 3), columns=['z', 'y', 'x'],
                        index=ids)


def cell_measures(dots: pd.DataFrame, cell_ids: Sequence[int], centres: pd.DataFrame,
                  channel: str, depth: Optional[JointDepth] = None) -> pd.DataFrame:
    """Per cell of *cell_ids* (every one, 0 dots included): the number of
    its dots, how many lie towards the joint space, their share, and how far
    on average they reach towards it beyond the nucleus (um).

    Parameters
    ----------
    dots : pd.DataFrame
        The called dots: ``cell, z, y, x``.
    cell_ids : sequence of int
        The cells.
    centres : pd.DataFrame
        Nucleus centres in voxels (``z, y, x``) by id (a cell has the id of
        its nucleus).
    channel : str
        Column prefix.
    depth : JointDepth, optional
        The joint space; without it the cavity columns are NaN.
    """
    ids = pd.Index([int(i) for i in cell_ids], name='label_id')
    dots = dots[dots['cell'].isin(ids)]
    counts = dots.groupby('cell').size().reindex(ids, fill_value=0)
    out = pd.DataFrame({f'{channel}_dots_n': counts.to_numpy(int)}, index=ids)
    cavity_n = pd.Series(np.nan, index=ids)
    advance = pd.Series(np.nan, index=ids)
    if depth is not None:
        here = depth.at(dots['z'], dots['y'], dots['x'])
        known = dots['cell'].isin(centres.index).to_numpy()
        centre = centres.reindex(dots['cell']).to_numpy(float)
        nucleus = np.full(len(dots), np.nan)
        nucleus[known] = depth.at(*centre[known].T)
        reach = pd.Series(nucleus - here, index=dots.index)
        by_cell = pd.DataFrame({'cell': dots['cell'], 'reach': reach,
                                'cavity': reach > CAVITY_UM})
        cavity_n = by_cell.groupby('cell')['cavity'].sum().reindex(ids, fill_value=0)
        cavity_n[~ids.isin(centres.index)] = np.nan
        advance = by_cell.groupby('cell')['reach'].mean().reindex(ids)
    out[f'{channel}_dots_cavity_n'] = cavity_n.to_numpy(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        frac = out[f'{channel}_dots_cavity_n'] / out[f'{channel}_dots_n'].replace(0, np.nan)
    out[f'{channel}_dots_cavity_frac'] = frac
    out[f'{channel}_dots_advance_um'] = advance.to_numpy(float)
    return out.reset_index()


# -- training pools ---------------------------------------------------------------------

def feature_spread(features: pd.DataFrame) -> Dict[str, Tuple[float, float]]:
    """Median and interquartile range of every feature."""
    spread = {}
    for name in features.columns:
        values = features[name].to_numpy(float)
        values = values[np.isfinite(values)]
        if not len(values):
            spread[name] = (0.0, 1.0)
            continue
        q1, median, q3 = np.percentile(values, [25, 50, 75])
        spread[name] = (float(median), float(q3 - q1))
    return spread


def export_paths(out_dir: Union[str, Path], prefix: str) -> Dict[str, Path]:
    """The files of the dots' export (``dot_panel.DotPanel.export``) in
    *out_dir*: ``<prefix>_dots.csv`` (every candidate), ``<prefix>_cell_dots.csv``
    (per cell; notebook I finds it by that ending) and the training pool
    ``<prefix>_dot_pool.json`` -- under ``dots``, ``cell_dots``, ``pool``."""
    out_dir = Path(out_dir)
    return {'dots': out_dir / f'{prefix}_dots.csv',
            'cell_dots': out_dir / f'{prefix}_cell_dots.csv',
            'pool': out_dir / f'{prefix}{POOL_SUFFIX}'}


def save_pool(path: Union[str, Path], features: pd.DataFrame, labels: np.ndarray,
              spread: Dict[str, Tuple[float, float]], channel: str, sample: str,
              blind: Optional[np.ndarray] = None) -> Path:
    """The decided candidates of a sample with their features and the
    sample's feature spread, for the training of later samples; *blind*
    marks the blind-test decisions (never trained on, here or later)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {'version': 1, 'sample': sample, 'channel': channel,
            'features': list(features.columns),
            'rows': np.where(np.isfinite(features.to_numpy(float)),
                             features.to_numpy(float), None).tolist(),
            'labels': [str(v) for v in labels],
            'blind': [bool(v) for v in (blind if blind is not None
                                        else np.zeros(len(labels), bool))],
            'spread': {k: list(v) for k, v in spread.items()}}
    path.write_text(json.dumps(data))
    return path


def load_pool(path: Union[str, Path]) -> Dict[str, Any]:
    return json.loads(Path(path).read_text())


def pooled_rows(pools: Sequence[Dict[str, Any]], spread: Dict[str, Tuple[float, float]]
                ) -> Tuple[pd.DataFrame, np.ndarray]:
    """The pools' rows, each feature mapped from its pool's spread onto
    *spread* (median and IQR), and their decisions."""
    frames: List[pd.DataFrame] = []
    labels: List[str] = []
    for pool in pools:
        keep = ~np.asarray(pool.get('blind', [False] * len(pool['labels'])), bool)
        rows = pd.DataFrame(pool['rows'], columns=pool['features'], dtype=float)[keep]
        for name in rows.columns:
            if name in spread and name in pool['spread']:
                m0, iqr0 = pool['spread'][name]
                m1, iqr1 = spread[name]
                if iqr0 > 0:
                    rows[name] = (rows[name] - m0) / iqr0 * iqr1 + m1
        frames.append(rows.reset_index(drop=True))
        labels += [label for label, k in zip(pool['labels'], keep) if k]
    if not frames:
        return pd.DataFrame(), np.array([], object)
    return pd.concat(frames, ignore_index=True), np.array(labels, object)
