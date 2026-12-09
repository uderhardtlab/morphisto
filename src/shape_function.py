"""Shape -> function prediction for notebook H v2.

Cells next to each other share their surroundings, so their shapes and their
markers are alike because of where they sit.  Cross-validation with random
folds puts such neighbours on both sides of a split and rewards a model that
recognises places; here every fold is made of whole spatial tiles.  Each
prediction is set against what size and depth alone predict: a shape signal is
one that size and position do not already carry.
"""

from __future__ import annotations

from typing import List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import balanced_accuracy_score, r2_score

Fold = Tuple[np.ndarray, np.ndarray]


def spatial_blocks(positions_um: np.ndarray, block_um: float) -> np.ndarray:
    """Tile of every cell: squares of *block_um* in XY (the tissue is thin in Z).

    Parameters
    ----------
    positions_um : ndarray
        (n, 3) cell centroids (x, y, z) in um.
    block_um : float
        Edge of the tiles in um -- larger than the range over which
        neighbouring cells resemble each other.

    Returns
    -------
    ndarray
        (n,) integer tile ids.
    """
    xy = np.asarray(positions_um, float)[:, :2]
    _tiles, ids = np.unique(np.floor(xy / block_um).astype(np.int64), axis=0,
                            return_inverse=True)
    return ids.ravel()


def blocked_folds(groups: np.ndarray, n_splits: int = 5, seed: int = 0) -> List[Fold]:
    """Cross-validation folds of whole groups (tiles), about equal in cells.

    Groups are dealt, largest first (ties in random order), to the fold with
    the fewest cells so far.

    Returns
    -------
    list of (train, test)
        Index arrays; every cell is tested exactly once.
    """
    groups = np.asarray(groups)
    labels, counts = np.unique(groups, return_counts=True)
    if len(labels) < n_splits:
        raise ValueError(f'{len(labels)} tiles for {n_splits} folds -- use smaller tiles')
    order = np.random.default_rng(seed).permutation(len(labels))
    order = order[np.argsort(-counts[order], kind='stable')]
    load, fold_of = np.zeros(n_splits), np.empty(len(labels), int)
    for g in order:
        k = int(np.argmin(load))
        fold_of[g] = k
        load[k] += counts[g]
    fold = fold_of[np.searchsorted(labels, groups)]
    return [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(n_splits)]


def random_folds(n: int, n_splits: int = 5, seed: int = 0) -> List[Fold]:
    """Ordinary random folds -- the leaky reference."""
    fold = np.random.default_rng(seed).permutation(n) % n_splits
    return [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(n_splits)]


def _is_classes(target: np.ndarray) -> bool:
    """Classes (gates, clusters) rather than a level: not float, or few values."""
    target = np.asarray(target)
    return target.dtype.kind != 'f' or len(np.unique(target)) <= 10


def _filled(features: np.ndarray) -> np.ndarray:
    x = np.asarray(features, float)
    if x.ndim == 1:
        x = x[:, None]
    missing = ~np.isfinite(x)
    if missing.any():
        median = np.nanmedian(np.where(missing, np.nan, x), axis=0)
        x = np.where(missing, np.where(np.isfinite(median), median, 0.0), x)
    return x


def cross_validated_score(features: np.ndarray, target: np.ndarray, folds: List[Fold],
                          n_estimators: int = 200, seed: int = 0) -> float:
    """Out-of-fold score of a random forest predicting *target* from *features*.

    Balanced accuracy for classes (chance 1 / number of classes), R^2 of the
    pooled out-of-fold predictions for a level (chance 0).  Missing feature
    values take the column median.
    """
    x, y = _filled(features), np.asarray(target)
    classes = _is_classes(y)
    predicted = np.empty(len(y), dtype=y.dtype if classes else float)
    for train, test in folds:
        if classes:
            model = RandomForestClassifier(n_estimators=n_estimators, max_depth=12,
                                           min_samples_leaf=5, class_weight='balanced',
                                           n_jobs=-1, random_state=seed)
        else:
            model = RandomForestRegressor(n_estimators=n_estimators, max_depth=12,
                                          min_samples_leaf=5, n_jobs=-1, random_state=seed)
        model.fit(x[train], y[train])
        predicted[test] = model.predict(x[test])
    return float(balanced_accuracy_score(y, predicted) if classes else r2_score(y, predicted))


def prediction_table(targets: Mapping[str, np.ndarray], feature_sets: Mapping[str, np.ndarray],
                     positions_um: np.ndarray, block_um: float = 100.0, n_splits: int = 5,
                     n_estimators: int = 200, with_random_folds: bool = False,
                     seed: int = 0) -> pd.DataFrame:
    """Every target predicted from every feature set, in spatial-block folds.

    Parameters
    ----------
    targets : mapping
        Name -> per-cell values: classes (gates, clusters) or a level
        (intensity, uptake); cells with a missing value are left out.
    feature_sets : mapping
        Name -> (cells, features), e.g. ``'size + depth'``, ``'shape'``,
        ``'shape + size + depth'``.
    positions_um : ndarray
        (cells, 3) centroids in um, for the tiles.
    block_um : float
        Tile edge in um.
    with_random_folds : bool
        Also score with random folds (``score_random_folds``): how much a
        leaky split would have flattered the model.

    Returns
    -------
    DataFrame
        One row per target and feature set: ``metric`` (balanced accuracy
        or R2), ``score``, ``chance``, cells and tiles used.
    """
    tiles = spatial_blocks(positions_um, block_um)
    rows = []
    for target_name, values in targets.items():
        values = np.asarray(values)
        known = (pd.notna(values) if values.dtype.kind in 'OUS'
                 else np.isfinite(values.astype(float)))
        y = values[known]
        classes = _is_classes(y)
        folds = blocked_folds(tiles[known], n_splits, seed)
        leaky = random_folds(int(known.sum()), n_splits, seed) if with_random_folds else None
        for set_name, features in feature_sets.items():
            x = _filled(features)[known]
            row = {'target': target_name, 'features': set_name,
                   'metric': 'balanced accuracy' if classes else 'R2',
                   'score': cross_validated_score(x, y, folds, n_estimators, seed),
                   'chance': 1.0 / len(np.unique(y)) if classes else 0.0,
                   'n_cells': int(known.sum()), 'n_tiles': len(np.unique(tiles[known]))}
            if leaky is not None:
                row['score_random_folds'] = cross_validated_score(x, y, leaky, n_estimators, seed)
            rows.append(row)
    return pd.DataFrame(rows)


def added_value(table: pd.DataFrame, full: str, baseline: str) -> pd.DataFrame:
    """What the *full* feature set adds over the *baseline* set, target by target.

    With *baseline* = position and size, ``added`` is what shape (and
    polarity) predict of a target beyond where the cell sits and how large it
    is -- the question whether shape relates to function at a given place.

    Returns
    -------
    DataFrame
        ``target``, ``metric``, ``baseline``, ``full``, ``added`` (full -
        baseline score, in the target's metric).
    """
    scores = table.pivot(index='target', columns='features', values='score')
    metric = table.groupby('target')['metric'].first()
    out = pd.DataFrame({'metric': metric, 'baseline': scores[baseline], 'full': scores[full]})
    out['added'] = out['full'] - out['baseline']
    order = list(dict.fromkeys(table['target']))
    return out.reindex(order).rename_axis('target').reset_index()


def plot_prediction_table(table: pd.DataFrame, title: Optional[str] = None):
    """Scores per target and feature set, chance marked; one panel per metric."""
    import matplotlib.pyplot as plt
    from plot_style import CATEGORICAL_COLORS, finalize_plot, get_subplots

    metrics = list(dict.fromkeys(table['metric']))
    per_panel = max(table[table['metric'] == m]['target'].nunique() for m in metrics)
    fig, axes = get_subplots(1, len(metrics), figsize=(6.5 * len(metrics), 1.2 + 0.8 * per_panel))
    axes = np.atleast_1d(axes)
    sets = list(dict.fromkeys(table['features']))
    for ax, metric in zip(axes, metrics):
        part = table[table['metric'] == metric]
        names = list(dict.fromkeys(part['target']))
        height = 0.8 / len(sets)
        for k, set_name in enumerate(sets):
            rows = part[part['features'] == set_name].set_index('target').reindex(names)
            ax.barh(np.arange(len(names)) + k * height, rows['score'], height=height,
                    color=CATEGORICAL_COLORS[k % len(CATEGORICAL_COLORS)], label=set_name)
        for i, name in enumerate(names):
            chance = part.loc[part['target'] == name, 'chance'].iloc[0]
            ax.plot([chance, chance], [i - 0.1, i + 0.8], color='#888888', ls='--', lw=1)
        ax.set_yticks(np.arange(len(names)) + 0.4 - height / 2)
        ax.set_yticklabels(names)
        ax.set_xlabel(f'{metric} (spatial-block CV; dashed: chance)')
        ax.legend(fontsize=8, loc='lower right')
    if title:
        fig.suptitle(title)
    finalize_plot(fig)
    plt.tight_layout()
    return fig
