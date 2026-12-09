"""Training pools: the nuclei classified by hand in one sample, kept to
train the classifier of the next.

F's export writes the pool of its sample (:func:`save_pool`): every nucleus
decided by hand -- training points, review decisions, the pieces of split
nuclei, blind-test calls; never predictions -- with its class and all its
features, the markers and radii they were measured with, and the spread of
each feature over the sample's nuclei.  A later sample's training takes the
pools picked in 'Set up training' (:class:`PoolPicker`) as well
(:func:`pooled_rows`): every feature mapped from its own sample's spread
onto the current one's -- median and interquartile range -- so differences
in staining and imaging between samples cancel.  The blind test set scores
the current sample only, with or without them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

POOL_SUFFIX = '_training_pool.json'   # next to F's <stem>_classification.csv
SPREAD_NUCLEI = 2000                   # nuclei sampled for a sample's feature spread
RADII = ('ring_radius_um', 'background_um', 'centroid_radius_um',
         'centroid_z_radius_um')
_CLASS_NAMES = {1: 'positive', 2: 'negative'}          # CLASS_POSITIVE, CLASS_NEGATIVE


def feature_spread(classifier: Any, names: Sequence[str],
                   n: int = SPREAD_NUCLEI) -> Tuple[np.ndarray, np.ndarray]:
    """Median and interquartile range of the features *names* over the
    nuclei of *classifier* (at most *n* of them, drawn alike every time)."""
    ids = np.array(sorted(classifier._all_labels))
    if len(ids) > n:
        ids = np.sort(np.random.default_rng(0).choice(ids, n, replace=False))
    values, _ = classifier.get_features_for_training(
        ids.tolist(), feature_mode='both', selected_features=list(names))
    q25, median, q75 = np.percentile(values, [25, 50, 75], axis=0)
    return median, q75 - q25


def _decisions(classifier: Any) -> Dict[int, int]:
    """The classes given by hand: annotations, then clear blind-test calls."""
    present = set(classifier._all_labels)
    decided = {lid: c for lid, c in classifier._annotations.items() if lid in present}
    for lid, call in getattr(classifier, '_test_calls', {}).items():
        if lid in present and lid not in decided and call in _CLASS_NAMES:
            decided[lid] = call
    return decided


def has_pool(classifier: Any) -> bool:
    """Whether :func:`save_pool` writes a pool for *classifier* now (a
    nucleus was decided by hand)."""
    return bool(_decisions(classifier))


def save_pool(classifier: Any, path: Union[str, Path],
              sample: Optional[str] = None) -> Optional[Path]:
    """Write the pool of *classifier*'s sample to *path* (JSON); None and
    nothing written when no nucleus was decided by hand.

    Parameters
    ----------
    classifier : InteractiveCellClassifier
    path : str or Path
        ``<stem>`` + :data:`POOL_SUFFIX` by convention.
    sample : str, optional
        Its name in later samples; the file name without the suffix by default.
    """
    path = Path(path)
    decided = _decisions(classifier)
    if not decided:
        return None
    ids = list(decided)
    values, names = classifier.get_features_for_training(ids, feature_mode='both')
    median, iqr = feature_spread(classifier, names)
    cfg = classifier.config
    pool = {
        'sample': sample or path.name.replace(POOL_SUFFIX, ''),
        'markers': list(classifier.marker_names),
        'radii': {r: getattr(cfg, r) for r in RADII},
        'features': list(names),
        'median': median.tolist(), 'iqr': iqr.tolist(),
        'label_ids': [int(i) for i in ids],
        'classes': [_CLASS_NAMES[decided[i]] for i in ids],
        'values': np.asarray(values, float).tolist(),
    }
    path.write_text(json.dumps(pool))
    return path


def load_pool(path: Union[str, Path]) -> Dict[str, Any]:
    """A pool :func:`save_pool` wrote, with its ``path``."""
    pool = json.loads(Path(path).read_text())
    pool['path'] = str(path)
    return pool


def check(pool: Dict[str, Any], classifier: Any, names: Sequence[str]) -> None:
    """Raise ValueError unless *pool* was measured like *classifier*'s
    sample: the same markers, radii and the features *names*."""
    problems = []
    if list(pool['markers']) != list(classifier.marker_names):
        problems.append(f"markers {pool['markers']}, now {classifier.marker_names}")
    for radius in RADII:
        then, now = pool['radii'].get(radius), getattr(classifier.config, radius)
        if (then is None) != (now is None) or (then is not None and
                                               not np.isclose(then, now)):
            problems.append(f'{radius} {then}, now {now}')
    missing = [n for n in names if n not in pool['features']]
    if missing:
        problems.append(f'no {missing}')
    if problems:
        raise ValueError(f"Training pool '{pool['sample']}' was measured otherwise: "
                         + '; '.join(problems) + '. Set the same, or leave it out.')


def pooled_rows(classifier: Any, pools: Sequence[Dict[str, Any]],
                names: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Features *names* (rows) and classes (1 positive, 0 negative) of the
    nuclei of *pools*, on the scale of *classifier*'s sample."""
    if not pools:
        return np.empty((0, len(names))), np.empty(0, int)
    for pool in pools:
        check(pool, classifier, names)
    median, iqr = feature_spread(classifier, names)
    rows, classes = [], []
    for pool in pools:
        columns = [pool['features'].index(n) for n in names]
        values = np.asarray(pool['values'], float)[:, columns]
        their_median = np.asarray(pool['median'], float)[columns]
        their_iqr = np.asarray(pool['iqr'], float)[columns]
        # a feature without spread in either sample is only shifted
        scale = np.where((their_iqr > 0) & (iqr > 0),
                         iqr / np.where(their_iqr > 0, their_iqr, 1.0), 1.0)
        rows.append((values - their_median) * scale + median)
        classes.append([1 if c == 'positive' else 0 for c in pool['classes']])
    return np.vstack(rows), np.concatenate(classes).astype(int)


def summary(pool: Dict[str, Any]) -> str:
    """'<sample>: n nuclei (p positive, q negative)'."""
    positive = pool['classes'].count('positive')
    return (f"{pool['sample']}: {len(pool['classes'])} nuclei ({positive} positive, "
            f"{len(pool['classes']) - positive} negative)")


def _ask_files() -> List[str]:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    paths = filedialog.askopenfilenames(
        title='Training pools of earlier samples',
        filetypes=[('Training pools', f'*{POOL_SUFFIX}'), ('All files', '*.*')])
    root.destroy()
    return list(paths)


class PoolPicker:
    """'Earlier samples' of the 'Set up training' panel: pools to train on
    as well (:attr:`pools`, handed to the classifier by
    ``apply_training_settings``)."""

    NONE = 'None: trained on the nuclei of this sample only.'

    def __init__(self):
        import ipywidgets as widgets

        self.pools: List[Dict[str, Any]] = []
        self._problems: List[str] = []
        self.add_button = widgets.Button(description='Add pools...',
                                         button_style='info',
                                         tooltip='Training pools (*' + POOL_SUFFIX +
                                                 ') written by the export of earlier '
                                                 'samples')
        self.clear_button = widgets.Button(description='Clear')
        self.listing = widgets.HTML()
        self.add_button.on_click(lambda _: self.add(_ask_files()))
        self.clear_button.on_click(lambda _: self.clear())
        self.widget = widgets.VBox([
            widgets.HTML('<h4>Earlier samples</h4>'),
            widgets.HBox([self.add_button, self.clear_button]), self.listing])
        self._show()

    def add(self, paths: Sequence[str]) -> None:
        """Load the pools at *paths*; a file that is none is said, not raised."""
        self._problems = []
        for path in paths:
            try:
                pool = load_pool(path)
            except (OSError, ValueError, KeyError) as error:
                self._problems.append(f'{Path(path).name}: {error}')
                continue
            self.pools = [p for p in self.pools if p['path'] != pool['path']] + [pool]
        self._show()

    def clear(self) -> None:
        self.pools, self._problems = [], []
        self._show()

    def _show(self) -> None:
        lines = [summary(p) for p in self.pools] or [self.NONE]
        lines += [f'<span style="color:#c62828">Not read: {p}</span>'
                  for p in self._problems]
        self.listing.value = '<br>'.join(lines)
