"""
src/crop_split.py
Train/test split of the repair crops that stays fixed from run to run and never
lets the same tissue sit on both sides.

- **Persistent.**  Every crop's side is stored in ``crop_split.json`` next to the
  crops and kept from then on, so the test F1 of different training runs is
  measured on the same held-out crops.
- **Grouped.**  Crops showing the same tissue form one group, and a group is
  always on one side.  Two crops of a source show the same tissue when they
  share a nucleus (its label ID is in the crop name), share voxels (crops cut
  from one volume are identical where they overlap, so some pair of planes
  correlates at r ~ 1), or have matching max projections over a tenth of the
  field (the same nuclei seen in different Z ranges).
- **Training wins.**  A group with any crop in training is training: a held-out
  crop that turns out to overlap a training crop moves to training, so the test
  set never holds tissue a model was trained on.  New crops joining a held-out
  group are held out with it.
- **Stratified.**  A group of new crops is held out when that keeps its
  source's held-out share at or below the test fraction (sources are processed
  in commit order), so every source gets test crops as it grows -- small
  sources first train, about every fifth crop is held out at 20%.

Used by :func:`crop_training.prepare_repair_crops_for_training`.
"""

from __future__ import annotations

import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import numpy as np

SPLIT_FILE = 'crop_split.json'
SHARED_VOXELS_R = 0.99   # best plane-pair Pearson r: the same voxels in both crops
MIN_OVERLAP = 0.10       # shared fraction of the field of view, for ...
MIN_CORRELATION = 0.80   # ... Pearson r of the max projections on that part


def load_crop_split(crops_dir: Path) -> Dict[str, str]:
    """Saved sides ``{crop name: 'train' | 'test'}``; empty when none is saved."""
    path = Path(crops_dir) / SPLIT_FILE
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding='utf-8'))


def save_crop_split(crops_dir: Path, split: Dict[str, str]) -> None:
    (Path(crops_dir) / SPLIT_FILE).write_text(
        json.dumps(dict(sorted(split.items())), indent=2), encoding='utf-8')


def split_counts(names: Iterable[str], crops_dir: Path) -> Dict[str, int]:
    """Saved sides of *names*: ``{'train': n, 'test': n, 'new': n}`` -- new
    crops get their side at the next slice preparation."""
    saved = load_crop_split(crops_dir)
    counts = {'train': 0, 'test': 0, 'new': 0}
    for n in names:
        counts[saved.get(n, 'new')] += 1
    return counts


def nucleus_ids(name: str) -> Set[str]:
    """Label IDs in a repair crop name: ``repair_<date>_<time>_<id>[_<id>...]``."""
    return {t for t in name.split('_')[3:] if t.isdigit()}


def _row_correlations(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson r of every row of *a* with every row of *b* (flat rows)."""
    def standardize(m):
        m = m - m.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(m, axis=1, keepdims=True)
        return np.divide(m, norm, out=np.zeros_like(m), where=norm > 0)
    return standardize(a) @ standardize(b).T


def crop_overlap(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float]:
    """Shared field of view of two crops ``(Z, Y, X)`` (or 2D views) and how
    well it matches.

    Phase correlation of the max projections gives the shift modulo the crop
    size; every unwrapped candidate sharing at least 2% of the field is scored
    on its overlap, and the best is kept (a sliver of overlap can correlate by
    chance and must not outrank the true shift).

    Returns
    -------
    overlap : float
        Shared area as a fraction of the larger field.
    r_projection : float
        Pearson r of the two max projections on the shared area.
    r_planes : float
        Highest Pearson r of any plane of *a* with any plane of *b* on the
        shared area: ~1 when the crops share voxels.
    """
    from skimage.registration import phase_cross_correlation

    a, b = (np.asarray(v, np.float32).reshape((-1,) + v.shape[-2:]) for v in (a, b))
    shape = np.maximum(a.shape[1:], b.shape[1:])
    a, b = (np.pad(v, [(0, 0)] + [(0, s - n) for s, n in zip(shape, v.shape[1:])],
                   constant_values=float(v.min())) for v in (a, b))
    pa, pb = a.max(axis=0), b.max(axis=0)
    shift, _, _ = phase_cross_correlation(pa - pa.mean(), pb - pb.mean())
    h, w = shape
    min_area = max(64, 0.02 * h * w)
    best = (0.0, 0.0, 0.0)
    for dy in {int(shift[0]), int(shift[0]) - int(np.sign(shift[0])) * h}:
        for dx in {int(shift[1]), int(shift[1]) - int(np.sign(shift[1])) * w}:
            if abs(dy) >= h or abs(dx) >= w:
                continue
            # a[..., y, x] matches b[..., y - dy, x - dx]
            ya, xa = slice(max(0, dy), h + min(0, dy)), slice(max(0, dx), w + min(0, dx))
            yb, xb = slice(max(0, -dy), h + min(0, -dy)), slice(max(0, -dx), w + min(0, -dx))
            area = (ya.stop - ya.start) * (xa.stop - xa.start)
            if area < min_area:
                continue
            r_projection = float(_row_correlations(pa[None, ya, xa].reshape(1, -1),
                                                   pb[None, yb, xb].reshape(1, -1))[0, 0])
            r_planes = float(_row_correlations(a[:, ya, xa].reshape(len(a), -1),
                                               b[:, yb, xb].reshape(len(b), -1)).max())
            if max(r_planes, r_projection) > max(best[1:]):
                best = (area / (h * w), r_projection, r_planes)
    return best


def same_tissue(name_a: str, name_b: str, a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two crops of one source show the same tissue (module doc)."""
    if nucleus_ids(name_a) & nucleus_ids(name_b):
        return True
    overlap, r_projection, r_planes = crop_overlap(a, b)
    return r_planes >= SHARED_VOXELS_R or (overlap >= MIN_OVERLAP
                                           and r_projection >= MIN_CORRELATION)


def group_crops(names: Iterable[str], sources: Dict[str, str],
                crops_dir: Path) -> List[List[str]]:
    """Crops showing the same tissue (:func:`same_tissue`), as groups -- the
    connected components within each source -- with names sorted."""
    import tifffile

    names = sorted(names)
    parent = {n: n for n in names}

    def root(n: str) -> str:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    by_source: Dict[str, List[str]] = defaultdict(list)
    for n in names:
        by_source[sources.get(n, '')].append(n)
    for members in by_source.values():
        stacks = {n: tifffile.imread(Path(crops_dir) / f'{n}_img.tif') for n in members}
        for p, q in combinations(members, 2):
            if root(p) != root(q) and same_tissue(p, q, stacks[p], stacks[q]):
                parent[root(q)] = root(p)
    groups: Dict[str, List[str]] = defaultdict(list)
    for n in names:
        groups[root(n)].append(n)
    return sorted(groups.values(), key=lambda g: g[0])


def assign_crop_split(names: Iterable[str], sources: Dict[str, str], crops_dir: Path,
                      test_fraction: float = 0.2) -> Tuple[Dict[str, str], List[str]]:
    """Side of every crop in *names*; saved assignments are kept (see module doc).

    Parameters
    ----------
    names : iterable of str
        Crops taking part in training (excluded crops left out; their saved
        side is kept for when they return).
    sources : dict
        Source label of every crop (:func:`crop_training.crop_source`).
    crops_dir : Path
        Folder of the crops and of ``crop_split.json`` (updated in place).
    test_fraction : float
        Target held-out share per source, applied to new crops only.

    Returns
    -------
    split : dict
        ``{name: 'train' | 'test'}`` for *names*.
    notes : list of str
        What changed: crops moved to training, new crops and their sides.
    """
    saved = load_crop_split(crops_dir)
    names = sorted(set(names))
    split: Dict[str, str] = {}
    notes: List[str] = []
    new_groups: List[List[str]] = []
    for group in group_crops(names, sources, crops_dir):
        sides = {saved[n] for n in group if n in saved}
        if 'train' in sides:
            moved = [n for n in group if saved.get(n) == 'test']
            if moved:
                notes.append(f"moved to train (overlaps training crops): {', '.join(moved)}")
            split.update({n: 'train' for n in group})
        elif sides:
            split.update({n: 'test' for n in group})
        else:
            new_groups.append(group)

    count = defaultdict(lambda: [0, 0])          # source -> [held out, all]
    for n, side in split.items():
        count[sources.get(n, '')][0] += side == 'test'
        count[sources.get(n, '')][1] += 1
    for group in new_groups:                       # commit order (names are timestamped)
        c = count[sources.get(group[0], '')]
        side = ('test' if (c[0] + len(group)) / (c[1] + len(group)) <= test_fraction + 1e-9
                else 'train')
        c[0] += len(group) if side == 'test' else 0
        c[1] += len(group)
        split.update({n: side for n in group})
    if new_groups and 'test' not in split.values():
        split.update({n: 'test' for n in new_groups[-1]})   # never train without a test set
    if new_groups:
        new = [n for g in new_groups for n in g]
        held = [n for n in new if split[n] == 'test']
        notes.append(f"new crops: {len(new) - len(held)} train, {len(held)} test"
                     + (f" ({', '.join(held)})" if held else ''))

    save_crop_split(crops_dir, {**saved, **split})
    return split, notes
