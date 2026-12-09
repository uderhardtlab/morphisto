"""Morphology as a continuum (notebook H v2).

When the shapes of a cell population form a continuum rather than types,
clusters cut it at arbitrary places.  This module keeps the continuum:

- **shape modes** -- the main axes of the shape embedding -- named by their
  correlation with interpretable descriptors and shown by cells along them;
- **tissue coordinates** of every cell: depth below the local tissue surface,
  distance to the nearest cell, neighbours within a radius;
- the **spatial correlation** of a shape value (variogram): over what
  distance cells resemble each other, and which share of the variance is
  structured in space at all;
- **archetypes** (Pareto task inference; Hart et al. 2015, Nat Methods 12:233;
  Adler et al. 2019, Cell Syst 8:43): a continuum bounded by a polytope whose
  corners are specialists for tasks.  The corners are fitted by archetypal
  analysis, the fit is tested against data shuffled axis by axis (t-ratio),
  and what is enriched near a corner suggests its task.

Cells of one image are not independent (neighbours share their
surroundings): p-values here screen, replication across animals decides.
"""

from __future__ import annotations

from math import factorial
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, linear_sum_assignment
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import mannwhitneyu, norm, spearmanr


def report(name: str, text: str) -> None:
    """One result line, aligned with the pipeline's lines."""
    print(f'{name:<11}: {text}')


# ======================================================================
# Tissue coordinates
# ======================================================================

IMAGE_COORDINATES = ('x_um', 'y_um', 'z_um', 'edge_gap_um', 'layer_tilt_deg')


def tissue_coordinates(centroids_um: np.ndarray, normals: np.ndarray, tops_um: np.ndarray,
                       radius_um: float = 100.0, density_radius_um: float = 30.0,
                       surface_quantile: float = 0.95, min_cells: int = 8,
                       radii_um: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Where every cell sits in its tissue layer.

    Parameters
    ----------
    centroids_um : ndarray
        (n, 3) cell centroids (z, y, x) in um.
    normals : ndarray
        (n, 3) each cell's "up", the local tissue normal
        (:func:`shape_descriptors.tissue_up`).
    tops_um : ndarray
        (n,) height of each cell's top above its centroid along its normal.
    radius_um : float
        Neighbourhood that defines the local surface.
    density_radius_um : float
        Radius for counting neighbours.
    surface_quantile : float
        The local tissue surface is this quantile of the heights of the cell
        tops within *radius_um* (the upper envelope of the layer).
    radii_um : ndarray, optional
        (n,) each cell's equivalent-sphere radius: adds the gap to the nearest
        cell.

    Returns
    -------
    DataFrame
        ``layer_depth_um`` (centroid below the local surface, along the
        normal), ``nn_distance_um`` (to the nearest centroid),
        ``n_neighbours_<r>um`` (centroids within *density_radius_um*) and,
        with *radii_um*, ``gap_to_neighbour_um`` (the nearest-centroid
        distance less both radii: crowding without the cells' own size;
        negative where non-spherical cells pack closer than their spheres
        would), one row per cell.
    """
    centroids = np.asarray(centroids_um, float)
    normals = np.asarray(normals, float)
    tops = np.asarray(tops_um, float)
    tree = cKDTree(centroids)
    k = min(min_cells, len(centroids))
    depth = np.empty(len(centroids))
    for i, c in enumerate(centroids):
        near = tree.query_ball_point(c, radius_um)
        if len(near) < k:
            near = tree.query(c, k=k)[1]
        near = np.atleast_1d(near)
        heights = (centroids[near] - c) @ normals[i] + tops[near]
        depth[i] = np.nanquantile(heights, surface_quantile) if np.isfinite(heights).any() else np.nan
    if len(centroids) > 1:
        distances, indices = tree.query(centroids, k=2)
        nearest, neighbour = distances[:, 1], indices[:, 1]
    else:
        nearest, neighbour = np.full(1, np.nan), np.zeros(1, int)
    counts = np.array([len(n) - 1 for n in tree.query_ball_point(centroids, density_radius_um)])
    table = pd.DataFrame({'layer_depth_um': depth, 'nn_distance_um': nearest,
                          f'n_neighbours_{density_radius_um:g}um': counts})
    if radii_um is not None:
        radii = np.asarray(radii_um, float)
        table['gap_to_neighbour_um'] = nearest - radii - radii[neighbour]
    return table


def image_coordinates(centroids_um: np.ndarray, normals: np.ndarray, cell_bounds: np.ndarray,
                      volume_shape: Optional[Sequence[int]],
                      spacing: Sequence[float]) -> pd.DataFrame:
    """Where every cell sits in the acquisition rather than in its layer.

    Parameters
    ----------
    centroids_um : ndarray
        (n, 3) cell centroids (z, y, x) in um in the image.
    normals : ndarray
        (n, 3) the local tissue normal at every cell.
    cell_bounds : ndarray
        (n, 6) first and last voxel of every cell (inclusive) along z, y and
        x: ``(z_first, z_last, y_first, y_last, x_first, x_last)``.
    volume_shape : sequence of int or None
        The imaged volume in voxels (z, y, x); None leaves the edge gap NaN.
    spacing : sequence of float
        Its voxel size (z, y, x) in um.

    Returns
    -------
    DataFrame
        ``IMAGE_COORDINATES``: the centroid (``x_um``, ``y_um``, ``z_um``);
        ``edge_gap_um``, the empty space between the cell and the nearest face
        of the volume (0: the cell is cut by the edge of the image); and
        ``layer_tilt_deg``, the angle of the layer normal from the optical (z)
        axis (0: the layer lies in the image plane).
    """
    centroids = np.asarray(centroids_um, float)
    bounds = np.asarray(cell_bounds, float)
    first, last = bounds[:, 0::2], bounds[:, 1::2]
    if volume_shape is None:
        edge_gap = np.full(len(centroids), np.nan)
    else:
        beyond = np.asarray(volume_shape, float) - 1 - last
        edge_gap = (np.minimum(first, beyond) * np.asarray(spacing, float)).min(axis=1)
    normals = np.asarray(normals, float)
    along_z = np.abs(normals[:, 0]) / np.linalg.norm(normals, axis=1)
    tilt = np.degrees(np.arccos(np.clip(along_z, 0.0, 1.0)))
    return pd.DataFrame({'x_um': centroids[:, 2], 'y_um': centroids[:, 1],
                         'z_um': centroids[:, 0], 'edge_gap_um': edge_gap,
                         'layer_tilt_deg': tilt})


# ======================================================================
# Shape modes
# ======================================================================

def mode_loadings(modes: np.ndarray, named: pd.DataFrame) -> pd.DataFrame:
    """Spearman r of every shape mode with every named descriptor: what a mode means."""
    modes = np.asarray(modes, float)
    rows = {}
    for k in range(modes.shape[1]):
        row = {}
        for column in named.columns:
            values = named[column].values.astype(float)
            ok = np.isfinite(values) & np.isfinite(modes[:, k])
            row[column] = spearmanr(modes[ok, k], values[ok])[0] if ok.sum() > 2 else np.nan
        rows[f'mode {k + 1}'] = row
    return pd.DataFrame(rows).T


def mode_representatives(modes: np.ndarray, mode: int, steps: int = 5,
                         spread: Tuple[float, float] = (0.05, 0.95)) -> np.ndarray:
    """Cells that walk along one mode: near its quantiles, ordinary in the others.

    Returns
    -------
    ndarray
        *steps* distinct cell indices, from low to high along *mode*.
    """
    modes = np.asarray(modes, float)
    sd = modes.std(axis=0)
    z = (modes - modes.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    others = np.delete(z, mode, axis=1)
    rest = 0.5 * (others ** 2).mean(axis=1) if others.shape[1] else np.zeros(len(z))
    picks = []
    for target in np.quantile(z[:, mode], np.linspace(spread[0], spread[1], steps)):
        cost = (z[:, mode] - target) ** 2 + rest
        cost[picks] = np.inf
        picks.append(int(np.argmin(cost)))
    return np.array(picks)


# ======================================================================
# Spatial correlation
# ======================================================================

def _exponential(h, nugget, sill, length):
    return nugget + (sill - nugget) * (1 - np.exp(-h / length))


def variogram(values: np.ndarray, positions_um: np.ndarray, max_distance_um: float = 300.0,
              n_bins: int = 15, n_permutations: int = 50, max_pairs: int = 2_000_000,
              seed: int = 0) -> Dict:
    """How far apart cells still resemble each other in *values*.

    The semivariance of the standardised values (half the mean squared
    difference of pairs) in distance bins: 1 = no more alike than random
    pairs.  A 95% envelope from shuffling the values over the cells shows
    what chance allows.  An exponential model with a nugget is fitted:
    ``gamma(h) = nugget + (sill - nugget) (1 - exp(-h / length))``.

    Returns
    -------
    dict
        ``distance_um`` (bin centres), ``gamma``, ``counts``, ``envelope``
        (low, high), ``length_um`` (correlation length), ``resolved``
        (whether that length lies within *max_distance_um*: if not, the values
        keep diverging over the whole range -- a gradient across the field,
        not a length), ``structured`` (share of the variance shared with
        the closest neighbours, 1 - nugget of the standardised values),
        ``nugget``, ``sill``.
    """
    values = np.asarray(values, float)
    positions = np.asarray(positions_um, float)
    ok = np.isfinite(values)
    values, positions = values[ok], positions[ok]
    values = (values - values.mean()) / values.std()
    rng = np.random.default_rng(seed)
    pairs = cKDTree(positions).query_pairs(max_distance_um, output_type='ndarray')
    if len(pairs) > max_pairs:
        pairs = pairs[rng.choice(len(pairs), max_pairs, replace=False)]
    distance = np.linalg.norm(positions[pairs[:, 0]] - positions[pairs[:, 1]], axis=1)
    edges = np.linspace(0, max_distance_um, n_bins + 1)
    which = np.clip(np.digitize(distance, edges) - 1, 0, n_bins - 1)
    counts = np.bincount(which, minlength=n_bins)

    def gamma(v):
        squared = 0.5 * (v[pairs[:, 0]] - v[pairs[:, 1]]) ** 2
        return np.bincount(which, squared, minlength=n_bins) / np.maximum(counts, 1)

    observed = gamma(values)
    shuffled = np.array([gamma(rng.permutation(values)) for _ in range(n_permutations)])
    envelope = (np.percentile(shuffled, 2.5, axis=0), np.percentile(shuffled, 97.5, axis=0))
    centres = (edges[:-1] + edges[1:]) / 2
    used = counts > 0
    try:
        (nugget, sill, length), _cov = curve_fit(
            _exponential, centres[used], observed[used],
            p0=[min(observed[used][0], 1.0), 1.0, max_distance_um / 5],
            bounds=([0.0, 0.0, 1e-3], [2.0, 3.0, 10 * max_distance_um]),
            sigma=1 / np.sqrt(counts[used]))
    except (RuntimeError, ValueError):
        nugget = sill = length = np.nan
    # The values are standardised (variance 1): what a cell does not share
    # with its closest neighbours is the nugget -- no sill needed, which a
    # gradient past the range would leave to extrapolation
    structured = float(np.clip(1.0 - nugget, 0, 1)) if np.isfinite(nugget) else np.nan
    return {'distance_um': centres, 'gamma': observed, 'counts': counts, 'envelope': envelope,
            'length_um': float(length), 'resolved': bool(np.isfinite(length)
                                                         and length <= max_distance_um),
            'structured': structured, 'max_distance_um': float(max_distance_um),
            'nugget': float(nugget), 'sill': float(sill)}


def correlation_summary(v: Dict, minimum_structured: float = 0.1) -> str:
    """The variogram in words: a correlation length, a gradient beyond the
    range looked at, or no spatial structure (below *minimum_structured* of
    the variance)."""
    if not np.isfinite(v['structured']) or v['structured'] < minimum_structured:
        return 'no spatial structure'
    if not v['resolved']:
        return f"a gradient beyond {v['max_distance_um']:g} um"
    return f"correlated over {v['length_um']:.0f} um"


# ======================================================================
# Archetypes
# ======================================================================

def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Each row of *v* projected onto the probability simplex (Duchi et al. 2008)."""
    n, k = v.shape
    u = -np.sort(-v, axis=1)
    cumulative = np.cumsum(u, axis=1) - 1
    positive = u - cumulative / np.arange(1, k + 1) > 0
    rho = k - np.argmax(positive[:, ::-1], axis=1)
    theta = cumulative[np.arange(n), rho - 1] / rho
    return np.maximum(v - theta[:, None], 0.0)


# The fits' projections give the values of _project_simplex to the last bit:
# where a fit stops depends on rounding, so other values would end it elsewhere


def _project_narrow(v: np.ndarray) -> np.ndarray:
    """:func:`_project_simplex` along the last axis of rows with few entries.

    The entries are put in order by a sorting network over the columns
    (minima and maxima: the same values a sort gives), and the threshold is
    accumulated column by column as the sorted cumulative sum is.
    """
    k = v.shape[-1]
    u = np.ascontiguousarray(np.moveaxis(v, -1, 0))
    low = np.empty_like(u[0])
    # Odd-even transposition: k rounds of neighbour comparisons sort any k
    for i in [i for r in range(k) for i in range(r % 2, k - 1, 2)]:
        np.minimum(u[i], u[i + 1], out=low)
        np.maximum(u[i], u[i + 1], out=u[i + 1])
        u[i] = low
    # Descending: the largest entry is the last row.  u - c / (j + 1) > 0
    # exactly when u > c / (j + 1)
    total = u[k - 1].copy()
    cumulative = total - 1
    positive = u[k - 1] > cumulative
    rho = positive.astype(np.int64)
    numerator = np.where(positive, cumulative, 0.0)
    for j in range(1, k):
        total += u[k - 1 - j]
        cumulative = total - 1
        positive = u[k - 1 - j] > cumulative / (j + 1)
        np.copyto(rho, j + 1, where=positive)
        np.copyto(numerator, cumulative, where=positive)
    # No entry passed (only where adding 1 is lost in rounding): all of them
    none = rho == 0
    if none.any():
        rho[none], numerator[none] = k, cumulative[none]
    return np.maximum(v - (numerator / rho)[..., None], 0.0)


def _project_sparse(v: np.ndarray, current: np.ndarray) -> np.ndarray:
    """:func:`_project_simplex` along the last axis of long rows that keep few
    entries, *current* the point of the simplex the step left from.

    For any set T of entries, ``(sum_T v - 1) / |T|`` lies below the
    threshold: with T the support of *current* it lies just below it, and
    only the entries above it, less a margin, can stay.  Only those are
    sorted.  An entry d below the threshold stays at least d / n below every
    later prefix mean of the sorted row, which the sort computes to within
    about n eps max|v|: the margin n^2 eps max|v| keeps every entry the sort
    could count.
    """
    shape = v.shape
    n = shape[-1]
    rows_v, rows_current = v.reshape(-1, n), current.reshape(-1, n)
    support = rows_current > 0
    count = np.count_nonzero(support, axis=1)
    bound = (np.add.reduce(rows_v, axis=1, where=support) - 1) / np.maximum(count, 1)
    if not count.all():
        bound = np.where(count > 0, bound, rows_v.max(axis=1) - 1)
    magnitude = np.maximum(rows_v.max(axis=1), -rows_v.min(axis=1))
    bound -= 1e-9 * (1 + np.abs(bound)) + n * n * 2.3e-16 * magnitude
    rows, cols = np.nonzero(rows_v > bound[:, None])
    kept = np.bincount(rows, minlength=len(rows_v))
    values = rows_v[rows, cols]
    # The candidates of every row in descending order, padded
    ordered = np.full((len(rows_v), int(kept.max())), np.inf)
    ordered[rows, np.arange(len(rows)) - np.repeat(np.cumsum(kept) - kept, kept)] = -values
    ordered.sort(axis=1)
    valid = np.arange(ordered.shape[1]) < kept[:, None]
    u = np.where(valid, -ordered, 0.0)
    cumulative = np.cumsum(u, axis=1) - 1
    positive = (u - cumulative / np.arange(1, u.shape[1] + 1) > 0) & valid
    rho = u.shape[1] - np.argmax(positive[:, ::-1], axis=1)
    theta = cumulative[np.arange(len(u)), rho - 1] / rho
    out = np.zeros_like(rows_v)
    out[rows, cols] = np.maximum(values - theta[rows], 0.0)
    # No candidate passed (only where adding 1 is lost in rounding): the sort
    # then takes the whole row
    none = ~positive.any(axis=1)
    if none.any():
        out[none] = _project_simplex(rows_v[none])
    return out.reshape(shape)


def _projected_gradient(value, gradient, x, step, iterations):
    """A few projected-gradient steps on the simplex rows of *x*, step by backtracking."""
    fx = value(x)
    for _ in range(iterations):
        g = gradient(x)
        while True:
            candidate = _project_simplex(x - step * g)
            change = candidate - x
            f_new = value(candidate)
            if f_new <= fx + np.sum(g * change) + np.sum(change ** 2) / (2 * step) + 1e-15:
                break
            step /= 2
            if step < 1e-30:
                return x, fx, step
        x, fx, step = candidate, f_new, step * 1.5
    return x, fx, step


def _furthest_sum(points: np.ndarray, m: int, seed: int) -> list:
    """Initial archetypes: cells far from each other (FurthestSum, Mørup & Hansen)."""
    start = int(np.random.default_rng(seed).integers(len(points)))
    chosen = [start]
    total = np.linalg.norm(points - points[start], axis=1)
    for _ in range(m - 1):
        candidates = total.copy()
        candidates[chosen] = -np.inf
        j = int(np.argmax(candidates))
        chosen.append(j)
        total += np.linalg.norm(points - points[j], axis=1)
    # The random start was arbitrary: replace it by the cell furthest from the rest
    total -= np.linalg.norm(points - points[start], axis=1)
    candidates = total.copy()
    candidates[chosen[1:]] = -np.inf
    return chosen[1:] + [int(np.argmax(candidates))]


def _take(a: np.ndarray, rows: Optional[np.ndarray]) -> np.ndarray:
    return a if rows is None else a[rows]


def _squares(r: np.ndarray) -> np.ndarray:
    """Per problem, the sum of squares (summed as np.sum sums one problem)."""
    return np.sum((r ** 2).reshape(len(r), -1), axis=1)


def _descend(w: np.ndarray, step: np.ndarray, residual, gradient, project,
             iterations: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """:func:`_projected_gradient` for a stack of problems side by side.

    Every problem keeps its own step and backtracking; a problem whose step
    vanishes ends its run, the others go on.  The loss is the sum of squares
    of ``residual(w, rows)`` (*rows*: the problems *w* belongs to, None for
    all); ``gradient(r, rows)`` takes the residual at the iterate, which is
    kept from the step that reached it.  *w* is updated in place.

    Returns
    -------
    w, loss, step
        Each (problems, ...).
    """
    n_problems = len(w)
    r = residual(w, None)
    f = _squares(r)
    ended = np.zeros(n_problems, bool)
    for _ in range(iterations):
        running = np.flatnonzero(~ended)
        if not len(running):
            break
        whole = len(running) == n_problems
        g = gradient(r if whole else r[running], None if whole else running)
        pending = np.arange(len(running))
        while len(pending):
            every = whole and len(pending) == n_problems
            rows = None if every else running[pending]
            g_rows = g if len(pending) == len(running) else g[pending]
            w_rows, step_rows = _take(w, rows), _take(step, rows)
            candidate = project(w_rows - step_rows[:, None, None] * g_rows, w_rows)
            change = candidate - w_rows
            r_new = residual(candidate, rows)
            f_new = _squares(r_new)
            ok = f_new <= (_take(f, rows) + np.sum((g_rows * change).reshape(len(change), -1),
                                                   axis=1)
                           + _squares(change) / (2 * step_rows) + 1e-15)
            if every:
                np.copyto(w, candidate, where=ok[:, None, None])
                np.copyto(r, r_new, where=ok[:, None, None])
                f = np.where(ok, f_new, f)
                step = np.where(ok, step_rows * 1.5, step_rows / 2)
                failed = np.flatnonzero(~ok)
            else:
                accepted, failed = rows[ok], rows[~ok]
                w[accepted], r[accepted], f[accepted] = candidate[ok], r_new[ok], f_new[ok]
                step[accepted] = step_rows[ok] * 1.5
                step[failed] = step_rows[~ok] / 2
            vanished = step[failed] < 1e-30
            ended[failed[vanished]] = True
            pending = pending[~ok][~vanished]
    return w, f, step


# Problems fitted side by side at most: about this many entries per array, so
# that each stays in cache (larger arrays made every operation 5-10x slower)
_BATCH_ENTRIES = 100_000


def _start_fits(originals: Sequence[np.ndarray], which: Sequence[int], m: int,
                seed: int) -> Dict[str, np.ndarray]:
    """The fits of the point sets *which* before their first alternation."""
    x = np.stack([originals[b] - originals[b].mean(axis=0) for b in which])
    c = np.zeros((len(which), m, x.shape[1]))
    for i, points in enumerate(x):
        c[i, np.arange(m), _furthest_sum(points, m, seed)] = 1.0
    ones = np.ones(len(which))
    return {'which': np.asarray(which), 'x': x,
            'xt': np.ascontiguousarray(x.transpose(0, 2, 1)), 'c': c,
            's': np.full((len(which), x.shape[1], m), 1.0 / m),
            'step_s': ones, 'step_c': ones.copy(), 'previous': np.full(len(which), np.nan),
            'iteration': np.zeros(len(which), int),
            'total': np.array([float(np.sum(points ** 2)) for points in x])}


def _alternate(fits: Dict[str, np.ndarray]) -> np.ndarray:
    """One alternation of every fit in *fits* (updated); returns the losses."""
    x, xt = fits['x'], fits['xt']
    z = fits['c'] @ x
    zt = np.ascontiguousarray(z.transpose(0, 2, 1))
    s, _f, fits['step_s'] = _descend(
        fits['s'], fits['step_s'],
        lambda w, rows: w @ _take(z, rows) - _take(x, rows),
        lambda r, rows: (2 * r) @ _take(zt, rows), lambda y, w: _project_narrow(y))
    st = np.ascontiguousarray(s.transpose(0, 2, 1))
    c, loss, fits['step_c'] = _descend(
        fits['c'], fits['step_c'],
        lambda w, rows: _take(s, rows) @ (w @ _take(x, rows)) - _take(x, rows),
        lambda r, rows: (2 * (_take(st, rows) @ r)) @ _take(xt, rows), _project_sparse)
    fits['s'], fits['c'] = s, c
    fits['iteration'] += 1
    return loss


def fit_archetypes_batch(point_sets: Sequence[np.ndarray], m: int, max_iter: int = 1000,
                         tol: float = 1e-9, seed: int = 0) -> list:
    """:func:`fit_archetypes` for many point sets of one shape at once.

    The sets are fitted side by side -- stacked arrays, one numpy call for
    all of them -- and each exactly as alone: its own steps, backtracking and
    stop.  A set that stops makes room for the next.

    Parameters
    ----------
    point_sets : sequence of ndarray
        (n, d) cells each, e.g. the cells and their shuffles.
    m, max_iter, tol, seed
        As :func:`fit_archetypes`, the same for every set.

    Returns
    -------
    list of dict
        :func:`fit_archetypes` of every set, in order.
    """
    originals = [np.asarray(points, float) for points in point_sets]
    if not originals:
        return []
    n, d = originals[0].shape
    size = max(1, _BATCH_ENTRIES // (n * max(m, d)))
    results = [None] * len(originals)
    waiting = list(range(len(originals)))
    fits = _start_fits(originals, waiting[:size], m, seed)
    waiting = waiting[size:]
    while len(fits['which']):
        loss = _alternate(fits)
        previous, iteration = fits['previous'], fits['iteration']
        settled = iteration > 1
        settled[settled] = (previous[settled] - loss[settled]
                            <= tol * np.maximum(previous[settled], 1e-30))
        done = settled | (iteration >= max_iter)
        for i in np.flatnonzero(done):
            b = fits['which'][i]
            results[b] = {'archetypes': fits['c'][i] @ originals[b],
                          'weights': fits['s'][i].copy(),
                          'explained': 1 - float(loss[i]) / float(fits['total'][i]),
                          'iterations': int(iteration[i])}
        fits['previous'] = loss
        if done.any():
            fits = {key: value[~done] for key, value in fits.items()}
            if waiting:
                fresh = _start_fits(originals, waiting[:int(done.sum())], m, seed)
                waiting = waiting[int(done.sum()):]
                fits = {key: np.concatenate([fits[key], fresh[key]]) for key in fits}
    return results


def fit_archetypes(points: np.ndarray, m: int, max_iter: int = 1000, tol: float = 1e-9,
                   seed: int = 0) -> Dict:
    """Archetypal analysis: *m* corners that the cells are convex mixtures of.

    Every archetype is a convex combination of cells (``archetypes = C X``)
    and every cell a convex combination of archetypes (``X ~ S archetypes``),
    fitted by alternating projected gradients (as PCHA, Mørup & Hansen 2012).
    Many point sets: :func:`fit_archetypes_batch`.

    Parameters
    ----------
    points : ndarray
        (n, d) cells.
    m : int
        Number of archetypes.
    max_iter : int
        Alternations at most.
    tol : float
        Stop once an alternation lowers the loss by no more than this share
        of it.
    seed : int
        Picks the cell FurthestSum starts from.

    Returns
    -------
    dict
        ``archetypes`` (m, d), ``weights`` S (n, m) -- each cell's mixture,
        rows summing to 1 --, ``explained`` (share of the variance the
        polytope reproduces), ``iterations``.
    """
    # Each alternation: 10 projected-gradient steps on S, then 10 on C; the
    # first alternation has nothing to compare its loss with
    return fit_archetypes_batch([points], m, max_iter=max_iter, tol=tol, seed=seed)[0]


def project_onto_archetypes(points: np.ndarray, archetypes: np.ndarray, max_iter: int = 10000,
                            tol: float = 1e-12) -> Dict:
    """Every cell as its nearest mixture of fixed archetypes.

    The weights minimise ``|w A - x|`` over the simplex -- the weight step of
    :func:`fit_archetypes` with the corners held -- by projected gradient.  A
    cell inside the polytope gets its barycentric coordinates; a cell outside
    goes to the nearest point of the polytope, and its distance from there is
    the residual: how far it lies beyond the shapes the corners span.  With
    the archetypes of a reference fit, every dataset is read against the same
    corners.

    Parameters
    ----------
    points : ndarray
        (n, d) cells; the first k columns are used, k the archetypes'
        dimensions (as in :func:`archetype_distances`).
    archetypes : ndarray
        (m, k) corners.
    max_iter : int
        Gradient steps at most.
    tol : float
        Stop once no weight moves by more than this in a step.

    Returns
    -------
    dict
        ``weights`` (n, m), rows on the simplex, and ``residual`` (n,); NaN for
        cells without coordinates.
    """
    z = np.asarray(archetypes, float)
    x = np.asarray(points, float)[:, :z.shape[1]]
    weights = np.full((len(x), len(z)), np.nan)
    residual = np.full(len(x), np.nan)
    rows = np.flatnonzero(np.isfinite(x).all(axis=1))
    if len(rows) == 0:
        return {'weights': weights, 'residual': residual}
    # Centred on the corners: the objective is the same (weights sum to 1),
    # the gradient keeps the weights' sum and its scale is the polytope's
    centre = z.mean(axis=0)
    zc, xc = z - centre, x[rows] - centre
    curvature = 2 * float(np.linalg.eigvalsh(zc @ zc.T).max())
    # Every step at 1 / curvature, which always descends: a step grown past
    # that would let the weights oscillate where the objective no longer
    # tells the steps apart
    step = 1.0 / curvature if curvature > 0 else 1.0
    w = np.full((len(rows), len(z)), 1.0 / len(z))
    for _ in range(max_iter):
        previous = w
        w, _f, _step = _projected_gradient(
            lambda v: float(np.sum((v @ zc - xc) ** 2)),
            lambda v: 2 * (v @ zc - xc) @ zc.T, w, step, 1)
        if np.abs(w - previous).max() <= tol:
            break
    weights[rows] = w
    residual[rows] = np.linalg.norm(w @ zc - xc, axis=1)
    return {'weights': weights, 'residual': residual}


def t_ratio(points: np.ndarray, archetypes: np.ndarray) -> float:
    """Volume of the archetype polytope over that of the cells' convex hull.

    Near 1, the cells fill a simplex; data without corners leave much of
    their hull outside any fitted simplex.  *points* and *archetypes* in the
    m - 1 dimensions of an m-archetype fit.
    """
    z = np.asarray(archetypes, float)
    simplex = abs(np.linalg.det(z[1:] - z[0])) / factorial(len(z) - 1)
    return float(simplex / ConvexHull(np.asarray(points, float)).volume)


def archetype_test(pcs: np.ndarray, m: int, n_shuffles: int = 100, seed: int = 0,
                   max_iter: int = 1000) -> Dict:
    """Fit *m* archetypes in the first m - 1 shape modes and test the fit.

    The t-ratio of the cells is compared with those of the same cells
    shuffled mode by mode, which keeps every mode's distribution and destroys
    any polytope (Hart et al. 2015).  The cells and the shuffles are fitted
    side by side (:func:`fit_archetypes_batch`).

    Parameters
    ----------
    pcs : ndarray
        (n, k) shape modes of the cells, k >= m - 1.
    m : int
        Number of archetypes.
    n_shuffles : int
        Shuffled copies of the cells.
    seed : int
        Seeds the shuffles and the fits.
    max_iter : int
        Alternations at most for every fit, the cells' and each shuffle's
        alike, so their t-ratios stay comparable when the cap ends the fits.

    Returns
    -------
    dict
        ``m``, ``fit``, ``t_ratio``, ``t_shuffled``, ``p`` (share of shuffles
        whose t-ratio reaches the cells', counting the cells), ``explained``.
    """
    x = np.asarray(pcs, float)[:, :m - 1]
    rng = np.random.default_rng(seed)
    shuffles = [np.column_stack([rng.permutation(column) for column in x.T])
                for _ in range(n_shuffles)]
    # The cells and every shuffle side by side, each fitted as alone
    fits = fit_archetypes_batch([x] + shuffles, m, max_iter=max_iter, seed=seed)
    fit = fits[0]
    observed = t_ratio(x, fit['archetypes'])
    t_shuffled = np.array([t_ratio(sample, f['archetypes'])
                           for sample, f in zip(shuffles, fits[1:])])
    p = (1 + np.sum(t_shuffled >= observed)) / (1 + n_shuffles)
    return {'m': m, 'fit': fit, 't_ratio': observed, 't_shuffled': t_shuffled,
            'p': float(p), 'explained': fit['explained']}


def archetype_scan(pcs: np.ndarray, m_values: Sequence[int] = (3, 4, 5, 6),
                   n_shuffles: int = 100, seed: int = 0,
                   max_iter: int = 1000) -> Tuple[pd.DataFrame, Dict[int, Dict]]:
    """:func:`archetype_test` for every number of archetypes in *m_values*,
    each fit capped at *max_iter* alternations.

    Returns
    -------
    scan : DataFrame
        ``m``, ``explained``, ``t_ratio``, ``t_shuffled_median``, ``p``.
    fits : dict
        m -> the test result (its ``fit`` holds archetypes and weights).
    """
    rows, fits = [], {}
    for m in m_values:
        result = archetype_test(pcs, m, n_shuffles, seed, max_iter)
        fits[m] = result
        rows.append({'m': m, 'explained': result['explained'], 't_ratio': result['t_ratio'],
                     't_shuffled_median': float(np.median(result['t_shuffled'])),
                     'p': result['p']})
        report('Archetypes', f"{m}: polytope explains {result['explained']:.0%} of modes "
                             f"1-{m - 1}; t-ratio {result['t_ratio']:.3f} vs shuffled "
                             f"{np.median(result['t_shuffled']):.3f}, p {result['p']:.3f}")
    return pd.DataFrame(rows), fits


def choose_archetypes(scan: pd.DataFrame, alpha: float = 0.05) -> Optional[int]:
    """The fewest archetypes whose polytope beats the shuffles (p <= *alpha*), or None."""
    significant = scan[scan['p'] <= alpha]
    return int(significant['m'].min()) if len(significant) else None


def archetype_distances(points: np.ndarray, fit: Dict) -> np.ndarray:
    """(n, m) distance of every cell to every archetype, in the fit's modes."""
    z = np.asarray(fit['archetypes'], float)
    return cdist(np.asarray(points, float)[:, :z.shape[1]], z)


def archetype_weight_columns(columns: Sequence[str]) -> list:
    """The ``archetype_<k>_weight`` columns among *columns*, in the order of k."""
    found = {}
    for column in columns:
        parts = str(column).split('_')
        if (len(parts) == 3 and parts[0] == 'archetype' and parts[1].isdigit()
                and parts[2] == 'weight'):
            found[int(parts[1])] = column
    return [found[k] for k in sorted(found)]


def specialist_thresholds(distances: np.ndarray, share: float = 0.1) -> np.ndarray:
    """Per archetype, the distance within which its *share* of nearest cells lie.

    Halfway between the last of them and the next cell, so that no cell sits
    on the boundary.  Taken from the cells of a reference fit, these fixed
    distances label the specialists of any dataset projected onto the same
    archetypes (:func:`archetype_specialists` with *thresholds*): the
    reference's own cells as by rank, another animal by how near its cells
    come to each corner, whatever their share.

    Returns
    -------
    ndarray
        (m,) distances; -inf where *share* leaves no cell, inf where it takes
        them all.
    """
    d = np.asarray(distances, float)
    d = np.sort(d[np.isfinite(d).all(axis=1)], axis=0)
    n_near = int(round(share * len(d)))
    if n_near == 0:
        return np.full(d.shape[1], -np.inf)
    if n_near >= len(d):
        return np.full(d.shape[1], np.inf)
    return (d[n_near - 1] + d[n_near]) / 2


def archetype_specialists(distances: np.ndarray, share: float = 0.1,
                          thresholds: Optional[Sequence[float]] = None) -> np.ndarray:
    """The cells nearest each archetype, labelled by it; the rest mixed.

    The *share* of cells nearest archetype k are its specialists (label k,
    counted from 1); a cell among the nearest of two archetypes goes to the
    nearer.  Every other cell is a mixture of the corners (0).  The cells
    between the corners are not split up: labelling each by its nearest
    archetype would cut the continuum into pseudo-clusters again.

    With *thresholds* -- a distance per archetype, the
    :func:`specialist_thresholds` of a reference fit -- the cells within the
    distance of archetype k are its specialists instead of a share: datasets
    projected onto the same archetypes are labelled alike, and each may hold
    more or fewer specialists than the reference.

    Returns
    -------
    ndarray
        (n,) int: 1..m specialists, 0 mixed, -1 for cells without distances.
    """
    d = np.asarray(distances, float)
    labels = np.full(len(d), -1, dtype=int)
    rows = np.flatnonzero(np.isfinite(d).all(axis=1))
    labels[rows] = 0
    if thresholds is not None:
        near = d[rows] <= np.asarray(thresholds, float)
    else:
        n_near = int(round(share * len(rows)))
        if n_near == 0:
            return labels
        near = np.zeros((len(rows), d.shape[1]), bool)
        for k in range(d.shape[1]):
            near[np.argsort(d[rows, k], kind='stable')[:n_near], k] = True
    chosen = near.any(axis=1)
    nearest = np.argmin(np.where(near, d[rows], np.inf), axis=1)
    labels[rows[chosen]] = nearest[chosen] + 1
    return labels


def archetype_reference(points: np.ndarray, archetypes: np.ndarray, share: float = 0.1) -> Dict:
    """Archetypes fitted on reference cells, frozen for reading other datasets.

    Parameters
    ----------
    points : ndarray
        (n, d) the reference cells in the shape modes of the fit.
    archetypes : ndarray
        (m, k) its corners, ``fit_archetypes(...)['archetypes']``.
    share : float
        Share of the reference cells nearest each archetype that are its
        specialists; their distances become the fixed thresholds.

    Returns
    -------
    dict
        ``archetypes``, ``thresholds`` (:func:`specialist_thresholds` of the
        reference cells), ``share``, ``residual_95`` (95th percentile of their
        projection residuals: a dataset with many cells beyond it holds
        shapes the corners do not span) and ``n_cells``.
    """
    z = np.asarray(archetypes, float)
    distances = archetype_distances(points, {'archetypes': z})
    residual = project_onto_archetypes(points, z)['residual']
    return {'archetypes': z, 'thresholds': specialist_thresholds(distances, share),
            'share': float(share), 'residual_95': float(np.nanpercentile(residual, 95)),
            'n_cells': int(np.isfinite(residual).sum())}


def number_archetypes(archetypes: np.ndarray, points: np.ndarray,
                      reference_weights: Optional[np.ndarray] = None
                      ) -> Tuple[np.ndarray, pd.DataFrame]:
    """The corners of a fit in a stable order: numbered after a reference's.

    A fit numbers its corners as it happens to find them, so a refit -- other
    weighting, other cells, another m -- can swap them.  With the weights the
    same cells have on a reference's corners (e.g. the cells placed in a saved
    shape space, :func:`project_onto_archetypes`), every corner takes the
    number of the reference corner whose weights its own follow most closely
    (correlation over the cells, matched one to one); corners left over come
    after the matched ones.  Without a reference the corners are ordered along
    the first mode, highest first (ties by the next mode).

    Parameters
    ----------
    archetypes : ndarray
        (m, k) corners of the fit.
    points : ndarray
        (n, d) the cells in the fit's modes (the first k columns are used).
    reference_weights : ndarray, optional
        (n, j) the same cells' weights on the reference's corners.

    Returns
    -------
    archetypes : ndarray
        (m, k) the corners renumbered: row i is archetype i + 1.
    numbering : DataFrame
        Per archetype: ``archetype`` (1..m), ``reference`` (the reference
        corner it follows, 1..j; 0 without), ``weight_r`` (that correlation).
    """
    z = np.asarray(archetypes, float)
    along_modes = list(np.lexsort([-z[:, c] for c in reversed(range(z.shape[1]))]))
    reference = np.zeros(len(z), int)
    r_matched = np.full(len(z), np.nan)
    if reference_weights is not None:
        own = project_onto_archetypes(points, z)['weights']
        other = np.asarray(reference_weights, float)
        rows = np.isfinite(own).all(axis=1) & np.isfinite(other).all(axis=1)
        r = np.corrcoef(own[rows].T, other[rows].T)[:len(z), len(z):]
        for i, j in zip(*linear_sum_assignment(-np.nan_to_num(r, nan=-1.0))):
            reference[i], r_matched[i] = j + 1, r[i, j]
    matched = sorted(np.flatnonzero(reference), key=lambda i: reference[i])
    order = matched + [i for i in along_modes if reference[i] == 0]
    numbering = pd.DataFrame({'archetype': np.arange(1, len(z) + 1),
                              'reference': reference[order], 'weight_r': r_matched[order]})
    report('Archetypes', 'numbered after the reference: ' + ', '.join(
        f'A{row.archetype} = its A{row.reference} (r {row.weight_r:.2f})' if row.reference
        else f'A{row.archetype} new' for row in numbering.itertuples())
        if reference_weights is not None else 'numbered along mode 1, highest first (no reference)')
    return z[order], numbering


def cell_archetypes(points: np.ndarray, reference: Dict) -> pd.DataFrame:
    """Every cell read against the archetypes of a reference.

    Its mixture of the corners (:func:`project_onto_archetypes`), its
    distance to each, its projection residual and its specialist label by
    the reference's fixed distances (:func:`archetype_specialists`): the
    reference's own cells as fitted, any other dataset in the same terms.

    Parameters
    ----------
    points : ndarray
        (n, d) cells in the reference's shape modes.
    reference : dict
        :func:`archetype_reference`.

    Returns
    -------
    DataFrame
        ``archetype_<k>_weight`` and ``archetype_<k>_distance`` for k = 1..m,
        ``archetype_residual``, ``archetype`` (1..m specialists, 0 mixed, -1
        without coordinates); one row per cell.
    """
    z = np.asarray(reference['archetypes'], float)
    projection = project_onto_archetypes(points, z)
    distances = archetype_distances(points, {'archetypes': z})
    labels = archetype_specialists(distances, thresholds=reference['thresholds'])
    table = {}
    for k in range(len(z)):
        table[f'archetype_{k + 1}_weight'] = projection['weights'][:, k]
        table[f'archetype_{k + 1}_distance'] = distances[:, k]
    table['archetype_residual'] = projection['residual']
    table['archetype'] = labels
    n = max(int(np.sum(labels >= 0)), 1)
    counts = [int(np.sum(labels == k)) for k in range(1, len(z) + 1)]
    report('Specialists', ', '.join(f'A{k} {c} ({c / n:.0%})' for k, c in enumerate(counts, 1))
           + f", {int(np.sum(labels == 0))} mixed -- within the reference's distance of a "
             f"corner (its nearest {reference['share']:.0%})")
    residual = projection['residual'][np.isfinite(projection['residual'])]
    if len(residual):
        report('Residual', f"median {np.median(residual):.3g}; "
                           f"{np.mean(residual > reference['residual_95']):.0%} of the cells "
                           f"lie further outside the polytope than 95% of the reference's "
                           f"({reference['residual_95']:.3g})")
    return pd.DataFrame(table)


def weight_hotspots(values: np.ndarray, positions_um: np.ndarray, k: int = 15,
                    alpha: float = 0.05) -> Dict:
    """Where each archetype's weight gathers in the tissue: Getis-Ord Gi*.

    Per column, the weights of every cell and its *k* nearest neighbours are
    summed and compared with what as many cells drawn at random would hold
    (Ord & Getis 1995); the z-scores are tested two-sided, and the false
    discovery rate is controlled over the cells of each column
    (:func:`benjamini_hochberg`).  A gradient shows as a hot end and a cold
    end -- read the maps with the correlation length.

    Parameters
    ----------
    values : ndarray
        (n, m) per-cell values (archetype weights), or (n,).
    positions_um : ndarray
        (n, d) cell positions in um.
    k : int
        Neighbours per cell.
    alpha : float
        False discovery rate.

    Returns
    -------
    dict
        ``z``, ``q`` (n, m); ``hot``, ``cold`` (n,): the column (from 1) whose
        weight the cell's neighbourhood holds significantly more (less) of --
        the strongest if several --, 0 for none.  Cells without a value or a
        position get NaN and 0 and are no one's neighbours.
    """
    x = np.asarray(values, float)
    x = x[:, None] if x.ndim == 1 else x
    positions = np.asarray(positions_um, float)
    valid = np.flatnonzero(np.isfinite(x).all(axis=1) & np.isfinite(positions).all(axis=1))
    z = np.full(x.shape, np.nan)
    q = np.full(x.shape, np.nan)
    hot = np.zeros(len(x), dtype=int)
    cold = np.zeros(len(x), dtype=int)
    n = len(valid)
    if n < 3:
        return {'z': z, 'q': q, 'hot': hot, 'cold': cold}
    v = x[valid]
    w = min(k, n - 1) + 1                                    # the cell and its neighbours
    _d, neighbours = cKDTree(positions[valid]).query(positions[valid], k=w)
    mean = v.mean(axis=0)
    spread = np.sqrt(np.maximum((v ** 2).mean(axis=0) - mean ** 2, 0.0))
    scale = spread * np.sqrt((n * w - w ** 2) / (n - 1))
    gi = np.divide(v[neighbours].sum(axis=1) - mean * w, scale,
                   out=np.zeros_like(v), where=scale > 0)
    qv = np.column_stack([benjamini_hochberg(column) for column in 2 * norm.sf(np.abs(gi)).T])
    for out, sign in ((hot, 1.0), (cold, -1.0)):
        strength = np.where((qv <= alpha) & (sign * gi > 0), sign * gi, -np.inf)
        out[valid] = np.where(np.isfinite(strength.max(axis=1)), strength.argmax(axis=1) + 1, 0)
    z[valid], q[valid] = gi, qv
    return {'z': z, 'q': q, 'hot': hot, 'cold': cold}


def benjamini_hochberg(p: Sequence[float]) -> np.ndarray:
    """False-discovery-rate q-values of p-values (Benjamini & Hochberg 1995)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(p)
    out[order] = np.minimum(q, 1.0)
    return out


def archetype_enrichment(distances: np.ndarray, features: pd.DataFrame,
                         closest: float = 0.1, min_cells: int = 5,
                         describe: Sequence[str] = (),
                         tiles: Optional[np.ndarray] = None) -> pd.DataFrame:
    """What sets the cells nearest each archetype apart (ParTI's enrichment).

    For every archetype the *closest* share of cells is compared with the
    rest, feature by feature (Mann-Whitney), with the effect as the
    difference of medians over the feature's interquartile range and the
    Spearman r of the feature with the distance to the archetype (negative:
    rising towards it).

    Parameters
    ----------
    distances : ndarray
        (n, m) distance of every cell to every archetype.
    features : DataFrame
        Per-cell values to compare.
    closest : float
        Share of cells counted as near an archetype.
    describe : sequence of str
        Features that build the shape space (form, curvature, SPHARM): they
        differ near a shape archetype by construction, so they describe the
        corner (role ``describes``) and are kept out of the tested family --
        q-values are computed per role.
    tiles : ndarray, optional
        A spatial tile per cell (``shape_function.spatial_blocks``).  Near and
        other cells are then also compared within every tile holding at least
        two of each, and the tiles combined by a sign test: a link that holds
        within tiles is not just two regional trends meeting (``tile_effect``:
        median within-tile difference in IQR; ``tile_p``; ``q_tile``).

    Returns
    -------
    DataFrame
        ``archetype`` (1-based), ``feature``, ``role``, ``median_near``,
        ``median_rest``, ``effect``, ``spearman_distance``, ``p``, ``q`` and,
        with *tiles*, ``tiles``, ``tile_effect``, ``tile_p``, ``q_tile``;
        sorted by role and q.
    """
    from scipy.stats import binomtest

    n, m = distances.shape
    describe = set(describe)
    groups = [np.flatnonzero(tiles == t) for t in np.unique(tiles)] if tiles is not None else []
    rows = []
    for a in range(m):
        near = np.zeros(n, bool)
        near[np.argsort(distances[:, a])[:max(min_cells, int(round(closest * n)))]] = True
        for feature in features.columns:
            values = features[feature].values.astype(float)
            ok = np.isfinite(values)
            x, y = values[near & ok], values[~near & ok]
            if len(x) < 3 or len(y) < 3 or np.ptp(values[ok]) == 0:
                continue
            iqr = np.subtract(*np.percentile(values[ok], [75, 25]))
            row = {'archetype': a + 1, 'feature': feature,
                   'role': 'describes' if feature in describe else 'tests',
                   'median_near': float(np.median(x)), 'median_rest': float(np.median(y)),
                   'effect': float((np.median(x) - np.median(y)) / iqr) if iqr > 0 else np.nan,
                   'spearman_distance': float(spearmanr(distances[ok, a], values[ok])[0]),
                   'p': float(mannwhitneyu(x, y, alternative='two-sided').pvalue)}
            if tiles is not None:
                differences = []
                for members in groups:
                    usable = members[ok[members]]
                    inside, outside = values[usable[near[usable]]], values[usable[~near[usable]]]
                    if len(inside) >= 2 and len(outside) >= 2:
                        differences.append(np.median(inside) - np.median(outside))
                differences = np.array(differences)
                up, down = int(np.sum(differences > 0)), int(np.sum(differences < 0))
                row.update({'tiles': len(differences),
                            'tile_effect': float(np.median(differences) / iqr)
                            if len(differences) and iqr > 0 else np.nan,
                            'tile_p': float(binomtest(up, up + down, 0.5).pvalue)
                            if up + down else np.nan})
            rows.append(row)
    table = pd.DataFrame(rows)
    if len(table):
        for role in table['role'].unique():
            mine = table['role'] == role
            table.loc[mine, 'q'] = benjamini_hochberg(table.loc[mine, 'p'].values)
            if tiles is not None:
                tested = mine & table['tile_p'].notna()
                table.loc[tested, 'q_tile'] = benjamini_hochberg(table.loc[tested, 'tile_p'].values)
        table = table.sort_values(['role', 'q'], ascending=[False, True]).reset_index(drop=True)
    return table
