"""How unusual every cell's shape is for where it sits (notebook H v2).

Neighbouring lining macrophages share their surroundings, and their shapes
follow the tissue (gradients across the field, correlation over tens of um).
So a cell is read against its neighbours rather than the whole population:
the median embedding of its k nearest neighbours -- the cell itself left out
-- predicts its shape, and the residual is measured as a Mahalanobis distance
under the residuals' robust covariance (minimum covariance determinant: the
odd cells do not widen it), made normal (Wilson-Hilferty) and standardised
over the cells.  0 is a cell as typical of its place as most, 3 one as far
out as three standard deviations.

Where such anomalies gather -- Getis-Ord Gi* of the score, each cell capped
at the threshold so that one extreme cell cannot make a hotspot
(:func:`morphology_continuum.weight_hotspots`) -- several cells nearby
changed shape together: a candidate local event, such as the lining
reshaping around a microlesion.  An anomaly among ordinary neighbours is a
candidate segmentation error (a merge, a fragment, a cell cut by the edge of
the image) or a cell that differs on its own: its nucleus and the image tell
them apart.  The quality-control table puts the score beside two signs of a
shape the models do not describe: the autoencoder's reconstruction error and
the SPHARM misfit.

The neighbourhoods set the scale of what stands out.  On synthetic fields
like NA13 (20 modes, 30% of the variance shared over ~50 um), with 30
neighbours predicting and a Gi* window of 6: a cell odd by 6 SD or more is
found (95-100%); one or two such cells together read as isolated; a group of
4 is found as a site in 95% of fields, of 6 or more in all.  A patch of
cells changed alike that is wider than about half the predicting
neighbourhood predicts its own interior: only its border stands out.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.covariance import MinCovDet

from morphology_continuum import report, weight_hotspots

# The four poses of a canonical grid (shape_descriptors.axis_flips): itself
# and its half turns, given as the pairs of grid axes each turn reverses
_POSES = ((), (0, 1), (0, 2), (1, 2))


def neighbour_median(values: np.ndarray, positions_um: np.ndarray, k: int = 30) -> np.ndarray:
    """What the neighbours of every cell look like: the median of each column
    over its *k* nearest cells, the cell itself left out.

    Parameters
    ----------
    values : ndarray
        (n,) or (n, d) per-cell values, e.g. the shape embedding.
    positions_um : ndarray
        (n, 3) cell positions in um.
    k : int
        Neighbours per cell (all other cells when there are fewer).

    Returns
    -------
    ndarray
        Of the shape of *values*; NaN for cells without a value or a
        position, which are no one's neighbours either.
    """
    x = np.asarray(values, float)
    flat = x.ndim == 1
    x = x[:, None] if flat else x
    positions = np.asarray(positions_um, float)
    out = np.full(x.shape, np.nan)
    valid = np.flatnonzero(np.isfinite(x).all(axis=1) & np.isfinite(positions).all(axis=1))
    if len(valid) >= 2:
        w = min(k, len(valid) - 1)
        _d, near = cKDTree(positions[valid]).query(positions[valid], k=w + 1)
        # A cell is among its own nearest, though not always first -- another
        # cell may sit on the same spot: drop it wherever it is
        own = near == np.arange(len(valid))[:, None]
        near = np.take_along_axis(near, np.argsort(own, axis=1, kind='stable'), axis=1)[:, :w]
        out[valid] = np.median(x[valid][near], axis=1)
    return out[:, 0] if flat else out


def robust_z(values: np.ndarray) -> np.ndarray:
    """*values* centred on their median and scaled by their MAD (x 1.4826,
    the standard deviation of a normal sample), so that outliers set neither
    the centre nor the scale.  NaN stays NaN; constant values give 0."""
    v = np.asarray(values, float)
    out = np.full(v.shape, np.nan)
    ok = np.isfinite(v)
    if ok.any():
        median = np.median(v[ok])
        scale = 1.4826 * np.median(np.abs(v[ok] - median))
        out[ok] = (v[ok] - median) / scale if scale > 0 else 0.0
    return out


def robust_mahalanobis(residuals: np.ndarray, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Mahalanobis distance of every row under the rows' robust covariance,
    and the distance standardised.

    The covariance is the minimum covariance determinant estimate, reweighted
    (Rousseeuw & Van Driessen 1999; ``sklearn.covariance.MinCovDet``): it is
    fitted to the most concentrated half of the rows, so odd rows do not
    widen it and hide themselves.  For Gaussian rows the squared distance
    follows chi-square with p degrees of freedom, and ``(d^2 / p)^(1/3)`` is
    close to normal (Wilson & Hilferty 1931); that cube root, centred and
    scaled by its median and MAD (:func:`robust_z`), is the score.

    Parameters
    ----------
    residuals : ndarray
        (n, p) rows, e.g. every cell less what its neighbours predict.
    seed : int
        Random state of the covariance search.

    Returns
    -------
    distance, z : ndarray
        (n,) each; NaN for rows holding a NaN (or all, with too few rows
        for a covariance).
    """
    r = np.asarray(residuals, float)
    r = r[:, None] if r.ndim == 1 else r
    distance = np.full(len(r), np.nan)
    z = np.full(len(r), np.nan)
    rows = np.flatnonzero(np.isfinite(r).all(axis=1))
    p = r.shape[1]
    if len(rows) <= p + 1:
        return distance, z
    squared = MinCovDet(random_state=seed).fit(r[rows]).mahalanobis(r[rows])
    distance[rows] = np.sqrt(squared)
    z[rows] = robust_z(np.cbrt(squared / p))
    return distance, z


def context_anomaly(embedding: np.ndarray, positions_um: np.ndarray, k: int = 30,
                    seed: int = 0) -> pd.DataFrame:
    """How unusual every cell's shape is for where it sits.

    The cell's embedding less the median embedding of its *k* nearest
    neighbours (:func:`neighbour_median`), as a robust Mahalanobis distance
    and its standardised score (:func:`robust_mahalanobis`).  Trends across
    the tissue are what the neighbours share, so they do not count; a shape
    common elsewhere counts where it does not belong.

    Every direction of the embedding counts alike, in units of its own
    spread: pass the modes that carry shape.  A minor mode built from a
    component of almost no spread, standardised to unit variance, outweighs
    the main axes (NA13: the last of the 20 modes, from SPHARM components of
    SD 0.003-0.08, made the strongest anomalies).

    Parameters
    ----------
    embedding : ndarray
        (n, d) the shape embedding (``MorphologyPipeline.pca_features``).
    positions_um : ndarray
        (n, 3) cell positions in um.
    k : int
        Neighbours that predict each cell.
    seed : int
        Random state of the covariance search.

    Returns
    -------
    DataFrame
        ``context_distance`` and ``context_z`` (0 a typical cell, 3 one as
        far out as three standard deviations), one row per cell.
    """
    x = np.asarray(embedding, float)
    distance, z = robust_mahalanobis(x - neighbour_median(x, positions_um, k), seed)
    return pd.DataFrame({'context_distance': distance, 'context_z': z})


def anomaly_sites(score: np.ndarray, positions_um: np.ndarray, k: int = 6,
                  threshold: float = 3.0, alpha: float = 0.05) -> pd.DataFrame:
    """Anomalies that gather, and anomalies among ordinary neighbours.

    Getis-Ord Gi* of the score over every cell and its *k* nearest neighbours,
    with the false discovery rate controlled over the cells
    (:func:`morphology_continuum.weight_hotspots`).  The score is capped at
    +-*threshold* first: no cell counts for more than the least anomaly, so a
    single extreme cell cannot make its neighbourhood hot -- a hotspot needs
    several odd cells together.  An anomaly (score >= *threshold*) in a hot
    neighbourhood is clustered, any other isolated.  Hot cells linked through
    their neighbourhoods form a site when they hold an anomaly.

    Parameters
    ----------
    score : ndarray
        (n,) standardised anomaly score (``context_z``).
    positions_um : ndarray
        (n, 3) cell positions in um.
    k : int
        Neighbours of the Gi* window (the cell itself is in it too).
    threshold : float
        Score from which a cell is an anomaly.
    alpha : float
        False discovery rate of the hotspots.

    Returns
    -------
    DataFrame
        ``context_gi`` (Gi* z of the capped score), ``context_q``,
        ``context_anomaly`` ('clustered', 'isolated' or '') and
        ``context_site`` (1, 2, ... by the strongest anomaly in it; 0 outside
        any), one row per cell.
    """
    z = np.asarray(score, float)
    positions = np.asarray(positions_um, float)
    hot = weight_hotspots(np.clip(z, -threshold, threshold), positions, k=k, alpha=alpha)
    is_hot = hot['hot'] == 1
    odd = np.isfinite(z) & (z >= threshold)
    anomaly = np.where(odd & is_hot, 'clustered', np.where(odd, 'isolated', ''))
    site = np.zeros(len(z), dtype=int)
    if is_hot.any():
        # The neighbourhoods of the Gi* (every cell with a score and a position)
        valid = np.flatnonzero(np.isfinite(z) & np.isfinite(positions).all(axis=1))
        w = min(k, len(valid) - 1) + 1
        _d, near = cKDTree(positions[valid]).query(positions[valid], k=w)
        hot_valid = is_hot[valid]
        i, j = np.repeat(np.arange(len(valid)), w), near.ravel()
        link = hot_valid[i] & hot_valid[j]
        graph = coo_matrix((np.ones(int(link.sum())), (i[link], j[link])),
                           shape=(len(valid), len(valid)))
        component = connected_components(graph, directed=False)[1]
        groups = [valid[hot_valid & (component == c)]
                  for c in np.unique(component[hot_valid & odd[valid]])]
        for number, members in enumerate(sorted(groups, key=lambda m: -np.max(z[m])), start=1):
            site[members] = number
    return pd.DataFrame({'context_gi': hot['z'][:, 0], 'context_q': hot['q'][:, 0],
                         'context_anomaly': anomaly, 'context_site': site})


def reconstruction_errors(model, grids: np.ndarray, use_gpu: bool = True,
                          batch_size: int = 32) -> np.ndarray:
    """The share of every cell its autoencoder does not reproduce.

    One minus the soft Dice overlap of input x and reconstruction y,
    ``1 - 2 sum(x y) / (sum(x) + sum(y))``, averaged over the four poses of
    the canonical grid (:func:`shape_descriptors.axis_flips`; the embedding
    is the mean over them too): 0 reproduced voxel for voxel, 1 nothing in
    common.  Unlike the per-voxel loss it does not fall as a thin cell fills
    less of its grid.

    Parameters
    ----------
    model : torch.nn.Module
        The autoencoder (``MorphologyPipeline.autoencoder_model``); its
        output starts with the reconstruction.
    grids : ndarray
        (n, s, s, s) its input (``MorphologyPipeline.autoencoder_masks``).
    use_gpu : bool
        Run on CUDA when available.
    batch_size : int
        Grids per pass.

    Returns
    -------
    ndarray
        (n,) errors; NaN for an empty grid (a cell whose grid failed).
    """
    import torch

    grids = np.asarray(grids, np.float32)
    device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
    model = model.to(device).eval()
    errors = np.full(len(grids), np.nan)
    with torch.no_grad():
        for start in range(0, len(grids), batch_size):
            batch = torch.from_numpy(grids[start:start + batch_size]).unsqueeze(1).to(device)
            error = torch.zeros(len(batch), device=device)
            for axes in _POSES:
                posed = torch.flip(batch, [a + 2 for a in axes]) if axes else batch
                reconstructed = model(posed)[0]
                overlap = (reconstructed * posed).flatten(1).sum(dim=1)
                total = reconstructed.flatten(1).sum(dim=1) + posed.flatten(1).sum(dim=1)
                error += 1 - 2 * overlap / total.clamp_min(1e-12)
            values = (error / len(_POSES)).cpu().numpy().astype(float)
            values[(batch.flatten(1).amax(dim=1) <= 0).cpu().numpy()] = np.nan
            errors[start:start + len(batch)] = values
    return errors


_CHECKS = (('ae_error', 'poorly reproduced by the autoencoder'),
           ('spharm_misfit', 'poorly fitted by SPHARM'))


def quality_table(embedding: np.ndarray, positions_um: np.ndarray,
                  ae_error: Optional[np.ndarray] = None,
                  spharm_misfit: Optional[np.ndarray] = None, k: int = 30, site_k: int = 6,
                  threshold: float = 3.0, alpha: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """Every cell's shape checked three ways, one row per cell.

    For where it sits (:func:`context_anomaly`; clustered or isolated by
    :func:`anomaly_sites`), and how well the shape models describe it: the
    autoencoder's reconstruction error (:func:`reconstruction_errors`) and
    the SPHARM misfit (``MorphologyPipeline.spharm_residual``: a cell that is
    not star-shaped).  Both are positive and skewed, so their score is the
    robust z of their logarithm.  An isolated anomaly the models describe
    badly as well is the first candidate for a segmentation error.

    Parameters
    ----------
    embedding : ndarray
        (n, d) the shape embedding.
    positions_um : ndarray
        (n, 3) cell positions in um.
    ae_error, spharm_misfit : ndarray, optional
        (n,) per-cell values; a check not given is left out.
    k : int
        Neighbours that predict each cell.
    site_k : int
        Neighbours of the Gi* window.
    threshold : float
        Score from which a cell is an anomaly.
    alpha : float
        False discovery rate of the hotspots.
    seed : int
        Random state of the covariance search.

    Returns
    -------
    DataFrame
        ``context_distance``, ``context_z``, ``context_gi``, ``context_q``,
        ``context_anomaly``, ``context_site`` and, for each check given, its
        values and ``<check>_z``.
    """
    table = context_anomaly(embedding, positions_um, k, seed)
    table = pd.concat([table, anomaly_sites(table['context_z'].values, positions_um, site_k,
                                            threshold, alpha)], axis=1)
    for name, values in (('ae_error', ae_error), ('spharm_misfit', spharm_misfit)):
        if values is not None:
            v = np.asarray(values, float)
            table[name] = v
            table[f'{name}_z'] = robust_z(np.log(np.where(v > 0, v, np.nan)))
    kind = table['context_anomaly'].values
    isolated = kind == 'isolated'
    report('Context', f"{int((kind != '').sum())} cells unusual for where they sit "
                      f"(z >= {threshold:g} against their {k} nearest neighbours): "
                      f"{int((kind == 'clustered').sum())} clustered in "
                      f"{int(table['context_site'].max())} sites (Gi*, {site_k} neighbours, "
                      f"q <= {alpha:g}), {int(isolated.sum())} isolated")
    given = [(name, words) for name, words in _CHECKS if name in table.columns]
    if given:
        poor = np.column_stack([table[f'{name}_z'].values >= threshold for name, _w in given])
        report('QC', ', '.join(f'{int(column.sum())} cells {words}'
                               for column, (_n, words) in zip(poor.T, given))
               + f' (z >= {threshold:g}); {int((poor.any(axis=1) & isolated).sum())} of the '
                 f'{int(isolated.sum())} isolated anomalies are either')
    return table


def plot_context_map(x: np.ndarray, y: np.ndarray, table: pd.DataFrame,
                     threshold: float = 3.0, alpha: float = 0.05):
    """The tissue map of the score and of where the anomalies gather.

    First map: every cell coloured by ``context_z``, clustered anomalies
    ringed (red), isolated ones crossed (black).  Second: Gi* z of the capped
    score (:func:`anomaly_sites`), hot cells ringed, sites numbered.
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    x, y = np.asarray(x, float), np.asarray(y, float)
    z = table['context_z'].values.astype(float)
    gi = table['context_gi'].values.astype(float)
    kind, site = table['context_anomaly'].values, table['context_site'].values
    hot = (table['context_q'].values <= alpha) & (gi > 0)
    # A field wider than tall is stacked, one map per row, so each map stays large
    aspect = np.ptp(y[np.isfinite(y)]) / max(np.ptp(x[np.isfinite(x)]), 1e-9)
    if aspect < 1:
        fig, axes = plt.subplots(2, 1, figsize=(10, 2 * (10 * aspect + 1.0)), squeeze=False)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(2 * (4.5 / aspect + 1.2), 5.0), squeeze=False)
    score_ax, gi_ax = axes.ravel()

    dots = score_ax.scatter(x, y, c=np.clip(z, -threshold, 2 * threshold), cmap='magma', s=10)
    score_ax.scatter(x[kind == 'clustered'], y[kind == 'clustered'], s=44, facecolors='none',
                     edgecolors='red', linewidths=1.0, label='clustered')
    score_ax.scatter(x[kind == 'isolated'], y[kind == 'isolated'], s=30, c='black', marker='x',
                     linewidths=1.0, label='isolated')
    score_ax.set_title(f"Shape for where it sits: {int((kind == 'clustered').sum())} clustered "
                       f"anomalies in {int(site.max())} sites, "
                       f"{int((kind == 'isolated').sum())} isolated (z >= {threshold:g})")
    score_ax.legend(loc='upper right', fontsize=8)

    limit = np.nanmax(np.abs(gi)) if np.isfinite(gi).any() else 1.0
    spots = gi_ax.scatter(x, y, c=gi, cmap='RdBu_r', vmin=-limit, vmax=limit, s=10)
    gi_ax.scatter(x[hot], y[hot], s=22, facecolors='none', edgecolors='darkred', linewidths=0.8,
                  label='hot')
    for number in range(1, int(site.max()) + 1):
        members = site == number
        gi_ax.annotate(str(number), (x[members].mean(), y[members].max()),
                       textcoords='offset points', xytext=(0, 6), ha='center', fontsize=8,
                       color='darkred')
    gi_ax.set_title(f'Where the anomalies gather: Gi* of the score capped at {threshold:g} '
                    f'({int(hot.sum())} hot cells, q <= {alpha:g})')

    for ax, mappable, label in ((score_ax, dots, 'context z'), (gi_ax, spots, 'Gi* z')):
        ax.set_aspect('equal')
        ax.set_xlabel('x (um)')
        ax.set_ylabel('y (um)')
        bar = make_axes_locatable(ax).append_axes('right', size='2.5%', pad=0.08)
        fig.colorbar(mappable, cax=bar, label=label)
    plt.tight_layout()
    return fig
