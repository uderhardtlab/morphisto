"""
src/chalign/fiducials.py
Broad-spectrum point fiducials: true correspondences between channels.

Pipeline per moving channel
---------------------------
1. **Collect.**  On a sparse block grid, spots are detected and fitted
   (``spots.find_spots``) in the reference block and in the moving block read
   around the position the prior predicts (plus a margin), so a spot near a
   block face still finds its partner.
2. **Shape filter.**  Spots whose fitted widths stray from the channel's
   median are dropped (merged neighbours, debris, partial objects).
3. **Match.**  Each reference spot is carried into the moving channel by the
   current model; its nearest moving spot within ``match_radius_um`` is
   accepted when the second-nearest is at least ``ratio`` times farther and
   the pair is mutually nearest.
4. **Refine.**  A robust affine fit to the matches replaces the prior, the
   matching is repeated with a radius of ``refine_k`` residual SDs, and pairs
   farther than that from the refined model are flagged as outliers.
5. **Hold out.**  Whole cubes of ``fold_um`` holding ``holdout_fraction`` of
   the matches are set aside (``holdout`` column).  Nothing downstream may fit
   on them; they score the final transform.

The match table has the same position / displacement columns as the
block-matching table (``z_um ... dx_um``, ``inlier``, ``weight``), so
``diagnose`` runs on it unchanged.

PSF difference
--------------
A matched pair is one object seen through two PSFs, so the difference of the
squared fitted widths ``s_mov^2 - s_ref^2`` is the difference of the squared
PSF widths, object size cancelling.  Its median per axis gives the Gaussian
blur that equalises the two channels (applied to the sharper one).
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import spots as sp
from .blockmatch import DISP_COLS, POS_COLS, AffinePrior, _robust_sigma, fit_prior
from .diagnose import spatial_folds
from .volume import ImsVolume

MOV_COLS = ["mz_um", "my_um", "mx_um"]


@dataclass
class FiducialParams:
    """Fiducial collection and matching (physical units)."""

    level: int = 0
    block_um: tuple[float, float, float] = (150.0, 150.0, 150.0)
    spacing_um: tuple[float, float, float] = (300.0, 300.0, 300.0)
    max_blocks: int = 400
    match_radius_um: float = 4.0
    ratio: float = 2.0
    width_tolerance: float = 0.3
    refine_k: float = 3.0
    refine_floor_um: float = 0.3
    holdout_fraction: float = 0.2
    fold_um: float = 300.0
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------------
# Collection
# ----------------------------------------------------------------------------

def collect(
    volume: ImsVolume,
    grid: pd.DataFrame,
    ref_channel: int,
    moving_channels: Sequence[int],
    fparams: FiducialParams,
    sparams: sp.SpotParams | None = None,
    priors: dict | None = None,
    workers: int | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[int, pd.DataFrame]:
    """Spots of the reference and every moving channel on a block grid.

    *grid* comes from ``blockmatch.plan_grid`` (block size and level taken
    from it).  Returns ``{channel: DataFrame}`` with the ``spots.FIT_COLS``
    plus ``block``; moving spots are taken from the prior-shifted read region,
    so their positions are in the shared frame like the reference ones.
    """
    sparams = sparams or sp.SpotParams()
    level = fparams.level
    voxel = volume.voxel(level)
    shape = np.array([int(grid[f"n_{a}"].iloc[0]) for a in "zyx"])
    h = sp.half_width(sparams, voxel)
    margin = np.ceil(fparams.match_radius_um / voxel).astype(int) + h + 2
    vol_shape = volume.shape(level)
    moving_channels = [int(c) for c in moving_channels]

    def run(row) -> dict[int, pd.DataFrame]:
        lo = np.array([row.lo_z, row.lo_y, row.lo_x], int)
        hi = lo + shape
        pos = np.array([row.z_um, row.y_um, row.x_um])
        out = {}
        ref = volume.read(ref_channel, level, lo, hi)
        df = sp.find_spots(ref, voxel, volume.index_to_um(level, lo), sparams)
        df["block"] = int(row.block)
        out[ref_channel] = df
        for c in moving_channels:
            start = np.zeros(3, int)
            if priors and c in priors:
                start = np.round(np.asarray(priors[c](pos)).ravel() / voxel).astype(int)
            mlo, mhi = lo + start - margin, hi + start + margin
            if (mlo < 0).any() or (mhi > vol_shape).any():
                continue
            mov = volume.read(c, level, mlo, mhi)
            dm = sp.find_spots(mov, voxel, volume.index_to_um(level, mlo), sparams)
            dm["block"] = int(row.block)
            out[c] = dm
        return out

    acc: dict[int, list] = {c: [] for c in [ref_channel, *moving_channels]}
    n_workers = workers or max(1, min(32, (os.cpu_count() or 4) // 2))
    done = 0
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(run, row) for row in grid.itertuples(index=False)]
        for fut in as_completed(futures):
            for c, df in fut.result().items():
                if len(df):
                    acc[c].append(df)
            done += 1
            if progress is not None:
                progress(done, len(grid))
    out = {}
    for c, parts in acc.items():
        df = pd.concat(parts, ignore_index=True) if parts else \
            pd.DataFrame(columns=[*sp.FIT_COLS, "block"])
        # moving read regions of neighbouring blocks may overlap: drop repeats
        key = df[["z_um", "y_um", "x_um"]].round(2)
        out[c] = df[~key.duplicated()].reset_index(drop=True)
    return out


# ----------------------------------------------------------------------------
# Matching
# ----------------------------------------------------------------------------

def match(ref: pd.DataFrame, mov: pd.DataFrame, predict: Callable | None,
          radius_um: float, ratio: float) -> np.ndarray:
    """Index pairs (i_ref, i_mov) of unambiguous, mutually nearest spots.

    *predict* maps reference positions (N, 3) to expected displacements;
    ``None`` = no displacement.
    """
    if len(ref) == 0 or len(mov) == 0:
        return np.empty((0, 2), int)
    rp = ref[["z_um", "y_um", "x_um"]].to_numpy(float)
    mp = mov[["z_um", "y_um", "x_um"]].to_numpy(float)
    pred = rp + (np.asarray(predict(rp)) if predict is not None else 0.0)
    d, j = cKDTree(mp).query(pred, k=2)
    near = d[:, 0] <= radius_um
    unique = d[:, 1] >= ratio * np.maximum(d[:, 0], 1e-9)
    # mutual: the moving spot's nearest predicted reference spot is this one
    _, back = cKDTree(pred).query(mp[j[:, 0]], k=1)
    mutual = back == np.arange(len(rp))
    keep = near & unique & mutual
    return np.stack([np.flatnonzero(keep), j[keep, 0]], 1)


def chance_matches(ref: pd.DataFrame, mov: pd.DataFrame, predict: Callable | None,
                   radius_um: float, ratio: float, offset_um: float | None = None) -> float:
    """Expected number of accidental matches.

    The matching is repeated with the prediction displaced laterally by
    *offset_um* (default five match radii, at least 20 um) in four
    directions; nothing real can match there, so the mean count is what the
    spot densities produce by coincidence.  Real fiducials exist only where
    the actual count clearly exceeds it.
    """
    off = float(offset_um or max(5.0 * radius_um, 20.0))
    base = predict if predict is not None else (lambda x: np.zeros_like(np.asarray(x)))
    counts = []
    for o in ([0, off, 0], [0, -off, 0], [0, 0, off], [0, 0, -off]):
        o = np.asarray(o, float)
        counts.append(len(match(ref, mov, lambda x, o=o: np.asarray(base(x)) + o,
                                radius_um, ratio)))
    return float(np.mean(counts))


def _pairs_table(ref: pd.DataFrame, mov: pd.DataFrame, pairs: np.ndarray,
                 channel: int) -> pd.DataFrame:
    r = ref.iloc[pairs[:, 0]].reset_index(drop=True)
    m = mov.iloc[pairs[:, 1]].reset_index(drop=True)
    t = pd.DataFrame({"channel": channel, "block": r["block"].to_numpy()})
    t[POS_COLS] = r[["z_um", "y_um", "x_um"]].to_numpy(float)
    t[MOV_COLS] = m[["z_um", "y_um", "x_um"]].to_numpy(float)
    t[DISP_COLS] = t[MOV_COLS].to_numpy() - t[POS_COLS].to_numpy()
    for col in ("amp", "sz_um", "sy_um", "sx_um", "loc_z_um", "loc_y_um", "loc_x_um",
                "snr"):
        t[f"ref_{col}"] = r[col].to_numpy(float)
        t[f"mov_{col}"] = m[col].to_numpy(float)
    var = sum(t[f"ref_loc_{a}_um"] ** 2 + t[f"mov_loc_{a}_um"] ** 2 for a in "zyx")
    t["loc_um"] = np.sqrt(var)
    w = 1.0 / (var + 0.05 ** 2)
    t["weight"] = (w / np.median(w)).clip(upper=4.0)
    return t


def _robust_model(df: pd.DataFrame, centre_um: Sequence[float]) -> AffinePrior | None:
    """Robust affine fit, or a translation when the pairs are too few."""
    for kind in ("affine", "translation"):
        try:
            return fit_prior(df, centre_um, kind)
        except ValueError:
            continue
    return None


def match_channel(
    ref: pd.DataFrame,
    mov: pd.DataFrame,
    channel: int,
    centre_um: Sequence[float],
    fparams: FiducialParams,
    prior: Callable | None = None,
) -> tuple[pd.DataFrame, AffinePrior | None, list[str]]:
    """Match, refine and hold out the fiducials of one moving channel.

    Returns
    -------
    (table, model, log)
        ``table``: one row per accepted pair (positions, displacement,
        widths, localisation, ``weight``, ``residual_um`` to the refined
        model, ``inlier``, ``holdout``); ``model``: the robust affine fit on
        the training inliers (``None`` when too few matches); ``log`` lines.
    """
    log = []
    ref = ref[sp.width_filter(ref, fparams.width_tolerance)].reset_index(drop=True)
    mov = mov[sp.width_filter(mov, fparams.width_tolerance)].reset_index(drop=True)
    log.append(f"ch{channel}: {len(ref)} reference / {len(mov)} moving spots after the "
               "shape filter")
    pairs = match(ref, mov, prior, fparams.match_radius_um, fparams.ratio)
    table = _pairs_table(ref, mov, pairs, channel)
    chance = chance_matches(ref, mov, prior, fparams.match_radius_um, fparams.ratio)
    log.append(f"  first matching (radius {fparams.match_radius_um:.1f} um): "
               f"{len(table)} pairs, ~{chance:.1f} expected by chance")
    if len(table) < 12:
        table["residual_um"] = np.nan
        table["inlier"] = False
        table["holdout"] = False
        log.append("  too few pairs for a model -- check spot size / threshold, or the "
                   "prior")
        return table, None, log

    folds = spatial_folds(table[POS_COLS].to_numpy(float), fparams.fold_um,
                          max(2, int(round(1.0 / max(fparams.holdout_fraction, 1e-3)))),
                          fparams.seed)
    model = None
    radius = fparams.match_radius_um
    for it in range(2):
        holdout = folds == 0 if fparams.holdout_fraction > 0 else np.zeros(len(table), bool)
        train = table.assign(inlier=~holdout)
        model = _robust_model(train, centre_um)
        if model is None:
            table["residual_um"] = np.nan
            table["inlier"] = False
            table["holdout"] = holdout
            table.attrs["chance"] = chance
            log.append(f"  {int((~holdout).sum())} training pairs are too few for a model")
            return table, None, log
        res = np.linalg.norm(table[DISP_COLS].to_numpy(float)
                             - model(table[POS_COLS].to_numpy(float)), axis=1)
        sigma = _robust_sigma(res[~holdout]) + 1e-6
        limit = max(fparams.refine_k * sigma + np.median(res[~holdout]),
                    fparams.refine_floor_um)
        if it == 0:
            radius = min(fparams.match_radius_um, max(limit, fparams.refine_floor_um))
            pairs = match(ref, mov, model, radius, fparams.ratio)
            table = _pairs_table(ref, mov, pairs, channel)
            folds = spatial_folds(table[POS_COLS].to_numpy(float), fparams.fold_um,
                                  max(2, int(round(1.0 / max(fparams.holdout_fraction,
                                                             1e-3)))), fparams.seed)
            chance = chance_matches(ref, mov, model, radius, fparams.ratio)
            log.append(f"  refined matching (radius {radius:.2f} um): {len(table)} pairs, "
                       f"~{chance:.1f} expected by chance")
    table.attrs["chance"] = chance
    table["residual_um"] = res
    table["inlier"] = res <= limit
    table["holdout"] = holdout
    # final model on training inliers only
    model = _robust_model(table[table["inlier"] & ~table["holdout"]], centre_um) or model
    n_in = int(table["inlier"].sum())
    log.append(f"  {n_in} inliers (residual <= {limit:.2f} um), "
               f"{int((table['inlier'] & table['holdout']).sum())} of them held out")
    return table, model, log


# ----------------------------------------------------------------------------
# Reports
# ----------------------------------------------------------------------------

def residual_stats(res: np.ndarray) -> dict:
    """Robust SD per axis, median and 95th percentile of the 3D residual."""
    res = np.asarray(res, float).reshape(-1, 3)
    if len(res) == 0:
        return {"n": 0}
    norm = np.linalg.norm(res, axis=1)
    return {"n": int(len(res)),
            "robust_sd_um": [float(1.4826 * np.median(np.abs(res[:, a] - np.median(res[:, a]))))
                             for a in range(3)],
            "bias_um": [float(np.median(res[:, a])) for a in range(3)],
            "median_um": float(np.median(norm)),
            "p95_um": float(np.percentile(norm, 95))}


def holdout_report(table: pd.DataFrame, model: Callable) -> dict:
    """Residuals of the held-out inlier fiducials under *model*."""
    sel = table[table["inlier"] & table["holdout"]]
    if len(sel) == 0:
        return {"n": 0}
    res = sel[DISP_COLS].to_numpy(float) - model(sel[POS_COLS].to_numpy(float))
    return residual_stats(res)


def psf_difference(table: pd.DataFrame) -> dict:
    """PSF width difference between the channels of matched inlier pairs.

    Returns ``delta_um2`` (median ``s_mov^2 - s_ref^2`` per axis z, y, x),
    its interquartile range, and the Gaussian blur (sigma, um) that equalises
    the channels: ``blur_ref_um`` / ``blur_mov_um`` (one of the two is zero
    per axis).
    """
    sel = table[table["inlier"]] if "inlier" in table else table
    if len(sel) < 5:
        return {"n": int(len(sel))}
    delta, iqr = [], []
    for a in "zyx":
        d = sel[f"mov_s{a}_um"].to_numpy(float) ** 2 - sel[f"ref_s{a}_um"].to_numpy(float) ** 2
        delta.append(float(np.median(d)))
        iqr.append([float(np.percentile(d, 25)), float(np.percentile(d, 75))])
    delta = np.array(delta)
    return {"n": int(len(sel)), "delta_um2": delta.tolist(), "iqr_um2": iqr,
            "blur_ref_um": np.sqrt(np.clip(delta, 0, None)).tolist(),
            "blur_mov_um": np.sqrt(np.clip(-delta, 0, None)).tolist(),
            "ref_sigma_um": [float(sel[f"ref_s{a}_um"].median()) for a in "zyx"],
            "mov_sigma_um": [float(sel[f"mov_s{a}_um"].median()) for a in "zyx"]}
