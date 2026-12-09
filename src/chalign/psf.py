"""
src/chalign/psf.py
PSF matching for block matching: which channel to blur, and by how much.

Two channels of a lightsheet volume see the same structure through different
PSFs (longer wavelength: thicker sheet, wider detection PSF; channel-specific
processing such as CLAHE).  A correlation of a sharp edge with a blurred one
is biased and noisy, worst along z.  Blurring the sharper channel to the
other's resolution -- only one channel, only as much as needed -- removes
that, which a joint low-pass of both channels cannot: it costs lateral
precision without equalising anything (measured on the knee data: joint
low-pass 2-3 um left the z noise near 1.1 um and raised the x noise to
0.8 um; a 3 um z blur of the reference alone took z to 0.85 um and improved
y and x).

The blur is described by two signed numbers, ``z`` and ``xy`` (um):
positive blurs the reference, negative the moving channel.  It is chosen by
measuring -- block matching on a subset of the grid, scored by the robust
cross-validated residual of an affine fit -- in a coordinate search (z at
``xy = 0``, then xy at the best z).  The optimum is broad, so a coarse search
suffices.  Fiducials, where a sample has enough of them, give a direct
estimate (:func:`from_fiducials`) to start from or compare with.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from . import blockmatch as bm
from . import diagnose as dg


@dataclass
class PsfTuneParams:
    """Candidate blurs (um) and the size of the scoring subset."""

    z_steps_um: tuple[float, ...] = (2.0, 4.0)
    xy_steps_um: tuple[float, ...] = (0.5, 1.0)
    max_blocks: int = 250
    fold_um: float = 500.0

    def to_dict(self) -> dict:
        return asdict(self)


def blur_pair(z_um: float, xy_um: float) -> tuple[tuple, tuple]:
    """Signed (z, xy) -> (reference sigma, moving sigma), each (z, y, x) um."""
    ref = (max(z_um, 0.0), max(xy_um, 0.0), max(xy_um, 0.0))
    mov = (max(-z_um, 0.0), max(-xy_um, 0.0), max(-xy_um, 0.0))
    return ref, mov


def describe(z_um: float, xy_um: float) -> str:
    parts = []
    for val, axis in ((z_um, "z"), (xy_um, "xy")):
        if abs(val) > 1e-9:
            parts.append(f"{'reference' if val > 0 else 'moving'} {axis} {abs(val):.1f} um")
    return ", ".join(parts) or "none"


def from_fiducials(psf: dict) -> tuple[float, float] | None:
    """Signed (z, xy) blur from ``fiducials.psf_difference`` output.

    ``delta = s_mov^2 - s_ref^2 > 0`` means the moving channel is wider, so the
    reference is blurred (positive sign).
    """
    if not psf or "delta_um2" not in psf:
        return None
    d = np.asarray(psf["delta_um2"], float)
    z = float(np.sign(d[0]) * np.sqrt(abs(d[0])))
    dxy = 0.5 * (d[1] + d[2])
    xy = float(np.sign(dxy) * np.sqrt(abs(dxy)))
    return z, xy


def affine_cv(df: pd.DataFrame, centre_um: Sequence[float], fold_um: float) -> dict:
    """Robust cross-validated residual of an affine fit to the inliers."""
    sel = df[df["inlier"]] if "inlier" in df else df
    sel = sel.reset_index(drop=True)
    if len(sel) < 20:                 # too few blocks for a cross-validated score
        return {"cv_robust_um": np.nan, "cv_z_um": np.nan, "cv_y_um": np.nan,
                "cv_x_um": np.nan}
    pos = sel[bm.POS_COLS].to_numpy(float)
    Y = sel[bm.DISP_COLS].to_numpy(float)
    w = dg._weights(sel)
    A = np.hstack([np.ones((len(sel), 1)), (pos - np.asarray(centre_um, float)) / 1000.0])
    folds = dg.spatial_folds(pos, fold_um, 5)
    pred = np.full_like(Y, np.nan)
    for f in range(5):
        tr, te = folds != f, folds == f
        if te.sum() == 0 or tr.sum() < 8:
            continue
        beta = np.stack([dg._wls(A[tr], Y[tr, a], w[tr]) for a in range(3)], 1)
        pred[te] = A[te] @ beta
    e = dg._errors(Y - pred)
    return {k: e[k] for k in ("cv_robust_um", "cv_z_um", "cv_y_um", "cv_x_um")}


def tune(
    volume,
    grid: pd.DataFrame,
    ref_channel: int,
    channel: int,
    params: bm.MatchParams,
    clean: bm.CleanParams,
    centre_um: Sequence[float],
    tune_params: PsfTuneParams | None = None,
    prior: Callable | None = None,
    start: tuple[float, float] = (0.0, 0.0),
    workers: int | None = None,
    log: Callable[[str], None] | None = None,
    backend: str = "auto",
    progress: Callable[[int, int], None] | None = None,
) -> tuple[tuple[float, float], pd.DataFrame]:
    """Coordinate search for the PSF-matching blur of one channel pair.

    Returns the best signed ``(z, xy)`` and the table of every candidate
    tried (blur, inliers, measurement noise, cross-validated residuals).
    *progress* receives ``(candidates scored, candidates planned)``.
    """
    tp = tune_params or PsfTuneParams()
    sub = grid
    if len(grid) > tp.max_blocks:
        rng = np.random.default_rng(params.seed)
        sub = grid.iloc[np.sort(rng.choice(len(grid), tp.max_blocks, replace=False))]
    rows: dict[tuple, dict] = {}
    z0, xy0 = start
    zs = sorted({0.0, z0, *tp.z_steps_um, *(-v for v in tp.z_steps_um)})
    xys = sorted({0.0, xy0, *tp.xy_steps_um, *(-v for v in tp.xy_steps_um)})
    planned = 1 + len(zs) + len(xys)

    def score(z: float, xy: float) -> dict:
        key = (round(z, 3), round(xy, 3))
        if key in rows:
            return rows[key]
        raw = bm.measure(volume, sub, ref_channel, [channel], params, workers=workers,
                         priors={channel: prior} if prior is not None else None,
                         blur={channel: blur_pair(z, xy)}, backend=backend, log=log)
        df = bm.clean(raw, clean, params.max_shift_um)
        noise = bm.measurement_noise(df, params.block_um, centre_um)["sigma_um"]
        row = {"z_um": z, "xy_um": xy, "blur": describe(z, xy),
               "inliers": int(df["inlier"].sum()), "blocks": int(len(df)),
               "noise_3d_um": float(np.sqrt(np.nansum(np.square(noise)))),
               **affine_cv(df, centre_um, tp.fold_um)}
        rows[key] = row
        if progress is not None:
            progress(min(len(rows), planned), planned)
        if log:
            log(f"  {row['blur']:32s} inliers {row['inliers']:4d}/{row['blocks']}  "
                f"residual {row['cv_robust_um']:.3f} um (z {row['cv_z_um']:.2f}, "
                f"y {row['cv_y_um']:.2f}, x {row['cv_x_um']:.2f})")
        return row

    def best_of(cands):
        scored = [score(z, xy) for z, xy in cands]
        ok = [r for r in scored if np.isfinite(r["cv_robust_um"])]
        if not ok:                    # nothing could be scored: no blur
            return 0.0, 0.0
        b = min(ok, key=lambda r: (round(r["cv_robust_um"], 3),
                                   abs(r["z_um"]) + abs(r["xy_um"])))
        return b["z_um"], b["xy_um"]

    score(0.0, 0.0)                   # baseline: always reported
    z_best, _ = best_of([(z, xy0) for z in zs])
    best = best_of([(z_best, xy) for xy in xys])
    if progress is not None:
        progress(planned, planned)
    table = pd.DataFrame(list(rows.values())).sort_values("cv_robust_um").reset_index(drop=True)
    if not np.isfinite(table["cv_robust_um"]).any():
        best = (0.0, 0.0)
        if log:
            log("  too few inlier blocks to score any blur (at least 20 needed) -- "
                "PSF matching left off; use more blocks or a larger volume")
    return best, table
