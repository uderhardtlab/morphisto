"""
src/chalign/field.py
Smooth displacement field: affine + cubic B-spline, fitted to measurements.

Model (per component a in z, y, x)
----------------------------------
``u_a(x) = t_a + G_a . (x - c) / 1000 + sum_k c_ak B_k(x)``

with ``B_k`` the tensor-product cubic B-splines of a regular control lattice
(spacing ``spacing_um``, covering the measurements' bounding box).  The affine
part carries the physics found in phase 1 (offset, axial scale, sheet tilt,
magnification); the spline carries the local, sample-induced structure.

Fit (penalised, weighted, robust least squares)
-----------------------------------------------
Minimise ``sum_i w_i (u_a(x_i) - d_ia)^2 + lambda (c_a' P c_a + eps |c_a|^2)``
where ``P`` sums squared second differences of the coefficients along each
lattice axis (a P-spline bending penalty; Eilers & Marx), and the small ridge
``eps`` pulls the spline -- not the field -- to zero where nothing is measured,
so the field falls back to the affine there.  It is linear in the unknowns:
one sparse solve per component and iteration.

* **Two sources, one fit.**  Block-matching displacements (dense, ~1 um in z)
  and fiducials (sparse, precise where real) enter together.  Each source and
  axis gets its own noise level, re-estimated from its residuals after each
  iteration (variance components), so neither dominates by count alone.
* **Robust.**  Huber weights on standardised residuals, hard rejection beyond
  ``reject_k`` SDs: occasional failed matches survive cleaning.
* **Smoothness by cross-validation.**  ``lambda`` is chosen on a log grid by
  K-fold CV with folds the size of the measurement spacing (interpolation
  between independent neighbours is what the field does).
* **Held-out test set.**  Measurements flagged ``holdout`` never enter the fit
  or the choice of ``lambda``; they score the final field.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .blockmatch import DISP_COLS, POS_COLS

MM = 1000.0


@dataclass
class FieldParams:
    """Field model and fit settings."""

    spacing_um: tuple[float, float, float] = (400.0, 400.0, 400.0)
    lambdas: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
    ridge: float = 1e-3                 # relative to lambda
    huber_k: float = 2.0
    reject_k: float = 5.0
    iterations: int = 4
    cv_folds: int = 5
    holdout_fraction: float = 0.15      # blocks set aside to score the field
    holdout_cube_um: float = 300.0
    use_fiducials: bool = True
    # per-tile offsets: each tile of a mosaic may carry its own inter-channel
    # offset (instrument); None = one field of view
    tile_pitch_um: tuple[float, float] | None = None
    tile_offset_um: tuple[float, float] = (0.0, 0.0)
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------------
# Cubic B-spline lattice
# ----------------------------------------------------------------------------

def _bspline_weights(f: np.ndarray) -> np.ndarray:
    """Uniform cubic B-spline weights of the 4 supporting control points."""
    f2, f3 = f * f, f * f * f
    return np.stack([(1 - f) ** 3 / 6.0,
                     (3 * f3 - 6 * f2 + 4) / 6.0,
                     (-3 * f3 + 3 * f2 + 3 * f + 1) / 6.0,
                     f3 / 6.0], -1)


@dataclass
class Lattice:
    """Control lattice: origin (um), spacing (um), number of control points."""

    origin_um: np.ndarray
    spacing_um: np.ndarray
    shape: tuple[int, int, int]

    @classmethod
    def covering(cls, lo_um, hi_um, spacing_um) -> "Lattice":
        lo = np.asarray(lo_um, float)
        hi = np.asarray(hi_um, float)
        h = np.asarray(spacing_um, float)
        n = np.maximum(np.ceil((hi - lo) / h).astype(int), 1)
        return cls(lo, h, tuple(int(v) + 3 for v in n))

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    def design(self, pts_um: np.ndarray) -> sparse.csr_matrix:
        """Sparse (N, K) matrix of basis values at the points (64 per row).

        Points outside the lattice are clamped to its border cells (the
        field is then extrapolated by the end polynomials).
        """
        pts = np.atleast_2d(np.asarray(pts_um, float))
        n = len(pts)
        t = (pts - self.origin_um) / self.spacing_um
        cells = np.array(self.shape) - 3
        i = np.clip(np.floor(t).astype(int), 0, cells - 1)
        frac = np.clip(t - i, 0.0, 1.0)
        rows, cols, vals = [], [], []
        w = [_bspline_weights(frac[:, a]) for a in range(3)]          # (N, 4) each
        kz, ky, kx = self.shape
        for a in range(4):
            for b in range(4):
                for c in range(4):
                    idx = ((i[:, 0] + a) * ky + (i[:, 1] + b)) * kx + (i[:, 2] + c)
                    rows.append(np.arange(n))
                    cols.append(idx)
                    vals.append(w[0][:, a] * w[1][:, b] * w[2][:, c])
        return sparse.csr_matrix((np.concatenate(vals),
                                  (np.concatenate(rows), np.concatenate(cols))),
                                 shape=(n, self.size))

    def penalty(self) -> sparse.csr_matrix:
        """Sum over axes of squared second differences of the coefficients."""
        mats = []
        for axis in range(3):
            eye = [sparse.identity(s, format="csr") for s in self.shape]
            m = self.shape[axis]
            if m < 3:
                continue
            d2 = sparse.diags([np.ones(m - 2), -2 * np.ones(m - 2), np.ones(m - 2)],
                              [0, 1, 2], shape=(m - 2, m))
            eye[axis] = d2
            D = sparse.kron(sparse.kron(eye[0], eye[1]), eye[2], format="csr")
            mats.append(D.T @ D)
        return sum(mats).tocsr()

    def to_dict(self) -> dict:
        return {"origin_um": self.origin_um.tolist(), "spacing_um": self.spacing_um.tolist(),
                "shape": list(self.shape)}

    @classmethod
    def from_dict(cls, d: dict) -> "Lattice":
        return cls(np.asarray(d["origin_um"], float), np.asarray(d["spacing_um"], float),
                   tuple(int(v) for v in d["shape"]))


def tile_index(pts_um: np.ndarray, pitch_um, offset_um) -> np.ndarray:
    """(N, 2) integer tile (y, x) of each point."""
    pts = np.atleast_2d(np.asarray(pts_um, float))
    return np.floor((pts[:, 1:] - np.asarray(offset_um, float))
                    / np.asarray(pitch_um, float)).astype(int)


@dataclass
class SplineField:
    """Fitted displacement field ``u(x)`` (um -> um), reference to moving.

    ``u = affine + tile offset + B-spline``; the tile term is a constant
    vector per mosaic tile (zero for the first tile, which the affine
    carries), present only when the fit was given a tile pitch.
    """

    lattice: Lattice
    centre_um: np.ndarray
    affine: np.ndarray                  # (4, 3): rows 1, z, y, x (mm units)
    coef: np.ndarray                    # (K, 3)
    info: dict = field(default_factory=dict)
    tiles: dict = field(default_factory=dict)   # pitch_um, offset_um, ids, values

    def tile_part(self, pts_um) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(pts_um, float))
        out = np.zeros((len(pts), 3))
        if not self.tiles:
            return out
        idx = tile_index(pts, self.tiles["pitch_um"], self.tiles["offset_um"])
        for tid, val in zip(self.tiles["ids"], self.tiles["values"]):
            out[(idx[:, 0] == tid[0]) & (idx[:, 1] == tid[1])] = val
        return out

    def global_part(self, pts_um) -> np.ndarray:
        """Affine plus tile offsets: everything but the B-spline."""
        return self.affine_part(pts_um) + self.tile_part(pts_um)

    def affine_part(self, pts_um) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(pts_um, float))
        return self.affine[0] + ((pts - self.centre_um) / MM) @ self.affine[1:4]

    def local_part(self, pts_um) -> np.ndarray:
        return self.lattice.design(pts_um) @ self.coef

    def __call__(self, pts_um) -> np.ndarray:
        return self.affine_part(pts_um) + self.tile_part(pts_um) + self.local_part(pts_um)

    def jacobian_det(self, pts_um, step_um: float = 5.0) -> np.ndarray:
        """``det(I + grad u)`` at the points, by central differences."""
        pts = np.atleast_2d(np.asarray(pts_um, float))
        J = np.zeros((len(pts), 3, 3))
        for b in range(3):
            e = np.zeros(3)
            e[b] = step_um
            J[:, :, b] = (self(pts + e) - self(pts - e)) / (2 * step_um)
        return np.linalg.det(np.eye(3)[None] + J)

    def to_dict(self) -> dict:
        return {"lattice": self.lattice.to_dict(), "centre_um": self.centre_um.tolist(),
                "affine": self.affine.tolist(), "coef": self.coef.tolist(),
                "info": self.info,
                "tiles": {k: (np.asarray(v).tolist() if k != "pitch_um" or v is not None
                              else None) for k, v in self.tiles.items()}}

    @classmethod
    def from_dict(cls, d: dict) -> "SplineField":
        tiles = dict(d.get("tiles") or {})
        if tiles:
            tiles["ids"] = [tuple(int(v) for v in t) for t in tiles["ids"]]
            tiles["values"] = np.asarray(tiles["values"], float)
        return cls(Lattice.from_dict(d["lattice"]), np.asarray(d["centre_um"], float),
                   np.asarray(d["affine"], float), np.asarray(d["coef"], float),
                   dict(d.get("info", {})), tiles)

    def save(self, path) -> None:
        import json
        from pathlib import Path

        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "SplineField":
        import json
        from pathlib import Path

        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ----------------------------------------------------------------------------
# Measurements
# ----------------------------------------------------------------------------

def measurements(blocks: pd.DataFrame | None, fiducials: pd.DataFrame | None,
                 channel: int, use_fiducials: bool = True) -> pd.DataFrame:
    """One table of displacement measurements of one channel.

    Columns: positions, displacements, ``source`` ("block" / "fiducial"),
    ``quality`` (relative weight within the source, median 1) and
    ``holdout`` (fiducials keep their own flag; blocks get one in
    :func:`fit_channel`).
    """
    parts = []
    if blocks is not None and len(blocks):
        b = blocks[(blocks["channel"] == channel) & blocks["inlier"]]
        q = np.clip(b["ncc_after"].to_numpy(float), 0.05, 1.0) ** 2 \
            if "ncc_after" in b else np.ones(len(b))
        parts.append(pd.DataFrame({**{c: b[c].to_numpy(float) for c in POS_COLS + DISP_COLS},
                                   "source": "block", "quality": q / np.median(q),
                                   "holdout": False}))
    if use_fiducials and fiducials is not None and len(fiducials):
        f = fiducials[(fiducials["channel"] == channel) & fiducials["inlier"].astype(bool)]
        if len(f):
            q = f["weight"].to_numpy(float) if "weight" in f else np.ones(len(f))
            parts.append(pd.DataFrame({
                **{c: f[c].to_numpy(float) for c in POS_COLS + DISP_COLS},
                "source": "fiducial", "quality": q / np.median(q),
                "holdout": f["holdout"].astype(bool).to_numpy()}))
    if not parts:
        return pd.DataFrame(columns=[*POS_COLS, *DISP_COLS, "source", "quality", "holdout"])
    return pd.concat(parts, ignore_index=True)


def _cube_holdout(pos: np.ndarray, cube_um: float, fraction: float, seed: int) -> np.ndarray:
    if fraction <= 0 or len(pos) == 0:
        return np.zeros(len(pos), bool)
    cell = np.floor(pos / cube_um).astype(np.int64)
    _, inv = np.unique(cell, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    rng = np.random.default_rng(seed)
    n_cells = int(inv.max()) + 1
    chosen = rng.random(n_cells) < fraction
    return chosen[inv]


def _cube_folds(pos: np.ndarray, cube_um: float, k: int, seed: int) -> np.ndarray:
    """Fold index (0 .. k-1) per point; whole cubes of *cube_um* share a fold and the
    cubes are dealt out evenly over the folds."""
    cell = np.floor(pos / cube_um).astype(np.int64)
    _, inv = np.unique(cell, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    n_cells = int(inv.max()) + 1 if len(inv) else 0
    return (np.random.default_rng(seed).permutation(n_cells) % k)[inv]


def blocked_holdout(meas: pd.DataFrame, centre_um: Sequence[float], params: FieldParams,
                    noise_um: Sequence[float] | None = None) -> dict:
    """Held-out error of the field model with every block scored once.

    A single hold-out draws whole cubes of ``holdout_cube_um`` at random, so on a
    small volume it scores a handful of cubes -- on a 1 mm crop between 21 and 81
    blocks, its result swinging with the draw.  Here the cubes are dealt out over
    ``K = round(1 / holdout_fraction)`` folds; each fold is held out once while the
    field (lambda by cross-validation) is fitted on the others, and the held-out
    residuals of all folds are pooled.  Fiducials keep their own hold-out flag and
    are not scored.

    Returns
    -------
    dict
        ``{"block": residual statistics of the pooled blocks, "folds": K,
        "fold_n": blocks scored per fold}``
    """
    meas = meas.reset_index(drop=True)
    is_block = (meas["source"] == "block").to_numpy()
    k = max(2, int(round(1.0 / max(params.holdout_fraction, 1e-3))))
    folds = _cube_folds(meas[POS_COLS].to_numpy(float), params.holdout_cube_um, k,
                        params.seed)
    res, fold_n, sigma = [], [], None
    for f in range(k):
        held = is_block & (folds == f)
        if not held.any():
            fold_n.append(0)
            continue
        fld, _, _, report = fit_channel(meas, centre_um, params, noise_um,
                                        block_holdout=held)
        sigma = sigma or report["sigma_um"]
        sel = meas[held]
        res.append(sel[DISP_COLS].to_numpy(float) - fld(sel[POS_COLS].to_numpy(float)))
        fold_n.append(int(held.sum()))
    clip = np.asarray(sigma["block"], float) * 3.0 if sigma and "block" in sigma \
        else np.full(3, np.inf)
    return {"block": _residual_stats(np.vstack(res), clip), "folds": k, "fold_n": fold_n}


def _folds(pos: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Folds of cubes one measurement spacing wide (~random, but adjacent
    duplicates of one structure stay together)."""
    from scipy.spatial import cKDTree

    if len(pos) < 3:
        return np.zeros(len(pos), int)
    d, _ = cKDTree(pos).query(pos, k=2)
    cube = max(float(np.median(d[:, 1])), 1.0)
    cell = np.floor(pos / cube).astype(np.int64)
    _, inv = np.unique(cell, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    rng = np.random.default_rng(seed)
    return (rng.permutation(int(inv.max()) + 1) % k)[inv]


# ----------------------------------------------------------------------------
# Fitting
# ----------------------------------------------------------------------------

def _solve(Xa: np.ndarray, B: sparse.csr_matrix, y: np.ndarray, w: np.ndarray,
           P: sparse.csr_matrix, lam: float, ridge: float) -> tuple[np.ndarray, np.ndarray]:
    """Penalised weighted least squares for one component."""
    A = sparse.hstack([sparse.csr_matrix(Xa), B], format="csr")
    Aw = A.multiply(w[:, None]).tocsr()
    lhs = (A.T @ Aw).tocsr()
    k = B.shape[1]
    reg = sparse.block_diag([sparse.csr_matrix((Xa.shape[1], Xa.shape[1])),
                             lam * (P + ridge * sparse.identity(k))], format="csr")
    rhs = Aw.T @ y
    sol = spsolve((lhs + reg).tocsc(), rhs)
    return sol[:Xa.shape[1]], sol[Xa.shape[1]:]


def _robust_sd(r: np.ndarray) -> float:
    r = r[np.isfinite(r)]
    return float(1.4826 * np.median(np.abs(r - np.median(r)))) if len(r) else float("nan")


def fit(meas: pd.DataFrame, lattice: Lattice, centre_um: Sequence[float], lam: float,
        params: FieldParams, sigma_init: dict | None = None) -> tuple[SplineField, dict]:
    """Robust, variance-component-weighted fit of one channel's field.

    *meas* must hold only the training measurements.  Returns the field and
    the per-source / per-axis noise SDs it converged to.
    """
    centre = np.asarray(centre_um, float)
    pos = meas[POS_COLS].to_numpy(float)
    Y = meas[DISP_COLS].to_numpy(float)
    q = meas["quality"].to_numpy(float)
    src = meas["source"].to_numpy(str)
    Xa = np.hstack([np.ones((len(pos), 1)), (pos - centre) / MM])
    tile_ids: list = []
    if params.tile_pitch_um is not None:
        tidx = tile_index(pos, params.tile_pitch_um, params.tile_offset_um)
        counts: dict = {}
        for t in map(tuple, tidx):
            counts[t] = counts.get(t, 0) + 1
        present = sorted(t for t, n in counts.items() if n >= 5)
        tile_ids = present[1:]                   # first tile: carried by the affine
        if tile_ids:
            Xa = np.hstack([Xa, np.stack([((tidx[:, 0] == t[0]) & (tidx[:, 1] == t[1]))
                                          .astype(float) for t in tile_ids], 1)])
    B = lattice.design(pos)
    P = lattice.penalty()
    sources = sorted(set(src))
    sigma = {s: np.array(sigma_init[s], float) if sigma_init and s in sigma_init
             else np.ones(3) for s in sources}
    robust = np.ones((len(pos), 3))
    aff = np.zeros((Xa.shape[1], 3))
    coef = np.zeros((lattice.size, 3))
    for it in range(max(1, params.iterations)):
        for a in range(3):
            s_ax = np.array([sigma[s][a] for s in src])
            w = q * robust[:, a] / np.maximum(s_ax, 1e-3) ** 2
            aff[:, a], coef[:, a] = _solve(Xa, B, Y[:, a], w, P, lam, params.ridge)
        res = Y - (Xa @ aff + B @ coef)
        for s in sources:
            m = src == s
            if m.sum() >= 5:
                sigma[s] = np.array([max(_robust_sd(res[m, a]), 0.02) for a in range(3)])
        s_pt = np.stack([sigma[s] for s in src])
        z = np.abs(res) / s_pt
        robust = np.where(z <= params.huber_k, 1.0, params.huber_k / np.maximum(z, 1e-9))
        robust[z > params.reject_k] = 0.0
    tiles = {}
    if tile_ids:
        tiles = {"pitch_um": list(params.tile_pitch_um),
                 "offset_um": list(params.tile_offset_um),
                 "ids": tile_ids, "values": aff[4:].copy()}
    fld = SplineField(lattice, centre, aff[:4].copy(), coef.copy(),
                      {"lambda": float(lam),
                       "sigma_um": {s: sigma[s].tolist() for s in sources},
                       "rejected": int((robust == 0).any(axis=1).sum()),
                       "n": int(len(pos))}, tiles)
    return fld, {s: sigma[s].tolist() for s in sources}


def residual_report(fld, meas: pd.DataFrame, sigma: dict | None = None) -> dict:
    """Residual statistics per source: robust SD and winsorised RMS per axis
    (clipped at 3 noise SDs of the source when *sigma* is given), median and
    95th percentile of the 3D residual."""
    out = {}
    if len(meas) == 0:
        return out
    res = meas[DISP_COLS].to_numpy(float) - fld(meas[POS_COLS].to_numpy(float))
    for s in sorted(set(meas["source"])):
        m = (meas["source"] == s).to_numpy()
        clip = np.asarray(sigma[s], float) * 3.0 if sigma and s in sigma else np.full(3, np.inf)
        out[s] = _residual_stats(res[m], clip)
    return out


def _residual_stats(r: np.ndarray, clip: np.ndarray) -> dict:
    """Robust SD, clipped RMS and bias per axis; median and 95th percentile in 3D."""
    n3 = np.linalg.norm(r, axis=1)
    return {"n": int(len(r)),
            "robust_sd_um": [_robust_sd(r[:, a]) for a in range(3)],
            "wrms_um": [float(np.sqrt(np.mean(np.minimum(r[:, a] ** 2, clip[a] ** 2))))
                        for a in range(3)],
            "bias_um": [float(np.median(r[:, a])) for a in range(3)],
            "median_um": float(np.median(n3)), "p95_um": float(np.percentile(n3, 95))}


def fit_channel(meas: pd.DataFrame, centre_um: Sequence[float], params: FieldParams,
                noise_um: Sequence[float] | None = None,
                log=None, block_holdout: np.ndarray | None = None,
                ) -> tuple[SplineField, pd.DataFrame, pd.DataFrame, dict]:
    """Hold out, choose lambda by CV, fit, and score one channel's field.

    Parameters
    ----------
    meas : DataFrame
        From :func:`measurements` (fiducials carry their own hold-out flag).
    centre_um : (z, y, x)
    params : FieldParams
    noise_um : (z, y, x), optional
        Block measurement noise (phase-1 bound), the starting variance
        component of the block source.
    block_holdout : (N,) bool, optional
        Which rows of *meas* to hold out among the blocks; default: whole
        cubes drawn at random (``holdout_fraction`` of ``holdout_cube_um``).

    Returns
    -------
    (field, measurements with ``holdout`` / ``residual`` columns, CV table,
    report)
    """
    meas = meas.copy().reset_index(drop=True)
    pos_all = meas[POS_COLS].to_numpy(float)
    is_block = (meas["source"] == "block").to_numpy()
    hold_blocks = np.asarray(block_holdout, bool) if block_holdout is not None else \
        _cube_holdout(pos_all, params.holdout_cube_um, params.holdout_fraction, params.seed)
    meas.loc[is_block, "holdout"] = hold_blocks[is_block]
    train = meas[~meas["holdout"].astype(bool)].reset_index(drop=True)
    test = meas[meas["holdout"].astype(bool)].reset_index(drop=True)
    if len(train) < 60:
        raise ValueError(f"{len(train)} training measurements are too few for a field "
                         "(at least 60) -- measure more blocks")
    tp = train[POS_COLS].to_numpy(float)
    lattice = Lattice.covering(pos_all.min(0) - 1.0, pos_all.max(0) + 1.0, params.spacing_um)
    sigma0 = {"block": list(noise_um) if noise_um is not None else [1.0, 0.5, 0.5],
              "fiducial": [0.3, 0.3, 0.3]}

    # Noise per source from an affine-only fit, then lambda by K-fold CV.
    # Score: winsorised RMS of residuals standardised by their source's noise
    # (clipped at 3 SD) -- immune to the occasional failed match, but, unlike a
    # median-based SD, it sees misfit confined to part of the volume, and a
    # precise fiducial weighs according to its precision.
    _, sigma0 = fit(train, lattice, centre_um, 1e9,
                    FieldParams(**{**params.to_dict(), "iterations": 3}), sigma0)
    src_train = train["source"].to_numpy(str)
    scale = np.stack([sigma0[s] for s in src_train])
    folds = _folds(tp, params.cv_folds, params.seed)
    quick = FieldParams(**{**params.to_dict(), "iterations": 2})
    # every (lambda, fold) fit is independent: run them in a thread pool (the
    # sparse solver releases the GIL for most of its work, ~3x on the knee)
    tasks = [(lam, f) for lam in params.lambdas for f in range(params.cv_folds)
             if (folds == f).sum() > 0 and (folds != f).sum() >= 30]

    def cv_fit(task):
        lam, f = task
        tr, te = folds != f, folds == f
        fld, _ = fit(train[tr], lattice, centre_um, lam, quick, sigma0)
        return lam, te, fld(tp[te])

    from concurrent.futures import ThreadPoolExecutor
    import os

    preds = {lam: np.full((len(train), 3), np.nan) for lam in params.lambdas}
    with ThreadPoolExecutor(max_workers=min(len(tasks) or 1, 16, os.cpu_count() or 4)) as pool:
        for lam, te, p_ in pool.map(cv_fit, tasks):
            preds[lam][te] = p_
    rows = []
    for lam in params.lambdas:
        pred = preds[lam]
        res = train[DISP_COLS].to_numpy(float) - pred
        ok = np.isfinite(res).all(1)
        if not ok.any():
            continue
        zc = np.minimum((res[ok] / scale[ok]) ** 2, 9.0)
        row = {"lambda": lam, "cv_score": float(np.sqrt(zc.mean()))}
        for a, ax in enumerate("zyx"):
            row[f"cv_{ax}_score"] = float(np.sqrt(zc[:, a].mean()))
        blk = ok & (src_train == "block")
        for a, ax in enumerate("zyx"):
            r = res[blk, a]
            lim = 3.0 * sigma0["block"][a] if "block" in sigma0 else np.inf
            row[f"block_{ax}_um"] = float(np.sqrt(np.mean(np.minimum(r ** 2, lim ** 2))))                 if blk.any() else np.nan
        rows.append(row)
        if log:
            log(f"  lambda {lam:g}: CV score {row['cv_score']:.4f} (1 = noise level); "
                f"block residual z {row['block_z_um']:.2f}, y {row['block_y_um']:.2f}, "
                f"x {row['block_x_um']:.2f} um")
    cv = pd.DataFrame(rows)
    if cv.empty or not np.isfinite(cv["cv_score"]).any():
        raise ValueError("cross-validation folds too small -- measure more blocks")
    lam = float(cv.loc[cv["cv_score"].idxmin(), "lambda"])

    fld, sig = fit(train, lattice, centre_um, lam, params, sigma0)
    affine_only, _ = fit(train, lattice, centre_um, 1e9, params, sigma0)   # spline frozen
    report = {
        "lambda": lam, "lattice": lattice.to_dict(), "sigma_um": sig,
        "train": residual_report(fld, train, sig),
        "holdout": residual_report(fld, test, sig),
        "holdout_affine_only": residual_report(affine_only, test, sig),
        "n_train": int(len(train)), "n_holdout": int(len(test)),
        "tiles": {"ids": [list(t) for t in fld.tiles.get("ids", [])],
                  "values_um": np.asarray(fld.tiles.get("values", np.zeros((0, 3)))).tolist()},
    }
    # local part amplitude and fold check on the lattice cells inside the data
    grid = _sample_points(pos_all, lattice)
    det = fld.jacobian_det(grid)
    local = np.linalg.norm(fld.local_part(grid), axis=1)
    report["jacobian_det_min"] = float(det.min()) if len(det) else float("nan")
    report["jacobian_det_max"] = float(det.max()) if len(det) else float("nan")
    report["local_p95_um"] = float(np.percentile(local, 95)) if len(local) else float("nan")
    meas["residual_um"] = np.linalg.norm(meas[DISP_COLS].to_numpy(float)
                                         - fld(pos_all), axis=1)
    fld.info.update({"holdout": report["holdout"], "lambda": lam})
    return fld, meas, cv, report


def _sample_points(pos: np.ndarray, lattice: Lattice, n: int = 4000) -> np.ndarray:
    """Points on a regular grid inside the bounding box of the measurements."""
    lo, hi = pos.min(0), pos.max(0)
    per = max(2, int(round(n ** (1 / 3))))
    axes = [np.linspace(l, h, per) for l, h in zip(lo, hi)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def report_lines(channel: int, report: dict) -> list[str]:
    """Human-readable summary of :func:`fit_channel`.

    Held-out fiducials are the precision check (their own noise is ~0.1 um);
    held-out blocks can only show a gain above their ~1 um measurement noise.
    """
    lines = [f"ch{channel}: lambda {report['lambda']:g}, control spacing "
             f"{' x '.join(f'{v:.0f}' for v in report['lattice']['spacing_um'])} um, "
             f"{report['n_train']} training / {report['n_holdout']} held-out measurements"]
    tiled = bool(report.get("tiles", {}).get("ids"))
    for t, v in zip(report.get("tiles", {}).get("ids", []),
                    report.get("tiles", {}).get("values_um", [])):
        lines.append(f"  tile (y {t[0]}, x {t[1]}) offset relative to the first tile: "
                     f"z {v[0]:+.2f}, y {v[1]:+.2f}, x {v[2]:+.2f} um")
    glob = "affine + tile offsets" if tiled else "affine only"
    for name, key in (("field", "holdout"), (glob, "holdout_affine_only")):
        for src, r in report.get(key, {}).items():
            w = r.get("wrms_um", r["robust_sd_um"])
            lines.append(f"  held-out {src}s under the {name}: RMS (clipped at 3 SD) "
                         f"z {w[0]:.2f}, y {w[1]:.2f}, x {w[2]:.2f} um; median "
                         f"{r['median_um']:.2f}, 95th pct {r['p95_um']:.2f} um (n={r['n']})")
    lines.append(f"  local (spline) part: 95th pct {report['local_p95_um']:.2f} um; "
                 f"det(J) {report['jacobian_det_min']:.4f} .. {report['jacobian_det_max']:.4f} "
                 "(no folds when > 0)")
    sig = report.get("sigma_um", {})
    lines.append("  noise per source (z, y, x um): " + "; ".join(
        f"{s} {' '.join(f'{v:.2f}' for v in sd)}" for s, sd in sig.items()))
    return lines
