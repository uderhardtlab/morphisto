"""
src/chalign/diagnose.py
Which transform model does the measured displacement field need?

A ladder of models of increasing flexibility is fitted to the inlier block
displacements of one moving channel, each component (z, y, x) by weighted
least squares, and scored by **spatially blocked** K-fold cross-validation:
blocks are grouped into cubes of ``fold_um`` and whole cubes are held out, so
a flexible model cannot score well by interpolating between neighbours of the
held-out block.  The recommended model is the smallest one whose
cross-validated error lies within ``tolerance`` of the best.

Model terms (positions in mm from the volume centre, so linear coefficients
read directly as um per mm = per mille):

* ``affine``     -- 1, z, y, x: global magnification, offset, tilt, rotation.
* ``field``      -- quadratic terms in the position relative to the optical
  axis (tile-local when tiled; plus the linear tile-local terms then):
  field curvature, per-tile magnification.
* ``depth``      -- depth below the surface (detection path) and sheet path,
  linear and quadratic: the sample-induced, dispersion-driven part.
* ``quadratic`` / ``cubic`` -- generic polynomials in z, y, x, as references
  for "how much structure is there at all".

The physical summary is read from the affine fit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from .blockmatch import DISP_COLS, POS_COLS

MM = 1000.0
MAX_SCALE_POINTS = 4000      # variogram / local scan subsample (O(N^2) memory)


def _poly_terms(X: np.ndarray, degree: int,
                names: Sequence[str] = ("z", "y", "x")) -> list[tuple[str, np.ndarray]]:
    from itertools import combinations_with_replacement

    terms = [("1", np.ones(len(X)))]
    for d in range(1, degree + 1):
        for combo in combinations_with_replacement(range(X.shape[1]), d):
            terms.append(("*".join(names[i] for i in combo),
                          np.prod(X[:, combo], axis=1)))
    return terms


Terms = list[tuple[str, np.ndarray]]


@dataclass
class ModelSpec:
    name: str
    build: Callable[[dict], Terms]
    description: str


def _ctx(df: pd.DataFrame, centre_um: np.ndarray, tiled: bool) -> dict:
    pos = (df[POS_COLS].to_numpy(float) - centre_um) / MM
    ctx = {"pos": pos, "tiled": tiled}
    for col, key in (("depth_um", "depth"), ("sheet_um", "sheet")):
        if col in df:
            v = df[col].to_numpy(float) / MM
            ctx[key] = np.where(np.isfinite(v), v, 0.0)
    if "fov_y_um" in df:
        ctx["fov"] = np.stack([df["fov_y_um"].to_numpy(float),
                               df["fov_x_um"].to_numpy(float)], 1) / MM
    return ctx


def _affine(c: dict) -> Terms:
    return _poly_terms(c["pos"], 1)


def _field(c: dict) -> Terms:
    if "fov" not in c:
        return []
    ly, lx = c["fov"][:, 0], c["fov"][:, 1]
    terms = [("fy*fy", ly * ly), ("fy*fx", ly * lx), ("fx*fx", lx * lx)]
    if c["tiled"]:
        terms = [("fy", ly), ("fx", lx)] + terms
    return terms


def _depth(c: dict) -> Terms:
    terms = []
    for key in ("depth", "sheet"):
        if key in c:
            terms += [(key, c[key]), (f"{key}^2", c[key] ** 2)]
    return terms


MODELS: list[ModelSpec] = [
    ModelSpec("translation", lambda c: [("1", np.ones(len(c["pos"])))],
              "one offset per axis"),
    ModelSpec("affine", _affine,
              "magnification, offset, tilt, rotation"),
    ModelSpec("affine + field", lambda c: _affine(c) + _field(c),
              "+ field curvature / per-tile terms"),
    ModelSpec("affine + depth", lambda c: _affine(c) + _depth(c),
              "+ depth below surface and sheet path"),
    ModelSpec("affine + field + depth", lambda c: _affine(c) + _field(c) + _depth(c),
              "instrument and sample terms together"),
    ModelSpec("quadratic", lambda c: _poly_terms(c["pos"], 2),
              "generic quadratic in z, y, x"),
    ModelSpec("quadratic + field + depth",
              lambda c: _poly_terms(c["pos"], 2) + _field(c) + _depth(c),
              "generic quadratic plus physical terms"),
    ModelSpec("cubic", lambda c: _poly_terms(c["pos"], 3),
              "generic cubic in z, y, x"),
]


def _design(spec: ModelSpec, ctx: dict) -> tuple[np.ndarray, list[str]]:
    """Design matrix and term names; constant (uninformative) terms dropped.

    A term is dropped when it does not vary over the blocks (e.g. no depth
    information, or a single layer of blocks along z) or when it is a linear
    combination of the terms already kept (e.g. ``fy`` equals ``y`` in a
    one-tile volume).
    """
    names, cols = [], []
    for name, col in spec.build(ctx):
        col = np.asarray(col, float)
        if name != "1" and np.ptp(col) <= 1e-12:
            continue
        trial = np.stack(cols + [col], 1)
        if cols and np.linalg.matrix_rank(trial, tol=1e-8 * np.abs(trial).max()) <= len(cols):
            continue
        names.append(name)
        cols.append(col)
    return np.stack(cols, 1), names


def _wls(A: np.ndarray, y: np.ndarray, w: np.ndarray, ridge: float = 1e-9) -> np.ndarray:
    sw = np.sqrt(w)
    Aw, yw = A * sw[:, None], y * sw
    n = A.shape[1]
    lhs = Aw.T @ Aw + ridge * np.trace(Aw.T @ Aw) / n * np.eye(n)
    return np.linalg.solve(lhs, Aw.T @ yw)


def _weights(df: pd.DataFrame) -> np.ndarray:
    """Per-measurement weight: ``weight`` (fiducials: inverse localisation
    variance), else ``ncc_after**2`` (block matching), else uniform."""
    if "weight" in df:
        return df["weight"].to_numpy(float)
    if "ncc_after" in df:
        return np.clip(df["ncc_after"].to_numpy(float), 0.05, 1.0) ** 2
    return np.ones(len(df))


def spatial_folds(pos_um: np.ndarray, cell_um: float, k: int, seed: int = 0) -> np.ndarray:
    """Fold index per point: whole cubes of *cell_um* go to one fold."""
    cell = np.floor(np.asarray(pos_um, float) / float(cell_um)).astype(np.int64)
    _, inv = np.unique(cell, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    n_cells = int(inv.max()) + 1
    rng = np.random.default_rng(seed)
    fold_of_cell = rng.permutation(n_cells) % k
    return fold_of_cell[inv]


def _errors(res: np.ndarray, prefix: str = "cv") -> dict:
    """RMS and robust (1.4826 MAD about zero) error, 3D and per component.

    Block matching fails occasionally in ways the cleaning does not catch;
    those heavy tails dominate an RMS but are matching failures, not field,
    so models are compared on the robust figure.
    """
    ok = np.isfinite(res).all(axis=1)
    r = res[ok]
    if len(r) == 0:
        return {f"{prefix}_rms_um": np.nan, f"{prefix}_robust_um": np.nan,
                f"{prefix}_z_um": np.nan, f"{prefix}_y_um": np.nan, f"{prefix}_x_um": np.nan}
    robust = 1.4826 * np.median(np.abs(r), axis=0)
    return {f"{prefix}_rms_um": float(np.sqrt(np.mean(np.sum(r ** 2, 1)))),
            f"{prefix}_robust_um": float(np.sqrt(np.sum(robust ** 2))),
            f"{prefix}_z_um": float(robust[0]), f"{prefix}_y_um": float(robust[1]),
            f"{prefix}_x_um": float(robust[2])}


# ----------------------------------------------------------------------------
# Length scale of the field
# ----------------------------------------------------------------------------

def variogram(df: pd.DataFrame, max_dist_um: float, n_bins: int = 15) -> pd.DataFrame:
    """Robust semivariogram of the displacement components.

    ``s_a(h) = sqrt(gamma_a(h))`` over block pairs at distance ``h``, with
    the Cressie-Hawkins estimator ``2 gamma = mean(|du|**0.5)**4 /
    (0.457 + 0.494 / N)`` -- insensitive to the occasional failed match.  For pure measurement noise ``s`` equals the noise sigma
    at every distance; a smooth field adds a component growing with ``h``
    until the correlation length, where ``s`` reaches the total spread.  The
    shortest-distance bin therefore bounds the noise, and the distance where
    ``s`` levels off is the scale a deformation model must resolve.
    """
    from scipy.spatial import cKDTree

    sel = df[df["inlier"]] if "inlier" in df else df
    pos = sel[POS_COLS].to_numpy(float)
    disp = sel[DISP_COLS].to_numpy(float)
    if len(pos) < 10:
        return pd.DataFrame()
    pairs = np.array(sorted(cKDTree(pos).query_pairs(float(max_dist_um))))
    if len(pairs) == 0:
        return pd.DataFrame()
    dist = np.linalg.norm(pos[pairs[:, 0]] - pos[pairs[:, 1]], axis=1)
    root = np.sqrt(np.abs(disp[pairs[:, 0]] - disp[pairs[:, 1]]))
    edges = np.linspace(0.0, float(max_dist_um), n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (dist >= lo) & (dist <= hi)
        if m.sum() < 10:
            continue
        n = int(m.sum())
        g = 0.5 * root[m].mean(axis=0) ** 4 / (0.457 + 0.494 / n)
        rows.append({"dist_um": float(np.median(dist[m])), "pairs": int(m.sum()),
                     "s_z_um": float(np.sqrt(g[0])), "s_y_um": float(np.sqrt(g[1])),
                     "s_x_um": float(np.sqrt(g[2])), "s_3d_um": float(np.sqrt(g.sum()))})
    return pd.DataFrame(rows)


def correlation_length(vg: pd.DataFrame, fraction: float = 0.9) -> float:
    """Distance at which the 3D variogram first reaches *fraction* of its
    plateau (median of the three longest-distance bins), above its nugget."""
    if len(vg) < 4:
        return float("nan")
    s = vg["s_3d_um"].to_numpy(float) ** 2
    nugget, sill = s[0], float(np.median(s[-3:]))
    if sill <= nugget:
        return float(vg["dist_um"].iloc[0])
    level = nugget + fraction * (sill - nugget)
    hit = np.flatnonzero(s >= level)
    return float(vg["dist_um"].iloc[hit[0]]) if len(hit) else float(vg["dist_um"].iloc[-1])


def local_scan(df: pd.DataFrame, centre_um: Sequence[float], bandwidths_um: Sequence[float],
               fold_um: float, k: int = 5, seed: int = 0) -> pd.DataFrame:
    """Cross-validated error of an affine field plus a local smooth residual.

    Per fold: affine fit on the training blocks, Gaussian kernel regression of
    their residuals (bandwidth ``h``), prediction at the held-out blocks.  The
    error as a function of ``h`` shows what a local deformation field
    (B-spline control spacing ~ ``2 h``) can reach, and at which scale.
    """
    sel = df[df["inlier"]] if "inlier" in df else df
    sel = sel.reset_index(drop=True)
    if len(sel) < 20:
        return pd.DataFrame()
    pos = sel[POS_COLS].to_numpy(float)
    Y = sel[DISP_COLS].to_numpy(float)
    w = _weights(sel)
    A = np.hstack([np.ones((len(sel), 1)), (pos - np.asarray(centre_um, float)) / MM])
    folds = spatial_folds(pos, fold_um, k, seed)
    d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
    rows = []
    for h in bandwidths_um:
        kern = np.exp(-d2 / (2.0 * float(h) ** 2))
        pred = np.full_like(Y, np.nan)
        for f in range(k):
            tr, te = folds != f, folds == f
            if te.sum() == 0 or tr.sum() < 8:
                continue
            beta = np.stack([_wls(A[tr], Y[tr, a], w[tr]) for a in range(3)], 1)
            res = Y[tr] - A[tr] @ beta
            kw = kern[np.ix_(te, tr)] * w[tr][None, :]
            norm = kw.sum(1, keepdims=True)
            smooth = np.where(norm > 1e-12, kw @ res / np.maximum(norm, 1e-12), 0.0)
            pred[te] = A[te] @ beta + smooth
        rows.append({"bandwidth_um": float(h), **_errors(Y - pred)})
    return pd.DataFrame(rows)


@dataclass
class Diagnosis:
    """Result of :func:`diagnose` for one moving channel."""

    channel: int
    table: pd.DataFrame
    recommended: str
    summary: dict
    residuals: pd.DataFrame
    coefficients: dict = field(default_factory=dict)
    variogram: pd.DataFrame = field(default_factory=pd.DataFrame)
    local: pd.DataFrame = field(default_factory=pd.DataFrame)

    def affine_model(self):
        """The affine fit as a callable ``AffinePrior`` (um in, um out)."""
        from .blockmatch import AffinePrior

        c = self.coefficients.get("affine") or self.coefficients["translation"]
        coef = np.zeros((4, 3))
        for row, name in enumerate(("1", "z", "y", "x")):
            if name in c:
                coef[row] = c[name]
        return AffinePrior(coef, np.asarray(self.summary["centre_um"], float))

    def lines(self) -> list[str]:
        """Human-readable report."""
        s = self.summary
        t = s["translation_um"]
        out = [
            f"recommended model: {self.recommended}",
            f"offset at the volume centre (z, y, x): {t[0]:+.2f} {t[1]:+.2f} {t[2]:+.2f} um",
        ]
        if self.recommended == "translation":
            out.append("(cross-validation does not support gradient terms -- the affine "
                       "figures below are noise-level, for reference only)")
        out += [
            f"lateral magnification difference: {s['lateral_magnification_permille']:+.3f} "
            f"per mille (y {s['scale_y_permille']:+.3f}, x {s['scale_x_permille']:+.3f}); "
            f"{s['lateral_magnification_permille'] * s['half_field_mm']:+.2f} um at "
            f"{s['half_field_mm']:.2f} mm from the centre",
            f"axial scale difference: {s['axial_scale_permille']:+.3f} per mille",
            f"in-plane rotation: {s['rotation_mrad']:+.3f} mrad",
            f"z offset across the field (sheet tilt): y {s['sheet_tilt_um_per_mm'][0]:+.2f}, "
            f"x {s['sheet_tilt_um_per_mm'][1]:+.2f} um/mm",
            f"lateral drift with z: y {s['lateral_drift_um_per_mm'][0]:+.2f}, "
            f"x {s['lateral_drift_um_per_mm'][1]:+.2f} um/mm",
        ]
        if s.get("depth_slope_um_per_mm") is not None:
            d = s["depth_slope_um_per_mm"]
            out.append(f"depth term (affine + depth fit), per mm below the surface: "
                       f"z {d[0]:+.2f}, y {d[1]:+.2f}, x {d[2]:+.2f} um")
        out.append(f"residual after the recommended model (cross-validated, 3D): "
                   f"robust {s['recommended_cv_robust_um']:.2f} um, "
                   f"RMS {s['recommended_cv_rms_um']:.2f} um (tails = failed matches)")
        if s.get("local_best_bandwidth_um") is not None:
            out.append(
                f"local field (affine + smooth residual): best at bandwidth "
                f"{s['local_best_bandwidth_um']:.0f} um -> robust "
                f"{s['local_cv_robust_um']:.2f} um "
                f"(B-spline control spacing ~{2 * s['local_best_bandwidth_um']:.0f} um)")
        if s.get("correlation_length_um") is not None:
            n = s["nugget_um"]
            out.append(
                f"variogram of the residual after the affine fit: z {n[0]:.2f}, "
                f"y {n[1]:.2f}, x {n[2]:.2f} um at the shortest distance (noise); "
                f"levels off at ~{s['correlation_length_um']:.0f} um")
        return out


def diagnose(
    df: pd.DataFrame,
    centre_um: Sequence[float],
    half_field_mm: float,
    tiled: bool = False,
    fold_um: float = 300.0,
    k: int = 5,
    tolerance: float = 0.05,
    seed: int = 0,
) -> Diagnosis:
    """Fit the model ladder to the inliers of one moving channel.

    Parameters
    ----------
    df : DataFrame
        Block table of one channel (``inlier`` column respected when present),
        with the geometry columns of ``descriptors.describe``.
    centre_um : (z, y, x)
        Reference point of the polynomial terms (volume centre).
    half_field_mm : float
        Half the lateral field size, to express magnification as um at the
        field edge.
    tiled : bool
        Whether the field position is tile-local.
    fold_um : float
        Cube size of the spatial cross-validation folds.
    k : int
        Number of folds.
    tolerance : float
        Relative slack on the best cross-validated error when picking the
        smallest adequate model.
    """
    sel = df[df["inlier"]] if "inlier" in df else df
    sel = sel.reset_index(drop=True)
    channel = int(sel["channel"].iloc[0]) if len(sel) else -1
    centre = np.asarray(centre_um, float)
    ctx = _ctx(sel, centre, tiled)
    Y = sel[DISP_COLS].to_numpy(float)
    w = _weights(sel)
    folds = spatial_folds(sel[POS_COLS].to_numpy(float), fold_um, k, seed)

    rows, preds, coefs = [], {}, {}
    for spec in MODELS:
        A, names = _design(spec, ctx)
        p = A.shape[1]
        if len(sel) < max(3 * p, 8):
            rows.append({"model": spec.name, "params_per_axis": p, "blocks": len(sel),
                         **_errors(np.full((0, 3), np.nan), "train"),
                         **_errors(np.full((0, 3), np.nan)),
                         "description": spec.description})
            continue
        beta = np.stack([_wls(A, Y[:, a], w) for a in range(3)], 1)
        fit = A @ beta
        cv = np.full_like(Y, np.nan)
        for f in range(k):
            tr, te = folds != f, folds == f
            if te.sum() == 0 or tr.sum() < p + 2:
                continue
            b = np.stack([_wls(A[tr], Y[tr, a], w[tr]) for a in range(3)], 1)
            cv[te] = A[te] @ b
        train = _errors(Y - fit, "train")
        rows.append({
            "model": spec.name, "params_per_axis": p, "blocks": len(sel),
            "train_rms_um": train["train_rms_um"], "train_robust_um": train["train_robust_um"],
            **_errors(Y - cv), "description": spec.description,
        })
        preds[spec.name] = fit
        coefs[spec.name] = dict(zip(names, beta))
    table = pd.DataFrame(rows)

    table = table[[c for c in ("model", "params_per_axis", "blocks", "train_robust_um",
                               "cv_robust_um", "cv_z_um", "cv_y_um", "cv_x_um",
                               "train_rms_um", "cv_rms_um", "description") if c in table]]
    valid = table.dropna(subset=["cv_robust_um"])
    if len(valid) == 0:
        raise ValueError(f"too few inlier blocks ({len(sel)}) to fit any model")
    best = float(valid["cv_robust_um"].min())
    adequate = valid[valid["cv_robust_um"] <= best * (1.0 + tolerance)]
    recommended = str(adequate.sort_values(["params_per_axis", "cv_robust_um"],
                                           kind="stable").iloc[0]["model"])

    # physical summary from the affine fit (um, um/mm); an axis without spread
    # of blocks has no gradient estimate (NaN)
    aff = coefs.get("affine", coefs.get("translation"))
    nan3 = np.full(3, np.nan)
    G = np.stack([aff.get(n, nan3) for n in ("z", "y", "x")], 1)   # G[a, b] = du_a/dx_b
    summary = {
        "translation_um": [float(v) for v in aff["1"]],
        "scale_y_permille": float(G[1, 1]),
        "scale_x_permille": float(G[2, 2]),
        "lateral_magnification_permille": float(0.5 * (G[1, 1] + G[2, 2])),
        "axial_scale_permille": float(G[0, 0]),
        "rotation_mrad": float(0.5 * (G[1, 2] - G[2, 1])),
        "sheet_tilt_um_per_mm": [float(G[0, 1]), float(G[0, 2])],
        "lateral_drift_um_per_mm": [float(G[1, 0]), float(G[2, 0])],
        "half_field_mm": float(half_field_mm),
        "centre_um": [float(v) for v in centre],
        "recommended": recommended,
        "recommended_cv_robust_um": float(table.set_index("model").loc[recommended,
                                                                        "cv_robust_um"]),
        "recommended_cv_rms_um": float(table.set_index("model").loc[recommended, "cv_rms_um"]),
        "depth_slope_um_per_mm": None,
    }
    if "depth" in coefs.get("affine + depth", {}):
        summary["depth_slope_um_per_mm"] = [float(v) for v in coefs["affine + depth"]["depth"]]

    # length scale: variogram and local smoother scan.  Both cost O(N^2)
    # memory (pairs, kernel matrix): on more than MAX_SCALE_POINTS blocks they
    # run on a fixed random subsample, plenty for a length scale.
    if len(sel) > MAX_SCALE_POINTS:
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(len(sel), MAX_SCALE_POINTS, replace=False))
        sel_s, Y_s, pred_s = sel.iloc[keep].reset_index(drop=True), Y[keep], \
            {k: v[keep] for k, v in preds.items()}
    else:
        sel_s, Y_s, pred_s = sel, Y, preds
    pos_all = sel_s[POS_COLS].to_numpy(float)
    span = float(np.linalg.norm(pos_all.max(0) - pos_all.min(0))) if len(sel) else 0.0
    detrended = sel_s.copy()
    detrended[DISP_COLS] = Y_s - pred_s.get("affine", pred_s.get("translation"))
    vg = variogram(detrended, max_dist_um=0.5 * span) if span > 0 else pd.DataFrame()
    spacing = float(np.median(_nn_distance(pos_all))) if len(sel) > 3 else fold_um
    bandwidths = [spacing * f for f in (0.5, 1, 2, 4, 8, 16) if spacing * f < span]
    # held-out cubes of one grid spacing: a local field interpolates between
    # neighbouring blocks, whose errors are independent (blocks do not overlap)
    local = local_scan(sel_s, centre, bandwidths, spacing, k, seed) if bandwidths \
        else pd.DataFrame()
    if len(vg):
        summary["nugget_um"] = [float(vg[c].iloc[0]) for c in ("s_z_um", "s_y_um", "s_x_um")]
        summary["correlation_length_um"] = correlation_length(vg)
    if len(local):
        best_local = local.loc[local["cv_robust_um"].idxmin()]
        summary["local_best_bandwidth_um"] = float(best_local["bandwidth_um"])
        summary["local_cv_robust_um"] = float(best_local["cv_robust_um"])
        summary["local_cv_rms_um"] = float(best_local["cv_rms_um"])

    residuals = sel[["block", "channel", *POS_COLS]].copy()
    for col in ("depth_um", "sheet_um", "radius_um"):
        if col in sel:
            residuals[col] = sel[col].to_numpy()
    res = Y - preds[recommended]
    residuals[["rz_um", "ry_um", "rx_um"]] = res
    residuals["r_um"] = np.linalg.norm(res, axis=1)
    return Diagnosis(channel=channel, table=table, recommended=recommended,
                     summary=summary, residuals=residuals, variogram=vg, local=local,
                     coefficients={m: {t: [float(x) for x in v] for t, v in c.items()}
                                   for m, c in coefs.items()})


def _nn_distance(pos: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree

    d, _ = cKDTree(pos).query(pos, k=2)
    return d[:, 1]


def per_tile(df: pd.DataFrame) -> pd.DataFrame:
    """Median displacement and block count per tile (inliers)."""
    sel = df[df["inlier"]] if "inlier" in df else df
    if "tile_y" not in sel:
        return pd.DataFrame()
    return (sel.groupby(["channel", "tile_y", "tile_x"])[DISP_COLS]
            .median().join(sel.groupby(["channel", "tile_y", "tile_x"]).size()
                           .rename("blocks")).reset_index())
