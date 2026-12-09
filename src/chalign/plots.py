"""
src/chalign/plots.py
Figures of the displacement map and its diagnosis.

Colour follows the job it does: the three displacement components are
categorical identities (fixed order z, y, x); a signed component mapped over
space is diverging (blue - neutral grey - red, symmetric limits, so zero is
grey); magnitudes are sequential (one blue ramp).  Every figure takes a block
table that already carries the geometry columns of ``descriptors.describe``.
"""

from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .blockmatch import DISP_COLS

COMPONENT_COLORS = {"dz_um": "#2a78d6", "dy_um": "#eb6834", "dx_um": "#1baf7a"}
COMPONENT_LABELS = {"dz_um": "dz", "dy_um": "dy", "dx_um": "dx", "dr_um": "radial"}
MUTED = "#898781"
DIVERGING = LinearSegmentedColormap.from_list(
    "chalign_div", ["#104281", "#2a78d6", "#f0efec", "#e34948", "#8f2323"])
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "chalign_seq", ["#cde2fb", "#6da7ec", "#2a78d6", "#184f95", "#0d366b"])


def _legend(ax, **kwargs) -> None:
    """Legend only when something is labelled (sparse data leaves panels empty)."""
    if ax.get_legend_handles_labels()[0]:
        ax.legend(**kwargs)


def _style(ax) -> None:
    ax.grid(True, linewidth=0.5, alpha=0.35)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8)


def _column_median(df: pd.DataFrame, a: str, b: str, cols: Sequence[str]) -> pd.DataFrame:
    """Median of *cols* over blocks sharing grid position (a, b)."""
    key = df[[a, b]].round(1)
    return df.assign(_a=key[a], _b=key[b]).groupby(["_a", "_b"])[list(cols)].median() \
        .reset_index().rename(columns={"_a": a, "_b": b})


def field_views(df: pd.DataFrame, channel: int, exaggerate: float = 10.0,
                title: str = "") -> plt.Figure:
    """Top (y-x) and side (z-x) views of the displacement field of one channel.

    Shown is the deviation from the channel's median displacement (printed in
    the title): a large common offset would otherwise saturate the colour
    scale and the arrows.  Each dot is a column of blocks (median along the
    projected axis), coloured by the out-of-plane component; arrows show the
    in-plane components, *exaggerate* times longer than they are.  Rejected
    blocks are grey crosses.
    """
    d = df[df["channel"] == channel]
    inl = d[d["inlier"]] if "inlier" in d else d
    rej = d[~d["inlier"]] if "inlier" in d else d.iloc[:0]
    offset = inl[DISP_COLS].median() if len(inl) else pd.Series(0.0, index=DISP_COLS)
    dev = inl.copy()
    dev[DISP_COLS] = inl[DISP_COLS] - offset
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), constrained_layout=True)
    views = [("y_um", "x_um", "dz_um", ("dx_um", "dy_um"), "top view (y vs x)"),
             ("z_um", "x_um", "dy_um", ("dx_um", "dz_um"), "side view (z vs x)")]
    for ax, (row, col, colour, (u, v), name) in zip(axes, views):
        med = _column_median(dev, row, col, DISP_COLS)
        lim = float(np.nanpercentile(np.abs(med[colour]), 98)) if len(med) else 1.0
        lim = max(lim, 0.1)
        sc = ax.scatter(med[col], med[row], c=med[colour], cmap=DIVERGING,
                        vmin=-lim, vmax=lim, s=46, linewidths=0)
        ax.quiver(med[col], med[row], med[u] * exaggerate, med[v] * exaggerate,
                  angles="xy", scale_units="xy", scale=1.0, width=0.0025,
                  color="#0b0b0b", alpha=0.8)
        if len(rej):
            ax.scatter(rej[col], rej[row], marker="x", s=12, color=MUTED,
                       linewidths=0.8, label="rejected")
        ax.set_xlabel("x (um)")
        ax.set_ylabel(f"{row[0]} (um)")
        ax.set_aspect("equal")
        ax.invert_yaxis()                 # image convention: index 0 at the top
        ax.set_title(f"{name}: colour {COMPONENT_LABELS[colour]}, arrows "
                     f"({COMPONENT_LABELS[u]}, {COMPONENT_LABELS[v]}) x{exaggerate:g}",
                     fontsize=9)
        _style(ax)
        cb = fig.colorbar(sc, ax=ax, shrink=0.8, pad=0.01)
        cb.set_label(f"{COMPONENT_LABELS[colour]} - median (um)", fontsize=8)
        cb.ax.tick_params(labelsize=8)
    o = offset.to_numpy(float)
    fig.suptitle(title or f"Displacement field, channel {channel}: deviation from the "
                 f"median ({o[0]:+.2f}, {o[1]:+.2f}, {o[2]:+.2f} um z, y, x); "
                 f"{len(inl)} inlier blocks, {len(rej)} rejected", fontsize=11)
    return fig


def _binned(x: np.ndarray, y: np.ndarray, n_bins: int = 12, min_count: int = 5):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < min_count:
        return np.array([]), np.array([]), np.array([]), np.array([])
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    centre, med, q1, q3 = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (x >= lo) & (x <= hi)
        if sel.sum() >= min_count:
            centre.append(float(np.median(x[sel])))
            med.append(float(np.median(y[sel])))
            q1.append(float(np.percentile(y[sel], 25)))
            q3.append(float(np.percentile(y[sel], 75)))
    return np.array(centre), np.array(med), np.array(q1), np.array(q3)


def _profile(ax, d: pd.DataFrame, xcol: str, ycols: Sequence[str], xlabel: str) -> None:
    for ycol in ycols:
        colour = COMPONENT_COLORS.get(ycol, "#6250d6")
        xc, med, q1, q3 = _binned(d[xcol].to_numpy(float), d[ycol].to_numpy(float))
        if not len(xc):
            continue
        ax.fill_between(xc, q1, q3, color=colour, alpha=0.15, linewidth=0)
        ax.plot(xc, med, color=colour, linewidth=2.0, marker="o", markersize=4,
                label=COMPONENT_LABELS[ycol])
        ax.annotate(COMPONENT_LABELS[ycol], (xc[-1], med[-1]), xytext=(4, 0),
                    textcoords="offset points", fontsize=8, va="center")
    ax.axhline(0.0, color=MUTED, linewidth=0.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("displacement (um)")
    _style(ax)


def profiles(df: pd.DataFrame, channel: int) -> plt.Figure:
    """Displacement against the acquisition-geometry coordinates.

    Panels: components vs depth below the surface (detection path); radial
    and axial components vs distance from the optical axis (magnification,
    field curvature); components vs sheet path.  Lines are binned medians,
    bands the interquartile range.
    """
    d = df[(df["channel"] == channel)]
    if "inlier" in d:
        d = d[d["inlier"]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    _profile(axes[0], d, "depth_um", DISP_COLS, "depth below surface (um)")
    axes[0].set_title("detection path", fontsize=9)
    _profile(axes[1], d, "radius_um", ["dr_um", "dz_um"], "distance from optical axis (um)")
    axes[1].set_title("field of view (radial lateral, axial)", fontsize=9)
    _profile(axes[2], d, "sheet_um", DISP_COLS, "sheet path in tissue (um)")
    axes[2].set_title("illumination path", fontsize=9)
    _legend(axes[0], fontsize=8, frameon=False, loc="best")
    _legend(axes[1], fontsize=8, frameon=False, loc="best")
    fig.suptitle(f"Displacement profiles, channel {channel} (median and IQR)", fontsize=11)
    return fig


def model_comparison(diag, noise_sigma_um: Sequence[float] | None = None) -> plt.Figure:
    """Cross-validated and in-sample RMS residual per model.

    The vertical line is the measurement noise (3D); a model
    reaching it explains everything the measurement can resolve.
    """
    tab = diag.table.dropna(subset=["cv_robust_um"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(tab) + 1.4), constrained_layout=True)
    yy = np.arange(len(tab))[::-1]
    rec = tab["model"] == diag.recommended
    ax.hlines(yy, tab["train_robust_um"], tab["cv_robust_um"], color=MUTED, linewidth=1.0)
    ax.scatter(tab["train_robust_um"], yy, s=40, facecolors="none",
               edgecolors="#2a78d6", linewidths=1.5, label="in-sample")
    ax.scatter(tab["cv_robust_um"], yy, s=48, color="#2a78d6", label="cross-validated")
    ax.scatter(tab.loc[rec, "cv_robust_um"], yy[rec.to_numpy()], s=120,
               facecolors="none", edgecolors="#eb6834", linewidths=2.0,
               label="recommended")
    for y, (_, r) in zip(yy, tab.iterrows()):
        ax.annotate(f"{r['cv_robust_um']:.2f} um  ({int(r['params_per_axis'])} terms)",
                    (r["cv_robust_um"], y), xytext=(8, 0), textcoords="offset points",
                    fontsize=8, va="center")
    if noise_sigma_um is not None and np.all(np.isfinite(noise_sigma_um)):
        floor = float(np.sqrt(np.sum(np.square(noise_sigma_um))))
        ax.axvline(floor, color=MUTED, linestyle="--", linewidth=1.0)
        ax.annotate("noise", (floor, yy.max() + 0.5), fontsize=8, color=MUTED,
                    ha="center")
    ax.set_yticks(yy)
    ax.set_yticklabels(tab["model"], fontsize=9)
    ax.set_xlabel("robust residual, 3D (um; 1.4826 MAD per axis)")
    ax.set_xlim(left=0)
    ax.set_ylim(-0.7, len(tab) - 0.2)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.set_title(f"Model ladder, channel {diag.channel}", fontsize=10)
    _style(ax)
    return fig


def residuals(diag) -> plt.Figure:
    """Residual components after the recommended model, against depth."""
    r = diag.residuals
    fig, ax = plt.subplots(figsize=(7.5, 4.0), constrained_layout=True)
    if "depth_um" in r:
        d = r.rename(columns={"rz_um": "dz_um", "ry_um": "dy_um", "rx_um": "dx_um"})
        _profile(ax, d, "depth_um", DISP_COLS, "depth below surface (um)")
        _legend(ax, fontsize=8, frameon=False)
    ax.set_title(f"Residuals after '{diag.recommended}', channel {diag.channel}",
                 fontsize=10)
    return fig


def length_scale(diag, noise_sigma_um: Sequence[float] | None = None) -> plt.Figure:
    """Variogram of the field and cross-validated error of a local field.

    Left: spread of displacement differences between blocks against their
    distance, per component.  The value at short distance bounds the
    measurement noise; the distance where the curves level off is the scale
    the deformation model must resolve.  Right: error of an affine field plus
    a Gaussian-smoothed residual against the smoothing bandwidth, with the
    best global model as reference.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), constrained_layout=True)
    vg = diag.variogram
    ax = axes[0]
    if len(vg):
        for col, comp in (("s_z_um", "dz_um"), ("s_y_um", "dy_um"), ("s_x_um", "dx_um")):
            ax.plot(vg["dist_um"], vg[col], color=COMPONENT_COLORS[comp], linewidth=2.0,
                    marker="o", markersize=4, label=COMPONENT_LABELS[comp])
            ax.annotate(COMPONENT_LABELS[comp], (vg["dist_um"].iloc[-1], vg[col].iloc[-1]),
                        xytext=(4, 0), textcoords="offset points", fontsize=8,
                        va="center")
        if noise_sigma_um is not None:
            for sig, comp in zip(noise_sigma_um, ("dz_um", "dy_um", "dx_um")):
                if np.isfinite(sig):
                    ax.axhline(sig, color=COMPONENT_COLORS[comp], linewidth=0.8,
                               linestyle="--", alpha=0.7)
        L = diag.summary.get("correlation_length_um")
        if L is not None and np.isfinite(L):
            ax.axvline(L, color=MUTED, linewidth=0.8)
            ax.annotate(f"levels off ~{L:.0f} um", (L, ax.get_ylim()[1]), fontsize=8,
                        color=MUTED, xytext=(4, -10), textcoords="offset points")
        ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.set_xlabel("distance between blocks (um)")
    ax.set_ylabel("spread of differences (um)")
    ax.set_ylim(bottom=0)
    ax.set_title("variogram of the residual after the affine fit "
                 "(dashed: measurement noise)", fontsize=9)
    _style(ax)

    ax = axes[1]
    loc = diag.local
    if len(loc):
        ax.plot(loc["bandwidth_um"], loc["cv_robust_um"], color="#2a78d6", linewidth=2.0,
                marker="o", markersize=5, label="affine + local smooth")
        best = loc.loc[loc["cv_robust_um"].idxmin()]
        ax.scatter([best["bandwidth_um"]], [best["cv_robust_um"]], s=120, facecolors="none",
                   edgecolors="#eb6834", linewidths=2.0, zorder=3)
        ax.annotate(f"{best['cv_robust_um']:.2f} um at {best['bandwidth_um']:.0f} um",
                    (best["bandwidth_um"], best["cv_robust_um"]), xytext=(8, -12),
                    textcoords="offset points", fontsize=8)
        ax.set_xscale("log")
    g = diag.table.dropna(subset=["cv_robust_um"])
    if len(g):
        gbest = g.loc[g["cv_robust_um"].idxmin()]
        ax.axhline(gbest["cv_robust_um"], color=MUTED, linestyle="--", linewidth=1.0)
        ax.annotate(f"best global model ({gbest['model']}): {gbest['cv_robust_um']:.2f} um",
                    (ax.get_xlim()[0], gbest["cv_robust_um"]), xytext=(4, 4),
                    textcoords="offset points", fontsize=8, color=MUTED)
    if noise_sigma_um is not None and np.all(np.isfinite(noise_sigma_um)):
        floor = float(np.sqrt(np.sum(np.square(noise_sigma_um))))
        ax.axhline(floor, color=MUTED, linestyle=":", linewidth=1.0)
        ax.annotate(f"noise {floor:.2f} um", (ax.get_xlim()[0], floor),
                    xytext=(4, 4), textcoords="offset points", fontsize=8, color=MUTED)
    ax.set_xlabel("smoothing bandwidth (um)")
    ax.set_ylabel("robust residual, 3D, cross-validated (um)")
    ax.set_ylim(bottom=0)
    ax.set_title("how local must the field be?", fontsize=9)
    _style(ax)
    fig.suptitle(f"Length scale of the displacement field, channel {diag.channel}",
                 fontsize=11)
    return fig


def psf_tuning(table: pd.DataFrame, channel: int) -> plt.Figure:
    """Scored PSF-matching candidates, best first (robust affine residual)."""
    t = table.dropna(subset=["cv_robust_um"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.5, 0.38 * len(t) + 1.4), constrained_layout=True)
    yy = np.arange(len(t))[::-1]
    ax.scatter(t["cv_robust_um"], yy, s=48, color="#2a78d6")
    ax.scatter(t["cv_robust_um"].iloc[:1], yy[:1], s=120, facecolors="none",
               edgecolors="#eb6834", linewidths=2.0)
    for y, (_, r) in zip(yy, t.iterrows()):
        ax.annotate(f"{r['cv_robust_um']:.3f} um  (z {r['cv_z_um']:.2f}, y {r['cv_y_um']:.2f},"
                    f" x {r['cv_x_um']:.2f}; {int(r['inliers'])} inliers)",
                    (r["cv_robust_um"], y), xytext=(8, 0), textcoords="offset points",
                    fontsize=8, va="center")
    ax.set_yticks(yy)
    ax.set_yticklabels(t["blur"], fontsize=8)
    ax.set_xlabel("robust affine residual, 3D, cross-validated (um)")
    ax.set_title(f"PSF matching candidates, channel {channel} (best ringed)", fontsize=10)
    _style(ax)
    return fig


def fiducials(table: pd.DataFrame, model, channel: int) -> plt.Figure:
    """Fiducial pairs: where they are, and how well the affine model fits them.

    Left: top view of the pairs (inliers coloured by their residual to the
    fiducial affine; held-out ones ringed; outliers grey).  Right: residual
    distribution of training and held-out inliers against depth.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), constrained_layout=True)
    ax = axes[0]
    if len(table) and model is not None:
        res = np.linalg.norm(table[DISP_COLS].to_numpy(float)
                             - model(table[["z_um", "y_um", "x_um"]].to_numpy(float)), axis=1)
        inl = table["inlier"].to_numpy(bool)
        hold = table["holdout"].to_numpy(bool)
        lim = max(float(np.percentile(res[inl], 98)) if inl.any() else 1.0, 0.05)
        sc = ax.scatter(table.loc[inl, "x_um"], table.loc[inl, "y_um"], c=res[inl],
                        cmap=SEQUENTIAL, vmin=0, vmax=lim, s=22, linewidths=0)
        ax.scatter(table.loc[inl & hold, "x_um"], table.loc[inl & hold, "y_um"], s=70,
                   facecolors="none", edgecolors="#eb6834", linewidths=1.2, label="held out")
        ax.scatter(table.loc[~inl, "x_um"], table.loc[~inl, "y_um"], marker="x", s=14,
                   color=MUTED, linewidths=0.8, label="outlier")
        cb = fig.colorbar(sc, ax=ax, shrink=0.8, pad=0.01)
        cb.set_label("residual to fiducial affine (um)", fontsize=8)
        cb.ax.tick_params(labelsize=8)
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        ax2 = axes[1]
        d = table.assign(r_um=res)
        for sel, colour, label in ((inl & ~hold, "#2a78d6", "training"),
                                   (inl & hold, "#eb6834", "held out")):
            if sel.any():
                ax2.scatter(d.loc[sel, "depth_um"] if "depth_um" in d else d.loc[sel, "z_um"],
                            d.loc[sel, "r_um"], s=14, color=colour, alpha=0.7, label=label,
                            linewidths=0)
        ax2.set_xlabel("depth below surface (um)" if "depth_um" in d else "z (um)")
        ax2.set_ylabel("residual, 3D (um)")
        ax2.set_ylim(bottom=0)
        ax2.legend(fontsize=8, frameon=False)
        ax2.set_title("residuals to the fiducial affine", fontsize=9)
        _style(ax2)
    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title("fiducial pairs, top view", fontsize=9)
    _style(ax)
    n_in = int(table["inlier"].sum()) if len(table) else 0
    fig.suptitle(f"Fiducials, channel {channel}: {len(table)} pairs, {n_in} inliers",
                 fontsize=11)
    return fig


def field_fit(fld, report: dict, cv: pd.DataFrame, meas: pd.DataFrame,
              channel: int) -> plt.Figure:
    """Smoothing choice, the local part of the field, and the held-out check.

    Left: cross-validated score against the smoothing weight lambda (1 =
    residuals at the noise level of their source).  Middle: the local
    (B-spline) part of the field in a top view at the median depth of the
    measurements -- colour the z component, arrows the lateral ones.  Right:
    held-out residuals (RMS clipped at 3 SD) under affine only and under the
    full field, per source and axis.
    """
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.0, 1.4, 1.1]})
    ax = axes[0]
    if len(cv):
        ax.plot(cv["lambda"], cv["cv_score"], color="#2a78d6", linewidth=2.0, marker="o",
                markersize=5)
        sel = cv[cv["lambda"] == report["lambda"]]
        ax.scatter(sel["lambda"], sel["cv_score"], s=120, facecolors="none",
                   edgecolors="#eb6834", linewidths=2.0, zorder=3)
        ax.set_xscale("log")
    ax.set_xlabel("smoothing weight lambda")
    ax.set_ylabel("cross-validated score (1 = noise level)")
    ax.set_title("smoothing by cross-validation", fontsize=9)
    _style(ax)

    ax = axes[1]
    pos = meas[["z_um", "y_um", "x_um"]].to_numpy(float)
    if len(pos):
        z0 = float(np.median(pos[:, 0]))
        ys = np.linspace(pos[:, 1].min(), pos[:, 1].max(), 40)
        xs = np.linspace(pos[:, 2].min(), pos[:, 2].max(), 40)
        Y, X = np.meshgrid(ys, xs, indexing="ij")
        pts = np.stack([np.full(Y.size, z0), Y.ravel(), X.ravel()], 1)
        loc = fld.local_part(pts).reshape(*Y.shape, 3)
        lim = max(float(np.percentile(np.abs(loc[..., 0]), 99)), 0.05)
        im = ax.pcolormesh(X, Y, loc[..., 0], cmap=DIVERGING, vmin=-lim, vmax=lim,
                           shading="auto")
        step = 4
        lat = max(float(np.percentile(np.hypot(loc[..., 1], loc[..., 2]), 99)), 1e-3)
        scale = 0.06 * (xs[-1] - xs[0]) / lat
        ax.quiver(X[::step, ::step], Y[::step, ::step], loc[::step, ::step, 2] * scale,
                  loc[::step, ::step, 1] * scale, angles="xy", scale_units="xy", scale=1.0,
                  width=0.003, color="#0b0b0b", alpha=0.8)
        near = np.abs(pos[:, 0] - z0) < 0.5 * float(np.ptp(pos[:, 0])) / 4 + 1
        ax.scatter(pos[near, 2], pos[near, 1], s=4, color=MUTED, linewidths=0)
        cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.01)
        cb.set_label("local dz (um)", fontsize=8)
        cb.ax.tick_params(labelsize=8)
        ax.set_title(f"local part at z = {z0:.0f} um (arrows: lateral, longest "
                     f"{lat:.2f} um)", fontsize=9)
        ax.set_aspect("equal")
        ax.invert_yaxis()
    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")
    _style(ax)

    ax = axes[2]
    rows = []
    for src in ("block", "fiducial"):
        a = report.get("holdout_affine_only", {}).get(src)
        f = report.get("holdout", {}).get(src)
        if a and f:
            for i, axis in enumerate("zyx"):
                rows.append((f"{src} {axis} (n={f['n']})", a["wrms_um"][i], f["wrms_um"][i]))
    if rows:
        yy = np.arange(len(rows))[::-1]
        for y, (label, a, f) in zip(yy, rows):
            ax.plot([a, f], [y, y], color=MUTED, linewidth=1.0)
        ax.scatter([r[1] for r in rows], yy, s=40, facecolors="none", edgecolors="#2a78d6",
                   linewidths=1.5, label="affine only")
        ax.scatter([r[2] for r in rows], yy, s=48, color="#2a78d6", label="affine + spline")
        ax.set_yticks(yy)
        ax.set_yticklabels([r[0] for r in rows], fontsize=8)
        _legend(ax, fontsize=8, frameon=False, loc="lower right")
    ax.set_xlabel("held-out residual, RMS clipped at 3 SD (um)")
    ax.set_xlim(left=0)
    ax.set_title("held-out measurements", fontsize=9)
    _style(ax)
    fig.suptitle(f"Field fit, channel {channel}: lambda {report['lambda']:g}, control "
                 f"spacing {report['lattice']['spacing_um'][0]:.0f} um", fontsize=11)
    return fig
