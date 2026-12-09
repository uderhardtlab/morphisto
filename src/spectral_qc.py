"""
src/spectral_qc.py
Quality-control plots for spectral unmixing: residuals, SAM, cross-correlation.

All public plot functions accept a pre-computed numpy array (*measured*)
instead of a Dask volume, avoiding redundant ``.compute()`` calls.
"""

from __future__ import annotations
import numpy as np
import dask.array as da
import matplotlib.pyplot as plt
import seaborn as sns


# -- helpers -------------------------------------------------------------------

def materialize(volume: da.Array | np.ndarray) -> np.ndarray:
    """Ensure we have a concrete numpy array (C, Z, Y, X) float32."""
    if isinstance(volume, da.Array):
        return volume.compute().astype(np.float32)
    return volume.astype(np.float32)


# -- metrics -------------------------------------------------------------------

def residuals(
    measured: np.ndarray, A: np.ndarray, unmixed: np.ndarray,
) -> np.ndarray:
    """
    (C, Z, Y, X) residual array (measured - reconstructed).

    Parameters
    ----------
    measured : np.ndarray
        (C, Z, Y, X) observed volume (pre-computed).
    """
    M, Z, Y, X = unmixed.shape
    recon = (A @ unmixed.reshape(M, -1)).reshape(-1, Z, Y, X)
    return measured - recon


def spectral_angle_map(
    measured: np.ndarray, A: np.ndarray, unmixed: np.ndarray,
) -> np.ndarray:
    """
    Per-voxel spectral angle in radians (Z, Y, X). Lower = better fit.

    Parameters
    ----------
    measured : np.ndarray
        (C, Z, Y, X) observed volume (pre-computed).
    """
    M, Z, Y, X = unmixed.shape
    recon = A @ unmixed.reshape(M, -1)  # (C, n_vox)
    meas = measured.reshape(-1, Z * Y * X).astype(np.float32)
    dot = (meas * recon).sum(axis=0)
    norm = np.linalg.norm(meas, axis=0) * np.linalg.norm(recon, axis=0)
    return np.arccos(np.clip(dot / (norm + 1e-12), -1, 1)).reshape(Z, Y, X)


def median_sam_deg(sam: np.ndarray) -> float:
    """Median spectral angle in degrees."""
    return float(np.median(sam) * 180 / np.pi)


# -- plots ---------------------------------------------------------------------

def plot_mip_comparison(
    mips_raw: np.ndarray,
    results: dict[str, np.ndarray],
    channel_names: list[str],
    fluorophore_labels: list[str],
) -> None:
    """Grid: rows = fluorophores, columns = [RAW] + methods."""
    methods = list(results.keys())
    n_fl = len(fluorophore_labels)
    n_cols = 1 + len(methods) * 2  # RAW + (method + diff) per method
    fig, axes = plt.subplots(
        n_fl, n_cols,
        figsize=(3.2 * n_cols, 3.5 * n_fl),
    )
    if n_fl == 1:
        axes = axes[np.newaxis, :]

    for row, fl in enumerate(fluorophore_labels):
        # Find matching raw channel (case-insensitive)
        raw = None
        for ci, cn in enumerate(channel_names):
            if cn.lower() == fl.lower():
                raw = mips_raw[ci]
                break
        if raw is not None:
            p2, p98 = np.percentile(raw, [2, 98])
        else:
            # No raw match -- auto-contrast from first unmixed method
            first_method = methods[0]
            _mip0 = results[first_method][row].max(axis=0)
            _nz = _mip0[_mip0 > 0]
            p2, p98 = (float(np.percentile(_nz, [2, 98])[0]),
                       float(np.percentile(_nz, [2, 98])[1])) if _nz.size > 0 else (0, 1)

        ax = axes[row, 0]
        if raw is not None:
            ax.imshow(raw, cmap="inferno", vmin=p2, vmax=p98)
            ax.set_title(f"{fl}\nRAW", fontsize=9)
        else:
            ax.set_title(f"{fl}\n(no RAW)", fontsize=9, color="#999999")
        ax.axis("off")

        for mi, method in enumerate(methods):
            mip = results[method][row].max(axis=0)

            # Unmixed channel
            ax = axes[row, 1 + mi * 2]
            ax.imshow(mip, cmap="inferno", vmin=p2, vmax=p98)
            ax.set_title(f"{method}", fontsize=9)
            ax.axis("off")

            # Difference image (RAW - method)
            ax = axes[row, 2 + mi * 2]
            if raw is not None:
                diff = raw.astype(float) - mip.astype(float)
                d_abs = np.abs(diff).max()
                if d_abs < 1:
                    d_abs = 1
                ax.imshow(diff, cmap="RdBu_r", vmin=-d_abs, vmax=d_abs)
                ax.set_title(f"RAW-{method}", fontsize=8)
            else:
                ax.set_title(f"(no RAW)", fontsize=8, color="#999999")
            ax.axis("off")

    plt.suptitle("MIP comparison: RAW | unmixed | difference (blue=removed, red=added)",
                 fontsize=11, y=1.01)
    plt.tight_layout()
    return fig


def plot_residuals(
    measured: np.ndarray,
    A: np.ndarray,
    results: dict[str, np.ndarray],
    channel_names: list[str],
) -> None:
    """
    Grid: rows = methods, columns = channels. RdBu_r with symmetric vmax.

    Parameters
    ----------
    measured : np.ndarray
        (C, Z, Y, X) pre-computed observed volume.
    """
    methods = list(results.keys())
    C = len(channel_names)
    fig, axes = plt.subplots(
        len(methods), C,
        figsize=(3.2 * C, 3.2 * len(methods)),
    )
    if len(methods) == 1:
        axes = axes[np.newaxis, :]

    for row, method in enumerate(methods):
        resid = residuals(measured, A, results[method])
        rms = np.sqrt((resid ** 2).mean(axis=(1, 2, 3)))
        for col in range(C):
            ax = axes[row, col]
            mip = resid[col].max(axis=0)
            vmax = np.percentile(np.abs(mip), 98)
            ax.imshow(mip, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            ax.set_title(
                f"{method} | {channel_names[col]}\nRMS={rms[col]:.1f}",
                fontsize=8,
            )
            ax.axis("off")

    plt.suptitle("Residuals (measured - reconstructed)", fontsize=12, y=1.01)
    plt.tight_layout()
    return fig


def plot_sam(
    measured: np.ndarray,
    A: np.ndarray,
    results: dict[str, np.ndarray],
) -> dict[str, float]:
    """
    One panel per method; returns {method: median_sam_deg}.

    Parameters
    ----------
    measured : np.ndarray
        (C, Z, Y, X) pre-computed observed volume.
    """
    methods = list(results.keys())
    fig, axes = plt.subplots(1, len(methods), figsize=(5 * len(methods), 4.5))
    if len(methods) == 1:
        axes = [axes]

    scores = {}
    for ax, method in zip(axes, methods):
        sam = spectral_angle_map(measured, A, results[method])
        med = median_sam_deg(sam)
        scores[method] = med
        im = ax.imshow(sam.max(axis=0), cmap="hot_r", vmin=0, vmax=np.pi / 4)
        plt.colorbar(im, ax=ax, fraction=0.046, label="angle (rad)")
        ax.set_title(f"{method}\nMedian SAM: {med:.1f} deg", fontsize=11)
        ax.axis("off")

    plt.suptitle("Spectral Angle Map -- lower = better", fontsize=13)
    plt.tight_layout()
    return fig, scores


def _phasor_coords(spectra: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    1st-harmonic phasor transform.

    Parameters
    ----------
    spectra : (C, N) float array -- C channels, N pixels/spectra.

    Returns
    -------
    G, S : (N,) arrays -- real and imaginary phasor coordinates.
    """
    C = spectra.shape[0]
    n = np.arange(C, dtype=np.float64)
    cos_basis = np.cos(2 * np.pi * n / C)[:, None]  # (C, 1)
    sin_basis = np.sin(2 * np.pi * n / C)[:, None]
    total = spectra.sum(axis=0) + 1e-12
    G = (spectra * cos_basis).sum(axis=0) / total
    S = (spectra * sin_basis).sum(axis=0) / total
    return G.astype(np.float32), S.astype(np.float32)


def _phasor_ref(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Phasor coordinates for each column (fluorophore) of the mixing matrix."""
    return _phasor_coords(A)  # A is (C, M)


def plot_phasor(
    measured: np.ndarray,
    A: np.ndarray,
    results: dict[str, np.ndarray],
    fluorophore_labels: list[str],
    subsample: int = 200_000,
    matrix_label: str = "measured",
) -> plt.Figure:
    """
    Spectral phasor plot: raw, reconstructed, and color-coded by dominant
    fluorophore.

    Parameters
    ----------
    measured : (C, Z, Y, X) pre-computed observed volume.
    A : (C, M) mixing matrix.
    results : {method: (M, Z, Y, X)} unmixed abundances.
    fluorophore_labels : length-M label list.
    subsample : max voxels to plot (random sample for speed).
    """
    import logging
    log = logging.getLogger(__name__)

    methods = list(results.keys())
    n_methods = len(methods)
    n_panels = 3 + n_methods  # raw + reconstructed(s) + residual + dominant
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5.5))

    C, Z, Y, X = measured.shape
    N = Z * Y * X
    meas_flat = measured.reshape(C, N).astype(np.float32)

    # Brightness filter: skip near-zero voxels
    brightness = meas_flat.sum(axis=0)
    bright_mask = brightness > np.percentile(brightness, 10)
    bright_idx = np.where(bright_mask)[0]

    # Subsample for plotting speed
    rng = np.random.default_rng(42)
    if len(bright_idx) > subsample:
        sel = rng.choice(bright_idx, subsample, replace=False)
    else:
        sel = bright_idx

    # Reference phasor positions
    G_ref, S_ref = _phasor_ref(A)

    # Print reference coordinates for diagnostics
    for k, lbl in enumerate(fluorophore_labels):
        log.info("Phasor ref %-15s  G=%+.3f  S=%+.3f", lbl, G_ref[k], S_ref[k])

    # Colormap for fluorophores -- use tab10 indices directly for max contrast
    cmap_tab = plt.cm.tab10
    fl_colors = [cmap_tab(i) for i in range(len(fluorophore_labels))]

    from matplotlib.colors import LogNorm, LinearSegmentedColormap
    _cyan_hot = LinearSegmentedColormap.from_list(
        "cyan_hot", ["#004455", "#00aacc", "#00ffff", "#aaffff", "#ffffff"])

    # Auto-range from data + reference positions (with padding)
    G_meas, S_meas = _phasor_coords(meas_flat[:, sel])
    all_G = np.concatenate([G_meas, G_ref])
    all_S = np.concatenate([S_meas, S_ref])
    g_lo, g_hi = float(np.percentile(all_G, 0.5)), float(np.percentile(all_G, 99.5))
    s_lo, s_hi = float(np.percentile(all_S, 0.5)), float(np.percentile(all_S, 99.5))
    pad_g = max((g_hi - g_lo) * 0.1, 0.05)
    pad_s = max((s_hi - s_lo) * 0.1, 0.05)
    prange = [[g_lo - pad_g, g_hi + pad_g], [s_lo - pad_s, s_hi + pad_s]]

    def _repel_labels(G_pts, S_pts, labels, ax, colors):
        """Place labels outward from data center so dots sit between."""
        # Center of all reference points
        gc = float(np.mean(G_pts))
        sc = float(np.mean(S_pts))
        for k, lbl in enumerate(labels):
            gk, sk = float(G_pts[k]), float(S_pts[k])
            # Direction from centroid through this dot -> outward
            dg, ds = gk - gc, sk - sc
            norm = max(np.sqrt(dg**2 + ds**2), 1e-6)
            # Offset in display points, pushed outward
            off_pts = 18
            dx = dg / norm * off_pts
            dy = ds / norm * off_pts
            ax.plot(gk, sk, 'o', color=colors[k],
                    markersize=16, markeredgecolor='white',
                    markeredgewidth=2.5, zorder=10)
            ha = 'left' if dx > 0 else 'right'
            ax.annotate(lbl, (gk, sk), fontsize=9,
                        fontweight='bold', color=colors[k],
                        textcoords='offset points', xytext=(dx, dy),
                        ha=ha, va='center',
                        arrowprops=dict(arrowstyle='-', color='#ffee00',
                                        lw=0.7, alpha=0.5),
                        bbox=dict(boxstyle='round,pad=0.2', fc='white',
                                  alpha=0.9, edgecolor=colors[k], lw=0.5),
                        zorder=11)

    def _density_panel(ax, G, S, title, color=None):
        """2D histogram density (log-scaled) or per-point color scatter."""
        if color is None:
            ax.hist2d(G, S, bins=256, cmap=_cyan_hot, norm=LogNorm(),
                      range=prange, cmin=1)
            ax.set_facecolor("black")
        else:
            ax.scatter(G, S, c=color, s=1.0, alpha=0.25, rasterized=True,
                       edgecolors="none")
            ax.set_xlim(*prange[0])
            ax.set_ylim(*prange[1])
            ax.set_facecolor("#f0f0f0")
        # Connector lines between all reference pairs (thickness ~ overlap)
        overlap = A.T @ A
        for ki in range(len(fluorophore_labels)):
            for kj in range(ki + 1, len(fluorophore_labels)):
                ov = float(overlap[ki, kj])
                lw = 0.5 + ov * 5
                coords = [G_ref[ki], G_ref[kj]], [S_ref[ki], S_ref[kj]]
                ax.plot(*coords, '-', color='black', linewidth=lw + 1,
                        alpha=0.7, zorder=9, solid_capstyle='round')
                ax.plot(*coords, '-', color='#ffee00', linewidth=lw,
                        alpha=0.9, zorder=9, solid_capstyle='round')
        _repel_labels(G_ref, S_ref, fluorophore_labels, ax, fl_colors)
        # Universal semicircle
        theta = np.linspace(0, np.pi, 200)
        ax.plot(0.5 * np.cos(theta), 0.5 * np.sin(theta),
                '--', color='gray', alpha=0.5, linewidth=0.8)
        ax.set_xlabel("G (cos)", fontsize=9)
        ax.set_ylabel("S (sin)", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")

    # Panel 1: Raw phasor (label reflects matrix source)
    _density_panel(axes[0], G_meas, S_meas, f"Raw ({matrix_label})")

    # Panels 2..N+1: Reconstructed phasor per method
    for mi, method in enumerate(methods):
        M = results[method].shape[0]
        unmixed_flat = results[method].reshape(M, N)
        recon = A @ unmixed_flat[:, sel]  # (C, n_sel)
        G_rec, S_rec = _phasor_coords(recon)
        _density_panel(axes[1 + mi], G_rec, S_rec, f"Reconstructed ({method})")

    # Residual phasor: displacement from raw to reconstructed (first method)
    method0 = methods[0]
    M0 = results[method0].shape[0]
    unmixed0 = results[method0].reshape(M0, N)
    recon0 = A @ unmixed0[:, sel]
    G_rec0, S_rec0 = _phasor_coords(recon0)
    dG = G_meas - G_rec0
    dS = S_meas - S_rec0
    dist = np.sqrt(dG**2 + dS**2)
    # Color by displacement magnitude: small=dim, large=bright
    from matplotlib.colors import Normalize
    _norm = Normalize(vmin=0, vmax=float(np.percentile(dist, 95)))
    _cmap_res = plt.cm.hot
    res_colors = _cmap_res(_norm(dist))
    ax_res = axes[1 + n_methods]
    ax_res.scatter(dG, dS, c=res_colors, s=1.0, alpha=0.3,
                   rasterized=True, edgecolors="none")
    ax_res.set_facecolor("black")
    ax_res.axhline(0, color='gray', alpha=0.3, lw=0.5)
    ax_res.axvline(0, color='gray', alpha=0.3, lw=0.5)
    med_dist = float(np.median(dist))
    ax_res.set_xlabel("dG (cos)", fontsize=9)
    ax_res.set_ylabel("dS (sin)", fontsize=9)
    ax_res.set_title(f"Residual phasor ({method0})\nmedian dist={med_dist:.3f}",
                     fontsize=10)
    ax_res.set_aspect("equal")

    # Last panel: color-coded by dominant fluorophore (first method)
    unmixed_sel = unmixed0[:, sel]
    dominant = unmixed_sel.argmax(axis=0)  # (n_sel,)
    pt_colors = np.array([fl_colors[d] for d in dominant])
    _density_panel(axes[-1], G_meas, S_meas,
                   f"Dominant fluorophore ({method0})", color=pt_colors)

    plt.suptitle("Spectral Phasor Analysis (1st harmonic)", fontsize=13, y=1.01)
    plt.tight_layout()
    return fig


def plot_cross_correlation(
    mips_raw: np.ndarray,
    results: dict[str, np.ndarray],
    channel_names: list[str],
    fluorophore_labels: list[str],
) -> None:
    """Cross-channel correlation heatmaps for raw + each unmixing method."""
    methods = list(results.keys())
    fig, axes = plt.subplots(
        1, 1 + len(methods),
        figsize=(4.8 * (1 + len(methods)), 4.5),
    )

    def _corrmat(arr2d):
        flat = arr2d.reshape(arr2d.shape[0], -1).astype(float)
        return np.corrcoef(flat)

    kw = dict(
        annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
        annot_kws={"size": 8}, linewidths=0.4,
    )
    sns.heatmap(
        _corrmat(mips_raw), ax=axes[0],
        xticklabels=channel_names, yticklabels=channel_names, **kw,
    )
    axes[0].set_title("Raw channels (off-diag = bleed-through)")

    for ax, method in zip(axes[1:], methods):
        mips_u = results[method].max(axis=1)
        sns.heatmap(
            _corrmat(mips_u), ax=ax,
            xticklabels=fluorophore_labels,
            yticklabels=fluorophore_labels, **kw,
        )
        ax.set_title(f"{method} (off-diag = pixel co-localization)")

    plt.suptitle(
        "Cross-channel correlation",
        fontsize=12,
    )
    plt.tight_layout()
    return fig


# -- panel metrics (collection efficiency + crosstalk %) -----------------------

def compute_panel_metrics(
    A: np.ndarray,
    fluorophore_labels: list[str],
    channel_names: list[str],
) -> dict:
    """
    Per-fluorophore collection efficiency and pairwise crosstalk percentages.

    Parameters
    ----------
    A : np.ndarray
        (C, M) L2-normalised mixing matrix.
    fluorophore_labels : list[str]
        M fluorophore labels.
    channel_names : list[str]
        C detector channel names.

    Returns
    -------
    dict
        ``efficiency`` : (M,) percent of total emission captured by assigned
        detector.  ``crosstalk_matrix`` : (M, M) percent of fluorophore j
        landing in fluorophore i's assigned channel.  ``assigned_channels`` :
        (M,) int indices.  ``worst_pair`` : (label_i, label_j, value).
        ``condition`` : float.
    """
    M = A.shape[1]
    assigned = A.argmax(axis=0)  # best detector per fluorophore
    col_totals = A.sum(axis=0) + 1e-12  # (M,)

    efficiency = np.array(
        [A[assigned[j], j] / col_totals[j] * 100 for j in range(M)]
    )

    # crosstalk[i, j] = % of fluorophore j's total signal in fluorophore i's
    # assigned channel
    xtalk = np.zeros((M, M))
    for i in range(M):
        for j in range(M):
            xtalk[i, j] = A[assigned[i], j] / col_totals[j] * 100

    # Worst off-diagonal pair
    off = xtalk.copy()
    np.fill_diagonal(off, 0)
    wi, wj = np.unravel_index(off.argmax(), off.shape)
    worst_pair = (fluorophore_labels[wi], fluorophore_labels[wj], float(off[wi, wj]))

    return {
        "efficiency": efficiency,
        "crosstalk_matrix": xtalk,
        "assigned_channels": assigned,
        "worst_pair": worst_pair,
        "condition": float(np.linalg.cond(A)),
    }


def plot_panel_metrics(
    metrics: dict,
    fluorophore_labels: list[str],
    channel_names: list[str],
) -> plt.Figure:
    """
    Three-panel figure: collection efficiency, crosstalk heatmap, summary.

    Parameters
    ----------
    metrics : dict
        Output of :func:`compute_panel_metrics`.
    fluorophore_labels : list[str]
        M fluorophore labels.
    channel_names : list[str]
        C detector channel names.
    """
    fig, (ax_eff, ax_xt, ax_txt) = plt.subplots(1, 3, figsize=(18, 5))

    M = len(fluorophore_labels)
    eff = metrics["efficiency"]
    xtalk = metrics["crosstalk_matrix"]

    # -- Panel 1: collection efficiency bar chart --
    colors = [plt.cm.tab10(j) for j in range(M)]
    ax_eff.barh(range(M), eff, color=colors, edgecolor="gray", height=0.6)
    ax_eff.axvline(30, color="red", linestyle="--", alpha=0.6, label="30% threshold")
    ax_eff.set_yticks(range(M))
    ax_eff.set_yticklabels(fluorophore_labels, fontsize=10)
    ax_eff.set_xlabel("Collection efficiency (%)", fontsize=10)
    ax_eff.set_title("Per-fluorophore collection efficiency", fontsize=11)
    ax_eff.legend(fontsize=9)
    ax_eff.set_xlim(0, 100)

    # -- Panel 2: crosstalk heatmap --
    mask_diag = np.eye(M, dtype=bool)
    sns.heatmap(
        xtalk, annot=True, fmt=".1f", cmap="rocket_r",
        vmin=0, ax=ax_xt, linewidths=0.5, mask=mask_diag,
        xticklabels=fluorophore_labels,
        yticklabels=fluorophore_labels,
        annot_kws={"size": 9},
    )
    ax_xt.set_title("Crosstalk (% of source signal)", fontsize=11)
    ax_xt.set_xlabel("Source fluorophore")
    ax_xt.set_ylabel("Receiving channel (assigned to)")

    # -- Panel 3: summary text --
    ax_txt.axis("off")
    wp = metrics["worst_pair"]
    cond = metrics["condition"]
    assigned = metrics["assigned_channels"]
    lines = [
        f"Condition number: {cond:.1f}",
        "",
        f"Worst crosstalk pair:",
        f"  {wp[1]} -> {wp[0]}'s channel = {wp[2]:.1f}%",
        "",
        "Channel assignments:",
    ]
    for j, label in enumerate(fluorophore_labels):
        ch = channel_names[assigned[j]] if assigned[j] < len(channel_names) else f"#{assigned[j]}"
        lines.append(f"  {label}: {ch} ({eff[j]:.0f}%)")

    if cond > 50:
        lines += ["", "Consider Tikhonov regularisation."]
    elif any(eff < 30):
        low = [fluorophore_labels[j] for j in range(M) if eff[j] < 30]
        lines += ["", f"Low efficiency: {', '.join(low)}"]

    ax_txt.text(0.05, 0.95, "\n".join(lines), va="top", fontsize=10,
                family="monospace", transform=ax_txt.transAxes)
    ax_txt.set_title("Summary", fontsize=11)

    plt.tight_layout()
    return fig
