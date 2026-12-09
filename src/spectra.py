"""
src/spectra.py
Reference spectrum extraction and mixing-matrix construction.
"""

from __future__ import annotations
import logging
import numpy as np
import dask.array as da
import matplotlib.pyplot as plt
import seaborn as sns

log = logging.getLogger(__name__)


# -- helpers -------------------------------------------------------------------

def _trimmed_mean(arr, axis, low=10, high=90):
    """Mean of values between low and high percentiles along axis."""
    lo = np.percentile(arr, low, axis=axis, keepdims=True)
    hi = np.percentile(arr, high, axis=axis, keepdims=True)
    mask = (arr >= lo) & (arr <= hi)
    # Per-row (per-channel) trimmed mean
    out = np.where(mask, arr, 0).sum(axis=axis) / np.maximum(mask.sum(axis=axis), 1)
    return out


# -- ROI extraction ------------------------------------------------------------

def extract_bbox(
    volume: da.Array,
    bbox: list[int],
    percentile_threshold: float = 50.0,
) -> np.ndarray:
    """
    Robust reference spectrum from a bounding-box ROI.

    Computes the median spectrum across voxels whose total intensity
    exceeds *percentile_threshold* of all voxels in the ROI, suppressing
    background contamination.

    Parameters
    ----------
    volume : da.Array
        (C, Z, Y, X) lazy volume.
    bbox : list[int]
        [z0, z1, y0, y1, x0, x1].
    percentile_threshold : float
        Percentile of total-intensity below which voxels are discarded.
        Set to 0 to use all voxels (equivalent to old behaviour but with
        median instead of mean).
    """
    z0, z1, y0, y1, x0, x1 = bbox
    log.info("  extract_bbox: z=%d:%d y=%d:%d x=%d:%d  vol_shape=%s",
             z0, z1, y0, y1, x0, x1, volume.shape)
    slab = volume[:, z0:z1, y0:y1, x0:x1].compute().astype(np.float64)
    log.info("  slab shape=%s, min=%.1f, max=%.1f, sum=%.1f",
             slab.shape, slab.min(), slab.max(), slab.sum())
    C = slab.shape[0]
    flat = slab.reshape(C, -1)  # (C, N)

    # Threshold: keep only bright voxels
    total = flat.sum(axis=0)
    cutoff = np.percentile(total, percentile_threshold)
    mask = total > cutoff
    if mask.sum() < 3:
        log.warning(
            "ROI %s: only %d voxels above threshold, using all",
            bbox, mask.sum(),
        )
        mask = np.ones(flat.shape[1], dtype=bool)

    bright = flat[:, mask]
    # Trimmed mean rejects hot pixels and bleed-through outliers
    result = _trimmed_mean(bright, axis=1)
    log.info("  threshold=%.1f, %d/%d voxels kept, per-channel mean=%s",
             cutoff, mask.sum(), flat.shape[1], result.round(1))
    return result


def extract_napari_shapes(
    shape_layers: dict,
    volume: da.Array,
    percentile_threshold: float = 75.0,
) -> dict[str, np.ndarray]:
    """
    Extract spectra from a {label: napari ShapesLayer} dict.

    Handles both 3D shapes (Z, Y, X -- drawn on individual slices)
    and 2D shapes (Y, X -- drawn on MIPs).  For 3D shapes the Z
    range is taken from the drawn coordinates; for 2D shapes the
    full Z extent of the volume is used.
    """
    full_z = volume.shape[1]
    spectra = {}
    from skimage.draw import polygon as draw_polygon

    for label, sl in shape_layers.items():
        if not sl.data:
            log.warning("No shape for '%s' -- skipped", label)
            continue

        n_shapes = len(sl.data)
        log.info("  %s: %d shapes, layer_scale=%s",
                 label, n_shapes, np.array(sl.scale))
        log.info("  volume shape: %s", volume.shape)

        # Process each shape separately and pool bright voxels
        # (avoids dilution from empty space between scattered ROIs)
        all_bright = []  # list of (C, N_bright) arrays
        for si, shape_coords in enumerate(sl.data):
            coords = np.array(shape_coords)
            ndim = coords.shape[1]
            if ndim == 3:
                z0 = max(int(coords[:, 0].min()), 0)
                z1 = min(int(coords[:, 0].max()) + 1, full_z)
                yx = coords[:, 1:]
            else:
                z0, z1 = 0, full_z
                yx = coords

            y0, x0 = yx.min(axis=0).astype(int).clip(0)
            y1 = min(int(yx[:, 0].max()) + 1, volume.shape[2])
            x1 = min(int(yx[:, 1].max()) + 1, volume.shape[3])

            slab = volume[:, z0:z1, y0:y1, x0:x1].compute().astype(np.float64)
            if slab.size == 0:
                continue
            C = slab.shape[0]
            flat = slab.reshape(C, -1)

            # Keep bright voxels from this shape
            total = flat.sum(axis=0)
            cutoff = np.percentile(total, percentile_threshold)
            bright = flat[:, total > cutoff]
            if bright.shape[1] > 0:
                all_bright.append(bright)
            log.info("    shape %d: z=%d:%d y=%d:%d x=%d:%d -> %d bright voxels",
                     si, z0, z1, y0, y1, x0, x1, bright.shape[1])

        if not all_bright:
            log.warning("  %s: no bright voxels found in any shape", label)
            spectra[label] = np.zeros(volume.shape[0])
        else:
            pooled = np.concatenate(all_bright, axis=1)  # (C, total_bright)
            spectra[label] = _trimmed_mean(pooled, axis=1)
            log.info("  %s result: %d bright voxels pooled, mean=%s",
                     label, pooled.shape[1], spectra[label].round(1))

    return spectra


# -- mixing matrix -------------------------------------------------------------

def build_mixing_matrix(
    spectra: dict[str, np.ndarray],
    ordered_labels: list[str],
    include_background: bool = False,
) -> tuple[np.ndarray, list[str], float]:
    """
    Stack reference spectra into A (n_detectors x n_fluorophores).

    Each column is L2-normalised. Validates that all labels exist in
    *spectra* and raises on missing keys.

    Parameters
    ----------
    spectra : dict[str, np.ndarray]
        {label: spectrum} from ROI extraction.
    ordered_labels : list[str]
        Fluorophore labels in desired column order.
    include_background : bool
        If True, append a constant-1 column (L2-normalised) to absorb
        detector dark current / baseline offset. The label ``"_background"``
        is appended to *ordered_labels*.

    Returns
    -------
    A : np.ndarray
        (C, M) or (C, M+1) mixing matrix.
    ordered_labels : list[str]
        Fluorophore labels in column order.
    cond : float
        Condition number of A.
    """
    missing = [l for l in ordered_labels if l not in spectra]
    if missing:
        raise KeyError(
            f"Labels not found in spectra dict: {missing}. "
            f"Available: {list(spectra.keys())}"
        )

    cols = np.column_stack([spectra[l] for l in ordered_labels]).astype(float)
    norms = np.linalg.norm(cols, axis=0, keepdims=True)
    A = cols / np.where(norms == 0, 1, norms)

    if include_background:
        C = A.shape[0]
        bg_col = np.ones((C, 1), dtype=float)
        bg_col /= np.linalg.norm(bg_col)
        A = np.hstack([A, bg_col])
        ordered_labels = list(ordered_labels) + ["_background"]

    cond = float(np.linalg.cond(A))
    return A, ordered_labels, cond


def subset_matrix(
    A: np.ndarray,
    fluorophore_labels: list[str],
    include_mask: np.ndarray,
) -> tuple[np.ndarray, list[str], float]:
    """
    Select a subset of columns from *A* based on a boolean mask.

    Parameters
    ----------
    A : np.ndarray
        (C, M) mixing matrix (columns already L2-normalised).
    fluorophore_labels : list[str]
        M fluorophore labels matching columns of *A*.
    include_mask : np.ndarray
        Boolean array of length M.  True = keep, False = exclude.

    Returns
    -------
    A_sub : np.ndarray
        (C, M') subset mixing matrix.
    labels_sub : list[str]
        Labels for included fluorophores.
    cond : float
        Condition number of *A_sub*.

    Raises
    ------
    ValueError
        If fewer than 2 columns remain.
    """
    mask = np.asarray(include_mask, dtype=bool)
    if mask.sum() < 2:
        raise ValueError(
            f"At least 2 fluorophores required; only {mask.sum()} selected."
        )
    A_sub = A[:, mask]
    labels_sub = [l for l, m in zip(fluorophore_labels, mask) if m]
    cond = float(np.linalg.cond(A_sub))
    return A_sub, labels_sub, cond


# -- diagnostics ---------------------------------------------------------------

def plot_spectra_and_overlap(
    A: np.ndarray,
    detector_names: list[str],
    fluorophore_labels: list[str],
    cond: float | None = None,
) -> None:
    """Three-panel figure: spectra (full row), overlap heatmap + phasor (row 2)."""
    import matplotlib.gridspec as gridspec
    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(2, 4, height_ratios=[1, 1], hspace=0.35, wspace=0.3,
                           width_ratios=[3, 1, 2, 2])
    ax_spec = fig.add_subplot(gs[0, :3])  # top row: spectra (3/4 width)
    ax_leg  = fig.add_subplot(gs[0, 3])   # top row: legend panel (1/4 width)
    ax_heat = fig.add_subplot(gs[1, :2])  # bottom left
    ax_phas = fig.add_subplot(gs[1, 2:])  # bottom right

    ax = ax_spec
    n_det = len(detector_names)
    cmap_tab = plt.cm.tab10

    # Sort channels by wavelength for display (parse lo_nm from names like "tom20 (502-541nm)")
    import re
    def _parse_lo_nm(name):
        m = re.search(r'\((\d+)', name)
        return int(m.group(1)) if m else 0
    sort_idx = sorted(range(n_det), key=lambda i: _parse_lo_nm(detector_names[i]))
    sorted_names = [detector_names[i] for i in sort_idx]
    A_sorted = A[sort_idx, :]  # reorder rows for display only

    x = np.arange(n_det)
    for j, label in enumerate(fluorophore_labels):
        color = cmap_tab(j)
        y = A_sorted[:, j]
        ax.fill_between(x, 0, y, alpha=0.15, color=color)
        ax.plot(x, y, color=color, linewidth=2.0, label=label, alpha=0.9)
        ax.scatter(x, y, color=color, s=45, zorder=5, edgecolors="white",
                   linewidths=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(sorted_names, fontsize=10)
    ax.set_title("Reference spectra (L2-normalised)", fontsize=11)
    ax.set_xlabel("Detector channel", fontsize=10)
    ax.set_ylabel("Norm. intensity", fontsize=10)
    ax.grid(alpha=0.25)
    ax.set_xlim(-0.3, n_det - 0.7)
    ax.set_ylim(0, None)

    # Dedicated legend panel
    ax_leg.axis("off")
    handles, labels = ax.get_legend_handles_labels()
    ax_leg.legend(handles, labels, fontsize=10, loc='center left',
                  frameon=True)

    ax = ax_heat
    overlap = A.T @ A
    mask = np.eye(len(fluorophore_labels), dtype=bool)
    sns.heatmap(
        overlap, annot=True, fmt=".2f", cmap="rocket_r",
        vmin=0, vmax=1, ax=ax, linewidths=0.5,
        xticklabels=fluorophore_labels,
        yticklabels=fluorophore_labels,
        mask=mask, annot_kws={"size": 9},
    )
    ax.set_title("Spectral overlap (cosine similarity)")

    # Panel 3: Reference phasor positions (dark theme)
    ax = ax_phas
    ax.set_facecolor("black")
    C = A.shape[0]
    ch_idx = np.arange(C, dtype=np.float64)
    cos_basis = np.cos(2 * np.pi * ch_idx / C)
    sin_basis = np.sin(2 * np.pi * ch_idx / C)
    for j, label in enumerate(fluorophore_labels):
        col = A[:, j]
        total = col.sum() + 1e-12
        g = float((col * cos_basis).sum() / total)
        s = float((col * sin_basis).sum() / total)
        color = cmap_tab(j)
        ax.plot(g, s, 'o', color=color, markersize=16,
                markeredgecolor='white', markeredgewidth=2.5, zorder=10)
        ax.annotate(label, (g, s), fontsize=9, fontweight='bold',
                    color=color, textcoords='offset points', xytext=(10, 8),
                    bbox=dict(boxstyle='round,pad=0.2', fc='black',
                              alpha=0.9, edgecolor=color, lw=0.5),
                    zorder=11)
    # Draw lines between all pairs, width proportional to overlap
    for i in range(len(fluorophore_labels)):
        for j2 in range(i + 1, len(fluorophore_labels)):
            ov = float(overlap[i, j2])
            if ov > 0.1:
                gi = float((A[:, i] * cos_basis).sum() / (A[:, i].sum() + 1e-12))
                si = float((A[:, i] * sin_basis).sum() / (A[:, i].sum() + 1e-12))
                gj = float((A[:, j2] * cos_basis).sum() / (A[:, j2].sum() + 1e-12))
                sj = float((A[:, j2] * sin_basis).sum() / (A[:, j2].sum() + 1e-12))
                ax.plot([gi, gj], [si, sj], '-', color='#ffee00',
                        alpha=min(ov, 0.7), linewidth=ov * 3, zorder=1)
    # Universal semicircle
    theta = np.linspace(0, np.pi, 200)
    ax.plot(0.5 * np.cos(theta), 0.5 * np.sin(theta),
            '--', color='gray', alpha=0.4, linewidth=0.8)
    ax.set_xlabel("G (cos)", fontsize=10, color="#cccccc")
    ax.set_ylabel("S (sin)", fontsize=10, color="#cccccc")
    ax.set_title("Reference phasor positions", fontsize=11)
    ax.set_aspect("equal")
    ax.tick_params(colors="#999999")
    ax.grid(alpha=0.15, color="#444444")
    for spine in ax.spines.values():
        spine.set_color("#444444")

    plt.tight_layout()

    if cond is None:
        cond = float(np.linalg.cond(A))

    if cond < 5:
        quality = "excellent -- robust to noise"
    elif cond < 10:
        quality = "good -- minor noise amplification"
    elif cond < 50:
        quality = "moderate -- some noise amplification, check dim regions"
    elif cond < 100:
        quality = "WARNING: high -- unmixing will amplify noise; consider Tikhonov"
    else:
        quality = "CRITICAL -- consider removing most-correlated pair or using Tikhonov"
    print(f"\nCondition number: {cond:.1f} ({quality})")
    print(f"  (1-5 = robust, 5-10 = good, 10-50 = moderate, >50 = use Tikhonov)")

    # Identify most-correlated off-diagonal pair
    off_diag = overlap.copy()
    np.fill_diagonal(off_diag, 0)
    i, j = np.unravel_index(off_diag.argmax(), off_diag.shape)
    print(
        f"Highest overlap: {fluorophore_labels[i]} <-> "
        f"{fluorophore_labels[j]} = {overlap[i, j]:.3f}"
    )
    return fig


# -- staining groups -----------------------------------------------------------

def compute_staining_groups(
    A: np.ndarray,
    fluorophore_labels: list[str],
    track_assignments: list[int] | None = None,
    max_crosstalk: float = 0.15,
) -> list[list[str]]:
    """
    Partition fluorophores into spectrally compatible staining groups.

    Dyes within the same group can be acquired together because their
    mutual spectral crosstalk is below *max_crosstalk*.  Dyes on
    different excitation tracks never conflict (physically separated).

    Parameters
    ----------
    A : np.ndarray
        (C, M) L2-normalised mixing matrix.
    fluorophore_labels : list[str]
        M fluorophore labels.
    track_assignments : list[int] | None
        Per-fluorophore excitation track index.  ``None`` = treat all
        as sharing a single track.
    max_crosstalk : float
        Cosine-similarity threshold above which two dyes conflict.

    Returns
    -------
    groups : list[list[str]]
        Each inner list contains labels of one compatible group.
    """
    M = A.shape[1]
    sim = A.T @ A  # cosine similarity (columns are L2-normalised)

    # Build conflict adjacency
    conflicts = np.zeros((M, M), dtype=bool)
    for i in range(M):
        for j in range(i + 1, M):
            same_track = (
                track_assignments is None
                or track_assignments[i] == track_assignments[j]
            )
            if same_track and sim[i, j] > max_crosstalk:
                conflicts[i, j] = conflicts[j, i] = True

    # Greedy graph colouring -- most constrained first
    order = sorted(range(M), key=lambda k: -conflicts[k].sum())
    groups_idx: list[list[int]] = []
    assigned = [False] * M

    for k in order:
        placed = False
        for g in groups_idx:
            if not any(conflicts[k, m] for m in g):
                g.append(k)
                placed = True
                break
        if not placed:
            groups_idx.append([k])
        assigned[k] = True

    return [[fluorophore_labels[i] for i in g] for g in groups_idx]


def plot_staining_groups(
    A: np.ndarray,
    groups: list[list[str]],
    fluorophore_labels: list[str],
    channel_names: list[str],
) -> plt.Figure:
    """
    Visualise staining groups as coloured blocks with intra-group crosstalk.

    Left panel: block diagram with fluorophore names.
    Right panel: table of worst intra-group cosine similarity per group.
    """
    fig, (ax_block, ax_table) = plt.subplots(
        1, 2, figsize=(14, max(3, len(groups) * 0.9)),
        gridspec_kw={"width_ratios": [3, 1]},
    )
    cmap = plt.cm.Pastel1
    label_to_idx = {l: i for i, l in enumerate(fluorophore_labels)}
    sim = A.T @ A

    # Block diagram
    for gi, group in enumerate(groups):
        y = len(groups) - 1 - gi
        ax_block.barh(y, 1, height=0.7, color=cmap(gi % 9), edgecolor="gray")
        text = "  |  ".join(group)
        ax_block.text(0.02, y, f"Group {gi + 1}:  {text}",
                      va="center", fontsize=10, fontweight="bold")
    ax_block.set_yticks([])
    ax_block.set_xticks([])
    ax_block.set_xlim(0, 1)
    ax_block.set_title("Staining groups", fontsize=11)
    for spine in ax_block.spines.values():
        spine.set_visible(False)

    # Intra-group crosstalk table
    rows = []
    for gi, group in enumerate(groups):
        if len(group) < 2:
            rows.append(f"Group {gi + 1}: --")
            continue
        idxs = [label_to_idx[l] for l in group]
        worst = max(sim[i, j] for i in idxs for j in idxs if i != j)
        rows.append(f"Group {gi + 1}: max overlap = {worst:.3f}")
    ax_table.axis("off")
    ax_table.set_title("Intra-group overlap", fontsize=11)
    ax_table.text(0, 0.95, "\n".join(rows), va="top", fontsize=10,
                  family="monospace", transform=ax_table.transAxes)

    plt.tight_layout()
    return fig


# -- matrix quality ------------------------------------------------------------

def matrix_quality_scores(
    A: np.ndarray,
    fluorophore_labels: list[str],
) -> dict:
    """
    Per-column purity, spectral uniqueness, and traffic-light indicators.

    Parameters
    ----------
    A : np.ndarray
        (C, M) L2-normalised mixing matrix.
    fluorophore_labels : list[str]
        M labels.

    Returns
    -------
    dict
        Keys: ``purity``, ``uniqueness_deg``, ``traffic_light``,
        ``condition``, ``rank``, ``worst_column``, ``recommendation``.
    """
    M = A.shape[1]
    purity = np.empty(M)
    uniqueness = np.empty(M)

    for j in range(M):
        col_sum = A[:, j].sum() + 1e-12
        purity[j] = A[A[:, j].argmax(), j] / col_sum

        angles = []
        for k in range(M):
            if k == j:
                continue
            cos_sim = np.clip(np.dot(A[:, j], A[:, k]), -1, 1)
            angles.append(np.degrees(np.arccos(cos_sim)))
        uniqueness[j] = min(angles) if angles else 90.0

    traffic = []
    for j in range(M):
        if purity[j] > 0.4 and uniqueness[j] > 20:
            traffic.append("green")
        elif purity[j] > 0.25 or uniqueness[j] > 10:
            traffic.append("yellow")
        else:
            traffic.append("red")

    cond = float(np.linalg.cond(A))
    rank = int(np.linalg.matrix_rank(A))

    # Combined score: normalised purity + normalised uniqueness
    combined = purity / (purity.max() + 1e-12) + uniqueness / 90.0
    worst = int(combined.argmin())

    if "red" in traffic:
        rec = (f"Column '{fluorophore_labels[worst]}' has poor separation. "
               "Replace from theoretical or re-draw ROI.")
    elif cond > 50:
        rec = "High condition number. Consider Tikhonov regularisation."
    elif "yellow" in traffic:
        rec = "Minor overlap detected. Review flagged columns."
    else:
        rec = "Matrix looks robust."

    return {
        "purity": purity,
        "uniqueness_deg": uniqueness,
        "traffic_light": traffic,
        "condition": cond,
        "rank": rank,
        "worst_column": worst,
        "recommendation": rec,
    }


# -- intensity adjustment ------------------------------------------------------

def rescale_to_reference(
    volume: da.Array | np.ndarray,
    reference_intensities: np.ndarray,
    z_subsample: int = 4,
) -> tuple:
    """
    Scale volume channels so their relative intensities match a reference.

    Parameters
    ----------
    volume : da.Array | np.ndarray
        (C, Z, Y, X) observed volume.
    reference_intensities : np.ndarray
        (C,) target per-channel intensities (e.g. ``A.sum(axis=1)``).
    z_subsample : int
        Subsample Z by this factor for fast median estimation.

    Returns
    -------
    scaled : same type as *volume*
        Rescaled volume.
    scale_factors : np.ndarray
        (C,) applied multiplicative factors.
    """
    ref = np.asarray(reference_intensities, dtype=np.float64)

    # Compute current per-channel medians on a Z-subsample
    sample = volume[:, ::z_subsample]
    if isinstance(sample, da.Array):
        sample = sample.compute()
    sample = sample.astype(np.float64)
    current = np.array([np.median(sample[c]) for c in range(sample.shape[0])])

    # Normalise both to relative proportions
    ref_rel = ref / (ref.sum() + 1e-12)
    cur_rel = current / (current.sum() + 1e-12)
    scale = ref_rel / (cur_rel + 1e-12)
    scale = np.clip(scale, 0.1, 10.0)

    # Apply via broadcasting
    shape = (volume.shape[0],) + (1,) * (volume.ndim - 1)  # (C, 1, 1, 1)
    scaled = volume * scale.reshape(shape).astype(np.float32)
    return scaled, scale
