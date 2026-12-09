"""Orthogonal slice previews and before/after comparison panels."""
from __future__ import annotations

import numpy as np
import logging

logger = logging.getLogger(__name__)

try:
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    HAS_MPL = True
except ImportError:
    HAS_MPL = False

from .io import VoxelSize


def ortho_slices(
    image: np.ndarray,
    center: tuple[int, int, int] | None = None,
) -> dict[str, np.ndarray]:
    """Return dict of 2D orthogonal slices at center.

    Returns
    -------
    dict
        Keys: 'xy', 'xz', 'yz' -- each a 2D float32 array.
    """
    if center is None:
        center = _intensity_centroid(image)
    cz, cy, cx = center
    return {
        "xy": image[cz, :, :],
        "xz": image[:, cy, :],
        "yz": image[:, :, cx],
    }


def mip(image: np.ndarray) -> dict[str, np.ndarray]:
    """Maximum intensity projections along each axis.

    Returns
    -------
    dict
        Keys: 'xy' (Z-MIP), 'xz' (Y-MIP), 'yz' (X-MIP).
    """
    return {
        "xy": image.max(axis=0),
        "xz": image.max(axis=1),
        "yz": image.max(axis=2),
    }


def compare_panels(
    before: np.ndarray,
    after: np.ndarray,
    mode: str = "mip",
    channel_name: str = "",
    voxel_size: VoxelSize | None = None,
    label_before: str = "Before",
    original: np.ndarray | None = None,
) -> "matplotlib.figure.Figure":
    """Create a comparison figure: original / before / after / difference.

    When ``original`` is provided, a 4-row layout is produced:
    row 0 = Raw original, row 1 = before (e.g. bleach-corrected),
    row 2 = after (deconvolved), row 3 = signed difference.
    Without ``original``, falls back to 3 rows (before / after / diff).

    Parameters
    ----------
    before, after : np.ndarray
        3D volumes (ZYX).
    mode : str
        'mip' for max projection, 'slice' for central slices.
    channel_name : str
        Label for the figure title.
    voxel_size : VoxelSize or None
        If given, draws a 10 um scalebar.
    label_before : str
        Label for the "before" row (e.g. "Raw", "Bleach-corrected").
    original : np.ndarray or None
        If provided, shown as an extra "Raw" row above ``before``.
    """
    if not HAS_MPL:
        raise ImportError("matplotlib required for compare_panels")

    fn = mip if mode == "mip" else ortho_slices
    views_a = fn(after)
    views_b = fn(before)
    views_o = fn(original) if original is not None else None

    # Build row list: [(views_dict, label), ...]
    rows = []
    if views_o is not None:
        rows.append((views_o, "Raw"))
    rows.append((views_b, label_before))
    rows.append((views_a, "Deconvolved"))

    n_rows = len(rows) + 1  # +1 for difference row
    fig, axes = plt.subplots(n_rows, 3, figsize=(14, 3.5 * n_rows))
    titles = ["XY", "XZ", "YZ"]
    keys = ["xy", "xz", "yz"]

    for col, key in enumerate(keys):
        aspect = "auto"
        if voxel_size is not None and key in ("xz", "yz"):
            aspect = voxel_size.z_um / voxel_size.x_um

        # Image rows -- each row gets its own display range
        for row, (views, label) in enumerate(rows):
            data = views[key]
            lo = float(np.percentile(data, 0.5))
            hi = float(np.percentile(data, 99.5))
            ax = axes[row, col]
            ax.imshow(
                data, cmap="gray", vmin=lo, vmax=hi,
                aspect=aspect, interpolation="nearest",
            )
            ax.set_title(f"{label} -- {titles[col]}", fontsize=10)
            ax.axis("off")

            if voxel_size is not None:
                px_size = voxel_size.x_um
                bar_px = 10.0 / px_size
                h = views[key].shape[0]
                w = views[key].shape[1]
                ax.add_patch(Rectangle(
                    (w - bar_px - 5, h - 12), bar_px, 4,
                    linewidth=0, edgecolor="none", facecolor="white",
                ))

        # Difference row (after - before)
        ax_diff = axes[n_rows - 1, col]
        diff = views_a[key].astype(np.float64) - views_b[key].astype(np.float64)
        abs_max = max(float(np.percentile(np.abs(diff), 99.5)), 1e-7)
        ax_diff.imshow(
            diff, cmap="RdBu_r", vmin=-abs_max, vmax=abs_max,
            aspect=aspect, interpolation="nearest",
        )
        ax_diff.set_title(f"Difference -- {titles[col]}", fontsize=10)
        ax_diff.axis("off")

    suptitle = f"Deconvolution: {mode.upper()}"
    if channel_name:
        suptitle += f" -- {channel_name}"
    fig.suptitle(suptitle, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_convergence(
    history: list[float],
    threshold: float | None = None,
    slab_boundaries: list[int] | None = None,
) -> "matplotlib.figure.Figure":
    """Plot per-iteration relative change.

    Parameters
    ----------
    history : list[float]
        Flat list of per-iteration deltas (may span multiple slabs).
    threshold : float or None
        Convergence threshold line.
    slab_boundaries : list[int] or None
        Indices into *history* where each slab starts. If provided,
        each slab is plotted as a separate segment with faint vertical
        separators, and x-axis shows per-slab iteration numbers.
    """
    if not HAS_MPL:
        raise ImportError("matplotlib required for plot_convergence")

    fig, ax = plt.subplots(figsize=(8, 3))

    if slab_boundaries and len(slab_boundaries) > 1:
        # Depth-variant: plot each slab as a separate colored segment
        # with per-slab iteration numbering
        bounds = list(slab_boundaries) + [len(history)]
        n_slabs = len(slab_boundaries)
        cmap = plt.cm.viridis
        for si in range(n_slabs):
            i0, i1 = bounds[si], bounds[si + 1]
            if i0 >= i1:
                continue
            slab_h = history[i0:i1]
            xs = list(range(1, len(slab_h) + 1))
            color = cmap(si / max(n_slabs - 1, 1))
            ax.semilogy(
                [i0 + x for x in xs], slab_h,
                "-", color=color, linewidth=1.0, alpha=0.7,
            )
            # Faint vertical separator at slab boundary
            if si > 0:
                ax.axvline(
                    i0, color="gray", linewidth=0.5,
                    linestyle=":", alpha=0.4,
                )
        ax.set_xlabel(f"Global iteration ({n_slabs} slabs)")
        ax.set_title("Convergence (per slab)")
    else:
        # Standard single-volume convergence
        ax.semilogy(range(1, len(history) + 1), history, "b-", linewidth=1.2)
        ax.set_xlabel("Iteration")
        ax.set_title("Convergence")

    if threshold is not None:
        ax.axhline(threshold, color="r", linestyle="--", linewidth=0.8,
                    label=f"threshold = {threshold:.1e}")
        ax.legend(fontsize=9)
    ax.set_ylabel("Relative change")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Internal
# ---------------------------------------------------------------------------

def _intensity_centroid(image: np.ndarray) -> tuple[int, int, int]:
    """Approximate intensity-weighted centroid (fast)."""
    # Use downsampled version for speed
    step = max(1, min(image.shape) // 64)
    small = image[::step, ::step, ::step].astype(np.float64)
    total = small.sum()
    if total == 0:
        return tuple(s // 2 for s in image.shape)
    zz, yy, xx = np.mgrid[
        : small.shape[0], : small.shape[1], : small.shape[2]
    ]
    cz = int(np.round((zz * small).sum() / total)) * step
    cy = int(np.round((yy * small).sum() / total)) * step
    cx = int(np.round((xx * small).sum() / total)) * step
    return (
        min(cz, image.shape[0] - 1),
        min(cy, image.shape[1] - 1),
        min(cx, image.shape[2] - 1),
    )
