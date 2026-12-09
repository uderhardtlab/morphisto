"""
microsam2/figures.py
Record figures of the notebook (napari is for looking, these are for the
results folder): object statistics, model comparison, prompted objects.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from microsam2.volume import Volume, percentile_range

_RNG = np.random.default_rng(0)
_LABEL_COLORS = _RNG.uniform(0.25, 1.0, size=(4096, 3))


def object_figure(
    table: pd.DataFrame, title: str, unit: str = "um", save_path: Optional[Path] = None
) -> plt.Figure:
    """Histograms of object volume (log) and Z extent."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    if table.empty:
        for ax in axes:
            ax.text(
                0.5, 0.5, "no objects", ha="center", va="center", transform=ax.transAxes
            )
    else:
        volumes = table["volume_um3"].to_numpy()
        lo, hi = max(volumes.min(), 1e-3), max(volumes.max(), volumes.min() * 1.01)
        axes[0].hist(volumes, bins=np.logspace(np.log10(lo), np.log10(hi), 40))
        axes[0].set_xscale("log")
        extent = table["z_extent"].to_numpy()
        axes[1].hist(extent, bins=np.arange(0.5, extent.max() + 1.5))
    axes[0].set_xlabel(f"object volume ({unit}^3)")
    axes[1].set_xlabel("z-extent (slices)")
    for ax in axes:
        ax.set_ylabel("objects")
    fig.suptitle(title)
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def comparison_figure(
    vol: Volume,
    results: Dict[str, np.ndarray],
    z: Optional[int] = None,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """One slice of the volume with the labels of every model."""
    z = vol.data.shape[0] // 2 if z is None else z
    lo, hi = percentile_range(vol.data[z : z + 1])
    fig, axes = plt.subplots(
        1, len(results), figsize=(4 * len(results), 4.2), squeeze=False
    )
    for ax, (name, labels) in zip(axes[0], results.items()):
        ax.imshow(vol.data[z], cmap="gray", vmin=lo, vmax=hi)
        ax.imshow(label_rgba(labels[z]), interpolation="nearest")
        ax.set_title(f"{name}: {len(np.unique(labels)) - 1} objects", fontsize=10)
        ax.set_axis_off()
    fig.suptitle(f"z = {z}")
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def prompted_figure(
    vol: Volume,
    prompted: np.ndarray,
    match: pd.DataFrame,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Each prompted object in XY (its middle slice) and XZ (through its centre)."""
    n = len(match)
    fig, axes = plt.subplots(
        2, max(n, 1), figsize=(3.2 * max(n, 1), 5.5), squeeze=False
    )
    aspect_xz = vol.voxel_um[0] / vol.voxel_um[2]
    lo, hi = percentile_range(vol.data)
    for col, row in enumerate(match.itertuples()):
        mask = prompted == row.object
        z = (row.z_first + row.z_last) // 2
        y = int(np.flatnonzero(mask[z].any(axis=1)).mean()) if mask[z].any() else 0
        for ax, image, labels, aspect in (
            (axes[0, col], vol.data[z], mask[z], 1.0),
            (axes[1, col], vol.data[:, y, :], mask[:, y, :], aspect_xz),
        ):
            ax.imshow(image, cmap="gray", vmin=lo, vmax=hi, aspect=aspect)
            ax.imshow(
                label_rgba(labels.astype(np.uint32) * row.object),
                aspect=aspect,
                interpolation="nearest",
            )
            ax.set_axis_off()
        axes[0, col].set_title(
            f"object {row.object}: z {row.z_first}-{row.z_last}, IoU {row.iou:.2f}",
            fontsize=9,
        )
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def label_rgba(labels: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """A 2D label image as RGBA, one colour per label, background transparent."""
    rgba = np.zeros(labels.shape + (4,), dtype=np.float32)
    fg = labels > 0
    rgba[fg, :3] = _LABEL_COLORS[labels[fg] % len(_LABEL_COLORS)]
    rgba[fg, 3] = alpha
    return rgba


def _save(fig: plt.Figure, save_path: Optional[Path]) -> None:
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
