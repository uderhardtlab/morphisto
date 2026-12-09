"""Figures and viewer layers of the CARE-iso notebook.

Plain matplotlib ``Figure`` objects, built without pyplot (no global state,
nothing shown or left open): the spectra of the blur fit (step 2), the loss
curves (step 3), the preview panels (step 4) and the spectral excess of a
fine-Z validation (step 6); and the preview as napari layers.  Each builder
takes the numbers to show; what is available to show is the session's
decision.  :func:`show_figure` displays one in the notebook as a PNG.  Frames:
um, axes (z, y, x).
"""

from __future__ import annotations

import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.figure import Figure

if TYPE_CHECKING:
    from careiso.blur import BlurEstimate
    from careiso.predict import Restored
    from careiso.quality import Excess

# resolution of a figure shown in the notebook
SHOW_DPI = 100
# preview panels: the three views of a row share one scale (inches per um) that
# fits their widths into PANEL_WIDTH_IN and the tallest into PANEL_HEIGHT_IN, and
# every panel is placed at its own size: a narrow crop gives a narrow figure, not
# thin images in wide columns.  Room around the panels (inches): left of the
# first, between two (tick labels), colour bar gap and width, right of it, above
# a row (its label and the panel titles) and below it (x labels)
PANEL_WIDTH_IN = 9.0
PANEL_HEIGHT_IN = 3.0
PANEL_LEFT_IN = 0.75
PANEL_GAP_IN = 0.85
PANEL_BAR_IN = (0.12, 0.15)
PANEL_RIGHT_IN = 0.6
PANEL_TOP_IN = 0.55
PANEL_BOTTOM_IN = 0.55


def show_figure(fig: Figure) -> None:
    """Display a figure in the notebook as a PNG image.

    The figures are built without pyplot, so the kernel's matplotlib
    integration never sees them, and ``display(fig)`` shows only their text
    until a pyplot figure has been drawn.  Rendered here at ``SHOW_DPI``, a
    figure shows whatever the backend.  Outside IPython the image's repr is
    printed, as ``IPython.display.display`` does.
    """
    from IPython.display import Image, display

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=SHOW_DPI, bbox_inches="tight")
    display(Image(data=buffer.getvalue(), format="png"))


@dataclass(frozen=True, eq=False)
class ViewerLayer:
    """One image layer for napari.

    Attributes
    ----------
    name : str
        Layer name.
    data : np.ndarray
        ``(z, y, x)`` on the output grid.
    scale : tuple of float
        Voxel size ``(dz_out, dy, dx)`` in um.
    colormap : str
        A napari colormap name.
    contrast : tuple of float
        Contrast limits.
    translate : tuple of float
        Position ``(z, y, x)`` in um of the layer's first voxel in the stack's
        frame (from the centre of the stack's first voxel), so a point picked
        on the layer is stack-relative, as ``CareIsoSession.preview`` takes it.
    """

    name: str
    data: np.ndarray
    scale: tuple[float, float, float]
    colormap: str
    contrast: tuple[float, float]
    translate: tuple[float, float, float] = (0.0, 0.0, 0.0)


def qc_contrast(values: np.ndarray) -> tuple[float, float]:
    """Contrast ``(0, p99.5)`` of a QC map (Laplace scale, disagreement)."""
    top = float(np.percentile(values, 99.5)) if values.size else 0.0
    return 0.0, max(top, 1e-6)


def preview_layers(
    stain: str,
    interp: np.ndarray,
    restored: Restored,
    voxel_um: tuple[float, float, float],
    tissue: tuple[float, float],
    origin_um: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> list[ViewerLayer]:
    """Interpolation, CARE-iso, Laplace scale and disagreement of a preview.

    Parameters
    ----------
    stain : str
        Prefix of the layer names.
    interp : np.ndarray
        ``(n_out, y, x)`` interpolated crop.
    restored : Restored
        Its restoration (made C-contiguous for the viewer).
    voxel_um : tuple of float
        Output voxel ``(dz_out, dy, dx)`` in um, the layers' scale.
    tissue : tuple of float
        Contrast of the intensity layers (the tissue range).
    origin_um : tuple of float
        ``(z, y, x)`` um of the crop's first voxel in the stack's frame: the
        layers' ``translate``.
    """
    origin = tuple(float(v) for v in origin_um)
    return [
        ViewerLayer(
            f"{stain} {what}", np.ascontiguousarray(data), voxel_um, cmap, lim, origin
        )
        for what, data, cmap, lim in _maps(interp, restored, tissue)
    ]


def _maps(interp: np.ndarray, restored: Restored, tissue: tuple[float, float]):
    """Name, array (not copied), colormap and contrast of the four preview maps."""
    return [
        ("interpolated", interp, "gray", tissue),
        ("CARE-iso", restored.mean, "gray", tissue),
        ("Laplace scale", restored.scale, "magma", qc_contrast(restored.scale)),
        (
            "disagreement",
            restored.disagreement,
            "magma",
            qc_contrast(restored.disagreement),
        ),
    ]


def blur_spectra(
    rows: Sequence[tuple[str, BlurEstimate, Mapping[str, float], str]]
) -> Figure:
    """Spectra of data blur estimates, one panel per channel.

    Parameters
    ----------
    rows : sequence
        ``(label, data estimate with plot data, sigma_extra of the other
        sources, chosen source)``.

    Returns
    -------
    Figure
        ``P_z`` of the data, the forward model at the fitted ``sigma_extra``,
        the lateral ``P_x`` and ``P_y``, the fit band shaded; log-log.
    """
    fig = Figure(figsize=(7.0, 3.6 * len(rows)), constrained_layout=True)
    for i, (label, est, others, chosen) in enumerate(rows):
        p = est.plot
        sel = p["f"] > 0
        freq = p["f"][sel]
        ax = fig.add_subplot(len(rows), 1, i + 1)
        ax.axvspan(est.band[0], est.band[1], color="0.92", label="fit band")
        ax.loglog(freq, p["p_z"][sel], color="k", label="P_z (data)")
        ax.loglog(
            freq,
            p["p_model"][sel],
            color="tab:red",
            label=f"model at sigma_extra {est.sigma_um:.3f} um",
        )
        ax.loglog(freq, p["p_x"][sel], color="tab:blue", lw=0.8, ls=":", label="P_x")
        ax.loglog(freq, p["p_y"][sel], color="tab:green", lw=0.8, ls=":", label="P_y")
        title = f"{label}: data {est.sigma_um:.3f} um"
        if others:
            title += "; " + ", ".join(f"{n} {s:.3f} um" for n, s in others.items())
        ax.set_title(f"{title} (chosen: {chosen})", fontsize=9)
        ax.set_xlabel("frequency (um^-1)")
        ax.set_ylabel("power density")
        ax.legend(fontsize=7)
    return fig


def loss_curves(rows: Sequence[tuple[str, Sequence[Mapping], int]]) -> Figure:
    """Training and held-out loss per epoch, one panel per channel.

    Parameters
    ----------
    rows : sequence
        ``(label, history rows with epoch / train_loss / val_loss, best epoch)``.
    """
    fig = Figure(figsize=(7.0, 3.0 * len(rows)), constrained_layout=True)
    for i, (label, history, best) in enumerate(rows):
        epochs = [row["epoch"] for row in history]
        ax = fig.add_subplot(len(rows), 1, i + 1)
        ax.plot(epochs, [row["train_loss"] for row in history], label="training")
        ax.plot(epochs, [row["val_loss"] for row in history], label="held-out planes")
        ax.axvline(best, color="0.5", ls="--", lw=0.8, label=f"best epoch {best}")
        ax.set_title(f"{label}: Laplace loss", fontsize=9)
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.legend(fontsize=7)
    return fig


def preview_panels(
    label: str,
    interp: np.ndarray,
    restored: Restored,
    voxel_um: Sequence[float],
    tissue: tuple[float, float],
) -> Figure:
    """XY / XZ / YZ through the middle of a preview crop, four rows.

    Rows: linear interpolation, CARE-iso, Laplace scale, disagreement.  The
    three views of a row share one scale in um and each is placed at its own
    size (``PANEL_WIDTH_IN`` / ``PANEL_HEIGHT_IN``), so a narrow crop gives a
    narrow figure instead of white gaps; no grid is drawn over the images.

    Parameters
    ----------
    label : str
        Channel label.
    interp : np.ndarray
        ``(n_out, y, x)`` interpolated crop.
    restored : Restored
        Its restoration.
    voxel_um : sequence of float
        Output voxel ``(dz_out, dy, dx)`` in um.
    tissue : tuple of float
        Contrast of the intensity rows (the tissue range).
    """
    dz, dy, dx = voxel_um
    n_out, h, w = interp.shape
    widths = (w * dx, w * dx, h * dy)  # um: XY, XZ, YZ
    heights = (h * dy, n_out * dz, n_out * dz)
    tallest = max(heights)
    scale = min(PANEL_WIDTH_IN / sum(widths), PANEL_HEIGHT_IN / tallest)
    bar_gap, bar = PANEL_BAR_IN
    width = (
        PANEL_LEFT_IN
        + sum(widths) * scale
        + 2 * PANEL_GAP_IN
        + bar_gap
        + bar
        + PANEL_RIGHT_IN
    )
    row_in = PANEL_TOP_IN + tallest * scale + PANEL_BOTTOM_IN
    height = 4 * row_in
    fig = Figure(figsize=(width, height))

    def box(x: float, top: float, w_in: float, h_in: float) -> list:
        """Figure fractions of a box ``w_in x h_in`` inches hanging from ``top``."""
        return [x / width, (top - h_in) / height, w_in / width, h_in / height]

    for row, (title, vol, cmap, (lo, hi)) in enumerate(_maps(interp, restored, tissue)):
        views = [
            ("XY", vol[n_out // 2], (0, w * dx, h * dy, 0), ("x", "y")),
            ("XZ", vol[:, h // 2, :], (0, w * dx, n_out * dz, 0), ("x", "z")),
            ("YZ", vol[:, :, w // 2], (0, h * dy, n_out * dz, 0), ("y", "z")),
        ]
        top = height - row * row_in - PANEL_TOP_IN
        fig.text(
            PANEL_LEFT_IN / width,
            (top + 0.3) / height,
            f"{label} {title}",
            fontsize=8,
            fontweight="bold",
        )
        x = PANEL_LEFT_IN
        for col, (plane, img, extent, (xl, yl)) in enumerate(views):
            w_in, h_in = widths[col] * scale, heights[col] * scale
            ax = fig.add_axes(box(x, top, w_in, h_in))
            ax.grid(False)
            im = ax.imshow(
                img,
                cmap=cmap,
                vmin=lo,
                vmax=hi,
                extent=extent,
                interpolation="nearest",
                aspect="auto",  # the box has the image's own aspect
            )
            ax.set_title(plane, fontsize=8, loc="left")
            ax.set_xlabel(f"{xl} (um)", fontsize=7)
            ax.set_ylabel(f"{yl} (um)", fontsize=7)
            ax.tick_params(labelsize=6)
            x += w_in + (PANEL_GAP_IN if col < 2 else bar_gap)
        cax = fig.add_axes(box(x, top, bar, tallest * scale))
        fig.colorbar(im, cax=cax)
        cax.tick_params(labelsize=6)
    return fig


def validation_spectra(
    rows: Sequence[tuple[str, Excess | None, Excess | None]], limit: float
) -> Figure:
    """Axial power of CARE-iso and interpolation over the fine stack's.

    Parameters
    ----------
    rows : sequence
        ``(label, excess of CARE-iso, excess of interpolation)``; ``None`` when
        not measured.
    limit : float
        The excess the threshold proposal tolerates (drawn dashed).
    """
    fig = Figure(figsize=(7.0, 3.2 * len(rows)), constrained_layout=True)
    for i, (label, care, linear) in enumerate(rows):
        ax = fig.add_subplot(len(rows), 1, i + 1)
        if care is None:
            ax.text(0.5, 0.5, "not measured", transform=ax.transAxes, ha="center")
        else:
            ax.plot(care.f, care.ratio, color="tab:red", label="CARE-iso")
            ax.plot(linear.f, linear.ratio, color="tab:blue", label="interpolation")
        ax.axhline(1.0, color="0.5", lw=0.8)
        ax.axhline(limit, color="k", ls="--", lw=0.8, label=f"limit {limit:g}")
        ax.set_title(f"{label}: axial power over the fine stack's", fontsize=9)
        ax.set_xlabel("axial frequency (um^-1)")
        ax.set_ylabel("spectral excess")
        ax.legend(fontsize=7)
    return fig
