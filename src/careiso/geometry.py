"""Output grid, linear Z resampling, output geometry and tile plan.

The restored stack keeps the first and last plane centre of the input and is
sampled at a Z step close to the lateral voxel.  Frames: um, axes (z, y, x);
``ImsGeometry.voxel_um`` is ``[dz, dy, dx]`` and ``ext_min`` / ``ext_max`` are
ordered ``[x, y, z]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from careiso import CareIsoError
from ims_writer import ImsGeometry

# a target step within 1 % of the input step is no refinement at all
STEP_GUARD = 0.99


class GridError(CareIsoError):
    """The Z grid, a resampling position list or a tile plan is unusable."""


@dataclass(frozen=True)
class ZGrid:
    """Input and output Z sampling of a restored stack.

    Attributes
    ----------
    n_in, n_out : int
        Plane counts of the input and of the output.
    dz_in, dz_out : float
        Plane spacing in um.  ``(n_out - 1) * dz_out == (n_in - 1) * dz_in``:
        the first and last plane centre are the input's.
    """

    n_in: int
    dz_in: float
    n_out: int
    dz_out: float

    def positions(self) -> np.ndarray:
        """Positions of the output planes in input-plane indices.

        Returns
        -------
        np.ndarray
            ``(n_out,)`` float64, ``j * dz_out / dz_in``; fractional.
        """
        return np.arange(self.n_out, dtype=np.float64) * self.dz_out / self.dz_in


def z_grid(n_in: int, dz_in: float, target_step: float) -> ZGrid:
    """Output Z grid of a stack: a step close to ``target_step``, same end planes.

    ``n_out = round((n_in - 1) * dz_in / target_step) + 1`` planes, then the
    step is adjusted to ``(n_in - 1) * dz_in / (n_out - 1)`` so that the first
    and the last plane centre stay.

    Parameters
    ----------
    n_in : int
        Number of input planes.
    dz_in : float
        Input Z step in um.
    target_step : float
        Wanted output Z step in um (usually the lateral voxel).

    Returns
    -------
    ZGrid

    Raises
    ------
    GridError
        With fewer than 2 planes, a step that is not positive, a step that is
        not finer than the input's, or one that would add no plane.
    """
    if n_in < 2:
        raise GridError(f"needs at least 2 Z planes (got {n_in})")
    if not dz_in > 0:
        raise GridError(f"input Z step {dz_in:.3f} um must be positive")
    if not target_step > 0:
        raise GridError(f"target step {target_step:.3f} um must be positive")
    if target_step >= STEP_GUARD * dz_in:
        raise GridError(
            f"target step {target_step:.3f} um must be finer than the input Z step "
            f"{dz_in:.3f} um"
        )
    span = (n_in - 1) * dz_in
    n_out = int(round(span / target_step)) + 1
    if n_out <= n_in:
        raise GridError(
            f"target step {target_step:.3f} um is too close to the input Z step "
            f"{dz_in:.3f} um: the output would not have more planes ({n_out}) "
            f"than the input ({n_in})"
        )
    return ZGrid(int(n_in), float(dz_in), n_out, span / (n_out - 1))


def resample_linear(x: np.ndarray, t: np.ndarray, axis: int = 0) -> np.ndarray:
    """Linear interpolation of ``x`` along ``axis`` at fractional indices ``t``.

    ``t`` is clipped to ``[0, n - 1]``; position ``t`` takes the planes
    ``i0 = min(floor(t), n - 2)`` and ``i0 + 1`` with weight ``t - i0`` on the
    second, so integer positions return the input planes bit for bit.  An axis
    of a single plane gives ``len(t)`` copies of it.  Planes are computed one by
    one: no temporary is larger than a plane.

    Parameters
    ----------
    x : np.ndarray
        Any dtype with at least one axis.
    t : np.ndarray
        ``(m,)`` finite positions in input-plane indices.
    axis : int
        Axis of ``x`` to resample.

    Returns
    -------
    np.ndarray
        float32, C-contiguous, ``x.shape`` with ``m`` planes along ``axis``.
    """
    x = np.asarray(x)
    t = np.asarray(t, dtype=np.float64)
    if t.ndim != 1:
        raise GridError(f"positions must be 1-D, got shape {t.shape}")
    if not np.isfinite(t).all():
        raise GridError("positions must be finite")
    n = x.shape[axis]
    shape = list(x.shape)
    shape[axis] = t.size
    out = np.empty(shape, np.float32)
    src, dst = np.moveaxis(x, axis, 0), np.moveaxis(out, axis, 0)
    if n == 1:
        dst[...] = src[0]
        return out
    tc = np.clip(t, 0.0, n - 1.0)
    i0 = np.minimum(np.floor(tc).astype(np.intp), n - 2)
    w = (tc - i0).astype(np.float32)
    for j in range(t.size):
        a = np.asarray(src[i0[j]], dtype=np.float32)
        if w[j] == 0:
            dst[j] = a
            continue
        b = np.asarray(src[i0[j] + 1], dtype=np.float32)
        dst[j] = a * (np.float32(1) - w[j]) + b * w[j]
    return out


def resample_z(vol: np.ndarray, grid: ZGrid) -> np.ndarray:
    """Upsample a stack along Z onto the output planes of ``grid``.

    Parameters
    ----------
    vol : np.ndarray
        ``(grid.n_in, ...)`` stack, any dtype.
    grid : ZGrid

    Returns
    -------
    np.ndarray
        ``(grid.n_out, ...)`` float32, linear interpolation in um.
    """
    if vol.shape[0] != grid.n_in:
        raise GridError(f"stack has {vol.shape[0]} Z planes, the grid {grid.n_in}")
    return resample_linear(vol, grid.positions(), axis=0)


def output_geometry(geometry: ImsGeometry, grid: ZGrid) -> ImsGeometry:
    """Geometry of the restored stack.

    Plane centres stay on the input's and the bounding box keeps its centre:
    ``ExtMin_z' = ExtMin_z + (dz_in - dz_out) / 2`` and ``ExtMax_z' = ExtMin_z' +
    n_out * dz_out``.  X and Y extents, voxel sizes, unit, channel names and
    colours are the input's.

    Parameters
    ----------
    geometry : ImsGeometry
        Geometry of the input stack (not modified).
    grid : ZGrid
        Z grid of that stack.

    Returns
    -------
    ImsGeometry
    """
    n_in, ny, nx = geometry.shape_zyx
    if n_in != grid.n_in:
        raise GridError(f"geometry has {n_in} Z planes, the grid {grid.n_in}")
    ext_min = [float(v) for v in geometry.ext_min]
    ext_max = [float(v) for v in geometry.ext_max]
    ext_min[2] += (grid.dz_in - grid.dz_out) / 2
    ext_max[2] = ext_min[2] + grid.n_out * grid.dz_out
    return ImsGeometry(
        shape_zyx=(grid.n_out, ny, nx),
        voxel_um=[grid.dz_out, *geometry.voxel_um[1:]],
        ext_min=ext_min,
        ext_max=ext_max,
        unit=geometry.unit,
        channel_names=list(geometry.channel_names),
        channel_colors=list(geometry.channel_colors),
    )


@dataclass(frozen=True)
class Tile:
    """Core rectangle ``[y0, y1) x [x0, x1)`` of a tiled restoration."""

    y0: int
    y1: int
    x0: int
    x1: int

    def read_box(self, halo: int, ny: int, nx: int) -> tuple[int, int, int, int]:
        """Core grown by ``halo`` pixels on every side, clipped to the image.

        Parameters
        ----------
        halo : int
            Context in pixels around the core.
        ny, nx : int
            Image size.

        Returns
        -------
        tuple[int, int, int, int]
            ``(y0, y1, x0, x1)`` of the block to read.
        """
        return (
            max(self.y0 - halo, 0),
            min(self.y1 + halo, ny),
            max(self.x0 - halo, 0),
            min(self.x1 + halo, nx),
        )


def plan_tiles(ny: int, nx: int, core: int) -> list[Tile]:
    """Cover a ``(ny, nx)`` image once with core tiles of up to ``core`` pixels.

    Parameters
    ----------
    ny, nx : int
        Image size in pixels.
    core : int
        Edge of a core tile; tiles at the far edges are smaller.

    Returns
    -------
    list[Tile]
        Row-major (y outer, x inner).
    """
    if ny < 1 or nx < 1 or core < 1:
        raise GridError(
            f"tile plan needs positive sizes (ny {ny}, nx {nx}, core {core})"
        )
    return [
        Tile(y, min(y + core, ny), x, min(x + core, nx))
        for y in range(0, ny, core)
        for x in range(0, nx, core)
    ]
