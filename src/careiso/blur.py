"""Extra axial blur of a channel: from the data, from the optics, from a bead.

CARE-iso learns to undo a 1D Gaussian blur ``sigma_extra`` (um) followed by
point sampling at the Z step: the part of the axial PSF that the lateral PSF
does not already contain.  Three sources estimate it:

* :func:`estimate_from_data` matches the power spectrum along Z of the tissue
  with the spectrum of lateral rows put through the training forward model
  (:mod:`careiso.degrade`), so aliasing and noise are modelled as in training;
* :func:`estimate_theoretical` reduces a computed confocal PSF;
* :func:`estimate_from_bead` reduces a measured bead stack.

For a PSF, the Gaussian equivalents of the lateral and axial FWHM give
``sigma_extra = sqrt(s_ax^2 - s_lat^2)``.

The data estimate compares like with like.  A 1D spectrum of a 3D volume
integrates over the two other directions, and in a row of an XY plane one of
them is Z, blurred by the axial PSF, while in a Z column both are lateral.
Matching Z columns against degraded rows directly therefore sees the axial
blur twice on one side; on the test phantom it under-estimates sigma by about
20 %.  Here the Z columns also receive the candidate blur, along the lateral
axis of the rows they are compared with, so that in both spectra the other two
directions carry the same blur (x <-> z symmetry of the XZ plane), and the
fit finds the sigma that makes the degraded XZ plane statistically symmetric.

Frames: um, axes (z, y, x); frequencies in cycles per um.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
import torch
from scipy import ndimage, optimize, signal

from careiso import CareIsoError
from careiso.degrade import (
    Degradation,
    add_matched_noise,
    blur_along,
    gaussian_kernel,
    sample_along,
)
from careiso.noise import NoiseModel, Normalization, foreground
from deconv.io import VoxelSize
from deconv.psf import (
    HAS_PSFMODELS,
    MicroscopeParams,
    compute_confocal_psf,
    load_bead_psf,
    psf_fwhm_um,
)

# a fit band shorter than this many frequency bins does not determine sigma
MIN_BINS = 5
# RMS log difference of the x and y spectra in the band above which the tissue
# is not isotropic enough for the estimate to be trusted
ISOTROPY_WARN = 0.25
# sigma is searched in [0, SIGMA_MAX_FACTOR dz]
SIGMA_MAX_FACTOR = 6.0
# lowest frequency of the fit band (um^-1): below it tissue-scale gradients and
# depth attenuation dominate
F_MIN = 1 / 50
# FWHM of a Gaussian over its standard deviation
FWHM_PER_SIGMA = 2.3548
# the noise floor is the median of P_z over the top FLOOR_SHARE of frequencies;
# the band ends where P_z falls to FLOOR_FACTOR times the floor
FLOOR_SHARE = 0.2
FLOOR_FACTOR = 2.0
# a segment is tissue when this share of its samples is foreground: the first
# share of the list that leaves MIN_SEGMENTS segments on every side is used
# (sparse stains rarely fill half of a segment as long as the stack is deep)
MASK_SHARES = (0.5, 0.4, 0.3, 0.2, 0.1)
# fewer segments than this give spectra dominated by a handful of objects
# (44 segments: sigma 90 % off on the phantom)
MIN_SEGMENTS = 500
# sigma within this share of the search range from either end is at the bound
BOUND_SHARE = 0.01
# coarse grid over the search range; the bounded minimisation then refines the
# bracket around the best grid point (guards against a local minimum)
GRID_POINTS = 13
# sigma is weakly determined when the RMS residual at sigma 0 exceeds the best
# one by no more than this share.  Phantom scans (5 seeds each, noise model on):
# 0.26 and 0.32 dz give 0-30 % (errors -100 % to +9 %), 0.37 dz 8-49 %,
# 0.43 dz 42-116 %, 0.54 dz (the test fixture) 85-260 %, 0.65 dz 203-335 %
WEAK_MARGIN = 0.30
# grid of the theoretical PSF (um, z y x) and its shape
THEORY_VOXEL_UM = (0.1, 0.04, 0.04)
THEORY_SHAPE = (161, 81, 81)
# fewer voxels per FWHM than this make the FWHM measurement coarse
MIN_FWHM_VOXELS = 3.0


class BlurError(CareIsoError):
    """The blur cannot be estimated from this input (the message says why)."""


@dataclass(frozen=True)
class Spectrum:
    """Mean power spectral density along a line.

    Attributes
    ----------
    f : np.ndarray
        Non-negative frequencies (cycles per um), ``rfftfreq``.
    power : np.ndarray
        Two-sided density at ``f`` (units^2 um): white noise of variance ``v``
        sampled at ``d`` um gives ``v d`` at every frequency but DC.
    n : int
        Number of segments averaged.
    """

    f: np.ndarray
    power: np.ndarray
    n: int


@dataclass(frozen=True)
class BlurEstimate:
    """Extra axial blur of one channel and how far it can be trusted.

    Attributes
    ----------
    source : str
        ``"data"``, ``"theoretical"`` or ``"bead"``.
    sigma_um : float
        ``sigma_extra`` in um.
    band : tuple of float
        Fit band ``(f_low, f_high)`` in um^-1 (NaN for a PSF).
    n_bins : int
        Frequency bins in the band (0 for a PSF).
    residual : float
        RMS log residual of the fit (NaN for a PSF).
    isotropy : float
        RMS log difference of the undegraded x and y spectra in the band (NaN
        for a PSF).
    at_bound : bool
        ``sigma_um`` lies at an end of the search range.
    warnings : tuple of str
        One line each; empty when nothing is suspect.
    plot : dict
        Data source: arrays ``f``, ``p_z`` (measured), ``p_model`` (the forward
        model's prediction of ``p_z`` at ``sigma_um``), ``p_x``, ``p_y``
        (undegraded lateral spectra), all on ``f``; ``{}`` otherwise.  Not part
        of the JSON record.
    noise_floor_z : float
        Data source: white-noise floor of the Z samples, normalised units^2 um
        -- the floor of ``P_z`` minus the floor of the noise-free model
        spectrum at ``sigma_um`` (at least 0).  ``noise_floor_z / dz`` is the
        noise variance of a Z sample (:func:`floor_noise`).  NaN for a PSF.
    noise_floor_xy : float
        Data source: floor of the undegraded lateral spectra, normalised
        units^2 um; ``/ dx`` the noise variance of an XY pixel (with any
        lateral structure at those frequencies).  NaN for a PSF.
    """

    source: str
    sigma_um: float
    band: tuple[float, float]
    n_bins: int
    residual: float
    isotropy: float
    at_bound: bool
    warnings: tuple[str, ...]
    plot: dict
    noise_floor_z: float = math.nan
    noise_floor_xy: float = math.nan


def psd_along(segments: np.ndarray, spacing_um: float) -> Spectrum:
    """Mean power spectral density of the rows of ``segments``.

    Each row has its mean removed and is multiplied by a periodic Hann window
    (as in Welch's method); ``|rfft|^2`` is averaged over the rows and scaled by
    ``spacing / sum(w^2)``.

    Parameters
    ----------
    segments : np.ndarray
        ``(N, L)`` finite values, ``N >= 1``, ``L >= 4``.
    spacing_um : float
        Sample spacing in um.

    Returns
    -------
    Spectrum
    """
    seg = np.asarray(segments, dtype=np.float64)
    if seg.ndim != 2 or seg.shape[0] < 1 or seg.shape[1] < 4:
        raise BlurError(
            f"psd needs (N, L) segments with N >= 1 and L >= 4, got {seg.shape}"
        )
    if not (math.isfinite(spacing_um) and spacing_um > 0.0):
        raise BlurError(f"psd needs a positive sample spacing ({spacing_um})")
    if not np.isfinite(seg).all():
        raise BlurError("psd segments must be finite")
    window = signal.get_window("hann", seg.shape[1])
    x = (seg - seg.mean(axis=1, keepdims=True)) * window
    power = np.mean(np.abs(np.fft.rfft(x, axis=1)) ** 2, axis=0)
    power *= spacing_um / float(np.sum(window * window))
    f = np.fft.rfftfreq(seg.shape[1], spacing_um)
    return Spectrum(f, power, int(seg.shape[0]))


# ------------------------------------------------------------------ from data


@dataclass(frozen=True)
class _Lateral:
    """Windows along one lateral axis.

    A window of ``window`` pixels holds the ``K`` sample positions
    ``margin + phase + k factor`` (``span`` pixels) between two margins.
    """

    name: str  # "x" or "y"
    axis: int  # axis of the volume along the rows (2 or 1)
    spacing: float  # lateral pixel (um)
    factor: float  # dz / spacing
    margin: int
    window: int
    starts: np.ndarray  # window starts along a row
    span: int


@dataclass(frozen=True)
class _Pair:
    """Lateral windows of one axis and the Z columns compared with them.

    ``strips`` holds, for every Z column, its neighbourhood of ``2 reach + 1``
    pixels along the same lateral axis, so that the column can be blurred like
    the rows.
    """

    lateral: _Lateral
    windows: torch.Tensor  # (N, window, 1) normalised
    strips: np.ndarray  # (M, K, 2 reach + 1) normalised
    reach: int


def _voxel(voxel_um: Sequence[float]) -> tuple[float, float, float]:
    """``(dz, dy, dx)`` as positive finite floats."""
    try:
        dz, dy, dx = (float(v) for v in voxel_um)
    except (TypeError, ValueError):
        raise BlurError(f"voxel must be (dz, dy, dx) in um, got {voxel_um!r}")
    if not all(math.isfinite(v) and v > 0.0 for v in (dz, dy, dx)):
        raise BlurError(f"voxel sizes must be positive and finite ({voxel_um!r})")
    return dz, dy, dx


def _reflect_index(pos: np.ndarray, n: int) -> np.ndarray:
    """Indices ``pos`` mirrored into ``[0, n)`` like ``degrade.reflect_pad``."""
    if n == 1:
        return np.zeros_like(pos)
    period = 2 * (n - 1)
    src = np.mod(pos, period)
    return np.where(src >= n, period - src, src)


def _choose(rng: np.random.Generator, n_candidates: int, n: int) -> np.ndarray:
    """``n`` of ``n_candidates`` indices at random, sorted (all when fewer)."""
    if n >= n_candidates:
        return np.arange(n_candidates)
    return np.sort(rng.choice(n_candidates, size=n, replace=False))


def _layout(
    shape: tuple[int, int, int],
    voxel: tuple[float, float, float],
    norm: Normalization,
    noise: NoiseModel | None,
    f_min: float,
) -> tuple[int, list[_Lateral]]:
    """Samples per segment ``K`` and the window geometry of x and y.

    ``K`` is the number of planes unless a row cannot hold their extent with
    the smallest margin of the forward model.  Rows long enough for the margin
    of the largest sigma (``Degradation(6 dz).margin``) are cut into adjacent
    windows of that size; a shorter row gives one window with the widest
    margin it allows.
    """
    n_z, n_y, n_x = shape
    dz, dy, dx = voxel
    sigma_max = SIGMA_MAX_FACTOR * dz
    axes = (("x", 2, dx, n_x), ("y", 1, dy, n_y))
    k = n_z
    for _, _, spacing, length in axes:
        factor = dz / spacing
        margin = Degradation(0.0, factor, norm, noise).margin
        k = min(k, math.floor((length - 1 - 2 * margin) / factor) + 1)
    if k < 4:
        raise BlurError(
            f"planes of {n_y} x {n_x} px cannot hold a segment of 4 Z samples "
            f"(Z step {dz / dx:.2f} px)"
        )
    f_seg = np.fft.rfftfreq(k, dz)
    n_possible = int(np.count_nonzero(f_seg >= f_min))
    if n_possible < MIN_BINS:
        raise BlurError(
            f"fit band has at most {n_possible} bins (< {MIN_BINS}): segments of {k} "
            f"planes resolve only {n_possible} frequencies from {f_min:.3f} um^-1 to "
            f"the Z Nyquist {f_seg[-1]:.3f} um^-1"
        )
    laterals = []
    for name, axis, spacing, length in axes:
        factor = dz / spacing
        span = math.ceil((k - 1) * factor) + 1
        margin = Degradation(sigma_max / spacing, factor, norm, noise).margin
        if length >= span + 2 * margin:
            window = span + 2 * margin
            count = length // window
            starts = (length - count * window) // 2 + window * np.arange(count)
        else:
            margin = (length - span) // 2
            window = span + 2 * margin
            starts = np.array([(length - window) // 2])
        laterals.append(
            _Lateral(name, axis, spacing, factor, margin, window, starts, span)
        )
    return k, laterals


def _tissue_shares(
    mask: np.ndarray, k: int, laterals: Sequence[_Lateral]
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Foreground share of every candidate Z column and lateral window.

    Returns the first planes of the Z column pieces (one piece of all planes,
    or pieces of ``K`` planes overlapping by half), their shares
    ``(pieces, y, x)``, and per lateral axis the shares of the sample spans
    ``(windows per row, z, other axis)``.
    """
    n_z = mask.shape[0]
    if k == n_z:
        z_starts = np.array([0])
    else:
        z_starts = np.arange(0, n_z - k + 1, max(1, k // 2))
    z_share = np.stack([mask[z0 : z0 + k].mean(axis=0) for z0 in z_starts])
    lateral_shares = []
    for lat in laterals:
        rows = np.moveaxis(mask, lat.axis, 2)  # (z, other axis, along the row)
        first = lat.starts + lat.margin
        lateral_shares.append(
            np.stack([rows[:, :, a : a + lat.span].mean(axis=2) for a in first])
        )
    return z_starts, z_share, lateral_shares


def _mask_share(
    z_share: np.ndarray, lateral_shares: Sequence[np.ndarray], k: int
) -> float:
    """The first of ``MASK_SHARES`` that leaves ``MIN_SEGMENTS`` on every side."""
    for share in MASK_SHARES:
        counts = [int(np.count_nonzero(a >= share)) for a in (z_share, *lateral_shares)]
        if min(counts) >= MIN_SEGMENTS:
            return share
    raise BlurError(
        f"too little tissue: {counts[0]} Z columns, {counts[1]} x-rows and "
        f"{counts[2]} y-rows of {k} samples hold >= {100 * MASK_SHARES[-1]:.0f} % "
        f"foreground (at least {MIN_SEGMENTS} each needed)"
    )


def _floor(spectrum: Spectrum) -> float:
    """Noise floor: median of the power over the top ``FLOOR_SHARE`` of frequencies."""
    f = spectrum.f
    return float(np.median(spectrum.power[f >= (1.0 - FLOOR_SHARE) * f[-1]]))


def _fit_band(spectrum: Spectrum, f_min: float, k: int) -> tuple[int, int]:
    """Bins ``[lo, hi)`` from ``f_min`` while ``P_z`` exceeds twice its floor."""
    f, power = spectrum.f, spectrum.power
    floor = _floor(spectrum)
    lo = int(np.searchsorted(f, f_min))
    hi = lo
    while hi < f.size and power[hi] > FLOOR_FACTOR * floor:
        hi += 1
    if hi - lo < MIN_BINS:
        f_end = f[hi - 1] if hi > lo else f_min
        raise BlurError(
            f"fit band has {hi - lo} bins (< {MIN_BINS}): the Z spectrum of {k} "
            f"planes stays above {FLOOR_FACTOR:g} x its noise floor only from "
            f"{f_min:.3f} to {f_end:.3f} um^-1"
        )
    return lo, hi


def _pair(
    vol: np.ndarray,
    norm: Normalization,
    lat: _Lateral,
    chosen: tuple[np.ndarray, ...],
    columns: tuple[np.ndarray, np.ndarray, np.ndarray],
    reach: int,
) -> _Pair:
    """Gather the chosen windows of ``lat`` and the lateral strips of the columns.

    ``chosen`` holds (window index along the row, plane, other-axis index) of
    each window, ``columns`` the (planes ``(M, K)``, y, x) of each Z column.
    The strips reflect at the volume edge like ``blur_along``.
    """
    which, z, other = chosen
    planes, yi, xi = columns
    pos = lat.starts[which][:, None] + np.arange(lat.window)[None, :]
    offsets = np.arange(-reach, reach + 1)[None, None, :]
    if lat.axis == 2:
        rows = vol[z[:, None], other[:, None], pos]
        across = _reflect_index(xi[:, None, None] + offsets, vol.shape[2])
        strips = vol[planes[:, :, None], yi[:, None, None], across]
    else:
        rows = vol[z[:, None], pos, other[:, None]]
        across = _reflect_index(yi[:, None, None] + offsets, vol.shape[1])
        strips = vol[planes[:, :, None], across, xi[:, None, None]]
    windows = torch.from_numpy(norm.forward(rows)).unsqueeze(-1)
    return _Pair(lat, windows, norm.forward(strips), reach)


class _ForwardModel:
    """Both sides of the fit at a candidate sigma.

    Per lateral axis the windows are blurred along the row (``blur_along``),
    sampled at ``dz`` from a random phase (``sample_along``) and given the
    matched noise (``add_matched_noise``); the paired Z columns get the same
    kernel along the same axis and matched noise too.  Phases and noise come
    from one ``torch.Generator`` seeded with ``seed`` on every evaluation
    (common random numbers): the cost is a deterministic function of sigma.
    """

    def __init__(
        self,
        pairs: Sequence[_Pair],
        k: int,
        dz: float,
        norm: Normalization,
        noise: NoiseModel | None,
        seed: int,
        band: slice,
    ) -> None:
        self.pairs, self.k, self.dz = list(pairs), k, dz
        self.norm, self.noise, self.seed, self.band = norm, noise, seed, band

    def _phases(self, gen: torch.Generator) -> list[torch.Tensor]:
        """First-sample positions in each window, x then y."""
        return [
            p.lateral.margin
            + p.lateral.factor
            * torch.rand(p.windows.shape[0], generator=gen, dtype=torch.float64)
            for p in self.pairs
        ]

    def clean_radii(self) -> list[int]:
        """Largest blur radius (px) per axis whose kernel stays inside the windows.

        The left side holds ``margin``; on the right, the last pixel read by the
        interpolation must keep the radius before the window's end.
        """
        radii = []
        phases = self._phases(torch.Generator().manual_seed(self.seed))
        for p, ph in zip(self.pairs, phases):
            last = int(torch.floor(ph + (self.k - 1) * p.lateral.factor).max()) + 1
            radii.append(min(p.lateral.margin, p.lateral.window - 1 - last))
        return radii

    def spectra(self, sigma: float) -> tuple[np.ndarray, np.ndarray]:
        """Mean spectra of the blurred Z columns and of the degraded rows."""
        gen = torch.Generator().manual_seed(self.seed)
        phases = self._phases(gen)
        p_cols, p_rows = 0.0, 0.0
        for p, ph in zip(self.pairs, phases):
            lat = p.lateral
            deg = Degradation(sigma / lat.spacing, lat.factor, self.norm, self.noise)
            blurred = blur_along(p.windows, deg.sigma_px)
            samples = add_matched_noise(
                sample_along(blurred, lat.factor, ph, self.k), deg, gen
            )
            p_rows = p_rows + psd_along(samples[:, :, 0].numpy(), self.dz).power
            kernel = gaussian_kernel(deg.sigma_px).astype(np.float32)
            r = kernel.size // 2
            cols = p.strips[:, :, p.reach - r : p.reach + r + 1] @ kernel
            cols = add_matched_noise(torch.from_numpy(cols), deg, gen)
            p_cols = p_cols + psd_along(cols.numpy(), self.dz).power
        return p_cols / len(self.pairs), p_rows / len(self.pairs)

    def log_ratio(self, p_cols: np.ndarray, p_rows: np.ndarray) -> np.ndarray:
        """``log P_cols - log P_rows`` over the band (refused if not finite)."""
        diff = np.log(p_cols[self.band]) - np.log(p_rows[self.band])
        if not np.isfinite(diff).all():
            raise BlurError("the model spectrum vanishes in the fit band")
        return diff

    def cost(self, sigma: float) -> float:
        """Mean squared log residual over the band, offset removed."""
        diff = self.log_ratio(*self.spectra(sigma))
        return float(np.mean((diff - diff.mean()) ** 2))


def _minimise(cost: Callable[[float], float], sigma_max: float) -> float:
    """Grid over ``[0, sigma_max]``, bounded Brent in the best bracket, the better.

    Bounded Brent never evaluates the ends of its bracket and can stop in a local
    dip inside it; the best grid point wins whenever its cost is lower (a global
    minimum at ``0`` or ``sigma_max`` is then returned exactly).
    """
    grid = np.linspace(0.0, sigma_max, GRID_POINTS)
    costs = [cost(s) for s in grid]
    best = int(np.argmin(costs))
    bracket = (grid[max(best - 1, 0)], grid[min(best + 1, GRID_POINTS - 1)])
    result = optimize.minimize_scalar(cost, bounds=bracket, method="bounded")
    if costs[best] <= float(result.fun):
        return float(grid[best])
    return float(result.x)


def estimate_from_data(
    vol: np.ndarray,
    voxel_um: Sequence[float],
    norm: Normalization,
    noise: NoiseModel | None,
    f_min: float = F_MIN,
    max_segments: int = 4000,
    seed: int = 0,
) -> BlurEstimate:
    """Extra axial blur by forward-model spectral matching (spec 2.1).

    1. Segments: Z columns of ``K`` planes and lateral windows whose ``K``
       sample positions span the same length in um (``K`` = all planes unless
       a row is too short; then the columns are cut into pieces of ``K``
       planes, so both sides share segment length and window).  A segment is
       tissue when a share ``t`` of it is ``foreground(vol)``, ``t`` the first
       of ``MASK_SHARES`` (0.5 first) that leaves ``MIN_SEGMENTS`` Z columns,
       x- and y-windows.  Up to ``max_segments`` Z columns and as many x- as
       y-windows are drawn at random (``seed``).
    2. ``P_z``: spectrum of the Z columns at ``dz``; noise floor = median of
       ``P_z`` over the top 20 % of frequencies; band = ``[f_min, f_hi]``,
       ``f_hi`` the last bin of the run from ``f_min`` with ``P_z > 2 floor``;
       fewer than ``MIN_BINS`` bins are refused.
    3. Model at ``sigma`` (:class:`_ForwardModel`): windows blurred along their
       row, sampled at ``dz`` with random phase, matched noise; the paired Z
       columns blurred by the same kernel along the same lateral axis, matched
       noise (the module docstring says why the columns are blurred too).
    4. ``cost(sigma)`` = mean over the band of ``(log P_cols - log P_rows - c)^2``
       with ``c`` the mean log difference, x and y pairs averaged; a grid of
       ``GRID_POINTS`` over ``[0, 6 dz]`` brackets the minimum and
       ``minimize_scalar(method="bounded")`` refines it.
    5. Reliability: ``residual = sqrt(cost)``; ``isotropy`` = RMS of
       ``log P_x - log P_y`` (undegraded windows) at the band frequencies,
       warned above ``ISOTROPY_WARN``; a sigma within 1 % of the search range
       from either end is warned; a sigma above that whose fit is hardly better
       than sigma 0 (RMS residual at 0 within ``WEAK_MARGIN`` of the best: a
       small sigma_extra, about 0.3 dz or less) is warned as weakly determined;
       so is a sigma whose kernel reaches past the margin of rows too short for
       the margin of ``6 dz`` (the reflected row end then enters the model).
    6. Noise floors (:func:`_noise_floors`): the floor of ``P_z`` minus the
       floor of the noise-free model spectrum at the fitted sigma, and the
       floor of the undegraded lateral rows -- what :func:`floor_noise` turns
       into the noise matching of a channel whose noise model is refused
       (deconvolved data).  The fit itself does not use them.

    Parameters
    ----------
    vol : np.ndarray
        ``(z, y, x)`` raw intensities of one channel.
    voxel_um : sequence of float
        ``(dz, dy, dx)`` in um.
    norm : Normalization
        Normalisation of the channel (the forward model works in its units).
    noise : NoiseModel or None
        Noise of the channel; ``None`` switches noise matching off on both
        sides.
    f_min : float
        Lowest frequency of the band (um^-1).
    max_segments : int
        Most Z columns, and most windows per lateral axis; at least
        ``MIN_SEGMENTS``.
    seed : int
        Selection of segments, phases and noise.

    Returns
    -------
    BlurEstimate
        ``source == "data"``.

    Raises
    ------
    BlurError
        Input of the wrong shape, no or too little tissue, a fit band of fewer
        than ``MIN_BINS`` bins, or planes too small for any segment.
    """
    vol = np.asarray(vol)
    if vol.ndim != 3:
        raise BlurError(f"the volume must be 3D (z, y, x), got shape {vol.shape}")
    voxel = _voxel(voxel_um)
    dz = voxel[0]
    if not (math.isfinite(f_min) and f_min > 0.0):
        raise BlurError(f"f_min must be positive and finite ({f_min})")
    if max_segments < MIN_SEGMENTS:
        raise BlurError(
            f"max_segments must be at least {MIN_SEGMENTS} (got {max_segments})"
        )
    k, laterals = _layout(vol.shape, voxel, norm, noise, f_min)
    mask = foreground(vol)
    if not mask.any():
        raise BlurError("no foreground: the channel is empty or constant")
    z_starts, z_share, lateral_shares = _tissue_shares(mask, k, laterals)
    share = _mask_share(z_share, lateral_shares, k)

    rng = np.random.default_rng(seed)
    piece, yi, xi = np.nonzero(z_share >= share)
    pick = _choose(rng, piece.size, max_segments)
    planes = z_starts[piece[pick]][:, None] + np.arange(k)[None, :]  # (M, K)
    yi, xi = yi[pick], xi[pick]
    p_z = psd_along(norm.forward(vol[planes, yi[:, None], xi[:, None]]), dz)
    lo, hi = _fit_band(p_z, f_min, k)

    sigma_max = SIGMA_MAX_FACTOR * dz
    n_win = min(
        [max_segments] + [int(np.count_nonzero(a >= share)) for a in lateral_shares]
    )
    pairs = []
    for lat, shares in zip(laterals, lateral_shares):
        chosen = np.nonzero(shares >= share)
        pick = _choose(rng, chosen[0].size, n_win)
        # the kernel radius at sigma_max, computed as the model computes it
        reach = gaussian_kernel(sigma_max / lat.spacing).size // 2
        chosen = tuple(c[pick] for c in chosen)
        pairs.append(_pair(vol, norm, lat, chosen, (planes, yi, xi), reach))
    model = _ForwardModel(pairs, k, dz, norm, noise, seed, slice(lo, hi))
    sigma = _minimise(model.cost, sigma_max)
    p_cols, p_rows = model.spectra(sigma)
    diff = model.log_ratio(p_cols, p_rows)
    offset = float(diff.mean())
    residual = float(np.sqrt(np.mean((diff - offset) ** 2)))
    residual_zero = math.sqrt(model.cost(0.0))

    # undegraded lateral spectra; their RMS log difference in the band
    p_lat = [psd_along(p.windows[:, :, 0].numpy(), p.lateral.spacing) for p in pairs]
    floor_z, floor_xy = _noise_floors(p_z, p_lat, model, sigma, p_rows)
    tiny = np.finfo(np.float64).tiny
    log_x, log_y = (
        np.interp(p_z.f[lo:hi], p.f[1:], np.log(np.maximum(p.power[1:], tiny)))
        for p in p_lat
    )
    isotropy = float(np.sqrt(np.mean((log_x - log_y) ** 2)))

    warnings = []
    if isotropy > ISOTROPY_WARN:
        warnings.append(
            f"structure differs along x and y (isotropy distance {isotropy:.2f} > "
            f"{ISOTROPY_WARN:g}): estimate unreliable"
        )
    at_bound = not BOUND_SHARE * sigma_max < sigma < (1 - BOUND_SHARE) * sigma_max
    if at_bound:
        warnings.append(
            f"sigma at the search bound ({sigma:.3g} um; searched 0 to "
            f"{sigma_max:.3g} um = {SIGMA_MAX_FACTOR:g} dz): estimate unreliable"
        )
    weak = residual_zero <= (1.0 + WEAK_MARGIN) * residual
    if sigma > BOUND_SHARE * sigma_max and weak:
        warnings.append(
            f"sigma weakly determined: the fit at sigma 0 is within "
            f"{100 * WEAK_MARGIN:.0f} % of the best (RMS log residual "
            f"{residual_zero:.3f} vs {residual:.3f}): estimate unreliable"
        )
    for p, clean in zip(pairs, model.clean_radii()):
        radius = gaussian_kernel(sigma / p.lateral.spacing).size // 2
        if radius > clean:
            warnings.append(
                f"{p.lateral.name}-rows too short for the forward model at sigma "
                f"{sigma:.3g} um (kernel radius {radius} px > margin {clean} px): "
                "approximate"
            )

    # the model's prediction of P_z: rows x (P_z / P_cols), offset removed, so
    # that log p_z - log p_model is the fit residual in the band
    correction = np.divide(
        p_z.power, p_cols, out=np.full_like(p_cols, np.nan), where=p_cols > 0
    )
    plot = {
        "f": p_z.f,
        "p_z": p_z.power,
        "p_model": p_rows * np.exp(offset) * correction,
        "p_x": np.interp(p_z.f, p_lat[0].f, p_lat[0].power),
        "p_y": np.interp(p_z.f, p_lat[1].f, p_lat[1].power),
    }
    return BlurEstimate(
        source="data",
        sigma_um=sigma,
        band=(float(p_z.f[lo]), float(p_z.f[hi - 1])),
        n_bins=hi - lo,
        residual=residual,
        isotropy=isotropy,
        at_bound=at_bound,
        warnings=tuple(warnings),
        plot=plot,
        noise_floor_z=floor_z,
        noise_floor_xy=floor_xy,
    )


def _noise_floors(
    p_z: Spectrum,
    p_lat: Sequence[Spectrum],
    model: _ForwardModel,
    sigma: float,
    p_rows: np.ndarray,
) -> tuple[float, float]:
    """White-noise floors of the Z samples and of the XY pixels (units^2 um).

    Z: the floor of ``P_z`` minus the floor of the noise-free model spectrum at
    ``sigma`` (the degraded rows without matched noise), at least 0 -- what the
    Z samples carry beyond the structure the model predicts there.  XY: the mean
    floor of the undegraded x and y spectra; no noise-free reference exists
    laterally, so lateral structure at those frequencies counts as noise (it
    only lowers the matched variance, by ``kappa`` times its share).
    """
    if model.noise is not None:  # the fit's rows carry matched noise: redo without
        quiet = _ForwardModel(
            model.pairs, model.k, model.dz, model.norm, None, model.seed, model.band
        )
        p_rows = quiet.spectra(sigma)[1]
    rows = Spectrum(p_z.f, p_rows, p_z.n)
    floor_z = max(_floor(p_z) - _floor(rows), 0.0)
    return floor_z, float(np.mean([_floor(p) for p in p_lat]))


def floor_noise(
    est: BlurEstimate, voxel_um: Sequence[float], norm: Normalization, sigma_um: float
) -> NoiseModel:
    """The noise model that noise matching uses from the Z-floor of an estimate.

    ``s_z^2 = noise_floor_z / dz`` and ``s_xy^2 = noise_floor_xy / dx`` (a
    white noise of variance ``s^2`` has the density ``s^2 x spacing`` in
    :func:`psd_along`'s scaling).  Training blurs a lateral row by
    ``sigma_um``, which keeps ``kappa s_xy^2`` of its noise, and
    ``add_matched_noise`` adds ``(1 - kappa) b`` at every sample; with

    ``b_eff = max(s_z^2 - kappa s_xy^2, 0) / (1 - kappa)``

    the samples carry the variance ``s_z^2`` of a real Z sample.  The model is
    ``NoiseModel(a=0, b=b_eff span^2)`` in input units.

    Parameters
    ----------
    est : BlurEstimate
        A data estimate (its floors).
    voxel_um : sequence of float
        ``(dz, dy, dx)`` in um of the stack it was made on.
    norm : Normalization
        The channel's normalisation (the floors are in its units).
    sigma_um : float
        The ``sigma_extra`` the network is trained for (``kappa``).

    Returns
    -------
    NoiseModel

    Raises
    ------
    BlurError
        An estimate without finite floors (a PSF source).
    """
    dz, _, dx = _voxel(voxel_um)
    floors = (est.noise_floor_z, est.noise_floor_xy)
    if not all(math.isfinite(v) and v >= 0.0 for v in floors):
        raise BlurError(
            f"no Z-floor noise estimate in the {est.source} blur estimate (only the "
            "data source measures it)"
        )
    s_z2, s_xy2 = floors[0] / dz, floors[1] / dx
    kappa = Degradation(sigma_um / dx, dz / dx, norm, None).kappa
    if kappa >= 1.0:  # no blur: the matched noise adds nothing whatever b is
        return NoiseModel(0.0, s_z2 * norm.span**2)
    b_eff = max(s_z2 - kappa * s_xy2, 0.0) / (1.0 - kappa)
    return NoiseModel(0.0, b_eff * norm.span**2)


# ------------------------------------------------------------ from a PSF


def _half_maximum_inside(profile: np.ndarray) -> bool:
    """The profile falls below half its maximum on both sides of the peak."""
    peak = int(np.argmax(profile))
    half = 0.5 * float(profile[peak])
    return bool((profile[:peak] < half).any() and (profile[peak + 1 :] < half).any())


def _sigma_from_psf(
    psf: np.ndarray, voxel: VoxelSize, what: str
) -> tuple[float, list[str]]:
    """``sqrt(s_ax^2 - s_lat^2)`` from the central profiles of a centred PSF."""
    cz, cy, cx = (s // 2 for s in psf.shape)
    profiles = {"lateral": psf[cz, cy, :], "axial": psf[:, cy, cx]}
    for name, profile in profiles.items():
        if not _half_maximum_inside(profile):
            raise BlurError(
                f"{what}: the {name} profile does not fall to half maximum inside "
                f"the window of {profile.size} voxels"
            )
    lat, ax = psf_fwhm_um(psf, voxel)
    s_lat, s_ax = lat / FWHM_PER_SIGMA, ax / FWHM_PER_SIGMA
    warnings = []
    for name, fwhm, step in (("lateral", lat, voxel.x_um), ("axial", ax, voxel.z_um)):
        if fwhm / step < MIN_FWHM_VOXELS:
            warnings.append(
                f"{what}: {name} FWHM {fwhm:.3f} um spans only {fwhm / step:.1f} "
                "voxels: coarse measurement"
            )
    if s_ax <= s_lat:
        warnings.append(
            f"{what}: axial FWHM {ax:.3f} um not above lateral {lat:.3f} um: "
            "no extra axial blur"
        )
    return math.sqrt(max(s_ax * s_ax - s_lat * s_lat, 0.0)), warnings


def _psf_estimate(source: str, sigma: float, warnings: Sequence[str]) -> BlurEstimate:
    """A PSF-based estimate: no band, no fit."""
    nan = float("nan")
    return BlurEstimate(
        source=source,
        sigma_um=float(sigma),
        band=(nan, nan),
        n_bins=0,
        residual=nan,
        isotropy=nan,
        at_bound=False,
        warnings=tuple(warnings),
        plot={},
    )


def _theoretical_psf(
    na: float,
    immersion_ri: float,
    sample_ri: float,
    ex_um: float,
    em_um: float,
    pinhole_au: float,
) -> tuple[np.ndarray, VoxelSize]:
    """Confocal PSF on the fixed grid ``THEORY_VOXEL_UM`` x ``THEORY_SHAPE``."""
    voxel = VoxelSize(*THEORY_VOXEL_UM)
    params = MicroscopeParams(
        numerical_aperture=na,
        emission_wavelength_um=em_um,
        immersion_ri=immersion_ri,
        sample_ri=sample_ri,
        voxel_size=voxel,
        pinhole_au=pinhole_au,
    )
    return compute_confocal_psf(params, ex_um, THEORY_SHAPE), voxel


def estimate_theoretical(
    na: float,
    immersion_ri: float,
    sample_ri: float,
    ex_um: float,
    em_um: float,
    pinhole_au: float = 1.0,
) -> BlurEstimate:
    """Extra axial blur of the computed confocal PSF (spec 2.2).

    ``deconv.psf.compute_confocal_psf`` (Gibson-Lanni via ``psfmodels``, a
    Gaussian approximation without it, which is warned) on a 0.1 x 0.04 x
    0.04 um grid of 161 x 81 x 81 voxels; FWHM of the central profiles
    (``psf_fwhm_um``); ``s = FWHM / 2.3548``; ``sqrt(max(s_ax^2 - s_lat^2, 0))``.
    Valid for raw data only.

    Parameters
    ----------
    na : float
        Numerical aperture, below ``immersion_ri``.
    immersion_ri, sample_ri : float
        Refractive indices of the immersion medium and the sample.
    ex_um, em_um : float
        Excitation and emission wavelengths in um.
    pinhole_au : float
        Pinhole diameter in Airy units.

    Returns
    -------
    BlurEstimate
        ``source == "theoretical"``.

    Raises
    ------
    BlurError
        Implausible optics, or a PSF whose profile does not fall to half
        maximum inside the grid (low NA: the axial FWHM exceeds 16 um).
    """
    values = {
        "NA": na,
        "immersion RI": immersion_ri,
        "sample RI": sample_ri,
        "excitation wavelength": ex_um,
        "emission wavelength": em_um,
    }
    for name, value in values.items():
        if not (math.isfinite(value) and value > 0.0):
            raise BlurError(f"theoretical PSF: {name} must be positive ({value})")
    if na >= immersion_ri:
        raise BlurError(
            f"theoretical PSF: NA {na:g} must be below the immersion RI "
            f"{immersion_ri:g}"
        )
    if not (math.isfinite(pinhole_au) and pinhole_au >= 0.0):
        raise BlurError(f"theoretical PSF: pinhole must be >= 0 AU ({pinhole_au})")
    psf, voxel = _theoretical_psf(na, immersion_ri, sample_ri, ex_um, em_um, pinhole_au)
    sigma, warnings = _sigma_from_psf(psf, voxel, "theoretical PSF")
    if not HAS_PSFMODELS:
        warnings.insert(0, "psfmodels not installed: Gaussian PSF approximation")
    return _psf_estimate("theoretical", sigma, warnings)


def estimate_from_bead(path: str | Path, voxel_um: Sequence[float]) -> BlurEstimate:
    """Extra axial blur of a measured bead stack (spec 2.3).

    The stack is read by ``deconv.psf.load_bead_psf`` (clipped at 0,
    normalised, padded to odd shape) and cropped back to the file's shape; the
    background, the median of its outer faces, is subtracted; the stack is
    cropped symmetrically around the brightest voxel of a lightly smoothed copy
    so that the central profiles pass through the bead; then it is reduced like
    the theoretical PSF.

    Parameters
    ----------
    path : str or Path
        3D TIFF ``(z, y, x)`` of one bead.
    voxel_um : sequence of float
        ``(dz, dy, dx)`` of the stack in um.

    Returns
    -------
    BlurEstimate
        ``source == "bead"``.

    Raises
    ------
    BlurError
        A missing or unreadable file, not a 3D stack, empty after background
        subtraction, or the bead's profile does not fall to half maximum inside
        the stack (one line each).
    """
    dz, dy, dx = _voxel(voxel_um)
    voxel = VoxelSize(dz, dy, dx)
    try:
        psf = load_bead_psf(str(path), voxel)
        with tifffile.TiffFile(str(path)) as tif:
            shape = tuple(int(s) for s in tif.series[0].shape)
    except (OSError, ValueError, tifffile.TiffFileError) as exc:  # missing, unreadable
        reason = getattr(exc, "strerror", None) or str(exc).splitlines()[0]
        raise BlurError(f"bead {Path(path).name}: {reason}") from None
    psf = psf[: shape[0], : shape[1], : shape[2]].astype(np.float64)
    faces = [psf[0], psf[-1], psf[:, 0], psf[:, -1], psf[:, :, 0], psf[:, :, -1]]
    background = float(np.median(np.concatenate([f.ravel() for f in faces])))
    psf = np.clip(psf - background, 0.0, None)
    if not psf.max() > 0.0:
        raise BlurError(f"bead {Path(path).name}: nothing above the background")
    peak = np.unravel_index(np.argmax(ndimage.gaussian_filter(psf, 1.0)), psf.shape)
    reach = [min(p, n - 1 - p) for p, n in zip(peak, psf.shape)]
    box = tuple(slice(p - r, p + r + 1) for p, r in zip(peak, reach))
    sigma, warnings = _sigma_from_psf(psf[box], voxel, f"bead {Path(path).name}")
    return _psf_estimate("bead", sigma, warnings)
