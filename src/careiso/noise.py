"""Normalisation, foreground and Poisson-Gaussian noise model of one channel.

The network works on intensities mapped to a fixed range and the training
degradation re-creates the noise of a real plane, so both need numbers measured
on the channel itself: the percentiles of its tissue and the variance law
``var(I) = a I + b`` (``a`` the gain, ``b`` the read noise squared plus the
rounding noise).  Zero is not an intensity but a clipped background in
microscopy data: it never counts as tissue and no window holding it enters the
noise fit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, stats
from skimage.filters import threshold_otsu

from careiso import CareIsoError

# fewer foreground voxels than this carry no usable percentile
MIN_FOREGROUND = 1000
# window statistics kept for the noise fit are thinned beyond this many input
# voxels (about 8 bytes per kept pixel)
PIXEL_BUDGET = 32_000_000
# share of the windows of an intensity bin, flattest first, that enter the fit
FLAT_SHARE = 0.5
# a bin with fewer kept windows has no usable low quantile
MIN_BIN_COUNT = 100
# a bin takes part only when the ratio of the (1 - q) to the q quantile of its
# variances, in units of the same ratio of a chi-square variable (1 for flat
# noise), lies between 1 / SPREAD_MAX and SPREAD_MAX: wider means edges, narrower
# means a structure that dominates the noise
SPREAD_MAX = 1.15
# reweighting rounds of the line fit
FIT_ROUNDS = 3
# the intensities of the accepted bins must spread over at least this share of
# the highest one, or the slope of the line is an extrapolation
MIN_SPAN = 0.25
MIN_BINS = 3
# a bin whose level stands this many times above the line is not noise
REJECT_ABOVE = 1.3
# relative standard error of a bin level from its n kept windows: about
# LEVEL_PRECISION / sqrt(n) (the windows overlap, so it is larger than the
# 0.7 / sqrt(n) of independent ones), but never better than at n = PRECISION_COUNT:
# window selection, zero exclusion and quantisation bias the levels of different
# bins by a few percent however much data there is
LEVEL_PRECISION = 1.5
PRECISION_COUNT = 1000
# largest median, over the accepted bins, of |level / line - 1| in units of that
# precision.  Flat noise: at most 0.70 over 236 fits (0.5 to 59 Mpx, gain 1 to 4,
# ranges 8-120 to 100-1500, sharp and blurred tiles, phantom); structure that
# dominates the variance (layered phantom, 23 fits): 1.34 or more
MAX_SCATTER = 1.0


class ChannelError(CareIsoError):
    """A channel has no usable signal (empty, constant, or no measurable noise)."""


@dataclass(frozen=True)
class Normalization:
    """Linear map of the channel's tissue range onto ``[0, 1]``.

    Attributes
    ----------
    p_low, p_high : float
        Intensities (input units) that map to 0 and 1; ``p_high > p_low``.
    """

    p_low: float
    p_high: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.p_low) and math.isfinite(self.p_high)):
            raise ChannelError(
                f"normalisation needs finite percentiles ({self.p_low}, {self.p_high})"
            )
        if self.p_high <= self.p_low:
            raise ChannelError(
                f"normalisation needs p_high > p_low ({self.p_low:g}, {self.p_high:g})"
            )

    @property
    def span(self) -> float:
        """Width ``p_high - p_low`` of the mapped range in input units."""
        return self.p_high - self.p_low

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Input units to normalised units (float32)."""
        x32 = np.asarray(x, dtype=np.float32)
        return (x32 - np.float32(self.p_low)) / np.float32(self.span)

    def inverse(self, x: np.ndarray) -> np.ndarray:
        """Normalised units back to input units (float32)."""
        x32 = np.asarray(x, dtype=np.float32)
        return x32 * np.float32(self.span) + np.float32(self.p_low)


def foreground(vol: np.ndarray) -> np.ndarray:
    """Tissue mask: voxels above the Otsu threshold of the non-zero values.

    Zero is the clipped background of the acquisition and is left out of the
    threshold statistics, so a mostly empty volume still splits tissue from the
    dim remainder.

    Parameters
    ----------
    vol : np.ndarray
        Any shape; integer or floating point (non-finite values are ignored).

    Returns
    -------
    np.ndarray
        Boolean mask of ``vol.shape``; all False with fewer than 1000 non-zero
        voxels or a single non-zero value.
    """
    vol = np.asarray(vol)
    valid = vol != 0
    if vol.dtype.kind == "f":
        valid &= np.isfinite(vol)
    values = vol[valid]
    if values.size < MIN_FOREGROUND or values.min() == values.max():
        return np.zeros(vol.shape, dtype=bool)
    return vol > threshold_otsu(values)


def normalization(
    coarse: np.ndarray, low: float = 1.0, high: float = 99.8
) -> Normalization:
    """Percentiles of the foreground of a coarse stack as a :class:`Normalization`.

    Parameters
    ----------
    coarse : np.ndarray
        A coarse version of the channel (at most about 64 Mvoxel).
    low, high : float
        Percentiles in 0..100 that map to 0 and 1.

    Returns
    -------
    Normalization

    Raises
    ------
    ChannelError
        ``"empty or constant: ..."`` when the foreground holds fewer than 1000
        voxels or the two percentiles coincide.
    """
    if not 0.0 <= low < high <= 100.0:
        raise CareIsoError(f"percentiles need 0 <= low < high <= 100 ({low}, {high})")
    coarse = np.asarray(coarse)
    mask = foreground(coarse)
    n_fg = int(np.count_nonzero(mask))
    if n_fg < MIN_FOREGROUND:
        raise ChannelError(
            f"empty or constant: {n_fg} foreground voxels (at least "
            f"{MIN_FOREGROUND} needed)"
        )
    p_low, p_high = np.percentile(coarse[mask], [low, high])
    if not p_high > p_low:
        raise ChannelError(
            f"empty or constant: p{low:g} = {p_low:g} and p{high:g} = {p_high:g} "
            "coincide"
        )
    return Normalization(float(p_low), float(p_high))


@dataclass(frozen=True)
class NoiseModel:
    """Poisson-Gaussian noise: ``var(I) = max(a I + b, 0)`` in input units.

    Attributes
    ----------
    a : float
        Gain (counts per photon); the slope of the variance.
    b : float
        Intensity-independent variance (read noise squared plus rounding).
    """

    a: float
    b: float

    def variance(self, intensity: np.ndarray) -> np.ndarray:
        """Noise variance at the given noise-free intensity (input units)."""
        return np.maximum(self.a * np.asarray(intensity) + self.b, 0.0)


def _window_statistics(
    plane: np.ndarray, window: int, clip_max: float | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, unbiased variance and structure of the flat-capable windows of a plane.

    A window qualifies when it and the four windows next to it (left, right,
    above, below, touching but not overlapping) lie inside the plane and hold no
    clipped value (zero, the dtype maximum, non-finite).  Its structure is

    ``t2 = (mL - mR)^2 / 2 + (mU - mD)^2 / 2 + (mL + mR - 2 m)^2 / 6
    + (mU + mD - 2 m)^2 / 6``

    from the means of the window (``m``) and of its four neighbours: each term
    has expectation ``var / window**2`` over flat noise, so ``t2`` has scale
    ``4 var / window**2`` at every intensity, and an edge, a ridge or a slope
    adds to it.  The window variance is independent of ``t2`` (only the window
    mean enters), so selecting on ``t2`` does not bias it; a gradient taken on
    the window itself does, by 3 to 4 %.

    Returns
    -------
    tuple of np.ndarray
        float32 ``m``, ``var`` (unbiased) and ``t2`` of the qualifying windows.
    """
    n = window * window
    reach = window + window // 2  # centre of a neighbour to its far edge
    finite = np.isfinite(plane)
    x = np.where(finite, plane, 0.0).astype(np.float64)
    clipped = (x == 0.0) | ~finite
    if clip_max is not None:
        clipped |= x >= clip_max
    ny, nx = x.shape
    if min(ny, nx) <= 2 * reach:
        empty = np.empty(0, np.float32)
        return empty, empty, empty
    mean = ndimage.uniform_filter(x, window, mode="nearest")
    mean_sq = ndimage.uniform_filter(x * x, window, mode="nearest")
    var = np.maximum(mean_sq - mean * mean, 0.0) * n / (n - 1)
    held = ndimage.maximum_filter(clipped.astype(np.uint8), size=window) > 0

    def at(array: np.ndarray, dy: int, dx: int) -> np.ndarray:
        """``array`` shifted by (dy, dx) over the interior of the plane."""
        return array[reach + dy : ny - reach + dy, reach + dx : nx - reach + dx]

    m = at(mean, 0, 0)
    left, right = at(mean, 0, -window), at(mean, 0, window)
    above, below = at(mean, -window, 0), at(mean, window, 0)
    structure = (
        (left - right) ** 2 / 2
        + (above - below) ** 2 / 2
        + (left + right - 2 * m) ** 2 / 6
        + (above + below - 2 * m) ** 2 / 6
    )
    ok = ~(
        at(held, 0, 0)
        | at(held, 0, -window)
        | at(held, 0, window)
        | at(held, -window, 0)
        | at(held, window, 0)
    )
    return (
        m[ok].astype(np.float32),
        at(var, 0, 0)[ok].astype(np.float32),
        structure[ok].astype(np.float32),
    )


def noise_model(
    planes: np.ndarray,
    window: int = 5,
    quantile: float = 0.1,
    n_bins: int = 32,
    flat_share: float = FLAT_SHARE,
    min_count: int = MIN_BIN_COUNT,
    spread_max: float = SPREAD_MAX,
) -> NoiseModel:
    """Fit ``var(I) = a I + b`` to the low-quantile envelope of local variances.

    1. Every XY plane gives, for each ``window x window`` neighbourhood whose
       four adjacent neighbourhoods hold no clipped value (zero, the dtype
       maximum), the local mean ``m``, the unbiased sample variance ``v`` and a
       structure statistic ``t2`` from the means of those neighbourhoods (see
       :func:`_window_statistics`).  Windows next to clipped background are
       thus never used.
    2. The ``m`` of all planes are cut into ``n_bins`` bins of equal width
       between their 0.5th and 99.5th percentile (windows outside are left
       out).
    3. In each bin the ``flat_share`` of the windows with the smallest ``t2``
       are kept.  ``t2`` has the same scale relative to the noise at every
       intensity, so this is a flatness test within the bin, and as it does not
       use the window's own pixels it leaves ``v`` unbiased.  A bin with fewer
       than ``min_count`` kept windows is dropped.
    4. A bin whose ``(1 - quantile)`` over ``quantile`` quantile ratio of ``v``
       is not within a factor ``spread_max`` of the chi-square ratio is
       dropped: wider means a bin of edges without flat tissue, narrower a bin
       dominated by a regular structure.
    5. Per remaining bin the ``quantile`` of ``v`` is divided by the same
       quantile of a chi-square variable with ``window**2 - 1`` degrees of
       freedom (scaled by those degrees): the noise variance at the bin's mean
       ``m``.  A residual structure only raises ``v``, so the low quantile
       stays on the noise floor where a median would not.
    6. A line ``a m + b`` with ``a, b >= 0`` is fitted to the bins by weighted
       least squares, each bin weighted by its kept count over the square of
       the line (equal relative precision, so high-intensity bins do not
       dominate the offset), reweighted three times.
    7. Structure only raises a level, so every bin standing more than 1.3 times
       above the line (``REJECT_ABOVE``) is dropped and the line refitted,
       until none does; an edge-only bin can pass the tests above and be 50
       times too high.
    8. The result is refused unless it can be a variance line: at least 3 bins
       remain, their intensities span a quarter of the highest, and the
       median over the remaining bins of ``|level / line - 1|`` is at most
       ``MAX_SCATTER`` times the precision of a bin level.  That precision is
       ``1.5 / sqrt(n)`` relative for ``n`` kept windows (they overlap), with
       ``n`` capped at 1000 (4.7 %): selection and quantisation biases of a few
       percent do not average out, so the statistic stays bounded however
       large the data are.  Flat noise: at most 0.70 (limit 1) over 236 fits
       from 0.5 to 59 Mpx; the layered phantom: 1.34 or more, or fewer than
       three bins.

    The offset ``b`` is only as good as the dimmest flat tissue: it is the
    variance at zero intensity, measured nowhere in clipped data.

    Parameters
    ----------
    planes : np.ndarray
        ``(N, Y, X)`` or ``(Y, X)`` raw intensities (integer or float); only
        the XY neighbourhood is used, planes are independent.
    window : int
        Odd side of the neighbourhood in pixels.
    quantile : float
        Envelope quantile, in (0, 0.5).
    n_bins : int
        Number of equal-width bins of the local mean.
    flat_share : float
        Share of the windows of a bin, flattest first, that are kept, in (0, 1].
    min_count : int
        Smallest number of kept windows of a bin that takes part in the fit.
    spread_max : float
        Factor (at least 1) of the bin acceptance test of step 4.

    Returns
    -------
    NoiseModel
        ``a`` and ``b`` in the units of ``planes``, both non-negative.

    Raises
    ------
    ChannelError
        ``"noise model: ..."`` when too few windows have clean surroundings,
        fewer than 3 intensity bins pass or survive the rejection of bins above
        the line, their intensities span less than a quarter of the highest one
        (no gain can be fitted), or they scatter around the line far beyond the
        precision of their levels (structure dominates; no flat tissue).
    """
    planes = np.asarray(planes)
    if planes.ndim == 2:
        planes = planes[np.newaxis]
    if planes.ndim != 3:
        raise CareIsoError(f"planes must be (N, Y, X) or (Y, X), got {planes.shape}")
    if window < 3 or window % 2 == 0:
        raise CareIsoError(f"window must be odd and at least 3 (got {window})")
    if not 0.0 < quantile < 0.5:
        raise CareIsoError(f"quantile must lie in (0, 0.5) (got {quantile})")
    if n_bins < MIN_BINS:
        raise CareIsoError(f"n_bins must be at least {MIN_BINS} (got {n_bins})")
    if not 0.0 < flat_share <= 1.0:
        raise CareIsoError(f"flat_share must lie in (0, 1] (got {flat_share})")
    if min_count < 1:
        raise CareIsoError(f"min_count must be at least 1 (got {min_count})")
    if spread_max < 1.0:
        raise CareIsoError(f"spread_max must be at least 1 (got {spread_max})")

    clip_max = float(np.iinfo(planes.dtype).max) if planes.dtype.kind in "ui" else None
    thin = max(1, math.ceil(planes.size / PIXEL_BUDGET))
    parts = [_window_statistics(plane, window, clip_max) for plane in planes]
    mean, var, structure = (
        np.concatenate([part[i][::thin] for part in parts]) for i in range(3)
    )
    if mean.size < MIN_BINS * min_count:
        raise ChannelError(
            f"noise model: only {mean.size} windows with unclipped surroundings "
            f"(at least {MIN_BINS * min_count} needed)"
        )
    low, high = np.percentile(mean, [0.5, 99.5])
    if not high > low:
        raise ChannelError("noise model: the local mean is constant")
    edges = np.linspace(low, high, n_bins + 1)
    bin_of = np.clip(np.searchsorted(edges, mean, side="right") - 1, 0, n_bins - 1)
    inside = (mean >= low) & (mean <= high)
    n_dof = window * window - 1
    envelope = stats.chi2.ppf(quantile, n_dof) / n_dof
    flat_spread = stats.chi2.ppf(1 - quantile, n_dof) / stats.chi2.ppf(quantile, n_dof)
    centres, levels, counts = [], [], []
    for b in range(n_bins):
        in_bin = np.flatnonzero((bin_of == b) & inside)
        if in_bin.size == 0:
            continue
        flat = structure[in_bin] <= np.quantile(structure[in_bin], flat_share)
        kept = in_bin[flat]
        if kept.size < min_count:
            continue
        low_v, high_v = np.quantile(var[kept], [quantile, 1 - quantile])
        spread = high_v / low_v / flat_spread
        if not 1.0 / spread_max <= spread <= spread_max:
            continue  # the variances spread wider than noise: edges, no flat tissue
        centres.append(float(mean[kept].mean(dtype=np.float64)))
        levels.append(float(low_v) / envelope)
        counts.append(float(kept.size))
    if len(centres) < MIN_BINS:
        raise ChannelError(
            f"noise model: only {len(centres)} intensity bins with {min_count} "
            f"or more flat windows (at least {MIN_BINS} needed)"
        )
    a, b, kept_bins = _robust_line(
        np.array(centres), np.array(levels), np.array(counts)
    )
    return NoiseModel(a, b)


def _robust_line(
    x: np.ndarray, y: np.ndarray, count: np.ndarray
) -> tuple[float, float, np.ndarray]:
    """Line through the bins that structure has not raised.

    Structure only raises a bin's level, so bins above the line are dropped and
    the line refitted, until none stands more than ``REJECT_ABOVE`` times above
    it.  Raises ``ChannelError`` when what is left cannot be a variance line:
    fewer than 3 bins, intensities spanning less than ``MIN_SPAN`` of the
    highest, or bins scattering around the line more than ``MAX_SCATTER``
    allows for the precision of their own levels (median deviation in units of
    the precision, which does not grow with the amount of data).
    """
    keep = np.ones(len(x), dtype=bool)
    while True:
        a, b = _fit_line(x[keep], y[keep], count[keep])
        line = np.maximum(a * x + b, 1e-12)
        over = keep & (y > REJECT_ABOVE * line)
        if not over.any():
            break
        keep &= ~over
        if keep.sum() < MIN_BINS:
            raise ChannelError(
                f"noise model: {len(x) - keep.sum()} of {len(x)} intensity bins lie "
                f"far above any line (edges or texture), fewer than {MIN_BINS} left"
            )
    top, bottom = x[keep].max(), x[keep].min()
    if top - bottom < MIN_SPAN * top:
        raise ChannelError(
            f"noise model: the flat tissue spans only intensities {bottom:.0f} to "
            f"{top:.0f}, too narrow to fit a gain"
        )
    deviation = np.abs(y[keep] / (a * x[keep] + b) - 1.0)
    precision = LEVEL_PRECISION / np.sqrt(np.minimum(count[keep], PRECISION_COUNT))
    scatter = float(np.median(deviation / precision))
    if scatter > MAX_SCATTER:
        raise ChannelError(
            f"noise model: the {keep.sum()} flat bins scatter typically {scatter:.1f} "
            f"times their precision around the best line (limit {MAX_SCATTER:g}); "
            "structure dominates the variance"
        )
    return a, b, keep


def _fit_line(x: np.ndarray, y: np.ndarray, count: np.ndarray) -> tuple[float, float]:
    """Relative-precision weighted least squares ``y = a x + b``, ``a, b >= 0``."""
    weight = count / y**2  # start from the levels: a high outlier hardly counts
    a = b = 0.0
    for _ in range(FIT_ROUNDS):
        a, b = _constrained_line(x, y, weight)
        weight = count / np.maximum(a * x + b, 1e-12) ** 2
    return a, b


def _constrained_line(
    x: np.ndarray, y: np.ndarray, w: np.ndarray
) -> tuple[float, float]:
    """Weighted least squares ``y = a x + b`` with ``a, b >= 0``."""
    design = np.stack([x, np.ones_like(x)], axis=1) * np.sqrt(w)[:, None]
    (a, b), *_ = np.linalg.lstsq(design, y * np.sqrt(w), rcond=None)
    if a < 0.0:  # no slope: the variance is a constant
        a, b = 0.0, float(np.average(y, weights=w))
    elif b < 0.0:  # no offset: a line through the origin
        a, b = float(np.sum(w * x * y) / np.sum(w * x * x)), 0.0
    return float(a), float(max(b, 0.0))
