"""Trust measures of a CARE-iso restoration and the scoring of a fine-Z validation.

Production guards (no ground truth, spec 5.2):

* :func:`axial_excess`: the spectral excess ``R(f) = P_z(f) / P_xy(f)``.  Both
  spectra come from :func:`careiso.blur.psd_along` and are power spectral
  densities per cycle per um (units^2 um) of the same restored stack: ``P_z`` of
  Z columns at the output step, ``P_xy`` of x- and y-rows at the XY pixel.  A
  density per unit frequency does not depend on the sampling step, so the two
  are comparable whatever the two steps are, and they are equal in expectation
  for an isotropic volume: ``R`` near 1 is the isotropy the restoration aims
  for, ``R > 1`` is axial power that the lateral spectrum (the undegraded
  reference) does not have -- structure the network invented.  ``R`` is
  evaluated from the Nyquist frequency of the input Z step (below it the data
  constrain the result; above it only the network does) up to the Nyquist of
  the coarser of the output Z step and the XY pixel, and only while the lateral
  spectrum exceeds twice its noise floor (beyond it both spectra are noise).
  Calibration (final fix wave): the Z columns run over the tissue's Z extent
  only (empty planes above and below a slab add no axial power but take the
  segment length); the same ratio of the linear interpolation of the input
  (:class:`Interpolated`) marks the bins where interpolation alone already
  exceeds the lateral spectrum -- images of the input Z sampling, which say
  nothing about the network -- and the guard reads only the other bins;
  ``R`` is smoothed over full 5-bin windows only, the first centred on the
  first bin at or above the input Nyquist (its two lower bins lie below it;
  centred two bins higher, the guard missed noise sharpening that peaks at
  the Nyquist -- final re-review, variant C).
* :func:`disagreement_fraction`, :func:`median_scale`: statistics of the XZ / YZ
  disagreement and of the Laplace scale over the foreground, fed per tile.
* :class:`Thresholds`, :func:`verdict`: ``"ok"`` or ``"check"`` with the failed
  criteria named.

Fine-Z validation (spec 5.1): :func:`coarse_planes` selects the planes a coarse
acquisition would have recorded, :func:`score_intermediate` scores a candidate
on the planes in between, :func:`fine_excess` compares the axial spectrum of a
restoration with the truth's above the coarse Nyquist frequency, and
:func:`propose_thresholds` turns a validation into thresholds.

Frames: um, axes (z, y, x); frequencies in cycles per um.  The spectra are
estimated from segments drawn at random (``seed``) from the foreground, so the
volumes may be memory maps of any size: only the chosen segments are read.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields

import numpy as np
from scipy import ndimage
from skimage.metrics import structural_similarity

from careiso import CareIsoError
from careiso.blur import (
    FLOOR_FACTOR,
    FLOOR_SHARE,
    MASK_SHARES,
    MIN_SEGMENTS,
    psd_along,
)
from careiso.noise import Normalization

# the spectral excess is a moving average over this many frequency bins; only
# full windows count (a window shortened at a band end is not a 5-bin average);
# the first is centred on the band's first bin and reaches SMOOTH_BINS // 2
# bins below it, the last ends at the band's top
SMOOTH_BINS = 5
# fewer smoothed bins than this do not make a band
MIN_BAND_BINS = 3
# a Z plane belongs to the tissue's Z extent when its foreground fraction
# reaches this share of the largest plane's: the extent runs from the first to
# the last such plane, plus TISSUE_MARGIN planes on each side (clipped)
TISSUE_PLANE_SHARE = 0.05
TISSUE_MARGIN = 4
# a spectrum of fewer segments than this is too noisy to be compared with a limit
# of 1.1; MIN_SEGMENTS (blur) is the number that is asked for when it exists
FEWEST_SEGMENTS = 16
# bins at the edge of a band count when within this share of the edge frequency
EDGE_TOLERANCE = 1e-9
# fine-Z step: |k s_f - dz_prod| may be this share of dz_prod
STEP_TOLERANCE = 0.01
# a fine-Z validation proposes thresholds only for a true excess up to this
TRUE_EXCESS_LIMIT = 1.1
# threshold proposal (plan decision 6)
GAIN_SHARE = 0.5
GAIN_FLOOR_DB = 0.1
EXCESS_MARGIN = 1.05
DISAGREEMENT_FACTOR = 1.5
DISAGREEMENT_OFFSET = 0.01
DISAGREEMENT_CAP = 0.2
# skimage's default SSIM window
SSIM_WINDOW = 7


class QualityError(CareIsoError):
    """A trust measure cannot be computed from this input (the message says why)."""


class ValidationError(CareIsoError):
    """The input of a fine-Z validation is unusable (the message says why)."""


@dataclass(frozen=True)
class Excess:
    """Spectral excess of a restoration.

    Attributes
    ----------
    f : np.ndarray
        Centres of the full ``SMOOTH_BINS``-bin windows (cycles per um): the
        bins of the band from its first on, as far as a window ends inside the
        band; the first windows reach two bins below the band.
    ratio : np.ndarray
        ``R(f)`` on ``f``, the moving average of ``SMOOTH_BINS`` bins.
    median, maximum : float
        Median and maximum of ``ratio`` over the ``kept`` bins (NaN when none
        is kept).
    band : tuple of float
        First and last frequency of ``f``.
    planes : tuple of int
        ``[z0, z1)``: the planes the Z columns were taken from (the tissue's Z
        extent with its margin).
    kept : np.ndarray
        Bins of ``f`` the guard reads: all, or with a reference those where
        the reference's ratio is at most 1.
    reference : np.ndarray or None
        The same smoothed ratio of the reference (linear interpolation of the
        input) on ``f``; ``None`` without one.
    excluded_share : float
        Share of the bins not kept.
    reference_median : float
        Median of ``reference`` (NaN without one).
    """

    f: np.ndarray
    ratio: np.ndarray
    median: float
    maximum: float
    band: tuple[float, float]
    planes: tuple[int, int] = (0, 0)
    kept: np.ndarray | None = None
    reference: np.ndarray | None = None
    excluded_share: float = 0.0
    reference_median: float = math.nan


class Interpolated:
    """Linear Z interpolation of an input stack, read segment by segment.

    Equal to ``geometry.resample_z`` (the rule of ``resample_linear``) at every
    voxel it is asked for, without the whole interpolated volume: a reference
    for :func:`axial_excess` that costs only the drawn segments.

    Parameters
    ----------
    stack : np.ndarray
        ``(n_in, y, x)`` input, any dtype (a memory map stays one).
    positions : np.ndarray
        ``(n_out,)`` fractional input-plane index of every output plane
        (``ZGrid.positions()``).
    """

    def __init__(self, stack: np.ndarray, positions: np.ndarray) -> None:
        self.stack = np.asarray(stack)
        if self.stack.ndim != 3 or 0 in self.stack.shape:
            raise QualityError(
                f"reference stack must be a non-empty (z, y, x) array, got "
                f"{self.stack.shape}"
            )
        t = np.asarray(positions, dtype=np.float64)
        if t.ndim != 1 or not np.isfinite(t).all():
            raise QualityError("reference positions must be finite and 1-D")
        n = self.stack.shape[0]
        self.positions = t
        tc = np.clip(t, 0.0, n - 1.0)
        self._i0 = np.minimum(np.floor(tc).astype(np.intp), max(n - 2, 0))
        self._w = (tc - self._i0).astype(np.float32) if n > 1 else np.zeros_like(tc)
        self._w = self._w.astype(np.float32)

    @property
    def shape(self) -> tuple[int, int, int]:
        """``(n_out, y, x)``."""
        return (self.positions.size, *self.stack.shape[1:])

    def crop(self, z0: int, z1: int) -> Interpolated:
        """The output planes ``[z0, z1)`` only."""
        return Interpolated(self.stack, self.positions[z0:z1])

    def gather(self, z: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
        """float32 values at the broadcast output indices ``(z, y, x)``."""
        i0, w = self._i0[z], self._w[z]
        a = self.stack[i0, y, x].astype(np.float32)
        if self.stack.shape[0] == 1:
            return a
        b = self.stack[i0 + 1, y, x].astype(np.float32)
        return np.where(w == 0, a, a * (np.float32(1) - w) + b * w)


def _gather(vol: object, z: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``vol[z, y, x]`` of an array or an :class:`Interpolated` reference."""
    if isinstance(vol, Interpolated):
        return vol.gather(z, y, x)
    return vol[z, y, x]


def tissue_planes(mask: np.ndarray) -> tuple[int, int]:
    """``[z0, z1)``: the tissue's Z extent with ``TISSUE_MARGIN`` planes around.

    The extent runs from the first to the last plane whose foreground fraction
    reaches ``TISSUE_PLANE_SHARE`` of the largest plane's; all planes when
    there is no foreground.

    Parameters
    ----------
    mask : np.ndarray
        ``(z, y, x)`` bool foreground.
    """
    counts = np.array([np.count_nonzero(plane) for plane in mask], dtype=np.int64)
    n = counts.size
    if not counts.any():
        return 0, n
    inside = np.flatnonzero(counts >= TISSUE_PLANE_SHARE * counts.max())
    return max(int(inside[0]) - TISSUE_MARGIN, 0), min(
        int(inside[-1]) + 1 + TISSUE_MARGIN, n
    )


# ------------------------------------------------------------ segment drawing


def _require_positive(error: type, **values: float) -> None:
    for label, value in values.items():
        if not (math.isfinite(value) and value > 0.0):
            raise error(
                f"{label.replace('_', ' ')} must be positive and finite ({value})"
            )


def _volume(vol: object, name: str, error: type) -> np.ndarray:
    """A 3D view of ``vol`` without a copy (memory maps stay memory maps)."""
    arr = np.asarray(vol)
    if arr.ndim != 3 or 0 in arr.shape:
        raise error(f"{name} must be a non-empty 3D (z, y, x) array, got {arr.shape}")
    return arr


def _tissue(mask: object, shape: tuple[int, ...], error: type) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.shape != shape:
        raise error(f"mask shape {arr.shape} differs from the volume shape {shape}")
    return arr if arr.dtype == bool else arr != 0


def _piece_starts(n: int, k: int) -> np.ndarray:
    """First planes of the Z pieces of ``k`` planes: all planes, or half overlaps."""
    if k >= n:
        return np.zeros(1, dtype=np.int64)
    return np.arange(0, n - k + 1, max(1, k // 2))


def _window_starts(n: int, k: int) -> np.ndarray:
    """First samples of the adjacent windows of ``k`` samples along a row of ``n``."""
    count = n // k
    return (n - count * k) // 2 + k * np.arange(count)


def _column_counts(mask: np.ndarray, starts: np.ndarray, k: int) -> np.ndarray:
    """Foreground samples of every Z piece: ``(pieces, y, x)``."""
    return np.stack([np.count_nonzero(mask[s : s + k], axis=0) for s in starts])


def _row_counts(mask: np.ndarray, starts: np.ndarray, k: int, axis: int) -> np.ndarray:
    """Foreground samples of every window along ``axis`` (2: x, 1: y).

    Returns ``(windows, z, other axis)``.
    """
    if axis == 2:
        parts = [np.count_nonzero(mask[:, :, s : s + k], axis=2) for s in starts]
    else:
        parts = [np.count_nonzero(mask[:, s : s + k, :], axis=1) for s in starts]
    return np.stack(parts)


def _share(counts: Sequence[np.ndarray], k: int, names: Sequence[str]) -> float:
    """The first of ``MASK_SHARES`` that leaves ``MIN_SEGMENTS`` on every side.

    When none does, the last share if every side keeps ``FEWEST_SEGMENTS``.
    """
    for share in MASK_SHARES:
        sizes = [int(np.count_nonzero(c >= share * k)) for c in counts]
        if min(sizes) >= MIN_SEGMENTS:
            return share
    if min(sizes) >= FEWEST_SEGMENTS:
        return MASK_SHARES[-1]
    found = ", ".join(f"{n} {name}" for n, name in zip(sizes, names))
    raise QualityError(
        f"too little foreground: {found} of {k} samples hold >= "
        f"{100 * MASK_SHARES[-1]:.0f} % foreground (at least {FEWEST_SEGMENTS} "
        "of each needed)"
    )


def _draw(
    rng: np.random.Generator, counts: np.ndarray, share: float, k: int, n: int
) -> tuple[np.ndarray, ...]:
    """Indices into ``counts`` of ``n`` random candidates holding ``share``."""
    hit = np.flatnonzero((counts >= share * k).ravel())
    if n < hit.size:
        hit = np.sort(rng.choice(hit, size=n, replace=False))
    return np.unravel_index(hit, counts.shape)


def _columns(
    vol: object, starts: np.ndarray, picks: Sequence[np.ndarray], k: int
) -> np.ndarray:
    """Z columns ``(n, k)`` at the picked (piece, y, x)."""
    piece, y, x = picks
    planes = starts[piece][:, None] + np.arange(k)[None, :]
    return _gather(vol, planes, y[:, None], x[:, None])


def _rows(
    vol: object,
    starts: np.ndarray,
    picks: Sequence[np.ndarray],
    k: int,
    axis: int,
) -> np.ndarray:
    """Row segments ``(n, k)`` along ``axis`` at the picked (window, z, other)."""
    which, z, other = picks
    pos = starts[which][:, None] + np.arange(k)[None, :]
    if axis == 2:
        return _gather(vol, z[:, None], other[:, None], pos)
    return _gather(vol, z[:, None], pos, other[:, None])


def _smooth(values: np.ndarray) -> np.ndarray:
    """Moving average of ``SMOOTH_BINS`` bins over full windows only.

    ``len(values) - SMOOTH_BINS + 1`` values, the average of each window of
    ``SMOOTH_BINS`` consecutive bins (none when there are fewer bins).
    """
    values = np.asarray(values, dtype=np.float64)
    if values.size < SMOOTH_BINS:
        return np.empty(0, np.float64)
    kernel = np.full(SMOOTH_BINS, 1.0 / SMOOTH_BINS)
    return np.convolve(values, kernel, mode="valid")


def _centres(f: np.ndarray) -> np.ndarray:
    """Frequencies of the centres of the full smoothing windows of ``f``."""
    half = SMOOTH_BINS // 2
    return np.asarray(f)[half : len(f) - half]


def _window_start(first: int, f_low: float, df: float) -> int:
    """First bin of the smoothing windows whose first centre is bin ``first``.

    The first full window is centred on the first bin at or above the band's
    lower edge ``f_low``; its ``SMOOTH_BINS // 2`` lower bins lie below the edge
    and must not reach the zero-frequency bin.
    """
    start = first - SMOOTH_BINS // 2
    if start < 1:
        raise QualityError(
            f"segments too short for the spectral excess: bins of {df:.3f} um^-1 "
            f"leave fewer than {SMOOTH_BINS // 2} bins between zero and "
            f"{f_low:.3f} um^-1 for the first smoothing window"
        )
    return start


def _excess(
    f: np.ndarray,
    ratio: np.ndarray,
    planes: tuple[int, int],
    reference: np.ndarray | None = None,
) -> Excess:
    """Smoothed ``ratio`` and its statistics; with a reference ratio, over the bins
    where the smoothed reference stays at most 1."""
    smooth, centres = _smooth(ratio), _centres(f)
    if reference is None:
        kept = np.ones(smooth.size, dtype=bool)
        ref, ref_median = None, math.nan
    else:
        ref = _smooth(reference)
        kept = ref <= 1.0
        ref_median = float(np.median(ref))
    chosen = smooth[kept]
    return Excess(
        f=centres,
        ratio=smooth,
        median=float(np.median(chosen)) if chosen.size else math.nan,
        maximum=float(chosen.max()) if chosen.size else math.nan,
        band=(float(centres[0]), float(centres[-1])),
        planes=(int(planes[0]), int(planes[1])),
        kept=kept,
        reference=ref,
        excluded_share=float(1.0 - kept.mean()),
        reference_median=ref_median,
    )


# ----------------------------------------------------------- spectral excess


def axial_excess(
    restored: np.ndarray,
    mask: np.ndarray,
    dz_out: float,
    xy_um: float,
    dz_in: float,
    max_segments: int = 4000,
    seed: int = 0,
    reference: Interpolated | np.ndarray | None = None,
) -> Excess:
    """Axial spectral excess of a restored stack against its lateral spectrum.

    ``R(f) = P_z(f) / P_xy(f)`` (module docstring for the units).  Only the
    tissue's Z extent counts (:func:`tissue_planes` of ``mask``: planes with a
    foreground fraction of at least 5 % of the largest, plus 4 planes on each
    side).  Segments have ``K`` samples, ``K`` the planes of that extent unless
    a row is shorter (then the shortest row length; the columns are cut into
    pieces of ``K`` planes, overlapping by half).  A segment is foreground when
    a share ``t`` of it is ``mask``, ``t`` the first of
    ``careiso.blur.MASK_SHARES`` (0.5 first) that
    leaves ``careiso.blur.MIN_SEGMENTS`` Z columns, x- and y-windows (the last
    share if each side keeps at least 16).  Up to ``max_segments`` Z columns
    and as many x- as y-windows are drawn at random.  ``P_xy`` is the spectrum
    of the x- and y-windows together, interpolated onto the frequencies of
    ``P_z``.

    The band starts at the first bin at or above ``1 / (2 dz_in)`` and runs
    while the frequency is at most ``min(1 / (2 xy_um), 1 / (2 dz_out))`` and
    ``P_xy`` exceeds twice its noise floor (median of its top 20 % of bins).
    ``R`` is smoothed over full 5-bin windows centred on the band's bins from
    the first on: the first window reaches two bins below the input Nyquist,
    the two top bins of the band are window edges only.

    With a ``reference`` -- the linear interpolation of the input on the same
    grid -- its ratio ``R_ref`` is taken on the same columns and rows and the
    same band, and median and maximum of ``R`` are those over the bins where
    ``R_ref <= 1``: where interpolation alone already exceeds the lateral
    spectrum, the excess is an image of the Z sampling, not evidence about the
    network.

    Parameters
    ----------
    restored : np.ndarray
        ``(z, y, x)`` restored channel in any dtype; may be a memory map: only
        the drawn segments are read.
    mask : np.ndarray
        Foreground of the same shape (bool, or non-zero).
    dz_out : float
        Z step of ``restored`` (um).
    xy_um : float
        XY pixel of ``restored`` (um).
    dz_in : float
        Z step of the acquisition (um).
    max_segments : int
        Most Z columns, and most windows per lateral axis; at least 16.
    seed : int
        Selection of the segments.
    reference : Interpolated or np.ndarray, optional
        ``restored``-shaped linear interpolation of the input
        (:class:`Interpolated` reads it segment by segment).

    Returns
    -------
    Excess
        ``band`` and ``f`` inside the band; ``kept``, ``reference``,
        ``excluded_share`` and ``reference_median`` describe the reference.

    Raises
    ------
    QualityError
        Wrong shapes or steps, too little foreground, a band of fewer than
        ``MIN_BAND_BINS + 2`` bins (no lateral signal above the noise between
        the two Nyquist frequencies), or segments too short for two bins
        between zero and the input Nyquist.
    """
    _require_positive(QualityError, dz_out=dz_out, xy_um=xy_um, dz_in=dz_in)
    if max_segments < FEWEST_SEGMENTS:
        raise QualityError(
            f"max_segments must be at least {FEWEST_SEGMENTS} (got {max_segments})"
        )
    vol = _volume(restored, "restored stack", QualityError)
    tissue = _tissue(mask, vol.shape, QualityError)
    if reference is not None and tuple(reference.shape) != vol.shape:
        raise QualityError(
            f"reference shape {tuple(reference.shape)} differs from the restored "
            f"shape {vol.shape}"
        )
    z0, z1 = tissue_planes(tissue)
    vol, tissue = vol[z0:z1], tissue[z0:z1]
    if isinstance(reference, Interpolated):
        reference = reference.crop(z0, z1)
    elif reference is not None:
        reference = np.asarray(reference)[z0:z1]
    n_z, n_y, n_x = vol.shape
    k = min(n_z, n_y, n_x)
    if k < 4:
        raise QualityError(f"segments of {k} samples are too short for a spectrum")

    z_starts = _piece_starts(n_z, k)
    x_starts = _window_starts(n_x, k)
    y_starts = _window_starts(n_y, k)
    counts = [
        _column_counts(tissue, z_starts, k),
        _row_counts(tissue, x_starts, k, 2),
        _row_counts(tissue, y_starts, k, 1),
    ]
    share = _share(counts, k, ("Z columns", "x-rows", "y-rows"))
    rng = np.random.default_rng(seed)
    n_lat = min(
        [max_segments] + [int(np.count_nonzero(c >= share * k)) for c in counts[1:]]
    )
    picks = [
        _draw(rng, counts[0], share, k, max_segments),
        _draw(rng, counts[1], share, k, n_lat),
        _draw(rng, counts[2], share, k, n_lat),
    ]

    def spectra(stack: object) -> tuple:
        """``P_z`` and ``P_xy`` (on the frequencies of ``P_z``) of the segments."""
        cols = _columns(stack, z_starts, picks[0], k)
        rows_x = _rows(stack, x_starts, picks[1], k, 2)
        rows_y = _rows(stack, y_starts, picks[2], k, 1)
        p_lat = psd_along(np.concatenate([rows_x, rows_y]), xy_um)
        return psd_along(cols, dz_out), p_lat

    p_z, p_lat = spectra(vol)
    floor = float(np.median(p_lat.power[p_lat.f >= (1.0 - FLOOR_SHARE) * p_lat.f[-1]]))
    lateral = np.interp(p_z.f, p_lat.f, p_lat.power)
    f_low = 1.0 / (2.0 * dz_in)
    f_high = min(1.0 / (2.0 * xy_um), 1.0 / (2.0 * dz_out))
    first = int(np.searchsorted(p_z.f, f_low * (1.0 - EDGE_TOLERANCE)))
    inside = (p_z.f[first:] <= f_high * (1.0 + EDGE_TOLERANCE)) & (
        lateral[first:] > FLOOR_FACTOR * floor
    )
    stop = np.flatnonzero(~inside)
    last = first + (int(stop[0]) if stop.size else inside.size)
    need = MIN_BAND_BINS + SMOOTH_BINS // 2
    if last - first < need:
        reach = f"up to {p_z.f[last - 1]:.3f} um^-1" if last > first else "nowhere"
        raise QualityError(
            f"spectral excess band has {last - first} bins (< {need}) from "
            f"{f_low:.3f} to {f_high:.3f} um^-1: the lateral spectrum exceeds "
            f"{FLOOR_FACTOR:g} x its noise floor {reach} in that range"
        )
    band = slice(_window_start(first, f_low, float(p_z.f[1])), last)
    ratio_ref = None
    if reference is not None:
        ref_z, ref_lat = spectra(reference)
        ref_lateral = np.interp(ref_z.f, ref_lat.f, ref_lat.power)[band]
        if not (ref_lateral > 0.0).all():
            raise QualityError("the reference has no lateral power in the band")
        ratio_ref = ref_z.power[band] / ref_lateral
    return _excess(
        p_z.f[band], p_z.power[band] / lateral[band], (z0, z1), ratio_ref
    )


def fine_excess(
    restored: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray,
    s_f: float,
    dz_coarse: float,
    max_segments: int = 4000,
    seed: int = 0,
) -> Excess:
    """Axial spectrum of a restoration over the truth's, above the coarse Nyquist.

    ``R(f) = P_z,restored(f) / P_z,truth(f)`` on the same Z columns of two
    stacks on the fine grid, from ``1 / (2 dz_coarse)`` to the Nyquist
    frequency of ``s_f``, smoothed over full 5-bin windows centred from the
    first bin at or above ``1 / (2 dz_coarse)`` on (the first window reaches
    two bins below it, as in :func:`axial_excess`).  ``R > 1`` is power
    that the truth does not have.  Columns run over the tissue's Z extent
    (:func:`tissue_planes` of ``mask``) and are drawn as in
    :func:`axial_excess` (a column is foreground when a share of it is
    ``mask``).

    Parameters
    ----------
    restored, truth : np.ndarray
        ``(z, y, x)`` on the fine grid, the same shape.
    mask : np.ndarray
        Foreground of the same shape (usually of ``truth``).
    s_f : float
        Z step of both (um).
    dz_coarse : float
        Z step of the coarse acquisition (um), larger than ``s_f``.
    max_segments : int
        Most Z columns; at least 16.
    seed : int
        Selection of the columns.

    Returns
    -------
    Excess

    Raises
    ------
    ValidationError
        Shapes that differ or steps that are not positive and ordered.
    QualityError
        ``max_segments`` below 16, too little foreground, a truth without power,
        a band of fewer than ``MIN_BAND_BINS + 2`` bins above the coarse
        Nyquist, or columns too short for two bins between zero and it.
    """
    _require_positive(ValidationError, s_f=s_f, dz_coarse=dz_coarse)
    if dz_coarse <= s_f:
        raise ValidationError(
            f"the fine step {s_f:.3f} um must be finer than the coarse step "
            f"{dz_coarse:.3f} um"
        )
    if max_segments < FEWEST_SEGMENTS:
        raise QualityError(
            f"max_segments must be at least {FEWEST_SEGMENTS} (got {max_segments})"
        )
    rest = _volume(restored, "restored stack", ValidationError)
    ref = _volume(truth, "truth", ValidationError)
    if rest.shape != ref.shape:
        raise ValidationError(
            f"restored shape {rest.shape} differs from the truth's shape {ref.shape}"
        )
    tissue = _tissue(mask, ref.shape, ValidationError)
    z0, z1 = tissue_planes(tissue)
    rest, ref, tissue = rest[z0:z1], ref[z0:z1], tissue[z0:z1]
    k = ref.shape[0]
    if k < 4:
        raise QualityError(f"columns of {k} planes are too short for a spectrum")
    starts = _piece_starts(k, k)
    counts = _column_counts(tissue, starts, k)
    share = _share([counts], k, ("Z columns",))
    picks = _draw(np.random.default_rng(seed), counts, share, k, max_segments)
    p_rest = psd_along(_columns(rest, starts, picks, k), s_f)
    p_true = psd_along(_columns(ref, starts, picks, k), s_f)

    f_low = 1.0 / (2.0 * dz_coarse)
    first = int(np.searchsorted(p_true.f, f_low * (1.0 - EDGE_TOLERANCE)))
    need = MIN_BAND_BINS + SMOOTH_BINS // 2
    if p_true.f.size - first < need:
        raise QualityError(
            f"spectral excess band has {p_true.f.size - first} bins "
            f"(< {need}) between {f_low:.3f} um^-1 and the fine Nyquist "
            f"{p_true.f[-1]:.3f} um^-1"
        )
    band = slice(_window_start(first, f_low, float(p_true.f[1])), None)
    if not (p_true.power[band] > 0.0).all():
        raise QualityError(
            "the truth has no axial power in the band: nothing to compare"
        )
    return _excess(
        p_true.f[band], p_rest.power[band] / p_true.power[band], (z0, z1)
    )


# ------------------------------------------------- disagreement, scale, verdict


def disagreement_fraction(
    dis: np.ndarray, mask: np.ndarray, norm: Normalization, level: float = 0.1
) -> float:
    """Share of foreground voxels where the XZ / YZ disagreement is large.

    Parameters
    ----------
    dis : np.ndarray
        Disagreement ``|u_xz - u_yz|`` in input units (any shape).
    mask : np.ndarray
        Foreground of the same shape (bool).
    norm : Normalization
        Normalisation of the channel; the limit is ``level * norm.span``.
    level : float
        Limit as a share of the normalised range.

    Returns
    -------
    float
        Foreground voxels with ``dis > level * span`` over foreground voxels;
        0.0 for an empty foreground (nothing exceeds), so that per-tile
        fractions can be weighted by their foreground counts.
    """
    values = np.asarray(dis)
    tissue = np.asarray(mask, dtype=bool)
    if values.shape != tissue.shape:
        raise QualityError(
            f"disagreement shape {values.shape} differs from the mask shape "
            f"{tissue.shape}"
        )
    if not (math.isfinite(level) and level > 0.0):
        raise QualityError(f"disagreement level must be positive and finite ({level})")
    total = int(np.count_nonzero(tissue))
    if total == 0:
        return 0.0
    return int(np.count_nonzero((values > level * norm.span) & tissue)) / total


def median_scale(scale: np.ndarray, mask: np.ndarray) -> float:
    """Median of the Laplace scale over the foreground.

    Parameters
    ----------
    scale : np.ndarray
        Scale map in input units (any shape).
    mask : np.ndarray
        Foreground of the same shape (bool).

    Returns
    -------
    float
        The median; NaN for an empty foreground.
    """
    values = np.asarray(scale)
    tissue = np.asarray(mask, dtype=bool)
    if values.shape != tissue.shape:
        raise QualityError(
            f"scale shape {values.shape} differs from the mask shape {tissue.shape}"
        )
    chosen = values[tissue]
    return float(np.median(chosen)) if chosen.size else math.nan


@dataclass(frozen=True)
class Thresholds:
    """Limits of the verdict (spec 5.2).

    Attributes
    ----------
    min_gain_db : float
        The held-out gain over interpolation must exceed this (dB).
    max_excess : float
        The maximum spectral excess may not exceed this.
    max_disagreement : float
        The disagreement fraction may not exceed this.
    disagreement_level : float
        Disagreement counts above this share of the normalised range.
    """

    min_gain_db: float = 0.5
    max_excess: float = 1.1
    max_disagreement: float = 0.05
    disagreement_level: float = 0.1

    def as_dict(self) -> dict:
        """The four limits as plain floats."""
        return {f.name: float(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, d: Mapping) -> Thresholds:
        """Thresholds from a record; missing keys keep their defaults.

        Raises
        ------
        QualityError
            Unknown keys, values that are not finite numbers, or out of range.
        """
        if not isinstance(d, Mapping):
            raise QualityError(f"thresholds must be a mapping, got {type(d).__name__}")
        names = [f.name for f in fields(cls)]
        unknown = sorted(str(k) for k in d if k not in names)
        if unknown:
            raise QualityError(f"unknown threshold keys: {', '.join(unknown)}")
        values = {}
        for name in names:
            if name not in d:
                continue
            value = d[name]
            if isinstance(value, bool) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                raise QualityError(f"threshold {name} must be a number ({value!r})")
            if not math.isfinite(value):
                raise QualityError(f"threshold {name} must be finite ({value})")
            values[name] = float(value)
        for name in ("max_excess", "disagreement_level"):
            if name in values and values[name] <= 0.0:
                raise QualityError(
                    f"threshold {name} must be positive ({values[name]})"
                )
        share = values.get("max_disagreement", 0.0)
        if not 0.0 <= share <= 1.0:
            raise QualityError(
                f"threshold max_disagreement must be between 0 and 1 ({share})"
            )
        return cls(**values)


def _pair(
    value: float, limit: float, digits: int = 2, scale: float = 1.0
) -> tuple[str, str]:
    """Both numbers with the fewest decimals (``digits`` to +2) that tell them apart."""
    for places in range(digits, digits + 3):
        a, b = f"{scale * value:.{places}f}", f"{scale * limit:.{places}f}"
        if a != b:
            break
    return a, b


def verdict(
    gain_db: float, excess_max: float, dis_frac: float, th: Thresholds
) -> tuple[str, list[str]]:
    """``"ok"`` or ``"check"`` with the failed criteria named (spec 5.2).

    ``ok`` needs ``gain_db > th.min_gain_db``, ``excess_max <= th.max_excess``
    and ``dis_frac <= th.max_disagreement``.  A value that is not a number
    (not measured) fails its criterion.

    Parameters
    ----------
    gain_db : float
        Held-out gain over interpolation (dB).
    excess_max : float
        Maximum of the axial spectral excess.
    dis_frac : float
        Disagreement fraction.
    th : Thresholds

    Returns
    -------
    tuple of (str, list of str)
        The verdict and one line per failed criterion, in the order gain,
        excess, disagreement.
    """
    why = []
    if math.isnan(gain_db):
        why.append("held-out gain not available")
    elif not gain_db > th.min_gain_db:
        a, b = _pair(gain_db, th.min_gain_db)
        why.append(f"held-out gain {a} dB <= {b}")
    if math.isnan(excess_max):
        why.append("spectral excess not available")
    elif not excess_max <= th.max_excess:
        a, b = _pair(excess_max, th.max_excess)
        why.append(f"spectral excess {a} > {b}")
    if math.isnan(dis_frac):
        why.append("disagreement not available")
    elif not dis_frac <= th.max_disagreement:
        a, b = _pair(dis_frac, th.max_disagreement, 1, 100.0)
        why.append(f"disagreement {a} % > {b} %")
    return ("check" if why else "ok"), why


# ------------------------------------------------------- fine-Z set-up, scores


def _ordinal(n: int) -> str:
    """``4th``, ``21st``, ``12th``."""
    suffixes = {1: "st", 2: "nd", 3: "rd"}
    return f"{n}th" if 10 <= n % 100 <= 20 else f"{n}{suffixes.get(n % 10, 'th')}"


def coarse_planes(
    n_fine: int, s_f: float, dz_prod: float
) -> tuple[int, np.ndarray, int]:
    """Planes a coarse acquisition would record from a fine stack (spec 5.1).

    ``k = round(dz_prod / s_f)``; the coarse stack is planes ``0, k, 2k, ...``
    and the fine stack is cut to ``(n_c - 1) * k + 1`` planes so that it ends on
    a coarse plane.

    Parameters
    ----------
    n_fine : int
        Planes of the fine stack.
    s_f : float
        Fine Z step (um).
    dz_prod : float
        Production Z step (um).

    Returns
    -------
    k : int
        Fine planes per coarse plane.
    keep : np.ndarray
        Indices of the coarse planes in the fine stack.
    n_trunc : int
        Planes of the truncated fine stack.

    Raises
    ------
    ValidationError
        A fine step that is not finer than the production step, that does not
        divide it within 1 % (the message names the step ``k s_f`` to enter
        instead), or a stack with fewer than 2 coarse planes.
    """
    _require_positive(ValidationError, fine_step=s_f, production_step=dz_prod)
    k = int(round(dz_prod / s_f))
    if k < 2:
        raise ValidationError(
            f"fine step {s_f:.3f} um must be finer than the production step "
            f"{dz_prod:.3f} um"
        )
    if abs(k * s_f - dz_prod) > STEP_TOLERANCE * dz_prod:
        raise ValidationError(
            f"fine step {s_f:.3f} um does not divide {dz_prod:.3f} um: every "
            f"{_ordinal(k)} plane gives {k * s_f:.3f} um (enter {k * s_f:.3f} as the "
            "production step to accept it)"
        )
    n_coarse = (int(n_fine) - 1) // k + 1
    if n_coarse < 2:
        raise ValidationError(
            f"{n_fine} fine planes give only {n_coarse} at every {_ordinal(k)} plane "
            "(at least 2 coarse planes needed)"
        )
    return k, np.arange(n_coarse) * k, (n_coarse - 1) * k + 1


def score_intermediate(
    truth: np.ndarray, candidate: np.ndarray, k: int, data_range: float
) -> dict:
    """PSNR, SSIM and NRMSE of ``candidate`` on the planes between coarse ones.

    Only planes ``j`` with ``j % k != 0`` count.  PSNR is
    ``10 log10(data_range^2 / MSE)`` with the MSE pooled over those planes
    (infinite for no error); SSIM is the mean over those planes of the 2D SSIM
    of each (7 x 7 window, ``data_range``); NRMSE is
    ``sqrt(sum (candidate - truth)^2 / sum truth^2)`` over them.

    Parameters
    ----------
    truth, candidate : np.ndarray
        ``(z, y, x)`` on the fine grid, the same shape.
    k : int
        Fine planes per coarse plane (at least 2).
    data_range : float
        Span of the intensity scale in the units of the arrays.

    Returns
    -------
    dict
        ``{"psnr": float, "ssim": float, "nrmse": float}``.

    Raises
    ------
    ValidationError
        Shapes that differ, ``k`` below 2, no plane between coarse planes, a
        data range that is not positive, planes smaller than the SSIM window, or
        NaN / infinite values in a scored plane of either array (a diverged or
        overflowed restoration is not scored; the message names the array).
    """
    ref = _volume(truth, "truth", ValidationError)
    cand = _volume(candidate, "candidate", ValidationError)
    if ref.shape != cand.shape:
        raise ValidationError(
            f"candidate shape {cand.shape} differs from the truth's shape {ref.shape}"
        )
    if k < 2:
        raise ValidationError(f"k must be at least 2 (got {k})")
    _require_positive(ValidationError, data_range=data_range)
    if min(ref.shape[1:]) < SSIM_WINDOW:
        raise ValidationError(
            f"planes of {ref.shape[1]} x {ref.shape[2]} px are smaller than the "
            f"{SSIM_WINDOW} x {SSIM_WINDOW} px SSIM window"
        )
    planes = [j for j in range(ref.shape[0]) if j % k != 0]
    if not planes:
        raise ValidationError(
            f"{ref.shape[0]} planes hold no intermediate plane at every {_ordinal(k)}"
        )
    sq_error = sq_truth = 0.0
    ssim = []
    for j in planes:
        a = ref[j].astype(np.float64)
        b = cand[j].astype(np.float64)
        for name, plane in (("truth", a), ("candidate", b)):
            if not np.isfinite(plane).all():
                raise ValidationError(
                    f"{name} contains non-finite values (plane {j}): not scored"
                )
        sq_error += float(np.sum((b - a) ** 2))
        sq_truth += float(np.sum(a * a))
        ssim.append(structural_similarity(a, b, data_range=data_range))
    mse = sq_error / (len(planes) * ref.shape[1] * ref.shape[2])
    if sq_truth > 0.0:
        nrmse = math.sqrt(sq_error / sq_truth)
    else:
        nrmse = 0.0 if sq_error == 0.0 else math.inf
    return {
        "psnr": 10.0 * math.log10(data_range**2 / mse) if mse > 0.0 else math.inf,
        "ssim": float(np.mean(ssim)),
        "nrmse": nrmse,
    }


def propose_thresholds(
    gain_db: float,
    guard_excess: float,
    dis_frac: float,
    care: dict,
    interp: dict,
    true_excess: float,
) -> Thresholds | None:
    """Thresholds from a fine-Z validation (plan decision 6), or ``None``.

    Proposed only when CARE-iso beat interpolation on PSNR and on SSIM and the
    true spectral excess (:func:`fine_excess` maximum) is at most 1.1: then
    ``min_gain_db = max(0.1, 0.5 gain)``, ``max_excess = 1.05 max(1, guard
    excess)``, ``max_disagreement = min(0.2, 1.5 fraction + 0.01)``.  Any
    measure that is not a finite number gives ``None``.

    Parameters
    ----------
    gain_db : float
        Held-out gain of the validation run (dB).
    guard_excess : float
        Maximum of :func:`axial_excess` on the restored fine-Z stack.
    dis_frac : float
        Its disagreement fraction.
    care, interp : dict
        :func:`score_intermediate` results of CARE-iso and of interpolation.
    true_excess : float
        Maximum of :func:`fine_excess`.

    Returns
    -------
    Thresholds or None
    """
    try:
        better = care["psnr"] > interp["psnr"] and care["ssim"] > interp["ssim"]
    except KeyError as exc:
        raise QualityError(f"scores need 'psnr' and 'ssim' (missing {exc})") from None
    measures = (gain_db, guard_excess, dis_frac, true_excess)
    if not (better and all(math.isfinite(m) for m in measures)):
        return None
    if true_excess > TRUE_EXCESS_LIMIT:
        return None
    return Thresholds(
        min_gain_db=max(GAIN_FLOOR_DB, GAIN_SHARE * gain_db),
        max_excess=EXCESS_MARGIN * max(1.0, guard_excess),
        max_disagreement=min(
            DISAGREEMENT_CAP, DISAGREEMENT_FACTOR * dis_frac + DISAGREEMENT_OFFSET
        ),
    )
