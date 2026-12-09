"""
src/chalign/blockmatch.py
Sparse 3D block matching between a reference channel and moving channels.

The displacement map is the measurement everything else in channel alignment
is judged against: a grid of blocks inside the specimen, each giving one
local displacement vector with a confidence, read at full resolution.

Matching
--------
Generalised phase correlation.  With ``F_r``, ``F_m`` the Fourier transforms
of the apodised, mean-free reference and moving blocks,

    R(k) = F_m(k) conj(F_r(k)) / (|F_m(k)| |F_r(k)|)^p  *  W(k)

``p = 1`` is classical phase correlation (all frequencies weighted equally,
sharp peak, noise sensitive), ``p = 0`` plain cross-correlation (dominated by
the brightest structures).  Intermediate values are more robust on
multi-stain pairs where only part of the structure is shared.  ``W`` is a
band-pass in physical frequency: a Gaussian low-pass of width
``smooth_um`` against shot noise and the different PSFs of the channels,
and a Gaussian high-pass of width ``highpass_um`` against illumination
gradients, which differ between wavelengths.  Since ``p`` whitens the
amplitudes, the band-pass must act on ``R``, not on the images.

The inverse transform of ``R`` peaks at the displacement ``u``: a structure at
reference position ``x`` appears at ``x + u`` in the moving block.  The peak
is searched inside ``max_shift_um`` and refined per axis with a three-point
parabola.

Confidence
----------
* ``peak_ratio``: peak height over the highest correlation outside an
  exclusion zone around the peak, both above the median of the search cube.
  Ambiguous or flat surfaces approach 1.
* ``ncc_before`` / ``ncc_after``: normalised cross-correlation of the
  band-passed blocks at zero shift and at ``u``, over the block core.  The
  difference shows what the shift buys; a low ``ncc_after`` means the two
  channels share little structure in that block.

Pre-zeroed background
---------------------
Acquisitions that write exact zeros outside the swept volume (and blocks of
padding) share one sharp edge across all channels.  That edge correlates
perfectly at zero shift and would bias every block it touches, so blocks
where more than ``max_zero_fraction`` of the voxels are zero in both the
reference and the moving block are skipped.  Zeros in one channel only --
background subtracted to zero -- are signal: padding is zero in every
channel of a file.  Read through a ``BlockSource`` (another view, with
padding of its own) a zero in either block counts.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import fft as sfft
from scipy import ndimage

from .volume import ImsVolume

AXES = ("z", "y", "x")
DISP_COLS = ["dz_um", "dy_um", "dx_um"]
PRIOR_COLS = ["pz_um", "py_um", "px_um"]
POS_COLS = ["z_um", "y_um", "x_um"]
MIN_PRIOR_INLIERS = {"translation": 4, "affine": 12}     # blocks a prior fit needs


# ----------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------

@dataclass
class MatchParams:
    """Block-matching parameters (physical units)."""

    level: int = 0
    block_um: tuple[float, float, float] = (80.0, 80.0, 80.0)
    spacing_um: tuple[float, float, float] = (80.0, 80.0, 80.0)
    max_shift_um: float = 12.0
    whitening: float = 0.8
    smooth_um: float = 1.0
    highpass_um: float = 20.0
    representation: str = "log"      # "log", "linear" or "gradient"
    gradient_um: float = 2.0         # Gaussian sigma of the gradient representation
    taper: float = 0.3               # Tukey alpha of the apodisation window
    refine_iterations: int = 3
    refine_tol: float = 0.02         # stop refining below this step (voxels)
    max_zero_fraction: float = 0.02
    min_mask_fraction: float = 0.5
    max_blocks: int = 2000
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CleanParams:
    """Outlier rejection of measured block displacements."""

    min_peak_ratio: float = 1.3
    min_ncc: float = 0.10
    bound_fraction: float = 0.9
    neighbour_radius_um: float = 0.0      # 0: session uses 1.75 spacings; clean() skips
    min_neighbours: int = 3
    mad_k: float = 4.0
    floor_um: float = 1.0
    iterations: int = 2

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------------
# Grid planning
# ----------------------------------------------------------------------------

def block_voxels(block_um: Sequence[float], voxel_um: Sequence[float]) -> np.ndarray:
    """Block size in voxels per axis: even and FFT-friendly, at least 16."""
    n = np.maximum(np.round(np.asarray(block_um, float) / np.asarray(voxel_um, float)), 16)
    return np.array([sfft.next_fast_len(int(v + (v % 2))) for v in n], int)


def _taper_voxels(n: int, alpha: float) -> int:
    return int(np.ceil(alpha * n / 2.0))


def search_voxels(params: MatchParams, voxel_um: Sequence[float],
                  shape: Sequence[int]) -> np.ndarray:
    """Peak search half-width per axis (at most a quarter of the block)."""
    m = np.ceil(params.max_shift_um / np.asarray(voxel_um, float)).astype(int)
    return np.minimum(m, np.asarray(shape, int) // 4)


def margin_voxels(params: MatchParams, voxel_um: Sequence[float],
                  shape: Sequence[int]) -> np.ndarray:
    """Extra moving data read around each block for the shifted resampling."""
    return search_voxels(params, voxel_um, shape) + 2


def check_params(params: MatchParams, voxel_um: Sequence[float]) -> list[str]:
    """Problems that would make the matching unreliable, as messages."""
    voxel = np.asarray(voxel_um, float)
    n = block_voxels(params.block_um, voxel)
    m = np.ceil(params.max_shift_um / voxel).astype(int)
    issues = []
    for a, ax in enumerate(AXES):
        core = n[a] - 2 * (_taper_voxels(n[a], params.taper) + m[a])
        if core < 8:
            issues.append(
                f"block too small along {ax}: {n[a]} voxels leave a core of "
                f"{core} after the taper and +-{m[a]} voxels of search -- enlarge "
                "the block or reduce Max shift")
    if not 0.0 <= params.whitening <= 1.0:
        issues.append("whitening must lie in [0, 1]")
    return issues


def plan_grid(
    volume: ImsVolume,
    params: MatchParams,
    mask: np.ndarray | None = None,
    mask_voxel: Sequence[float] | None = None,
    mask_origin: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Block positions on a regular grid inside the specimen.

    Parameters
    ----------
    volume : ImsVolume
    params : MatchParams
    mask : (Z, Y, X) bool array, optional
        Specimen mask on any (coarse) grid; blocks keep only when at least
        ``min_mask_fraction`` of a 5 x 5 x 5 sample of their footprint lies
        inside.  ``None`` keeps every block.
    mask_voxel, mask_origin : (z, y, x) um
        Geometry of *mask* in the shared frame.

    Returns
    -------
    DataFrame
        One row per block: ``block``, ``lo_z/lo_y/lo_x`` (level indices of the
        first voxel), ``n_z/n_y/n_x`` and the block centre ``z_um/y_um/x_um``.
    """
    level = params.level
    shape = volume.shape(level)
    voxel = volume.voxel(level)
    n = block_voxels(params.block_um, voxel)
    step = np.maximum(np.round(np.asarray(params.spacing_um, float) / voxel), 1).astype(int)
    margin = margin_voxels(params, voxel, n)
    if (n + 2 * margin > shape).any():
        raise ValueError(f"block {n.tolist()} plus search margin {margin.tolist()} voxels "
                         f"exceeds the level shape {shape.tolist()}")

    starts = []
    for a in range(3):
        span = shape[a] - n[a] - 2 * margin[a]
        k = span // step[a]
        offset = margin[a] + (span - k * step[a]) // 2   # centre the grid
        starts.append(offset + step[a] * np.arange(k + 1))
    lo = np.stack(np.meshgrid(*starts, indexing="ij"), -1).reshape(-1, 3)
    centres = volume.index_to_um(level, lo + (n - 1) / 2.0)

    if mask is not None:
        mvox = np.asarray(mask_voxel, float)
        morg = np.asarray(mask_origin, float)
        frac = np.linspace(-0.4, 0.4, 5)
        offs = np.stack(np.meshgrid(frac, frac, frac, indexing="ij"), -1).reshape(-1, 3)
        offs = offs * (n * voxel)
        pts = centres[:, None, :] + offs[None, :, :]
        idx = np.round((pts - morg) / mvox).astype(int)
        idx = np.clip(idx, 0, np.array(mask.shape) - 1)
        inside = mask[idx[..., 0], idx[..., 1], idx[..., 2]].mean(axis=1)
        keep = inside >= params.min_mask_fraction
        lo, centres = lo[keep], centres[keep]

    if len(lo) > params.max_blocks:
        rng = np.random.default_rng(params.seed)
        pick = np.sort(rng.choice(len(lo), params.max_blocks, replace=False))
        lo, centres = lo[pick], centres[pick]

    df = pd.DataFrame({
        "block": np.arange(len(lo)),
        "lo_z": lo[:, 0], "lo_y": lo[:, 1], "lo_x": lo[:, 2],
        "n_z": n[0], "n_y": n[1], "n_x": n[2],
    })
    df[POS_COLS] = centres
    return df


def auto_spacing(
    volume: ImsVolume,
    params: MatchParams,
    mask: np.ndarray,
    mask_voxel: Sequence[float],
    mask_origin: Sequence[float],
    floor_fraction: float = 1.0 / 3.0,
    iterations: int = 3,
    tolerance: float = 0.1,
) -> float:
    """Isotropic grid spacing (um) that fits about ``params.max_blocks`` blocks
    inside the specimen mask.

    A fixed spacing tuned on a whole specimen starves a crop (and wastes a
    whole specimen's grid on random subsampling); sizing the grid by its block
    count makes one setting work on both.  Starts from
    ``(mask volume / max_blocks) ** (1/3)`` and corrects it on the planned grid
    (``s *= (n / target) ** (1/3)``) until the count is within *tolerance* of
    the target, at most *iterations* times.  Never below *floor_fraction* of the
    block edge: neighbouring blocks then overlap by at most ``1 - floor_fraction``
    (on a specimen too small for the target, the floor wins).
    """
    target = max(int(params.max_blocks), 1)
    floor = float(np.max(params.block_um)) * floor_fraction
    mask_um3 = float(np.count_nonzero(mask) * np.prod(np.asarray(mask_voxel, float)))
    s = max((mask_um3 / target) ** (1.0 / 3.0), floor)
    for _ in range(iterations):
        grid = plan_grid(volume, replace(params, spacing_um=(s, s, s), max_blocks=10 ** 9),
                         mask, mask_voxel, mask_origin)
        n = len(grid)
        if n == 0 or abs(n - target) <= tolerance * target:
            break
        corrected = max(s * (n / target) ** (1.0 / 3.0), floor)
        if corrected == s:                       # already at the floor
            break
        s = corrected
    return round(float(s), 1)


# ----------------------------------------------------------------------------
# Single-block matching
# ----------------------------------------------------------------------------

def _tukey(n: int, alpha: float) -> np.ndarray:
    from scipy.signal.windows import tukey

    return tukey(n, alpha).astype(np.float32)


class _Spectral:
    """Per-shape cached window and frequency weights."""

    def __init__(self, shape: Sequence[int], voxel_um: Sequence[float],
                 params: MatchParams) -> None:
        self.shape = tuple(int(s) for s in shape)
        win = np.ones(self.shape, np.float32)
        for a, n in enumerate(self.shape):
            w = _tukey(n, params.taper)
            sl = [None, None, None]
            sl[a] = slice(None)
            win = win * w[tuple(sl)]
        self.window = win
        # physical frequencies (cycles / um) of the rfft layout
        f = [sfft.fftfreq(n, d=v) for n, v in zip(self.shape[:2], voxel_um[:2])]
        f.append(sfft.rfftfreq(self.shape[2], d=voxel_um[2]))
        fz, fy, fx = np.meshgrid(*f, indexing="ij", sparse=True)
        k2 = fz ** 2 + fy ** 2 + fx ** 2
        two_pi2 = 2.0 * np.pi ** 2
        # at least half a voxel per axis: a correlation peak narrower than a
        # voxel cannot be interpolated (sub-voxel estimates lock to integers)
        sig = np.maximum(float(params.smooth_um), 0.5 * np.asarray(voxel_um, float))
        self.smooth_vox = sig / np.asarray(voxel_um, float)
        low = np.exp(-two_pi2 * (sig[0] ** 2 * fz ** 2 + sig[1] ** 2 * fy ** 2
                                 + sig[2] ** 2 * fx ** 2))
        high = 1.0 - np.exp(-two_pi2 * params.highpass_um ** 2 * k2) \
            if params.highpass_um > 0 else np.ones_like(k2)
        self.band = (low * high).astype(np.float32)
        self.band[0, 0, 0] = 0.0
        taper = np.array([_taper_voxels(n, params.taper) for n in self.shape])
        self.search = search_voxels(params, voxel_um, self.shape)
        lo = taper + self.search
        hi = np.array(self.shape) - lo
        self.core = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def _transform(block: np.ndarray, params: MatchParams,
               voxel_um: Sequence[float],
               blur_um: Sequence[float] | None = None) -> np.ndarray:
    """The representation that is correlated, as float32.

    ``linear``: background-free intensity.  ``log``: its ``log1p``, so bright
    structures of one stain do not dominate.  ``gradient``: Gaussian gradient
    magnitude of the log intensity -- for channel pairs whose stains share
    boundaries (tissue edges, voids, fibres) rather than intensity patterns.

    *blur_um* (z, y, x sigma) is a Gaussian applied to the raw intensity
    first: PSF matching, blurring the sharper channel of a pair to the
    other's resolution so an edge sits at the same place in both.
    """
    v = block.astype(np.float32)
    if blur_um is not None and np.any(np.asarray(blur_um, float) > 0):
        v = ndimage.gaussian_filter(v, np.asarray(blur_um, float) / np.asarray(voxel_um, float))
    v -= np.percentile(v, 1.0)    # exact: the log below is sensitive to this offset
    np.clip(v, 0.0, None, out=v)
    if params.representation in ("log", "gradient"):
        v = np.log1p(v)
    if params.representation == "gradient":
        sigma = np.maximum(params.gradient_um / np.asarray(voxel_um, float), 0.5)
        v = ndimage.gaussian_gradient_magnitude(v, sigma).astype(np.float32)
    return v


def _window(v: np.ndarray, spec: _Spectral) -> np.ndarray:
    """Mean-free (under the window) and apodised."""
    w = spec.window
    return (v - float((v * w).sum() / w.sum())) * w


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else float("nan")


def _three_point(c_m: float, c_0: float, c_p: float) -> float:
    """Sub-voxel offset of a peak from three samples.

    Gaussian fit (parabola through the logarithms) when all samples are
    positive -- exact for the Gaussian-shaped peak the low-pass imposes --
    otherwise a parabola.
    """
    if min(c_m, c_0, c_p) > 0:
        c_m, c_0, c_p = np.log(c_m), np.log(c_0), np.log(c_p)
    den = c_m - 2.0 * c_0 + c_p
    if den >= 0:                       # not a maximum: no refinement
        return 0.0
    return float(np.clip(0.5 * (c_m - c_p) / den, -0.5, 0.5))


def _local_peak(corr: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Per-axis three-point refinement around integer index *centre* (wrapped)."""
    shape = np.array(corr.shape)
    c0 = float(corr[tuple(centre % shape)])
    sub = np.zeros(3)
    for a in range(3):
        lo_i = centre.copy(); lo_i[a] -= 1
        hi_i = centre.copy(); hi_i[a] += 1
        sub[a] = _three_point(float(corr[tuple(lo_i % shape)]), c0,
                              float(corr[tuple(hi_i % shape)]))
    return sub


def _peak_ratio(cube: np.ndarray, p_idx: np.ndarray, base: float) -> float:
    """Main peak over the strongest competing peak, both above *base*.

    Competing peaks are local maxima outside the main peak's lobe (the
    connected region above half its height).  A fixed exclusion radius would
    compare a broad main peak -- blurred data, a wide PSF -- with its own
    shoulder and report an excellent match as ambiguous.
    """
    peak = float(cube[tuple(p_idx)])
    if peak <= base:
        return 1.0
    lobe_mask = cube > base + 0.5 * (peak - base)
    labels, _ = ndimage.label(lobe_mask)
    lobe = labels == labels[tuple(p_idx)]
    local_max = ndimage.maximum_filter(cube, size=3, mode="nearest") == cube
    rivals = cube[local_max & ~lobe]
    second = float(rivals.max()) if rivals.size else base
    den = second - base
    return float((peak - base) / den) if den > 0 else float("inf")


def phase_shift(spectrum: np.ndarray, shift: Sequence[float],
                shape: Sequence[int]) -> np.ndarray:
    """``rfftn`` spectrum of data moved by +*shift* voxels (periodic).

    The shift theorem as three 1D phase ramps broadcast over the spectrum --
    the same result as ``ndimage.fourier_shift``, which evaluates a complex
    exponential per element in double precision and was 40% of the block-
    matching time (and does not release the GIL).
    """
    n = [int(v) for v in shape]
    ramps = []
    for a, freq in enumerate((sfft.fftfreq(n[0]), sfft.fftfreq(n[1]), sfft.rfftfreq(n[2]))):
        r = np.exp(-2j * np.pi * freq * float(shift[a])).astype(spectrum.dtype)
        sl = [None, None, None]
        sl[a] = slice(None)
        ramps.append(r[tuple(sl)])
    return spectrum * ramps[0] * ramps[1] * ramps[2]


def _whiten(cross: np.ndarray, p: float) -> np.ndarray:
    if p <= 0:
        return cross
    scale = np.power(np.abs(cross), p)
    return cross / (scale + 1e-6 * float(scale.max()) + 1e-30)


class _Moving:
    """Moving data with a margin, resampled at ``x + s`` on the block grid.

    Shifting the *data* and re-applying the window keeps the window fixed
    to the content.  Shifting the correlation instead (or windowing both
    blocks in place) leaves the window's own autocorrelation in the
    estimate, which biases sub-voxel shifts toward zero.
    """

    def __init__(self, data: np.ndarray, margin: np.ndarray, shape: Sequence[int],
                 params: MatchParams, voxel_um: Sequence[float],
                 blur_um: Sequence[float] | None = None) -> None:
        self.margin = np.asarray(margin, int)
        self.shape = tuple(int(s) for s in shape)
        self.data = _transform(data, params, voxel_um, blur_um)
        self._spectrum = None

    def crop(self, shift_vox: np.ndarray | None = None) -> np.ndarray:
        """Block-sized data sampled at ``x + shift`` (voxels)."""
        v = self.data
        if shift_vox is not None and np.any(np.abs(shift_vox) > 1e-6):
            if self._spectrum is None:
                self._spectrum = sfft.rfftn(v, workers=1)
            # sampling at x + s = moving the content by -s
            f = phase_shift(self._spectrum, -np.asarray(shift_vox, float), v.shape)
            v = sfft.irfftn(f, s=v.shape, workers=1)
        m = self.margin
        return v[m[0]:m[0] + self.shape[0], m[1]:m[1] + self.shape[1],
                 m[2]:m[2] + self.shape[2]]


def match_pair(
    ref_block: np.ndarray,
    mov_block: np.ndarray,
    voxel_um: Sequence[float],
    params: MatchParams,
    spec: _Spectral | None = None,
    ref_spectrum: np.ndarray | None = None,
    margin: Sequence[int] = (0, 0, 0),
    blur_um: tuple | None = None,
) -> dict:
    """Displacement of the moving data relative to *ref_block*.

    Parameters
    ----------
    ref_block : (Z, Y, X) array
    mov_block : array
        Same grid, extended by *margin* voxels on every side (``margin`` 0:
        same shape as the reference, refinement then wraps periodically).
    voxel_um : (dz, dy, dx)
    params : MatchParams
    spec : _Spectral, optional
        Cached window / weights for this block shape (built when ``None``).
    ref_spectrum : complex array, optional
        ``rfftn`` of the prepared reference block, to reuse across moving
        channels.
    margin : (mz, my, mx)
        Extra voxels of *mov_block* on each side of the block.
    blur_um : (ref_sigma, mov_sigma), optional
        PSF-matching blur (z, y, x um each) of the reference and the moving
        data; the reference blur only matters when *ref_spectrum* is None.

    Returns
    -------
    dict
        ``dz_um, dy_um, dx_um`` (moving offset ``u``), ``peak``,
        ``peak_ratio``, ``ncc_before``, ``ncc_after``, ``at_bound`` (peak on
        the search border along some axis).
    """
    voxel = np.asarray(voxel_um, float)
    shape = ref_block.shape
    if spec is None:
        spec = _Spectral(shape, voxel, params)
    if ref_spectrum is None:
        ref_blur = blur_um[0] if blur_um is not None else None
        ref_spectrum = sfft.rfftn(_window(_transform(ref_block, params, voxel, ref_blur),
                                          spec), workers=1)
    mov = _Moving(mov_block, margin, shape, params, voxel,
                  blur_um[1] if blur_um is not None else None)

    def correlate(shift_vox=None):
        fm = sfft.rfftn(_window(mov.crop(shift_vox), spec), workers=1)
        cross = _whiten(fm * np.conj(ref_spectrum), params.whitening) * spec.band
        return sfft.irfftn(cross, s=spec.shape, workers=1), fm

    corr, fm0 = correlate()
    m = spec.search
    idx = [np.arange(-int(mm), int(mm) + 1) % int(n) for mm, n in zip(m, spec.shape)]
    cube = corr[np.ix_(*idx)]
    base = float(np.median(cube))
    p_idx = np.array(np.unravel_index(int(np.argmax(cube)), cube.shape))
    peak = float(cube[tuple(p_idx)])
    at_bound = bool(((p_idx == 0) | (p_idx == np.array(cube.shape) - 1)).any())

    peak_ratio = _peak_ratio(cube, p_idx, base)

    shift_vox = (p_idx - m).astype(float)
    fm1 = fm0
    if not at_bound:
        shift_vox += _local_peak(corr, (p_idx - m).astype(int))
        # Iterative refinement: resample the moving data at the current
        # estimate and fit the residual peak at zero, where three-point
        # estimators are unbiased.
        for _ in range(params.refine_iterations):
            c2, fm1 = correlate(shift_vox)
            step = _local_peak(c2, np.zeros(3, int))
            shift_vox += step
            if np.abs(step).max() < params.refine_tol:
                break
        else:
            fm1 = correlate(shift_vox)[1]

    # NCC of the band-passed blocks over the core, before / after the shift
    core = spec.core
    bp_r = sfft.irfftn(ref_spectrum * spec.band, s=spec.shape, workers=1)[core]
    bp_m0 = sfft.irfftn(fm0 * spec.band, s=spec.shape, workers=1)[core]
    bp_m1 = sfft.irfftn(fm1 * spec.band, s=spec.shape, workers=1)[core]

    disp = shift_vox * voxel
    return {"dz_um": float(disp[0]), "dy_um": float(disp[1]), "dx_um": float(disp[2]),
            "peak": peak, "peak_ratio": peak_ratio,
            "ncc_before": _ncc(bp_r, bp_m0), "ncc_after": _ncc(bp_r, bp_m1),
            "at_bound": at_bound}


# ----------------------------------------------------------------------------
# Whole-grid measurement
# ----------------------------------------------------------------------------

@dataclass
class AffinePrior:
    """Smooth displacement model used as the search centre of fine matching.

    ``u(x) = coef[0] + ((x - centre) / 1000) @ coef[1:4]`` (um, x in um): a
    translation (``coef[1:4] = 0``) or an affine field.
    """

    coef: np.ndarray                      # (4, 3)
    centre_um: np.ndarray                 # (3,)

    def __call__(self, pts_um) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(pts_um, float))
        rel = (pts - self.centre_um) / 1000.0
        return self.coef[0] + rel @ self.coef[1:4]

    def to_dict(self) -> dict:
        return {"coef": np.asarray(self.coef).tolist(),
                "centre_um": np.asarray(self.centre_um).tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "AffinePrior":
        return cls(np.asarray(d["coef"], float), np.asarray(d["centre_um"], float))


def fit_prior(df: pd.DataFrame, centre_um: Sequence[float], model: str = "affine",
              trim_k: float = 3.0) -> AffinePrior:
    """Robust translation or affine fit to the inliers of one channel.

    Weighted least squares (``weight`` column, else ``ncc_after**2``), then refits without
    blocks whose residual exceeds the median by *trim_k* robust deviations.
    """
    sel = df[df["inlier"]] if "inlier" in df else df
    if len(sel) < MIN_PRIOR_INLIERS[model]:
        article = "an" if model[0] in "aeiou" else "a"
        raise ValueError(f"{len(sel)} inlier blocks are too few for {article} {model} prior")
    centre = np.asarray(centre_um, float)
    rel = (sel[POS_COLS].to_numpy(float) - centre) / 1000.0
    if model == "translation":
        A = np.ones((len(sel), 1))
    else:
        A = np.hstack([np.ones((len(sel), 1)), rel])
    Y = sel[DISP_COLS].to_numpy(float)
    if "weight" in sel:
        w = sel["weight"].to_numpy(float)
    elif "ncc_after" in sel:
        w = np.clip(sel["ncc_after"].to_numpy(float), 0.05, 1.0) ** 2
    else:
        w = np.ones(len(sel))
    keep = np.ones(len(sel), bool)
    beta = np.zeros((A.shape[1], 3))
    for _ in range(3):
        sw = np.sqrt(w[keep])[:, None]
        beta, *_ = np.linalg.lstsq(A[keep] * sw, Y[keep] * sw, rcond=None)
        res = np.linalg.norm(Y - A @ beta, axis=1)
        keep = res <= np.median(res) + trim_k * (_robust_sigma(res) + 1e-6)
    coef = np.zeros((4, 3))
    coef[:beta.shape[0]] = beta
    return AffinePrior(coef, centre)


class BlockSource:
    """Reader of the block pairs :func:`measure` matches, in place of the file.

    Without a source, both blocks come from the measured file and the moving
    read is moved by a whole-voxel prior.  A source delivers both blocks on the
    reference grid itself, e.g. the moving block from another file resampled
    through a full transform (``mview.warpread.WarpedSource``).

    A source travels to the worker processes with every batch, so it must be
    picklable and small: open files in :meth:`open`, which is called again for
    every batch and should then cost nothing.

    Attributes
    ----------
    paths : tuple of str
        Files the source reads; the worker pool is rebuilt when they change
        (empty: the pool is keyed by the measured file).
    """

    paths: tuple[str, ...] = ()

    def open(self, cache_gb: float) -> None:
        """Make the files readable in this process.

        Parameters
        ----------
        cache_gb : float
            Chunk-cache budget of each file opened.
        """
        raise NotImplementedError

    def reference(self, level: int, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """Reference block: index box ``[lo, hi)`` of the reference grid.

        Parameters
        ----------
        level : int
            Pyramid level of the reference grid (``params.level``).
        lo, hi : ndarray of int, shape (3,)
            Index box (z, y, x).

        Returns
        -------
        ndarray
            Block of shape ``hi - lo``.
        """
        raise NotImplementedError

    def moving(
        self, level: int, lo: np.ndarray, hi: np.ndarray, margin: np.ndarray
    ) -> tuple[np.ndarray | None, str, np.ndarray]:
        """Moving block on the reference grid, extended by *margin* voxels.

        Parameters
        ----------
        level : int
            Pyramid level of the reference grid.
        lo, hi : ndarray of int, shape (3,)
            Index box of the reference block.
        margin : ndarray of int, shape (3,)
            Extra voxels on every side: the block covers
            ``[lo - margin, hi + margin)``.

        Returns
        -------
        block : ndarray or None
            None when the block cannot be delivered.
        status : str
            ``"ok"``, else why *block* is None (the table's ``status``).
        prior_um : ndarray, shape (3,)
            Displacement (um, z, y, x) the source already applied at the
            block centre; :func:`measure` adds it to the measured residual.
        """
        raise NotImplementedError


@dataclass
class _Job:
    """Everything a worker needs to match grid rows (picklable)."""

    path: str
    level: int
    ref_channel: int
    moving_channels: list
    params: MatchParams
    shape: tuple
    margin: np.ndarray
    voxel: np.ndarray
    vol_shape: np.ndarray
    priors: dict | None
    blur: dict | None
    source: BlockSource | None = None


def _match_row(volume: ImsVolume, job: _Job, spec: _Spectral, row: dict) -> list[dict]:
    """All moving channels of one grid block."""
    if job.source is not None:
        return _match_source_row(job, spec, row)
    shape, margin, voxel, params = job.shape, job.margin, job.voxel, job.params
    lo = np.array([row["lo_z"], row["lo_y"], row["lo_x"]], int)
    hi = lo + np.array(shape)
    ref = volume.read(job.ref_channel, job.level, lo, hi)
    ref_zero = ref == 0
    pos = np.array([row["z_um"], row["y_um"], row["x_um"]])
    base = {"block": int(row["block"]), "z_um": row["z_um"], "y_um": row["y_um"],
            "x_um": row["x_um"]}
    out = []
    ref_specs: dict = {}
    for c in job.moving_channels:
        start = np.zeros(3, int)
        if job.priors and c in job.priors:
            start = np.round(np.asarray(job.priors[c](pos)).ravel() / voxel).astype(int)
        p_um = start * voxel
        rec = dict(base, channel=c, pz_um=p_um[0], py_um=p_um[1], px_um=p_um[2])
        mlo, mhi = lo + start - margin, hi + start + margin
        if (mlo < 0).any() or (mhi > job.vol_shape).any():
            rec.update(status="edge", zero_frac=np.nan)
            out.append(rec)
            continue
        mov = volume.read(c, job.level, mlo, mhi)
        centre = mov[margin[0]:margin[0] + shape[0], margin[1]:margin[1] + shape[1],
                     margin[2]:margin[2] + shape[2]]
        zero = float((ref_zero & (centre == 0)).mean())     # shared zeros only
        rec["zero_frac"] = zero
        if zero > params.max_zero_fraction:
            rec["status"] = "zeros"
        elif ref.max() == ref.min() or centre.max() == centre.min():
            rec["status"] = "flat"
        else:
            pair_blur = job.blur.get(c) if job.blur else None
            ref_blur = tuple(np.round(pair_blur[0], 3)) if pair_blur is not None else None
            if ref_blur not in ref_specs:
                ref_specs[ref_blur] = sfft.rfftn(
                    _window(_transform(ref, params, voxel, ref_blur), spec), workers=1)
            res = match_pair(ref, mov, voxel, params, spec, ref_specs[ref_blur], margin,
                             pair_blur)
            for col, p_ in zip(DISP_COLS, p_um):
                res[col] += float(p_)
            rec.update(res)
            rec["status"] = "ok"
        out.append(rec)
    return out


def _match_source_row(job: _Job, spec: _Spectral, row: dict) -> list[dict]:
    """One grid block with both blocks read through ``job.source``.

    As the default path, with the source's continuous prior in place of the
    whole-voxel one and without PSF blur (the source applies its own); the one
    moving block is recorded under the channel label ``job.moving_channels[0]``.
    """
    shape, margin, voxel, params = job.shape, job.margin, job.voxel, job.params
    lo = np.array([row["lo_z"], row["lo_y"], row["lo_x"]], int)
    hi = lo + np.array(shape)
    ref = job.source.reference(job.level, lo, hi)
    mov, status, prior_um = job.source.moving(job.level, lo, hi, margin)
    p_um = np.asarray(prior_um, float).ravel()
    rec = {"block": int(row["block"]), "z_um": row["z_um"], "y_um": row["y_um"],
           "x_um": row["x_um"], "channel": job.moving_channels[0],
           "pz_um": p_um[0], "py_um": p_um[1], "px_um": p_um[2]}
    if mov is None:
        rec.update(status=status, zero_frac=np.nan)
        return [rec]
    centre = mov[margin[0]:margin[0] + shape[0], margin[1]:margin[1] + shape[1],
                 margin[2]:margin[2] + shape[2]]
    zero = max(float((ref == 0).mean()), float((centre == 0).mean()))
    rec["zero_frac"] = zero
    if zero > params.max_zero_fraction:
        rec["status"] = "zeros"
    elif ref.max() == ref.min() or centre.max() == centre.min():
        rec["status"] = "flat"
    else:
        res = match_pair(ref, mov, voxel, params, spec, None, margin, None)
        for col, p_ in zip(DISP_COLS, p_um):
            res[col] += float(p_)
        rec.update(res)
        rec["status"] = "ok"
    return [rec]


# -- process workers ---------------------------------------------------------
#
# Threads plateau near 25 blocks/s: parts of the per-block work (the Gaussian
# PSF blur, small numpy steps) hold the GIL, and every HDF5 call shares
# h5py's lock.  Worker processes have neither problem -- each opens the file
# itself -- and scale with the cores.  The pool is kept alive between calls
# (PSF tuning and refinement call measure() many times) and rebuilt only when
# the file or the size changes.

_WORKER: dict = {}
_POOL: dict = {}


def _worker_init(paths: tuple[str, ...], cache_gb: float) -> None:
    _WORKER["volume"] = ImsVolume(paths[0], cache_gb=cache_gb)
    _WORKER["specs"] = {}
    _WORKER["cache_gb"] = cache_gb


def _worker_batch(job: _Job, rows: list[dict]) -> list[dict]:
    vol = _WORKER["volume"]
    if job.source is not None:
        job.source.open(_WORKER["cache_gb"])
    key = (job.shape, tuple(np.round(job.voxel, 6)), repr(job.params))
    spec = _WORKER["specs"].get(key)
    if spec is None:
        spec = _WORKER["specs"][key] = _Spectral(job.shape, job.voxel, job.params)
    out = []
    for row in rows:
        out.extend(_match_row(vol, job, spec, row))
    return out


def _process_pool(paths: tuple[str, ...], n: int, cache_gb: float):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    key = (tuple(str(p) for p in paths), int(n), float(cache_gb))
    if _POOL.get("key") != key:
        shutdown_workers()
        _POOL["pool"] = ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn"),
                                            initializer=_worker_init,
                                            initargs=(key[0], cache_gb))
        _POOL["key"] = key
    return _POOL["pool"]


def shutdown_workers() -> None:
    """Stop the worker processes (they are reused until the file changes)."""
    pool = _POOL.pop("pool", None)
    _POOL.pop("key", None)
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


def measure(
    volume: ImsVolume,
    grid: pd.DataFrame,
    ref_channel: int,
    moving_channels: Sequence[int],
    params: MatchParams,
    workers: int | None = None,
    progress: Callable[[int, int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    priors: dict | None = None,
    blur: dict | None = None,
    backend: str = "auto",
    cache_gb: float = 0.25,
    log: Callable[[str], None] | None = None,
    source: BlockSource | None = None,
) -> pd.DataFrame:
    """Match every grid block of each moving channel against the reference.

    Reads only the blocks (all channels of one block per task).  HDF5 reads
    serialise on h5py's global lock; the FFT work of other blocks proceeds
    meanwhile, so a thread pool keeps the CPUs busy without process start-up.

    Parameters
    ----------
    priors : dict, optional
        ``{channel: callable}`` returning the expected displacement (um) at
        block centres, typically an :class:`AffinePrior` from a coarse pass.
        The moving block is then read around the prior position (snapped to
        whole voxels) and ``max_shift_um`` bounds the deviation from it, so a
        large global offset costs no search range.
    blur : dict, optional
        ``{channel: (ref_sigma_um, mov_sigma_um)}`` PSF-matching blur per
        moving channel (z, y, x each; zeros = none).
    backend : {"auto", "processes", "threads"}
        ``processes`` runs *workers* processes (each with its own file handle
        and a *cache_gb* chunk cache) -- several times faster on many cores;
        ``threads`` shares this process (no start-up, but limited by the GIL
        and h5py's lock to ~25 blocks/s).  ``auto`` = processes from 100
        blocks on, falling back to threads if processes cannot start.
        Windows starts workers by re-importing the main module: from a
        script, call this under ``if __name__ == "__main__":`` (notebooks
        need nothing).
    source : BlockSource, optional
        Reads both blocks of every grid block instead of *volume*, which then
        only supplies the reference grid (level geometry).  *moving_channels*
        holds one channel label for the table; *priors* and *blur* are
        ignored.  The source's ``prior_um`` is recorded as ``pz_um / py_um /
        px_um`` and added to the measured displacement (not snapped to whole
        voxels); the ``zeros`` and ``flat`` checks apply as without a source,
        and a moving block the source cannot deliver gets its status.  Workers
        call ``source.open(cache_gb)`` (threads: once, here; processes: per
        batch) and are rebuilt when ``source.paths`` change.

    Returns
    -------
    DataFrame
        One row per (block, moving channel): the grid columns, ``channel``,
        the :func:`match_pair` fields (``ncc_before`` is taken at the search
        centre), the search centre ``pz_um / py_um / px_um``, ``zero_frac``
        and ``status`` (``"ok"``, ``"zeros"``, ``"flat"`` or ``"edge"`` when
        the prior position leaves the volume).
    """
    level = params.level
    voxel = volume.voxel(level)
    issues = check_params(params, voxel)
    if issues:
        raise ValueError("; ".join(issues))
    if len(grid) == 0:
        raise ValueError("the grid has no blocks -- check the mask and the block size")
    moving_channels = [int(c) for c in moving_channels]
    if source is not None and len(moving_channels) != 1:
        raise ValueError("a block source gives one moving block per grid block: "
                         f"pass one moving channel label, not {moving_channels}")
    shape = tuple(int(grid[f"n_{a}"].iloc[0]) for a in AXES)
    spec = _Spectral(shape, voxel, params)
    margin = margin_voxels(params, voxel, shape)

    vol_shape = volume.shape(level)
    job = _Job(str(volume.path), level, ref_channel, moving_channels, params, shape,
               margin, np.asarray(voxel, float), np.asarray(vol_shape), priors, blur,
               source)
    rows = grid.to_dict("records")
    total = len(rows)
    n_workers = workers or max(1, min(32, (os.cpu_count() or 4) // 2))
    use_proc = backend == "processes" or (backend == "auto" and total >= 100)
    records: list[dict] = []
    done = 0

    def tick(n: int) -> bool:
        nonlocal done
        done += n
        if progress is not None:
            progress(done, total)
        return should_stop is not None and should_stop()

    if use_proc:
        try:
            paths = (source.paths if source is not None else ()) or (str(volume.path),)
            pool = _process_pool(paths, n_workers, cache_gb)
            size = max(2, min(16, total // (4 * n_workers) or 1))
            batches = [rows[i:i + size] for i in range(0, total, size)]
            futures = {pool.submit(_worker_batch, job, b): len(b) for b in batches}
            try:
                for fut in as_completed(futures):
                    records.extend(fut.result())
                    if tick(futures[fut]):
                        break
            finally:
                for f in futures:
                    f.cancel()
        except Exception as exc:                  # pool could not start or broke
            shutdown_workers()
            if backend == "processes":
                raise
            if log:
                log(f"worker processes failed ({type(exc).__name__}: {exc}); using threads")
            records, done = [], 0
            use_proc = False
    if not use_proc:
        if source is not None:
            source.open(cache_gb)
        with ThreadPoolExecutor(max_workers=n_workers) as tpool:
            futures = [tpool.submit(_match_row, volume, job, spec, row) for row in rows]
            try:
                for fut in as_completed(futures):
                    records.extend(fut.result())
                    if tick(1):
                        break
            finally:
                for f in futures:
                    f.cancel()

    df = pd.DataFrame.from_records(records)
    cols = ["block", "channel", *POS_COLS, *DISP_COLS, *PRIOR_COLS, "peak", "peak_ratio",
            "ncc_before", "ncc_after", "at_bound", "zero_frac", "status"]
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    df = df[cols].sort_values(["channel", "block"]).reset_index(drop=True)
    df["at_bound"] = df["at_bound"].fillna(False).astype(bool)
    return df


# ----------------------------------------------------------------------------
# Cleaning
# ----------------------------------------------------------------------------

def _robust_sigma(values: np.ndarray) -> float:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def clean(df: pd.DataFrame, params: CleanParams,
          max_shift_um: float | None = None) -> pd.DataFrame:
    """Flag unreliable block displacements, per moving channel.

    Adds ``inlier`` (bool) and ``reject`` (reason, empty for inliers):

    * ``status`` -- the block was skipped during measurement;
    * ``confidence`` -- ``peak_ratio`` or ``ncc_after`` below threshold, or the
      shift made the correlation worse;
    * ``bound`` -- peak on or near the search border;
    * ``neighbours`` -- deviates from the median of the inlier neighbours
      within ``neighbour_radius_um`` by more than
      ``max(floor_um, mad_k * sigma)``, sigma being the robust spread of all
      such deviations (iterated).
    """
    from scipy.spatial import cKDTree

    out = df.copy()
    out["reject"] = ""
    out.loc[out["status"] != "ok", "reject"] = "status"
    ok = out["reject"] == ""
    weak = ok & ((out["peak_ratio"] < params.min_peak_ratio)
                 | (out["ncc_after"] < params.min_ncc)
                 | (out["ncc_after"] < out["ncc_before"] - 0.02))
    out.loc[weak, "reject"] = "confidence"
    ok = out["reject"] == ""
    bound = ok & out["at_bound"].astype(bool)
    if max_shift_um:
        lim = params.bound_fraction * float(max_shift_um)
        start = 0.0
        if set(PRIOR_COLS) <= set(out.columns):
            start = out[PRIOR_COLS].fillna(0.0).to_numpy(float)
        dev = np.abs(out[DISP_COLS].to_numpy(float) - start)
        bound |= ok & pd.Series((dev > lim).any(axis=1), index=out.index)
    out.loc[bound, "reject"] = "bound"

    for _ in range(max(1, params.iterations)):
        for ch in out["channel"].unique():
            sel = (out["channel"] == ch) & (out["reject"] == "")
            idx = np.flatnonzero(sel.to_numpy())
            if len(idx) <= params.min_neighbours:
                continue
            pos = out.loc[sel, POS_COLS].to_numpy(float)
            disp = out.loc[sel, DISP_COLS].to_numpy(float)
            tree = cKDTree(pos)
            dev = np.full(len(idx), np.nan)
            for i, nb in enumerate(tree.query_ball_point(pos, params.neighbour_radius_um)):
                nb = [j for j in nb if j != i]
                if len(nb) >= params.min_neighbours:
                    dev[i] = float(np.linalg.norm(disp[i] - np.median(disp[nb], axis=0)))
            if np.isfinite(dev).sum() < params.min_neighbours:
                continue
            sigma = _robust_sigma(dev[np.isfinite(dev)])
            limit = max(params.floor_um, params.mad_k * sigma)
            bad = np.isfinite(dev) & (dev > limit)
            out.iloc[idx[bad], out.columns.get_loc("reject")] = "neighbours"
    out["inlier"] = out["reject"] == ""
    return out


def measurement_noise(df: pd.DataFrame, block_um: Sequence[float],
                      centre_um: Sequence[float], shell: float = 1.25) -> dict:
    """Per-axis measurement noise of the inlier blocks, independent of the grid spacing.

    Neighbouring blocks see nearly the same field, so half the variance of their
    displacement differences is the per-block noise -- provided that

    * the two blocks share no voxels: overlapping blocks share noise and agree too
      well, so on a grid denser than the block size the figure would fall;
    * the field between them is taken out: on a sparse grid the differences carry
      real field variation, and the figure would rise.

    So the affine trend is removed first (robust fit, translation if the blocks are
    too few), and only pairs that are at least one block apart along some axis are
    used, in the nearest such shell (up to *shell* times the shortest distance).  On
    the knee data the crop (74 um grid) and the whole knee (235 um) agree to 0.1 um
    per axis; neighbour differences over all pairs within 1.5 spacings gave 0.78 and
    1.18 um (3D).

    Returns
    -------
    dict
        ``n_pairs``, ``sigma_um`` (z, y, x; NaN with fewer than 10 pairs) and
        ``distance_um`` (outer radius of the shell).
    """
    from scipy.spatial import cKDTree

    none = {"n_pairs": 0, "sigma_um": [float("nan")] * 3, "distance_um": float("nan")}
    sel = df[df["inlier"]] if "inlier" in df else df
    prior = None
    for model in ("affine", "translation"):
        try:
            prior = fit_prior(sel, centre_um, model)
            break
        except ValueError:
            continue
    if prior is None:
        return none
    pos = sel[POS_COLS].to_numpy(float)
    res = sel[DISP_COLS].to_numpy(float) - prior(pos)
    block = np.asarray(block_um, float)
    tree = cKDTree(pos)
    span = float(np.linalg.norm(pos.max(0) - pos.min(0)))
    radius = 2.0 * float(block.max())
    while True:                      # widen until pairs one block apart turn up
        pairs = tree.query_pairs(radius, output_type="ndarray")
        d = pos[pairs[:, 1]] - pos[pairs[:, 0]] if len(pairs) else np.zeros((0, 3))
        apart = (np.abs(d) >= block - 1e-6).any(axis=1)
        if apart.sum() >= 10 or radius > span:
            break
        radius *= 2.0
    pairs, dist = pairs[apart], np.linalg.norm(d[apart], axis=1)
    if len(pairs) == 0:
        return none
    outer = shell * float(np.percentile(dist, 1))
    near = dist <= outer
    if near.sum() < 10:
        return {**none, "n_pairs": int(near.sum()), "distance_um": outer}
    diff = res[pairs[near, 0]] - res[pairs[near, 1]]
    return {"n_pairs": int(near.sum()),
            "sigma_um": [_robust_sigma(diff[:, a]) / np.sqrt(2.0) for a in range(3)],
            "distance_um": outer}


def summary_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Blocks per channel by outcome (inlier or rejection reason)."""
    outcome = np.where(df["inlier"], "inlier", df["reject"]) if "inlier" in df \
        else df["status"]
    tab = pd.crosstab(df["channel"], outcome)
    tab["total"] = tab.sum(axis=1)
    return tab
