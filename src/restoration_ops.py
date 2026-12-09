"""
src/restoration_ops.py
Image restoration operations for ``notebooks/X_image_restoration.ipynb``.

Every operation works on a float32 ``(Z, Y, X)`` block in the source's
intensity units and takes its sizes in **micrometres**, so a recipe tuned on a
coarse pyramid level means the same thing at full resolution.

Operations that need whole-volume statistics (percentile ranges, a
flat-field profile, a depth gain curve) are split in two: ``fit`` runs once
on the preview volume and returns a small *state*; ``apply`` then uses that
state on any block -- the preview, a full-resolution check box, or one Z slab
of the final run -- so slabs never disagree and no seams appear.  Positional
state (the flat-field profile, the depth curve) is stored in micrometres and
interpolated onto the block's own grid.

Each operation declares its *halo*: how far (um) along each axis it looks
beyond a voxel.  The pipeline reads that much extra data around every block
and trims it afterwards, which makes slab-wise processing identical to
processing the whole volume at once.

Registry: :data:`OPS`, keyed by operation name.  Adding an operation means
adding one :class:`OpSpec` with its parameters and functions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

import restoration_backend as rb

try:
    import pywt
    HAS_PYWT = True
except ImportError:  # destriping needs PyWavelets
    HAS_PYWT = False

try:
    import numba
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False



# ----------------------------------------------------------------------------
# Block context
# ----------------------------------------------------------------------------

@dataclass
class BlockContext:
    """Where a block sits: voxel size and physical coordinates (um).

    ``z_um`` / ``y_um`` / ``x_um`` are the voxel-centre coordinates of the
    block's planes, rows and columns in the source's level-0 anchored frame;
    ``out_max`` is the largest value of the output dtype (for range
    stretching).
    """

    voxel_um: Tuple[float, float, float]
    z_um: np.ndarray
    y_um: np.ndarray
    x_um: np.ndarray
    out_max: float = 65535.0

    @classmethod
    def for_block(cls, shape: Sequence[int], voxel_um: Sequence[float],
                  origin_um: Sequence[float], out_max: float = 65535.0
                  ) -> "BlockContext":
        coords = [o + v * np.arange(n) for n, v, o in zip(shape, voxel_um, origin_um)]
        return cls(tuple(float(v) for v in voxel_um), *coords, out_max=out_max)


@dataclass
class Param:
    """One operation parameter, rendered as a widget by the recipe builder."""

    name: str
    label: str
    default: Any
    kind: str = 'float'              # float | int | choice | bool
    lo: Optional[float] = None
    hi: Optional[float] = None
    step: Optional[float] = None
    choices: Optional[List[Tuple[str, Any]]] = None
    unit: str = ''
    help: str = ''


@dataclass
class OpSpec:
    """An operation: parameters, halo, optional fit, apply."""

    name: str
    label: str
    category: str
    params: List[Param]
    apply: Callable[[np.ndarray, Dict, Dict, BlockContext], np.ndarray]
    halo_um: Callable[[Dict], Tuple[float, float, float]] = lambda p: (0.0, 0.0, 0.0)
    fit: Optional[Callable[[np.ndarray, Dict, BlockContext], Dict]] = None
    help: str = ''
    slow: bool = False
    # peak working memory, in float32 copies of the block it is given
    mem_factor: float = 3.0
    # needs whole XY planes (per-plane FFT / statistics): never split in Y
    whole_planes: bool = False

    def defaults(self) -> Dict[str, Any]:
        return {p.name: p.default for p in self.params}


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def _sigma_vox(sigma_um: Sequence[float], voxel_um: Sequence[float]) -> List[float]:
    return [max(float(s), 0.0) / float(v) for s, v in zip(sigma_um, voxel_um)]


def _size_vox(size_um: float, voxel: float) -> int:
    """Odd window size in voxels covering *size_um* (at least 1)."""
    n = int(round(float(size_um) / float(voxel)))
    return max(1, n | 1)


def _percentiles(vol: np.ndarray, pcts: Sequence[float],
                 max_samples: int = 20_000_000) -> List[float]:
    step = max(1, int(np.ceil((vol.size / max_samples) ** (1 / vol.ndim))))
    sample = vol[tuple(slice(None, None, step) for _ in range(vol.ndim))]
    return [float(v) for v in np.percentile(sample, pcts)]


def _interp_curve(x_new: np.ndarray, x: Sequence[float], y: Sequence[float]) -> np.ndarray:
    return np.interp(x_new, np.asarray(x, float), np.asarray(y, float))


def _interp_profile(state: Dict, ctx: BlockContext) -> np.ndarray:
    """An XY profile stored on its own um grid, sampled on the block grid."""
    key = ('profile', len(ctx.y_um), len(ctx.x_um), float(ctx.y_um[0]), float(ctx.x_um[0]),
           ctx.voxel_um[1], ctx.voxel_um[2])
    cache = state.setdefault('_cache', {})
    if key not in cache:
        prof = np.asarray(state['profile'], np.float32)
        oy, ox = state['origin_um']
        vy, vx = state['voxel_um']
        py = oy + vy * np.arange(prof.shape[0])
        px = ox + vx * np.arange(prof.shape[1])
        # separable linear interpolation, edges held constant
        cols = np.stack([np.interp(ctx.y_um, py, prof[:, j]) for j in range(prof.shape[1])],
                        axis=1)
        cache.clear()
        cache[key] = np.stack([np.interp(ctx.x_um, px, row) for row in cols]).astype(np.float32)
    return cache[key]


# ----------------------------------------------------------------------------
# Denoising
# ----------------------------------------------------------------------------

def _gaussian(vol, p, s, ctx):
    return rb.gaussian(vol, _sigma_vox((p['sigma_z'], p['sigma_xy'], p['sigma_xy']),
                                       ctx.voxel_um))


def _median(vol, p, s, ctx):
    size = (_size_vox(p['size_z'], ctx.voxel_um[0]),
            _size_vox(p['size_xy'], ctx.voxel_um[1]),
            _size_vox(p['size_xy'], ctx.voxel_um[2]))
    return rb.median(vol, size)


def _hot_pixels(vol, p, s, ctx):
    """Replace isolated outliers (hot pixels, cosmic hits) by the 3x3 median.

    The noise scale is the per-plane median absolute deviation of the
    residual, so the threshold adapts to each plane's noise.  Exact zeros
    are left out of it: on a flat background (padding, clipped background
    subtraction) they would drive the scale to 0 and flag every local
    maximum of real structure.
    """
    med = rb.median(vol, (1, 3, 3))
    resid = vol - med
    mad = np.empty(vol.shape[0], np.float32)
    for z, r in enumerate(np.abs(resid).reshape(vol.shape[0], -1)):
        nz = r[r > 0]
        mad[z] = np.median(nz) if nz.size >= 25 else np.inf     # flat plane: nothing hot
    hot = resid > p['k'] * (mad * 1.4826 + 1e-6)[:, None, None]
    return np.where(hot, med, vol).astype(np.float32)


def _nl_means(vol, p, s, ctx):
    from skimage.restoration import denoise_nl_means, estimate_sigma

    lo, hi = s['lo'], s['hi']
    scale = max(hi - lo, 1e-6)
    norm = (vol - lo) / scale
    sigma = float(np.mean(estimate_sigma(norm[norm.shape[0] // 2], channel_axis=None)))
    patch = max(1, int(round(p['patch_um'] / ctx.voxel_um[1])))
    dist = max(1, int(round(p['search_um'] / ctx.voxel_um[1])))
    if vol.shape[0] < 2 * patch + 1:
        out = np.stack([denoise_nl_means(pl, h=p['strength'] * sigma, sigma=sigma,
                                         patch_size=patch, patch_distance=dist,
                                         fast_mode=True, channel_axis=None)
                        for pl in norm])
    else:
        out = denoise_nl_means(norm, h=p['strength'] * sigma, sigma=sigma, patch_size=patch,
                               patch_distance=dist, fast_mode=True, channel_axis=None)
    return (out * scale + lo).astype(np.float32)


def signal_voxels(vol: np.ndarray, k: float = 3.0, max_samples: int = 20_000_000,
                  min_count: int = 1000) -> np.ndarray:
    """Voxels clearly above background, sampled.

    Background is the bulk of the voxels: its level is the median, its noise
    the median absolute deviation (MAD).  Signal is everything above level +
    *k* x noise (or simply above the level when the background is perfectly
    flat, e.g. zeros).  Falls back to all voxels when fewer than *min_count*
    qualify (dense data).
    """
    step = max(1, int(np.ceil((vol.size / max_samples) ** (1 / vol.ndim))))
    sample = vol[tuple(slice(None, None, step) for _ in range(vol.ndim))].ravel()
    level = float(np.median(sample))
    noise = float(np.median(np.abs(sample - level))) * 1.4826
    sig = sample[sample > level + k * noise]
    return sig if sig.size >= min_count else sample


def _fit_range(vol, p, ctx):
    """Intensity range of a step: the low percentile of all voxels (the black
    point is the true background floor) and the high percentile of the signal
    (default) or of all voxels.

    Taking the top from the signal keeps it meaningful for sparse data, where
    most voxels are empty and any whole-volume percentile below ~90 lands in
    the background; taking the bottom from all voxels keeps dim tissue in
    range for dense data (signal only would start above its noise)."""
    lo = _percentiles(vol, [p.get('low_pct', 0.5)])[0]
    if p.get('range_from', 'signal') == 'signal':
        hi = float(np.percentile(signal_voxels(vol), p.get('high_pct', 99.8)))
    else:
        hi = _percentiles(vol, [p.get('high_pct', 99.8)])[0]
    return {'lo': lo, 'hi': max(hi, lo + 1e-6)}


# ----------------------------------------------------------------------------
# Background and illumination
# ----------------------------------------------------------------------------

def _background(vol, p, s, ctx):
    """Subtract a smooth background estimated per plane.

    *opening*: rolling-ball-like -- a grey opening with a square of the given
    radius removes everything smaller than it; computed on a block-reduced
    plane so large radii stay fast, then smoothed and upsampled.
    *gaussian*: a large Gaussian blur as the background.
    """
    r_vox = max(1.0, p['radius_um'] / ctx.voxel_um[1])
    if p['method'] == 'gaussian':
        bg = rb.gaussian(vol, (0.0, r_vox, r_vox))
    else:
        # opening on a block-reduced copy (radius / 8 per step) keeps large
        # radii fast; the result is smoothed and brought back to full size
        f = max(1, int(r_vox // 8))
        small = vol[:, ::f, ::f] if f > 1 else vol
        k = max(3, int(round(2 * r_vox / f)) | 1)
        bg = rb.uniform(rb.grey_opening(small, (1, k, k)), (1, k, k))
        if f > 1:
            bg = _upsample_xy(bg, vol.shape[1:])
    out = vol - p['fraction'] * bg
    return np.maximum(out, 0.0) if p['clip'] else out


def _upsample_xy(small: np.ndarray, shape_yx: Tuple[int, int]) -> np.ndarray:
    """Linear upsampling of a strided ``[:, ::f, ::f]`` copy back to *shape_yx*."""
    ny, nx = shape_yx
    fy, fx = ny / small.shape[1], nx / small.shape[2]
    yi = np.clip((np.arange(ny) + 0.5) / fy - 0.5, 0, small.shape[1] - 1)
    xi = np.clip((np.arange(nx) + 0.5) / fx - 0.5, 0, small.shape[2] - 1)
    y0 = np.floor(yi).astype(int)
    x0 = np.floor(xi).astype(int)
    y1 = np.minimum(y0 + 1, small.shape[1] - 1)
    x1 = np.minimum(x0 + 1, small.shape[2] - 1)
    wy = (yi - y0).astype(np.float32)[None, :, None]
    wx = (xi - x0).astype(np.float32)[None, None, :]
    top = small[:, y0][:, :, x0] * (1 - wx) + small[:, y0][:, :, x1] * wx
    bot = small[:, y1][:, :, x0] * (1 - wx) + small[:, y1][:, :, x1] * wx
    return (top * (1 - wy) + bot * wy).astype(np.float32)


def _fit_flatfield(vol, p, ctx):
    """XY illumination profile: the smoothed mean over Z, normalised to 1."""
    prof = vol.mean(axis=0)
    sig = _sigma_vox((p['smooth_um'], p['smooth_um']), ctx.voxel_um[1:])
    prof = ndi.gaussian_filter(prof, sig, mode='nearest')
    ref = float(np.percentile(prof, 50)) or 1.0
    prof = np.clip(prof / ref, p['min_gain_inv'], None)
    return {'profile': prof.astype(np.float32),
            'origin_um': (float(ctx.y_um[0]), float(ctx.x_um[0])),
            'voxel_um': (float(ctx.voxel_um[1]), float(ctx.voxel_um[2]))}


def _flatfield(vol, p, s, ctx):
    return vol / _interp_profile(s, ctx)[None]


def _fit_depth(vol, p, ctx):
    """Per-plane signal level vs depth, smoothed: the attenuation curve."""
    stats = []
    for z in range(vol.shape[0]):
        plane = vol[z]
        fg = plane[plane > p['tissue_above']]
        stats.append(float(np.percentile(fg, p['pct'])) if fg.size > 100 else np.nan)
    stats = np.array(stats)
    ok = np.isfinite(stats)
    if ok.sum() < 2:
        return {'z_um': [0.0, 1.0], 'gain': [1.0, 1.0]}
    stats = np.interp(np.arange(len(stats)), np.flatnonzero(ok), stats[ok])
    stats = ndi.gaussian_filter1d(stats, max(p['smooth_um'] / ctx.voxel_um[0], 0.1),
                                  mode='nearest')
    target = float(np.max(stats)) if p['target'] == 'brightest' else float(np.median(stats))
    gain = np.clip(target / np.maximum(stats, 1e-6), 1.0 / p['max_gain'], p['max_gain'])
    return {'z_um': ctx.z_um.tolist(), 'gain': gain.tolist(), 'level': stats.tolist()}


def _depth(vol, p, s, ctx):
    gain = _interp_curve(ctx.z_um, s['z_um'], s['gain']).astype(np.float32)
    return vol * gain[:, None, None]


def _destripe_plane(plane: np.ndarray, levels: int, sigma: float, wavelet: str,
                    vertical: bool) -> np.ndarray:
    """Wavelet-FFT stripe removal (Muench et al., Opt. Express 2009).

    Stripes running along X (horizontal) are horizontal edges: they sit in
    the horizontal detail band of every wavelet level, as energy at zero
    frequency along X.  A Gaussian notch around that frequency in the band's
    Fourier transform along X removes them and leaves other structure alone.
    Vertical stripes are handled on the transposed plane.
    """
    img = plane.T if vertical else plane
    coeffs = pywt.wavedec2(img, wavelet, level=levels)
    out = [coeffs[0]]
    for ch, cv, cd in coeffs[1:]:
        f = np.fft.fft(ch, axis=1)
        k = np.fft.fftfreq(ch.shape[1]) * ch.shape[1]   # integer frequency index
        damp = 1 - np.exp(-(k ** 2) / (2 * sigma ** 2))
        ch = np.real(np.fft.ifft(f * damp[None, :], axis=1))
        out.append((ch, cv, cd))
    rec = pywt.waverec2(out, wavelet)[:img.shape[0], :img.shape[1]]
    return (rec.T if vertical else rec).astype(np.float32)


def _destripe(vol, p, s, ctx):
    if not HAS_PYWT:
        raise RuntimeError('destriping needs PyWavelets (pip install PyWavelets)')
    vertical = p['direction'] == 'vertical'
    levels = int(p['levels'])
    max_lv = pywt.dwt_max_level(min(vol.shape[1:]), pywt.Wavelet(p['wavelet']).dec_len)
    levels = max(1, min(levels, max_lv))
    return np.stack([_destripe_plane(pl, levels, p['sigma'], p['wavelet'], vertical)
                     for pl in vol])


# ----------------------------------------------------------------------------
# Contrast
# ----------------------------------------------------------------------------

CLAHE_BINS = 256


def _tile_size(tile_um: float, voxel: float, n: int) -> int:
    return max(1, min(n, int(round(tile_um / voxel))))


def _fit_clahe(vol, p, ctx):
    """Per-tile equalisation curves, fitted once on the preview.

    The volume (mapped to 0..1 by the fitted range) is cut into tiles of the
    given size in um; each tile's histogram is clipped at ``clip_limit`` x
    its voxel count -- the excess spread evenly over all bins, as in CLAHE --
    and its cumulative sum is the tile's curve.  Curves are stored with the
    tile centres in um, so any block (preview, check box, full-resolution
    slab) applies the same tiles: no halo, no seams, and the full run looks
    like the preview.  Histograms come from the preview level, which is less
    noisy than full resolution; with tiles tens of um across, structure
    dominates them.
    """
    state = _fit_range(vol, p, ctx)
    lo, hi = state['lo'], state['hi']
    nb = CLAHE_BINS
    shape = vol.shape
    k = [_tile_size(t, v, n) for t, v, n in
         zip((p['tile_z_um'], p['tile_xy_um'], p['tile_xy_um']), ctx.voxel_um, shape)]
    nt = [-(-n // kk) for n, kk in zip(shape, k)]
    hist = np.zeros((nt[0], nt[1] * nt[2], nb), np.float64)
    ty = (np.arange(shape[1]) // k[1])[:, None] * nt[2]
    tx = (np.arange(shape[2]) // k[2])[None, :]
    tile_yx = (ty + tx).ravel()
    for tz in range(nt[0]):
        block = vol[tz * k[0]:(tz + 1) * k[0]]
        bins = np.clip(((block - lo) / (hi - lo) * nb).astype(np.int64), 0, nb - 1)
        idx = (np.broadcast_to(tile_yx, (block.shape[0], tile_yx.size)).ravel() * nb
               + bins.reshape(block.shape[0], -1).ravel())
        hist[tz] = np.bincount(idx, minlength=nt[1] * nt[2] * nb).reshape(-1, nb)
    hist = hist.reshape(nt[0], nt[1], nt[2], nb)
    count = hist.sum(-1, keepdims=True)
    clim = np.maximum(p['clip_limit'] * count, 1.0)
    for _ in range(3):                       # clip and spread the excess evenly
        excess = np.maximum(hist - clim, 0).sum(-1, keepdims=True)
        hist = np.minimum(hist, clim) + excess / nb
    cdf = np.cumsum(hist, axis=-1) / np.maximum(hist.sum(-1, keepdims=True), 1e-9)

    def centres(axis):
        n, kk, v = shape[axis], k[axis], ctx.voxel_um[axis]
        start = (ctx.z_um, ctx.y_um, ctx.x_um)[axis][0]
        first = np.arange(nt[axis]) * kk
        last = np.minimum(first + kk, n) - 1
        return (start + (first + last) / 2.0 * v).tolist()

    state.update(lut=cdf.astype(np.float32), centres_um=[centres(a) for a in range(3)])
    return state


def _clahe_weights(coords, centres):
    """Per coordinate along one axis: the two tile centres around it and the
    weight of the second (constant beyond the outer centres)."""
    n = len(centres)
    t = np.interp(coords, centres, np.arange(n, dtype=float)) if n > 1 else np.zeros(len(coords))
    i0 = np.clip(np.floor(t).astype(np.int64), 0, max(n - 2, 0))
    w = np.clip(t - i0, 0.0, 1.0) if n > 1 else np.zeros(len(coords))
    i1 = np.minimum(i0 + 1, n - 1)
    return i0, i1, w.astype(np.float32)


if HAS_NUMBA:
    import threading

    # one kernel at a time: each already uses every core, and calls from the
    # pipeline's thread pool would otherwise oversubscribe them
    _kernel_lock = threading.Lock()

    @numba.njit(parallel=True, cache=True)
    def _clahe_kernel(vol, lut, lo, hi, blend, z0, z1, wz, y0, y1, wy, x0, x1, wx):
        nz, ny, nx = vol.shape
        nb = lut.shape[3]
        out = np.empty(vol.shape, np.float32)
        scale = hi - lo
        for row in numba.prange(nz * ny):
            zi = row // ny
            yi = row - zi * ny
            for xi in range(nx):
                v = vol[zi, yi, xi]
                norm = min(max((v - lo) / scale, np.float32(0.0)), np.float32(1.0))
                f = norm * nb - np.float32(0.5)
                b0 = min(max(int(np.floor(f)), 0), nb - 1)
                b1 = min(b0 + 1, nb - 1)
                wb = min(max(f - b0, np.float32(0.0)), np.float32(1.0))
                acc = np.float32(0.0)
                for cz in range(2):
                    iz = z0[zi] if cz == 0 else z1[zi]
                    wzz = np.float32(1.0) - wz[zi] if cz == 0 else wz[zi]
                    if wzz == 0:
                        continue
                    for cy in range(2):
                        iy = y0[yi] if cy == 0 else y1[yi]
                        wyy = np.float32(1.0) - wy[yi] if cy == 0 else wy[yi]
                        for cx in range(2):
                            ix = x0[xi] if cx == 0 else x1[xi]
                            wxx = np.float32(1.0) - wx[xi] if cx == 0 else wx[xi]
                            c = lut[iz, iy, ix, b0] * (np.float32(1.0) - wb) + lut[iz, iy, ix, b1] * wb
                            acc += (wzz * (wyy * wxx)) * c
                eq = blend * acc + (np.float32(1.0) - blend) * norm
                # beyond the fitted range values continue linearly (see _clahe)
                out[zi, yi, xi] = (eq * scale + lo + max(v - hi, np.float32(0.0))
                                   + min(v - lo, np.float32(0.0)))
        return out


def _clahe(vol, p, s, ctx):
    """Apply the fitted tile curves: per voxel, a trilinear blend of the
    curves of the 8 surrounding tile centres (constant beyond the outer
    centres), each read between histogram bins.  Result in source units;
    values beyond the fitted range are not clipped but continue linearly.
    Compiled (numba, all cores) when available, else :func:`_clahe_numpy`."""
    if not HAS_NUMBA:
        return _clahe_numpy(vol, p, s, ctx)
    f32 = np.float32
    lut = np.ascontiguousarray(s['lut'], f32)
    weights = [_clahe_weights(coords, centres)
               for coords, centres in zip((ctx.z_um, ctx.y_um, ctx.x_um), s['centres_um'])]
    with _kernel_lock:
        return _clahe_kernel(np.ascontiguousarray(vol, f32), lut, f32(s['lo']), f32(s['hi']),
                             f32(p['blend']), *[a for w in weights for a in w])


def _clahe_numpy(vol, p, s, ctx):
    """:func:`_clahe` in NumPy (the reference; holds the GIL in its gathers)."""
    lo, hi = s['lo'], s['hi']
    lut = np.asarray(s['lut'], np.float32)
    nb = lut.shape[-1]
    ntz, nty, ntx = lut.shape[:3]
    flat = lut.reshape(-1)
    z0, z1, wz = _clahe_weights(ctx.z_um, s['centres_um'][0])
    y0, y1, wy = _clahe_weights(ctx.y_um, s['centres_um'][1])
    x0, x1, wx = _clahe_weights(ctx.x_um, s['centres_um'][2])
    out = np.empty(vol.shape, np.float32)
    for zi in range(vol.shape[0]):
        norm = np.clip((vol[zi] - lo) / (hi - lo), 0.0, 1.0)
        f = norm * nb - 0.5
        b0 = np.clip(np.floor(f).astype(np.int64), 0, nb - 1)
        b1 = np.minimum(b0 + 1, nb - 1)
        wb = np.clip(f - b0, 0.0, 1.0).astype(np.float32)
        acc = np.zeros(norm.shape, np.float32)
        for iz, wzz in ((z0[zi], 1 - wz[zi]), (z1[zi], wz[zi])):
            if wzz == 0:
                continue
            for iy, wyy in ((y0, 1 - wy), (y1, wy)):
                for ix, wxx in ((x0, 1 - wx), (x1, wx)):
                    base = ((iz * nty + iy[:, None]) * ntx + ix[None, :]) * nb
                    v = flat[base + b0] * (1 - wb) + flat[base + b1] * wb
                    acc += (wzz * wyy[:, None] * wxx[None, :]) * v
        out[zi] = p['blend'] * acc + (1 - p['blend']) * norm
    # Values outside the fitted range pass through, continuing from its ends:
    # the range comes from the (downsampled, whole-volume) preview, so a bright
    # region at full resolution can lie far above it -- clipping would flatten
    # all of it into one plateau.  Equalisation acts inside the range only.
    out = out * (hi - lo) + lo
    out += np.maximum(vol - hi, 0.0) + np.minimum(vol - lo, 0.0)
    return out.astype(np.float32)


def _gamma(vol, p, s, ctx):
    lo, hi = s['lo'], s['hi']
    norm = np.clip((vol - lo) / (hi - lo), 0, None)
    return (norm ** p['gamma'] * (hi - lo) + lo).astype(np.float32)


def _rescale(vol, p, s, ctx):
    """Linear stretch: the fitted low/high percentiles to 0 / the output range."""
    lo, hi = s['lo'], s['hi']
    top = ctx.out_max * p['headroom']
    return ((vol - lo) / (hi - lo) * top).astype(np.float32)


def _unsharp(vol, p, s, ctx):
    sig = _sigma_vox((p['radius_z_um'], p['radius_um'], p['radius_um']), ctx.voxel_um)
    blur = rb.gaussian(vol, sig)
    return vol + p['amount'] * (vol - blur)


def _offset(vol, p, s, ctx):
    return np.maximum(vol - s['lo'], 0.0) if p['clip'] else vol - s['lo']


def _fit_offset(vol, p, ctx):
    return {'lo': _percentiles(vol, [p['pct']])[0]}


# ----------------------------------------------------------------------------
# Registry
# ----------------------------------------------------------------------------

_RANGE_PARAMS = [
    Param('range_from', 'Range from', 'signal', kind='choice',
          choices=[('signal only (above background)', 'signal'), ('all voxels', 'all')]),
    Param('low_pct', 'Low percentile', 0.5, lo=0.0, hi=50.0, step=0.1, unit='%'),
    Param('high_pct', 'High percentile', 99.8, lo=1.0, hi=100.0, step=0.05, unit='%'),
]

OPS: Dict[str, OpSpec] = {op.name: op for op in [
    # --- denoising -------------------------------------------------------------
    OpSpec('gaussian', 'Gaussian smoothing', 'Denoise', [
        Param('sigma_xy', 'Sigma XY', 0.5, lo=0.0, hi=50.0, step=0.1, unit='um'),
        Param('sigma_z', 'Sigma Z', 0.5, lo=0.0, hi=50.0, step=0.1, unit='um'),
    ], _gaussian, halo_um=lambda p: (4 * p['sigma_z'], 4 * p['sigma_xy'], 4 * p['sigma_xy']),
        help='Suppresses pixel noise; blurs edges as much as noise.'),
    OpSpec('median', 'Median filter', 'Denoise', [
        Param('size_xy', 'Window XY', 1.5, lo=0.0, hi=50.0, step=0.1, unit='um'),
        Param('size_z', 'Window Z', 0.0, lo=0.0, hi=50.0, step=0.1, unit='um'),
    ], _median, halo_um=lambda p: (p['size_z'], p['size_xy'], p['size_xy']),
        help='Removes salt-and-pepper noise and keeps edges; window 0 = that axis untouched.'),
    OpSpec('hot_pixels', 'Hot-pixel removal', 'Denoise', [
        Param('k', 'Threshold (x noise)', 8.0, lo=2.0, hi=50.0, step=0.5),
    ], _hot_pixels, halo_um=lambda p: (0.0, 2.0, 2.0), whole_planes=True,
        help='Replaces isolated bright outliers by their 3x3 median; touches nothing else.'),
    OpSpec('nl_means', 'Non-local means', 'Denoise', [
        Param('strength', 'Strength (x noise)', 0.8, lo=0.1, hi=5.0, step=0.05),
        Param('patch_um', 'Patch', 2.0, lo=0.1, hi=20.0, step=0.1, unit='um'),
        Param('search_um', 'Search radius', 6.0, lo=0.5, hi=50.0, step=0.5, unit='um'),
    ] + _RANGE_PARAMS, _nl_means, fit=_fit_range,
        halo_um=lambda p: (p['search_um'] + p['patch_um'],) * 3,
        help='Averages similar patches: strong denoising that keeps fine texture. Slow in 3D.',
        slow=True, mem_factor=8.0, whole_planes=True),
    # --- background / illumination ------------------------------------------------
    OpSpec('background', 'Background subtraction', 'Background', [
        Param('method', 'Method', 'opening', kind='choice',
              choices=[('rolling-ball (opening)', 'opening'), ('large Gaussian', 'gaussian')]),
        Param('radius_um', 'Radius', 30.0, lo=1.0, hi=1000.0, step=1.0, unit='um',
              help='larger than the largest object to keep'),
        Param('fraction', 'Fraction removed', 1.0, lo=0.0, hi=1.0, step=0.05),
        Param('clip', 'Clip at 0', True, kind='bool'),
    ], _background, halo_um=lambda p: (0.0,) + (
        (3 if p['method'] == 'gaussian' else 2) * p['radius_um'],) * 2,
        help='Removes slowly varying haze and autofluorescence plane by plane.'),
    OpSpec('flatfield', 'Flat-field correction', 'Background', [
        Param('smooth_um', 'Profile smoothing', 200.0, lo=10.0, hi=5000.0, step=10.0, unit='um'),
        Param('min_gain_inv', 'Floor (fraction of median)', 0.2, lo=0.01, hi=1.0, step=0.01),
    ], _flatfield, fit=_fit_flatfield,
        help='Evens out uneven XY illumination (vignetting, sheet profile).'),
    OpSpec('depth', 'Depth attenuation correction', 'Background', [
        Param('pct', 'Signal percentile', 95.0, lo=50.0, hi=99.99, step=0.5, unit='%'),
        Param('tissue_above', 'Tissue above', 2.0, lo=-1e6, hi=1e9, step=1.0,
              help='only voxels above this count as tissue'),
        Param('smooth_um', 'Curve smoothing', 20.0, lo=0.0, hi=1000.0, step=1.0, unit='um'),
        Param('target', 'Match planes to', 'brightest', kind='choice',
              choices=[('brightest plane', 'brightest'), ('median plane', 'median')]),
        Param('max_gain', 'Max gain', 8.0, lo=1.0, hi=100.0, step=0.5),
    ], _depth, fit=_fit_depth,
        help='Brightens deep planes so the signal level is even through the stack.'),
    OpSpec('destripe', 'Stripe removal (light-sheet)', 'Background', [
        Param('direction', 'Stripes run', 'horizontal', kind='choice',
              choices=[('horizontal (along X)', 'horizontal'), ('vertical (along Y)', 'vertical')]),
        Param('levels', 'Wavelet levels', 5, kind='int', lo=1, hi=10, step=1),
        Param('sigma', 'Damping', 3.0, lo=0.5, hi=20.0, step=0.5),
        Param('wavelet', 'Wavelet', 'db3', kind='choice',
              choices=[('db3', 'db3'), ('db5', 'db5'), ('sym4', 'sym4'), ('coif2', 'coif2')]),
    ], _destripe, mem_factor=6.0, whole_planes=True,
        help='Removes shadow stripes along the sheet direction (wavelet-FFT filter).'),
    # --- contrast ------------------------------------------------------------------
    OpSpec('clahe', 'Adaptive histogram equalisation (CLAHE)', 'Contrast', [
        Param('tile_xy_um', 'Tile XY', 100.0, lo=5.0, hi=5000.0, step=5.0, unit='um'),
        Param('tile_z_um', 'Tile Z', 50.0, lo=1.0, hi=5000.0, step=5.0, unit='um'),
        Param('clip_limit', 'Clip limit', 0.01, lo=0.001, hi=1.0, step=0.001),
        Param('blend', 'Blend with input', 1.0, lo=0.0, hi=1.0, step=0.05),
    ] + _RANGE_PARAMS, _clahe, fit=_fit_clahe, mem_factor=2.0 if HAS_NUMBA else 4.0,
        help='Local contrast: dim regions brought up, bright ones kept in range. Tile '
             'curves are fitted on the preview, so the full run matches it.'),
    OpSpec('gamma', 'Gamma', 'Contrast', [
        Param('gamma', 'Gamma', 0.7, lo=0.1, hi=5.0, step=0.05,
              help='< 1 lifts dim structures, > 1 suppresses them'),
    ] + _RANGE_PARAMS, _gamma, fit=_fit_range),
    OpSpec('rescale', 'Contrast stretch', 'Contrast', [
        Param('headroom', 'Fill of output range', 0.9, lo=0.1, hi=1.0, step=0.05),
    ] + _RANGE_PARAMS, _rescale, fit=_fit_range,
        help='Maps the low / high percentiles to 0 / the output range.'),
    OpSpec('unsharp', 'Unsharp mask (sharpen)', 'Contrast', [
        Param('radius_um', 'Radius XY', 1.0, lo=0.1, hi=50.0, step=0.1, unit='um'),
        Param('radius_z_um', 'Radius Z', 0.0, lo=0.0, hi=50.0, step=0.1, unit='um'),
        Param('amount', 'Amount', 0.8, lo=0.0, hi=5.0, step=0.05),
    ], _unsharp, halo_um=lambda p: (4 * p['radius_z_um'], 4 * p['radius_um'], 4 * p['radius_um'])),
    OpSpec('offset', 'Offset (subtract floor)', 'Contrast', [
        Param('pct', 'Floor percentile', 1.0, lo=0.0, hi=99.0, step=0.1, unit='%'),
        Param('clip', 'Clip at 0', True, kind='bool'),
    ], _offset, fit=_fit_offset, help='Subtracts the camera offset / background floor.'),
]}

CATEGORIES = ['Denoise', 'Background', 'Contrast']


# ----------------------------------------------------------------------------
# What changing a parameter does (shown under each step in the notebook)
# ----------------------------------------------------------------------------

PARAM_HELP: Dict[str, Dict[str, str]] = {
    'gaussian': {
        'sigma_xy': 'higher = smoother, less noise, but fine detail and edges blur; '
                    'about the size of the noise grain is a good start',
        'sigma_z': 'higher = smoothing across planes; keep at or below the Z step to avoid '
                   'smearing structures between planes; 0 = plane by plane',
    },
    'median': {
        'size_xy': 'larger = removes bigger specks and more noise, but rounds corners and '
                   'erases thin lines narrower than about half the window',
        'size_z': 'larger = also filters across planes (stronger, slower); 0 = plane by plane',
    },
    'hot_pixels': {
        'k': 'lower = more pixels count as outliers and are replaced (risk: real bright dots '
             'such as small puncta); higher = only extreme spikes are touched',
    },
    'nl_means': {
        'strength': 'higher = smoother, cleaner background, but faint texture fades; '
                    'lower = gentler, more noise remains',
        'patch_um': 'size of the patches compared; larger = matches more structure, more '
                    'robust to noise, slower; about the size of the finest detail',
        'search_um': 'how far similar patches are sought; larger = stronger averaging, much '
                     'slower (time grows with the cube of the radius)',
        'range_from': 'where the high percentile is taken: signal only = voxels clearly above background (sparse data: the empty bulk would otherwise pull it into the background); all voxels = the whole volume. The low percentile always uses all '
                      'voxels (black point = background floor)',
        'low_pct': 'bottom of the intensity range the noise is judged in (percentile of '
                   'the range source); rarely needs changing',
        'high_pct': 'top of that range; lower it if the brightest structures dominate',
    },
    'background': {
        'method': 'rolling-ball (opening) follows the dark floor under the structures and '
                  'keeps peaks intact; large Gaussian is smoother but dims large bright areas',
        'radius_um': 'larger than the biggest object you want to keep; too small = objects '
                     'are partly subtracted (hollow centres), too large = haze remains',
        'fraction': '1 = remove the full background; lower = remove only part of it '
                    '(keeps some context, softer look)',
        'clip': 'on = negative values after subtraction become 0; off keeps them '
                '(useful only for later float processing)',
    },
    'flatfield': {
        'smooth_um': 'scale of the illumination profile; larger = only broad vignetting is '
                     'corrected; smaller = also follows local brightness (risk: flattens '
                     'real tissue differences)',
        'min_gain_inv': 'limits the boost in the darkest corners: lower = stronger '
                        'brightening of dark edges (and their noise)',
    },
    'depth': {
        'pct': 'which signal level is matched between planes: higher (95-99) = bright '
               'structures, lower (50-80) = typical tissue',
        'tissue_above': 'voxels at or below this count as background and are ignored; raise '
                        'it if empty space or the mounting medium skews the curve',
        'smooth_um': 'larger = smoother correction curve, ignores plane-to-plane jitter; '
                     'smaller = follows quick changes (and noise)',
        'target': 'brightest plane = deep planes are brought up to the top; median plane = '
                  'top and bottom both move towards the middle',
        'max_gain': 'caps the brightening of the deepest planes; lower = less noise '
                    'amplified, attenuation only partly corrected',
    },
    'destripe': {
        'direction': 'the direction the stripes run in the image (napari view); wrong '
                     'direction = no effect, or damage to structures along the other axis',
        'levels': 'more levels = also removes wider stripes; too many = may blur large '
                  'structures along the stripe direction',
        'sigma': 'width of the notch filter; larger = removes stripes more completely, but '
                 'more ringing next to bright objects',
        'wavelet': 'shape of the wavelet; db3 is a good default, longer wavelets (db5, coif2) '
                   'give smoother results with slightly more ringing',
    },
    'clahe': {
        'tile_xy_um': 'size of the regions equalised separately; smaller = stronger local '
                      'contrast (and noise, patchiness); larger = gentler, closer to global',
        'tile_z_um': 'the same along Z; larger = more consistent from plane to plane',
        'clip_limit': 'how far contrast may be stretched; higher = stronger, more noise '
                      'amplified; lower = subtler (0.005-0.02 typical)',
        'blend': '1 = full equalisation; lower mixes the original back in for a more '
                 'natural look',
        'range_from': 'where the high percentile is taken: signal only = voxels clearly above background (sparse data: the empty bulk would otherwise pull it into the background); all voxels = the whole volume. The low percentile always uses all '
                      'voxels (black point = background floor)',
        'low_pct': 'bottom of the range that is equalised; values below pass through '
                   'unchanged',
        'high_pct': 'top of the range that is equalised; values above pass through unchanged '
                    '(not equalised, not clipped). Lower = equalisation concentrates on dimmer '
                    'structures',
    },
    'gamma': {
        'gamma': 'below 1 brightens dim structures relative to bright ones (lifts faint '
                 'signal and background noise); above 1 darkens them',
        'range_from': 'where the high percentile is taken: signal only = voxels clearly above background (sparse data: the empty bulk would otherwise pull it into the background); all voxels = the whole volume. The low percentile always uses all '
                      'voxels (black point = background floor)',
        'low_pct': 'black point of the curve: values below it are set to the black point',
        'high_pct': 'white point of the curve; values above it continue the curve upwards',
    },
    'rescale': {
        'headroom': 'fraction of the output range the high percentile maps to; lower leaves '
                    'room for the brightest voxels instead of clipping them',
        'range_from': 'where the high percentile is taken: signal only = voxels clearly above background (sparse data: the empty bulk would otherwise pull it into the background); all voxels = the whole volume. The low percentile always uses all '
                      'voxels (black point = background floor)',
        'low_pct': 'becomes 0 (black); higher = darker background, faint signal may vanish',
        'high_pct': 'becomes the top of the range; lower = brighter image, more saturation',
    },
    'unsharp': {
        'radius_um': 'size of the details enhanced: small = fine edges, large = '
                     'local contrast of bigger structures',
        'radius_z_um': 'sharpen across planes as well; 0 = plane by plane',
        'amount': 'strength; higher = crisper edges but halos around bright objects and '
                  'amplified noise',
    },
    'offset': {
        'pct': 'percentile subtracted as the floor; higher = darker background, but faint '
               'signal near the floor disappears',
        'clip': 'on = values below the floor become 0; off keeps negative values',
    },
}


def _attach_help() -> None:
    """Give every parameter its note (copies: shared parameter objects such as
    the percentile range get operation-specific text)."""
    from dataclasses import replace

    for name, spec in OPS.items():
        notes = PARAM_HELP.get(name, {})
        spec.params = [replace(p, help=notes.get(p.name, p.help)) for p in spec.params]


_attach_help()


# ----------------------------------------------------------------------------
# Chains
# ----------------------------------------------------------------------------

@dataclass
class Step:
    """One recipe step: an operation, its parameters, on/off."""

    op: str
    params: Dict[str, Any] = field(default_factory=dict)
    enabled: bool = True

    def full_params(self) -> Dict[str, Any]:
        return {**OPS[self.op].defaults(), **self.params}

    def to_dict(self) -> Dict:
        return {'op': self.op, 'params': self.full_params(), 'enabled': self.enabled}

    @classmethod
    def from_dict(cls, d: Dict) -> 'Step':
        return cls(d['op'], dict(d.get('params', {})), bool(d.get('enabled', True)))


def active(chain: Sequence[Step]) -> List[Step]:
    return [s for s in chain if s.enabled]


def chain_halo_um(chain: Sequence[Step]) -> Tuple[float, float, float]:
    """Total reach of a chain along (z, y, x): halos add up step by step."""
    total = np.zeros(3)
    for s in active(chain):
        total += np.asarray(OPS[s.op].halo_um(s.full_params()), float)
    return tuple(float(v) for v in total)


def chain_mem_factor(chain: Sequence[Step]) -> float:
    """Peak working memory of a chain in float32 copies of its block."""
    return max([OPS[s.op].mem_factor for s in active(chain)] or [1.0])


def chain_whole_planes(chain: Sequence[Step]) -> bool:
    return any(OPS[s.op].whole_planes for s in active(chain))


def fit_chain(vol: np.ndarray, chain: Sequence[Step], ctx: BlockContext,
              keep_steps: bool = False) -> Tuple[List[Dict], np.ndarray, List[np.ndarray]]:
    """Run *chain* on *vol*, fitting each step's state on its own input.

    Returns
    -------
    (states, result, intermediates)
        One state per active step (``{}`` for steps without a fit); the
        processed volume; and, with *keep_steps*, the volume after each step.
    """
    states, steps_out = [], []
    cur = np.asarray(vol, np.float32)
    for s in active(chain):
        spec, p = OPS[s.op], s.full_params()
        state = spec.fit(cur, p, ctx) if spec.fit else {}
        cur = spec.apply(cur, p, state, ctx).astype(np.float32, copy=False)
        states.append(state)
        if keep_steps:
            steps_out.append(cur)
    return states, cur, steps_out


def run_chain(vol: np.ndarray, chain: Sequence[Step], states: Sequence[Dict],
              ctx: BlockContext) -> np.ndarray:
    """Apply *chain* with fitted *states* (from :func:`fit_chain`) to a block."""
    cur = np.asarray(vol, np.float32)
    steps = active(chain)
    if len(states) != len(steps):
        raise ValueError('the chain changed since it was fitted -- fit it again')
    for s, state in zip(steps, states):
        cur = OPS[s.op].apply(cur, s.full_params(), state, ctx).astype(np.float32, copy=False)
    return cur


def public_state(state: Dict) -> Dict:
    """A fitted state without its runtime cache, large arrays summarised by
    shape (report friendly)."""
    out = {}
    for k, v in state.items():
        if k.startswith('_'):
            continue
        if isinstance(v, np.ndarray):
            out[k] = v.tolist() if v.size <= 16 else f'array {tuple(v.shape)}'
        else:
            out[k] = v
    return out
