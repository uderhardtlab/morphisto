"""Shared utilities: GPU check, dtype conversion, memory estimation."""
from __future__ import annotations

import numpy as np
import logging

logger = logging.getLogger(__name__)

try:
    import cupy as cp

    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False


def pad_to_odd(array: np.ndarray) -> np.ndarray:
    """Pad each dimension by 1 if even, so shape is always odd."""
    pad_width = [(0, 1 - s % 2) for s in array.shape]
    if any(p[1] for p in pad_width):
        return np.pad(array, pad_width, mode="constant")
    return array


def normalize_percentile(
    image: np.ndarray, low: float = 1.0, high: float = 99.9,
) -> np.ndarray:
    """Clip to percentile range and rescale to [0, 1] as float32."""
    lo, hi = np.percentile(image, [low, high])
    if hi <= lo:
        return np.zeros_like(image, dtype=np.float32)
    out = np.clip((image.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
    return out


def to_uint16(image: np.ndarray, autoscale: bool = True) -> np.ndarray:
    """Convert float image to uint16. Autoscale stretches [0, max] to full range."""
    img = image.astype(np.float64)
    if autoscale:
        vmin, vmax = 0.0, float(img.max())
        if vmax > vmin:
            img = (img - vmin) / (vmax - vmin) * 65535.0
    return np.clip(img, 0, 65535).astype(np.uint16)


def check_gpu() -> dict:
    """Return GPU availability info."""
    if not HAS_CUPY:
        return {"available": False, "device_name": "", "free_gb": 0.0}
    try:
        dev = cp.cuda.Device()
        free, total = dev.mem_info
        props = cp.cuda.runtime.getDeviceProperties(dev.id)
        name = props["name"]
        if isinstance(name, bytes):
            name = name.decode()
        return {
            "available": True,
            "device_name": name,
            "free_gb": free / 1024**3,
            "total_gb": total / 1024**3,
        }
    except Exception:
        return {"available": False, "device_name": "", "free_gb": 0.0}


def estimate_memory_gb(
    image_shape: tuple,
    psf_shape: tuple,
    use_gpu: bool = False,
    dtype=np.float32,
) -> dict:
    """Estimate peak RAM/VRAM needed for deconvolution.

    Counts actual allocations in ``_rl_loop``:

    * 7 image-sized arrays: image_safe, estimate, y_prev, g_prev, g_curr,
      + 2 transients (blurred / ratio / correction, noise weight)
    * 2 complex rFFT buffers: H_fft, HT_fft
    * 1 float rFFT buffer: Butterworth mask

    Hybrid VRAM (volume stays in RAM, only FFT buffers on GPU):

    * Persistent: H_fft (complex rFFT) + bw_mask (float rFFT)
    * Transient per FFT call: X (complex rFFT) + result_gpu (float fft_shape)

    Returns
    -------
    dict
        Keys: 'image_gb', 'peak_gb', 'fft_shape', 'fits_gpu',
        'hybrid_vram_gb', 'fits_hybrid'.
    """
    from scipy.fft import next_fast_len

    pad_shape = tuple(
        next_fast_len(s + p - 1) for s, p in zip(image_shape, psf_shape)
    )
    itemsize = np.dtype(dtype).itemsize
    image_gb = float(np.prod(image_shape, dtype=np.int64)) * itemsize / 1024**3

    # rFFT buffer sizes
    rfft_elems = float(
        np.prod(pad_shape[:-1], dtype=np.int64)
    ) * (pad_shape[-1] // 2 + 1)
    complex_rfft_gb = rfft_elems * 8 / 1024**3   # complex64
    float_rfft_gb = rfft_elems * 4 / 1024**3      # float32
    float_fft_gb = float(np.prod(pad_shape, dtype=np.int64)) * 4 / 1024**3

    # GPU whole-volume peak
    peak_gb = 7 * image_gb + 2 * complex_rfft_gb + float_rfft_gb

    # Hybrid VRAM: persistent + transient
    hybrid_vram_gb = (
        complex_rfft_gb + float_rfft_gb       # persistent: H_fft + bw_mask
        + complex_rfft_gb + float_fft_gb      # transient: X + result_gpu
    )

    fits_gpu = False
    fits_hybrid = False
    if use_gpu and HAS_CUPY:
        try:
            free = cp.cuda.Device().mem_info[0] / 1024**3
            # CuPy FFT planning + scratch + pool overhead adds ~2x beyond
            # raw buffer estimates.  Use 50% margin for safety.
            fits_gpu = peak_gb < free * 0.50
            fits_hybrid = hybrid_vram_gb < free * 0.50
        except Exception:
            pass

    return {
        "image_gb": image_gb,
        "peak_gb": peak_gb,
        "fft_shape": pad_shape,
        "fits_gpu": fits_gpu,
        "hybrid_vram_gb": hybrid_vram_gb,
        "fits_hybrid": fits_hybrid,
    }
