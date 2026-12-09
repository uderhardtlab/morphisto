"""Tests for deconv.algorithm -- per DECONV_ALGORITHM_FIX_v3.md."""
import sys
from pathlib import Path

# Ensure src/ is importable
_src = str(Path(__file__).resolve().parent.parent / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)

import inspect
import numpy as np
import threading
from scipy.ndimage import gaussian_filter, convolve, sobel


def _make_test_volume():
    """32x64x64 synthetic blobs convolved with a small Gaussian PSF."""
    rng = np.random.default_rng(42)
    gt = np.zeros((32, 64, 64), dtype=np.float32)
    for _ in range(20):
        z, y, x = rng.integers([0, 0, 0], [32, 64, 64])
        gt[z, y, x] = 1000.0
    gt = gaussian_filter(gt, sigma=[0.8, 0.8, 0.8])

    psf_size = 11
    psf = np.zeros((psf_size,) * 3, dtype=np.float32)
    psf[psf_size // 2, psf_size // 2, psf_size // 2] = 1.0
    psf = gaussian_filter(psf, sigma=1.5)
    psf /= psf.sum()

    blurred = convolve(gt, psf, mode="reflect").astype(np.float32)
    blurred += rng.poisson(blurred * 0.02).astype(np.float32)
    return blurred, psf


def _sharpness(vol):
    sl = vol[vol.shape[0] // 2].astype(np.float64)
    return float(np.sqrt(sobel(sl, 0) ** 2 + sobel(sl, 1) ** 2).mean())


def test_butterworth_in_source():
    from deconv.algorithm import deconvolve
    src = inspect.getsource(deconvolve)
    assert "butterworth" in src, (
        "butterworth regularization missing from deconvolve() source"
    )


def test_noise_floor_in_source():
    from deconv.algorithm import deconvolve
    src = inspect.getsource(deconvolve)
    assert "noise_floor" in src, (
        "noise_floor term missing from deconvolve() source"
    )


def test_stop_event_param():
    from deconv.algorithm import deconvolve
    import inspect
    sig = inspect.signature(deconvolve)
    assert "stop_event" in sig.parameters, (
        "deconvolve() missing stop_event parameter"
    )


def test_deconv_sharpens():
    from deconv.algorithm import deconvolve, DeconvParams
    blurred, psf = _make_test_volume()
    params = DeconvParams(
        n_iterations=40,
        butterworth_order=10,
        butterworth_cutoff=0.5,
        convergence_threshold=1e-5,
        use_gpu=False,
    )
    result = deconvolve(blurred, psf, params)
    sharp_before = _sharpness(blurred)
    sharp_after = _sharpness(result.image)
    assert sharp_after > sharp_before, (
        f"Deconvolution blurred the image: "
        f"after={sharp_after:.4f} <= before={sharp_before:.4f}"
    )


def test_noise_params_improve_snr():
    """With correct noise params, result SNR must be higher than without."""
    from deconv.algorithm import deconvolve, DeconvParams
    from deconv.noise import NoiseParams
    blurred, psf = _make_test_volume()

    base_params = DeconvParams(
        n_iterations=30, butterworth_order=10,
        butterworth_cutoff=0.58, use_gpu=False,
    )
    noise_params = NoiseParams(
        photon_conversion_factor=2.0,
        readout_noise_variance=4.0,
        background_level=50.0,
    )
    params_with_noise = DeconvParams(
        n_iterations=30, butterworth_order=10,
        butterworth_cutoff=0.58, use_gpu=False,
        noise_params=noise_params,
    )

    r_base = deconvolve(blurred, psf, base_params)
    r_noise = deconvolve(blurred, psf, params_with_noise)

    bg_mask = blurred < float(blurred.mean())
    var_base = float(r_base.image[bg_mask].var())
    var_noise = float(r_noise.image[bg_mask].var())
    assert var_noise < var_base, (
        f"Noise-aware result has higher background variance: "
        f"{var_noise:.4f} >= {var_base:.4f}"
    )


def test_bg_subtraction_before_rl():
    """Background must be subtracted before RL when noise_params has bg."""
    from deconv.algorithm import deconvolve, DeconvParams
    from deconv.noise import NoiseParams

    blurred, psf = _make_test_volume()
    blurred_bg = blurred + 200.0

    noise_params = NoiseParams(
        photon_conversion_factor=2.0,
        readout_noise_variance=4.0,
        background_level=200.0,
    )
    params = DeconvParams(
        n_iterations=30, butterworth_order=10,
        butterworth_cutoff=0.58, use_gpu=False,
        noise_params=noise_params, bg_every_n=2,
    )

    result = deconvolve(blurred_bg, psf, params)

    bg_mask = blurred < float(blurred.mean() * 0.5)
    bg_before = float(blurred_bg[bg_mask].mean())
    bg_after = float(result.image[bg_mask].mean())
    assert bg_after < bg_before * 0.5, (
        f"Background not suppressed: after={bg_after:.1f} >= "
        f"half of before={bg_before * 0.5:.1f}"
    )


def test_background_suppression_percentile():
    """Pre-RL background subtraction via noise_params must reduce mean."""
    from deconv.algorithm import deconvolve, DeconvParams
    from deconv.noise import NoiseParams

    blurred, psf = _make_test_volume()
    blurred_bg = blurred + 500.0

    params_no_bg = DeconvParams(
        n_iterations=30, butterworth_order=10,
        butterworth_cutoff=0.58, bg_every_n=0,
        use_gpu=False,
    )
    params_bg = DeconvParams(
        n_iterations=30, butterworth_order=10,
        butterworth_cutoff=0.58, bg_every_n=0,
        noise_params=NoiseParams(1.0, 0.0, 500.0),
        use_gpu=False,
    )

    r_no_bg = deconvolve(blurred_bg, psf, params_no_bg)
    r_bg = deconvolve(blurred_bg, psf, params_bg)

    assert r_bg.image.mean() < r_no_bg.image.mean() * 0.5, (
        f"Background suppression insufficient: "
        f"with={r_bg.image.mean():.1f} >= 50% of without={r_no_bg.image.mean():.1f}"
    )


def test_cancel():
    from deconv.algorithm import deconvolve, DeconvParams
    blurred, psf = _make_test_volume()
    stop = threading.Event()
    stop.set()
    params = DeconvParams(n_iterations=200, use_gpu=False)
    result = deconvolve(blurred, psf, params, stop_event=stop)
    assert getattr(result, "cancelled", False), (
        "result.cancelled should be True when stop_event is pre-set"
    )
    assert result.n_iterations <= 3, (
        f"Expected <=3 iterations after immediate cancel, "
        f"got {result.n_iterations}"
    )
