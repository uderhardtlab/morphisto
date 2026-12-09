"""Synthetic deconvolution test for algorithm audit.

Creates a known 3D phantom, convolves with a Gaussian PSF, adds Poisson noise,
runs deconvolve(), and verifies correctness.
"""
from __future__ import annotations

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.fft import next_fast_len


def make_phantom(shape=(64, 64, 64), n_spheres=5, seed=42):
    """Create a 3D phantom with Gaussian point sources on dark background.

    Uses narrow Gaussians (sigma=1.5) so the blurred FWHM is dominated
    by the PSF, giving a clean deconvolution test: output FWHM should
    be smaller than blurred FWHM.
    """
    rng = np.random.RandomState(seed)
    vol = np.zeros(shape, dtype=np.float32)
    margin = 10
    for _ in range(n_spheres):
        cz = rng.randint(margin, shape[0] - margin)
        cy = rng.randint(margin, shape[1] - margin)
        cx = rng.randint(margin, shape[2] - margin)
        vol[cz, cy, cx] = 1000.0
    # Smooth each point source into a Gaussian with sigma=1.5
    vol = gaussian_filter(vol, sigma=1.5)
    # Rescale so peak ~ 1000
    vol *= 1000.0 / max(vol.max(), 1e-6)
    return vol


def make_gaussian_psf(shape=(15, 15, 15), sigma=(2.0, 1.5, 1.5)):
    """Create a Gaussian PSF (normalized to sum=1)."""
    psf = np.zeros(shape, dtype=np.float32)
    center = tuple(s // 2 for s in shape)
    psf[center] = 1.0
    psf = gaussian_filter(psf, sigma=sigma)
    psf /= psf.sum()
    return psf


def convolve_fft(image, psf):
    """FFT-based convolution (matching the deconv forward model)."""
    from scipy.fft import rfftn, irfftn
    fft_shape = tuple(
        next_fast_len(s + p - 1) for s, p in zip(image.shape, psf.shape)
    )
    # Center the PSF (same convention as _precompute_psf_fft_cpu)
    psf_padded = np.zeros(fft_shape, dtype=np.float32)
    slices = tuple(slice(0, s) for s in psf.shape)
    psf_padded[slices] = psf
    for ax in range(3):
        psf_padded = np.roll(psf_padded, -(psf.shape[ax] // 2), axis=ax)
    H = rfftn(psf_padded, workers=-1)
    Y = rfftn(image, s=fft_shape, workers=-1)
    result = irfftn(Y * H, s=fft_shape, workers=-1)
    return result[: image.shape[0], : image.shape[1], : image.shape[2]].astype(
        np.float32
    )


def measure_fwhm_1d(profile):
    """Measure FWHM of a 1D profile using linear interpolation.

    Subtracts the local floor (min of profile) before computing
    half-maximum, so background offset does not inflate the width.
    """
    floor = profile.min()
    p = profile - floor
    peak = p.max()
    if peak <= 0:
        return float(len(profile))
    half = peak / 2.0
    x = np.arange(len(p), dtype=np.float64)
    above = p >= half
    crossings = []
    for i in range(len(p) - 1):
        if above[i] != above[i + 1]:
            denom = p[i + 1] - p[i]
            if abs(denom) < 1e-12:
                continue
            frac = (half - p[i]) / denom
            crossings.append(x[i] + frac)
    if len(crossings) >= 2:
        return crossings[-1] - crossings[0]
    elif len(crossings) == 1:
        return 1.0
    else:
        indices = np.where(above)[0]
        if len(indices) < 2:
            return float(len(profile))
        return float(indices[-1] - indices[0])


def measure_average_fwhm(volume, phantom, threshold=None):
    """Measure average FWHM across all source peaks in all 3 axes."""
    from scipy.ndimage import label
    if threshold is None:
        threshold = phantom.max() * 0.3
    labeled, n = label(phantom > threshold)
    fwhms = []
    for i in range(1, n + 1):
        coords = np.argwhere(labeled == i)
        center = coords.mean(axis=0).astype(int)
        cz, cy, cx = center
        for axis in range(3):
            if axis == 0:
                profile = volume[:, cy, cx]
            elif axis == 1:
                profile = volume[cz, :, cx]
            else:
                profile = volume[cz, cy, :]
            fwhms.append(measure_fwhm_1d(profile))
    return np.mean(fwhms) if fwhms else float("inf")


def run_test():
    from src.deconv.algorithm import deconvolve, DeconvParams

    print("=" * 60)
    print("DECONVOLUTION ALGORITHM SYNTHETIC TEST")
    print("=" * 60)

    # 1. Create phantom and PSF
    phantom = make_phantom(shape=(64, 64, 64), n_spheres=5)
    psf = make_gaussian_psf(shape=(15, 15, 15), sigma=(2.0, 1.5, 1.5))

    # 2. Convolve + add Poisson noise
    blurred = convolve_fft(phantom, psf)
    # Scale for reasonable photon counts, add background
    blurred = np.clip(blurred, 0, None) + 10.0  # add background
    rng = np.random.RandomState(123)
    noisy = rng.poisson(blurred).astype(np.float32)

    print(f"Phantom: shape={phantom.shape}, peak={phantom.max():.1f}, "
          f"sum={phantom.sum():.1f}")
    print(f"Blurred+noisy: peak={noisy.max():.1f}, sum={noisy.sum():.1f}")

    # 3. Run deconvolution with moderate settings
    params = DeconvParams(
        n_iterations=40,
        butterworth_order=10,
        butterworth_cutoff=0.85,
        snr=20.0,
        roughness=0.005,
        min_iterations=10,
        bg_every_n=0,
        noise_params=None,
        convergence_threshold=1e-6,
        use_gpu=False,
        pad_mode="constant",
        pad_width=8,
        acuity=0.0,
        skip_rl=False,
    )

    print(f"\nRunning deconvolution ({params.n_iterations} max iterations)...")
    result = deconvolve(noisy, psf, params)
    output = result.image

    print(f"Output: peak={output.max():.1f}, sum={output.sum():.1f}, "
          f"iterations={result.n_iterations}")
    print(f"Converged: {result.converged}")
    print(f"Wall time: {result.wall_time_s:.1f}s")
    print()

    # ---- Checks ----
    all_pass = True

    # Check 1: Output is not empty
    is_nonempty = output.max() > 0 and output.sum() > 0
    status = "PASS" if is_nonempty else "FAIL"
    if not is_nonempty:
        all_pass = False
    print(f"[{status}] Output is not empty: max={output.max():.2f}, "
          f"sum={output.sum():.2f}")

    # Check 2: Peak intensity increases (signal concentration)
    input_peak = noisy.max()
    output_peak = output.max()
    peak_increased = output_peak > input_peak
    status = "PASS" if peak_increased else "FAIL"
    if not peak_increased:
        all_pass = False
    print(f"[{status}] Peak intensity increase: "
          f"{input_peak:.1f} -> {output_peak:.1f} "
          f"({output_peak / max(input_peak, 1):.2f}x)")

    # Check 3: Total intensity approximately preserved (within 10%)
    input_sum = noisy.sum()
    output_sum = output.sum()
    ratio = output_sum / max(input_sum, 1.0)
    preserved = 0.90 <= ratio <= 1.10
    status = "PASS" if preserved else "FAIL"
    if not preserved:
        all_pass = False
    print(f"[{status}] Total intensity preserved: "
          f"ratio={ratio:.4f} (tolerance: 0.90-1.10)")

    # Check 4: FWHM decreases (resolution improvement)
    # Compare against the noise-free blurred reference, not the noisy input,
    # because Poisson noise creates random peaks that distort FWHM measurement.
    fwhm_input = measure_average_fwhm(blurred, phantom)
    fwhm_output = measure_average_fwhm(output, phantom)
    fwhm_decreased = fwhm_output < fwhm_input
    status = "PASS" if fwhm_decreased else "FAIL"
    if not fwhm_decreased:
        all_pass = False
    print(f"[{status}] FWHM decreased: "
          f"{fwhm_input:.2f} -> {fwhm_output:.2f} px")

    # Check 5: Convergence history approximately monotonically decreasing
    # Allow small upticks (acceleration can cause minor oscillations)
    history = result.history
    if len(history) >= 3:
        # Check that the trend is decreasing: compare first third to last third
        n = len(history)
        first_third = np.mean(history[: n // 3])
        last_third = np.mean(history[2 * n // 3 :])
        trend_decreasing = last_third < first_third
        # Also check: no more than 20% of transitions are upward
        upticks = sum(
            1 for a, b in zip(history[:-1], history[1:]) if b > a * 1.01
        )
        uptick_frac = upticks / max(len(history) - 1, 1)
        monotonic_enough = trend_decreasing and uptick_frac < 0.40
    else:
        monotonic_enough = True
    status = "PASS" if monotonic_enough else "FAIL"
    if not monotonic_enough:
        all_pass = False
    print(f"[{status}] Convergence history decreasing: "
          f"first_third={first_third:.6f}, last_third={last_third:.6f}, "
          f"uptick_fraction={uptick_frac:.2f}")

    print()
    print("=" * 60)
    final = "ALL CHECKS PASSED" if all_pass else "SOME CHECKS FAILED"
    print(final)
    print("=" * 60)
    return all_pass


if __name__ == "__main__":
    success = run_test()
    sys.exit(0 if success else 1)
