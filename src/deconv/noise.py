"""Noise parameter estimation for Poisson-Gaussian model.

Uses spatial block mean-variance statistics with robust (Theil-Sen) fitting.
For pre-normalized float data, recommends pure Poisson mode.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class NoiseParams:
    photon_conversion_factor: float  # electrons per ADU (gain)
    readout_noise_variance: float  # Gaussian variance (ADU^2)
    background_level: float  # mean background intensity


def estimate_noise_params(
    image: np.ndarray, roi: tuple | None = None,
) -> NoiseParams:
    """Estimate Poisson-Gaussian noise parameters via mean-variance method.

    Divides the image into spatial blocks, computes per-block mean and
    variance, and fits Var = (1/gain) * Mean + readout_variance using
    a robust Theil-Sen estimator.

    Parameters
    ----------
    image : np.ndarray
        3D image (ZYX).
    roi : tuple or None
        If provided, (z_slice, y_slice, x_slice) to restrict estimation.

    Returns
    -------
    NoiseParams
    """
    work = (
        image[roi].astype(np.float32) if roi is not None
        else image.astype(np.float32, copy=False)
    )

    background = float(np.percentile(work, 5.0))

    # Check for normalized float data
    is_normalized = work.max() <= 1.5 and work.min() >= -0.5
    if is_normalized:
        logger.info(
            "Data appears normalized (range [%.3f, %.3f]). "
            "Consider using pure Poisson mode instead of "
            "Poisson-Gaussian noise estimation.",
            work.min(), work.max(),
        )

    # Spatial blocks -- vectorized (no Python loops)
    block = 8
    nz, ny, nx = work.shape
    # Trim to exact multiples of block size
    tz, ty, tx = (nz // block) * block, (ny // block) * block, (nx // block) * block
    trimmed = work[:tz, :ty, :tx]
    # Reshape into (n_blocks, block^3) for vectorized mean/var
    reshaped = trimmed.reshape(
        tz // block, block, ty // block, block, tx // block, block,
    ).transpose(0, 2, 4, 1, 3, 5).reshape(-1, block ** 3)
    means = reshaped.mean(axis=1)
    variances = reshaped.var(axis=1)

    if len(means) < 20:
        logger.warning("Too few blocks for noise estimation.")
        return NoiseParams(1.0, float(np.var(work)), background)

    # Remove outlier blocks (texture/edges) -- blocks where variance
    # is far above the median for similar means. Use 10 intensity bins.
    good = np.ones(len(means), dtype=bool)
    bin_edges = np.percentile(means, np.linspace(0, 100, 11))
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (means >= lo) & (means <= hi)
        if mask.sum() < 3:
            continue
        med_var = np.median(variances[mask])
        mad = np.median(np.abs(variances[mask] - med_var))
        thresh = med_var + 5.0 * max(mad, 1e-15)
        good &= ~(mask & (variances > thresh))

    m, v = means[good], variances[good]
    if len(m) < 10 or m.max() - m.min() < 1e-10:
        gain = 1.0
        readout_var = float(np.median(v))
    else:
        # Theil-Sen robust slope estimation
        gain, readout_var = _theil_sen_fit(m, v)

    logger.info(
        f"Noise estimation ({good.sum()}/{len(means)} blocks): "
        f"gain={gain:.2f}, readout_var={readout_var:.4f}, "
        f"background={background:.4f}"
    )
    return NoiseParams(gain, readout_var, background)


def _theil_sen_fit(
    means: np.ndarray, variances: np.ndarray,
) -> tuple[float, float]:
    """Robust Theil-Sen fit for Var = (1/gain) * Mean + readout_var.

    Returns (gain, readout_var).
    """
    n = len(means)
    # Subsample pairs for speed if too many blocks
    max_pairs = 50000
    if n * (n - 1) // 2 > max_pairs:
        idx = np.random.choice(n, size=int(np.sqrt(2 * max_pairs)), replace=False)
    else:
        idx = np.arange(n)

    slopes = []
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            dm = means[idx[j]] - means[idx[i]]
            if abs(dm) < 1e-15:
                continue
            slopes.append((variances[idx[j]] - variances[idx[i]]) / dm)

    if not slopes:
        return 1.0, float(np.median(variances))

    slope = float(np.median(slopes))
    intercept = float(np.median(variances - slope * means))

    gain = 1.0 / max(slope, 1e-10) if slope > 0 else 1.0
    readout_var = max(intercept, 0.0)
    return gain, readout_var


def estimate_background(
    image: np.ndarray, percentile: float = 5.0,
) -> float:
    """Estimate background intensity as the given percentile."""
    return float(np.percentile(image, percentile))


def subtract_background(
    image: np.ndarray, background: float,
) -> np.ndarray:
    """Subtract background and clip to zero. Returns float32."""
    return np.clip(image.astype(np.float32) - background, 0.0, None)


def correct_bleaching(
    image: np.ndarray, method: str = "exponential",
) -> tuple[np.ndarray, dict]:
    """Correct Z-bleaching (intensity decay across slices).

    Parameters
    ----------
    image : np.ndarray
        3D volume (ZYX, float32).
    method : str
        'exponential' or 'linear'.

    Returns
    -------
    tuple[np.ndarray, dict]
        (corrected_image, fit_info) where fit_info contains
        'method', 'means_before', 'means_after', 'factors'.
    """
    nz = image.shape[0]
    z_indices = np.arange(nz, dtype=np.float64)

    # Robust per-slice mean (trimmed: exclude top/bottom 5%)
    means = np.empty(nz, dtype=np.float64)
    for z in range(nz):
        sl = image[z].ravel()
        p5, p95 = np.percentile(sl, [5, 95])
        mask = (sl >= p5) & (sl <= p95)
        means[z] = sl[mask].mean() if mask.any() else sl.mean()

    info = {"method": method, "means_before": means.copy()}

    if method == "exponential":
        from scipy.optimize import curve_fit

        def exp_decay(z, a, k, c):
            return a * np.exp(-k * z) + c

        try:
            p0 = [means[0] - means[-1], 0.01, means[-1]]
            popt, _ = curve_fit(
                exp_decay, z_indices, means, p0=p0,
                bounds=([0, 0, 0], [np.inf, 1.0, np.inf]),
                maxfev=5000,
            )
            fitted = exp_decay(z_indices, *popt)
            info["params"] = {"a": popt[0], "k": popt[1], "c": popt[2]}
        except Exception as exc:
            logger.warning(f"Exponential fit failed ({exc}), using linear.")
            method = "linear"

    if method == "linear":
        coeffs = np.polyfit(z_indices, means, 1)
        fitted = np.polyval(coeffs, z_indices)
        info["params"] = {"slope": coeffs[0], "intercept": coeffs[1]}

    # Correction factors: normalize so brightest slice = 1.0
    fitted_max = fitted.max()
    if fitted_max <= 0:
        logger.warning("Bleaching fit: all fitted values <= 0, skipping.")
        info["factors"] = np.ones(nz)
        info["means_after"] = means
        return image.copy(), info

    factors = fitted_max / np.clip(fitted, fitted_max * 0.01, None)
    factors = np.clip(factors, 1.0, 5.0)  # cap at 5x amplification

    # Check for no-bleaching case (k <= 0 or flat curve)
    if factors.max() - factors.min() < 0.01:
        logger.info("No significant bleaching detected.")
        info["factors"] = factors
        info["means_after"] = means
        return image.copy(), info

    # Apply correction
    corrected = image.copy().astype(np.float32)
    for z in range(nz):
        corrected[z] *= np.float32(factors[z])

    info["factors"] = factors
    means_after = np.empty(nz)
    for z in range(nz):
        sl = corrected[z].ravel()
        p5, p95 = np.percentile(sl, [5, 95])
        mask = (sl >= p5) & (sl <= p95)
        means_after[z] = sl[mask].mean() if mask.any() else sl.mean()
    info["means_after"] = means_after

    logger.info(
        f"Bleaching corrected ({method}): "
        f"factor range [{factors.min():.2f}, {factors.max():.2f}]"
    )
    return corrected, info
