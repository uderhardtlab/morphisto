"""Training forward model: lateral planes degraded like the axial direction.

A patch ``(B, L, W)`` holds the degraded direction along dim 1 and an
untouched direction along dim 2.  The forward model blurs dim 1 with the
Gaussian axial blur (reflect padding), samples it at ``phase + k factor``
(linear interpolation, ``phase`` drawn per patch), adds the noise that blurring
removed, and linearly interpolates back onto the original pixel grid.  The
blur estimator and the held-out test use the same functions, so the numerics
are explicit:

* positions are computed in float64 and rounded identically on every device;
* interpolation is a gather and one float32 blend per sample, the rule of
  ``geometry.resample_linear``;
* the blur is a convolution with TF32 switched off, so CPU and CUDA agree to
  float32 rounding;
* random numbers come only from the generator that is passed in.

Frames: pixels along the degraded axis; intensities normalised
(``Normalization``) unless stated otherwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from careiso import CareIsoError
from careiso.noise import NoiseModel, Normalization

# a blur narrower than this (in px) is no blur at all
SIGMA_FLOOR = 1e-3


class DegradeError(CareIsoError):
    """A forward-model argument is out of range or has the wrong shape."""


def _check_factor(factor: float) -> None:
    """Refuse a sampling step that is not a positive finite number."""
    if not (math.isfinite(factor) and factor > 0.0):
        raise DegradeError(f"sampling factor must be positive and finite ({factor})")


def _check_volume(x: torch.Tensor, name: str = "x") -> None:
    """Refuse anything but a floating-point ``(B, L, W)`` tensor."""
    if x.ndim != 3:
        raise DegradeError(f"{name} must be (B, L, W), got shape {tuple(x.shape)}")
    if not x.is_floating_point():
        raise DegradeError(f"{name} must be floating point, got {x.dtype}")


def _phase_vector(
    phases: torch.Tensor, batch: int, device: torch.device
) -> torch.Tensor:
    """Phases as a float64 ``(batch,)`` tensor on ``device``."""
    if tuple(phases.shape) != (batch,):
        raise DegradeError(
            f"need one phase per patch ({batch},), got shape {tuple(phases.shape)}"
        )
    return phases.to(device=device, dtype=torch.float64)


def reflect_pad(x: torch.Tensor, pad: int, dim: int) -> torch.Tensor:
    """Pad ``pad`` planes on both sides of ``dim`` like ``np.pad(mode="reflect")``.

    The edge plane is not repeated; a pad of ``L`` or more reflects again and
    again (a triangle wave over the axis).  An axis of one plane is replicated.

    Parameters
    ----------
    x : torch.Tensor
        Any shape.
    pad : int
        Planes added on each side, ``>= 0``.
    dim : int
        Axis to pad.

    Returns
    -------
    torch.Tensor
        ``x.shape`` with ``L + 2 pad`` planes along ``dim`` (a new tensor).
    """
    if pad < 0:
        raise DegradeError(f"padding must be >= 0 ({pad})")
    n = x.shape[dim]
    pos = np.arange(-pad, n + pad, dtype=np.int64)
    if n == 1:
        src = np.zeros_like(pos)
    else:
        period = 2 * (n - 1)
        src = np.mod(pos, period)
        src = np.where(src >= n, period - src, src)
    index = torch.from_numpy(src).to(x.device)
    return x.index_select(dim, index)


def interp_along(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Linear interpolation of ``x`` along dim 1 at fractional indices ``t``.

    The rule of ``geometry.resample_linear``: ``t`` is clipped to ``[0, L - 1]``
    and takes the planes ``i0 = min(floor(t), L - 2)`` and ``i0 + 1`` with weight
    ``t - i0`` on the second, as ``a (1 - w) + b w`` in the dtype of ``x``;
    weight 0 returns the plane itself.  An axis of one plane gives copies of it.

    Parameters
    ----------
    x : torch.Tensor
        ``(B, L, W)`` floating point.
    t : torch.Tensor
        ``(M,)`` positions shared by all patches, or ``(B, M)`` one row per
        patch; finite, in plane indices of ``x``.

    Returns
    -------
    torch.Tensor
        ``(B, M, W)`` in the dtype of ``x``.
    """
    _check_volume(x)
    batch, length, width = x.shape
    if t.ndim == 1:
        t = t.unsqueeze(0).expand(batch, -1)
    elif t.ndim != 2 or t.shape[0] != batch:
        raise DegradeError(
            f"positions must be (M,) or ({batch}, M), got shape {tuple(t.shape)}"
        )
    t = t.to(device=x.device, dtype=torch.float64)
    if not bool(torch.isfinite(t).all()):
        raise DegradeError("positions must be finite")
    m = t.shape[1]
    if length == 1:
        return x.expand(batch, m, width).clone()
    tc = t.clamp(0.0, length - 1.0)
    i0 = tc.floor().long().clamp(max=length - 2)
    w = (tc - i0).to(x.dtype).unsqueeze(-1)
    idx = i0.unsqueeze(-1).expand(batch, m, width)
    a = x.gather(1, idx)
    b = x.gather(1, idx + 1)
    return torch.where(w == 0, a, a * (1 - w) + b * w)


def gaussian_kernel(sigma_px: float, truncate: float = 4.0) -> np.ndarray:
    """Normalised Gaussian of radius ``ceil(truncate sigma_px)``.

    Parameters
    ----------
    sigma_px : float
        Standard deviation in pixels, ``>= 0``; below 1e-3 the kernel is ``[1]``.
    truncate : float
        Radius in standard deviations.

    Returns
    -------
    np.ndarray
        float64, odd length, sum 1.
    """
    if not (math.isfinite(sigma_px) and sigma_px >= 0.0):
        raise DegradeError(f"blur sigma must be finite and >= 0 ({sigma_px})")
    if not (math.isfinite(truncate) and truncate > 0.0):
        raise DegradeError(f"truncate must be positive and finite ({truncate})")
    if sigma_px < SIGMA_FLOOR:
        return np.ones(1, dtype=np.float64)
    radius = int(math.ceil(truncate * sigma_px))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma_px) ** 2)
    return k / k.sum()


@dataclass(frozen=True)
class Degradation:
    """Parameters of the training forward model.

    Attributes
    ----------
    sigma_px : float
        Axial blur (standard deviation) in lateral-grid pixels, ``>= 0``.
    factor : float
        Sampling step of the degraded axis in pixels (axial step over lateral
        step), ``> 0``.
    norm : Normalization
        Maps intensities to the normalised units of the patches.
    noise : NoiseModel or None
        Noise of the acquisition (input units); ``None`` adds none.
    """

    sigma_px: float
    factor: float
    norm: Normalization
    noise: NoiseModel | None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.sigma_px) and self.sigma_px >= 0.0):
            raise DegradeError(f"blur sigma must be finite and >= 0 ({self.sigma_px})")
        _check_factor(self.factor)

    @property
    def kappa(self) -> float:
        """``sum(k^2)`` of the blur kernel: the share of white-noise variance kept."""
        k = gaussian_kernel(self.sigma_px)
        return float(np.sum(k * k))

    @property
    def margin(self) -> int:
        """Planes on each side of a patch that the output does not contain.

        ``2 ceil(factor) + ceil(4 sigma_px) + 2``.  ``ceil(4 sigma_px)`` keeps
        the reflect padding of the blur out of the window.  The two factors
        cover the sample grid: a batch shares one sample count ``n``, fixed by
        its largest phase (below ``factor``), so a patch with a small phase
        ends its grid up to ``2 factor`` before the last plane, and the
        interpolation of the window's last pixel needs the sample after it.  The
        ``+ 2`` absorbs rounding of the positions.
        """
        return 2 * math.ceil(self.factor) + math.ceil(4.0 * self.sigma_px) + 2


def blur_along(x: torch.Tensor, sigma_px: float) -> torch.Tensor:
    """Gaussian blur along dim 1 with reflect padding.

    Parameters
    ----------
    x : torch.Tensor
        ``(B, L, W)`` floating point.
    sigma_px : float
        Standard deviation in pixels; below 1e-3 ``x`` itself is returned.

    Returns
    -------
    torch.Tensor
        ``(B, L, W)``.
    """
    _check_volume(x)
    kernel = gaussian_kernel(sigma_px)
    if kernel.size == 1:
        return x
    radius = kernel.size // 2
    padded = reflect_pad(x, radius, 1).unsqueeze(1)  # (B, 1, L + 2 r, W)
    weight = torch.from_numpy(kernel).to(device=x.device, dtype=x.dtype)
    weight = weight.view(1, 1, -1, 1)
    # TF32 would cost 3 decimals; the blur has to match the CPU result
    tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        out = F.conv2d(padded, weight)
    finally:
        torch.backends.cudnn.allow_tf32 = tf32
    return out.squeeze(1)


def n_samples(length: int, factor: float, phase: float) -> int:
    """Samples ``phase + k factor`` that fit into ``length`` planes.

    Parameters
    ----------
    length : int
        Planes of the axis; positions run up to ``length - 1``.
    factor : float
        Sampling step in planes.
    phase : float
        Position of the first sample.

    Returns
    -------
    int
        ``floor((length - 1 - phase) / factor) + 1`` (``<= 0`` if ``phase``
        lies beyond the last plane).
    """
    _check_factor(factor)
    return int(math.floor((length - 1 - float(phase)) / factor)) + 1


def sample_along(
    x: torch.Tensor, factor: float, phases: torch.Tensor, n: int
) -> torch.Tensor:
    """Samples at ``phase + k factor``, ``k = 0 .. n - 1``, along dim 1.

    Parameters
    ----------
    x : torch.Tensor
        ``(B, L, W)`` floating point.
    factor : float
        Sampling step in planes.
    phases : torch.Tensor
        ``(B,)`` position of the first sample of each patch.
    n : int
        Samples per patch, ``>= 1``; every position should lie in ``[0, L - 1]``
        (``n_samples`` gives the largest such ``n``), others are clipped.

    Returns
    -------
    torch.Tensor
        ``(B, n, W)``.
    """
    _check_volume(x)
    _check_factor(factor)
    if n < 1:
        raise DegradeError(f"need at least one sample ({n})")
    ph = _phase_vector(phases, x.shape[0], x.device)
    k = torch.arange(n, dtype=torch.float64, device=x.device)
    return interp_along(x, ph.unsqueeze(1) + factor * k.unsqueeze(0))


def add_matched_noise(
    samples: torch.Tensor, deg: Degradation, generator: torch.Generator
) -> torch.Tensor:
    """Add the noise that blurring took out of the samples.

    Blurring white noise of variance ``v`` leaves ``kappa v``; Gaussian noise of
    variance ``v (1 - kappa)`` restores ``v``.  In normalised units ``v`` is
    ``noise.variance(norm.inverse(s)) / span^2`` at the intensity ``s`` of each
    sample (``max(a I + b, 0)``, ``I = p_low + span s``).

    Parameters
    ----------
    samples : torch.Tensor
        Normalised, blurred, sampled values (any shape, floating point).
    deg : Degradation
        Supplies ``noise`` (``None`` returns ``samples`` itself), ``norm`` and
        ``kappa``.
    generator : torch.Generator
        Source of the normal deviates; they are drawn on its device and moved to
        the device of ``samples``, so a CPU generator gives the same noise for
        CPU and CUDA data.

    Returns
    -------
    torch.Tensor
        ``samples`` plus noise, same shape and dtype.
    """
    if deg.noise is None:
        return samples
    intensity = deg.norm.p_low + deg.norm.span * samples
    variance = torch.clamp(deg.noise.a * intensity + deg.noise.b, min=0.0)
    variance = variance * ((1.0 - deg.kappa) / deg.norm.span**2)
    z = torch.randn(
        tuple(samples.shape),
        generator=generator,
        device=generator.device,
        dtype=samples.dtype,
    ).to(samples.device)
    return samples + z * torch.sqrt(variance)


def upsample_along(
    samples: torch.Tensor, factor: float, phases: torch.Tensor, length: int
) -> torch.Tensor:
    """Linear interpolation of samples back onto ``length`` pixels of dim 1.

    Pixel ``p`` reads the sample position ``(p - phase) / factor``, clipped to
    the first and last sample.

    Parameters
    ----------
    samples : torch.Tensor
        ``(B, n, W)`` values at ``phase + k factor``.
    factor : float
        Sampling step in pixels.
    phases : torch.Tensor
        ``(B,)`` position of the first sample of each patch.
    length : int
        Pixels of the output.

    Returns
    -------
    torch.Tensor
        ``(B, length, W)``.
    """
    _check_volume(samples, "samples")
    _check_factor(factor)
    ph = _phase_vector(phases, samples.shape[0], samples.device)
    pixels = torch.arange(length, dtype=torch.float64, device=samples.device)
    return interp_along(samples, (pixels.unsqueeze(0) - ph.unsqueeze(1)) / factor)


def degrade(
    patches: torch.Tensor,
    deg: Degradation,
    generator: torch.Generator,
    out_len: int,
    phases: torch.Tensor | None = None,
) -> torch.Tensor:
    """Blur, sample, add matched noise and interpolate back; return the centre.

    The random numbers are drawn from ``generator``, phases first, then noise.
    All patches of the batch take the same number of samples ``n``, the most
    that fits for the largest phase, so the sample grid of a patch with a small
    phase ends before its last plane; the margin keeps that and the padding of
    the blur out of the returned window.

    Parameters
    ----------
    patches : torch.Tensor
        ``(B, out_len + 2 deg.margin, W)`` normalised, degraded along dim 1.
    deg : Degradation
        Forward-model parameters.
    generator : torch.Generator
        Randomness for phases and noise.
    out_len : int
        Planes of the result.
    phases : torch.Tensor or None
        ``(B,)`` first-sample positions, ``>= 0``; ``None`` draws them uniformly
        from ``[0, factor)``.

    Returns
    -------
    torch.Tensor
        ``(B, out_len, W)``, contiguous: the planes ``margin .. margin + out_len``
        of the degraded patches.
    """
    _check_volume(patches, "patches")
    batch, length, _ = patches.shape
    margin = deg.margin
    if out_len < 1 or length != out_len + 2 * margin:
        raise DegradeError(
            f"patches need {out_len} + 2 x {margin} planes, got {length}"
        )
    if phases is None:
        phases = torch.rand(
            batch, generator=generator, device=generator.device, dtype=torch.float64
        ).mul_(deg.factor)
    ph = _phase_vector(phases, batch, patches.device)
    low, high = torch.stack(torch.aminmax(ph)).tolist()
    if not (math.isfinite(low) and math.isfinite(high)):
        raise DegradeError("phases must be finite")
    if low < 0.0:
        raise DegradeError(f"phases must be >= 0 (smallest {low:g})")
    n = n_samples(length, deg.factor, high)
    if n < 1:
        raise DegradeError(f"phase {high:g} lies beyond the patch of {length} planes")
    samples = sample_along(blur_along(patches, deg.sigma_px), deg.factor, ph, n)
    samples = add_matched_noise(samples, deg, generator)
    restored = upsample_along(samples, deg.factor, ph, length)
    return restored[:, margin : margin + out_len].contiguous()
