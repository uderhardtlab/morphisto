"""One channel on the production path of CARE-iso: analysis, model, measures.

The session (steps 1-5) and the fine-Z validation (step 6) put a channel
through the same functions, so the validation tests what production does:

* :func:`analyse` -- foreground threshold, tissue percentiles and the centre of
  the foreground on the coarse level; the noise model on level-0 XY planes,
  because mean-pooled pyramid levels divide the noise variance 4-8 x (spec
  3.1);
* :class:`ChannelState` -- what has been decided about a channel (restore,
  blur estimates and the chosen one, its :class:`Model`) and how it reads;
* :func:`choose_noise` -- the noise a training matches: the parametric model
  of :func:`analyse` (spec 3.1), else the Z-floor estimate of the data blur fit
  (``blur.floor_noise``: deconvolved data defeat the parametric model), else
  none -- and how that reads;
* :func:`fit` and :func:`save_trained` -- the training degradation, the
  training run and the model file (spec 3.2-3.3); every :class:`Model` keeps
  the ``sigma_extra`` and the voxel geometry it was made for, and its record
  the noise actually matched;
* :class:`Meter` and :func:`measures` -- the trust measures of a restoration,
  accumulated tile by tile without whole-volume float maps, and its verdict
  (spec 5.2);
* :func:`fmt`, :func:`held_text`, :func:`verdict_line` -- how those results
  read in a report line.

Frames: um, axes (z, y, x).
"""

from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from skimage.filters import threshold_otsu

from careiso import CareIsoError, quality
from careiso.blur import BlurEstimate, estimate_theoretical, floor_noise
from careiso.degrade import Degradation
from careiso.geometry import Tile, ZGrid, resample_z
from careiso.model import CareUNet, ModelRecord, NetConfig, save_model
from careiso.noise import (
    MIN_FOREGROUND,
    ChannelError,
    NoiseModel,
    Normalization,
    noise_model,
    normalization,
)
from careiso.predict import Restored
from careiso.quality import Thresholds
from careiso.source import Source
from careiso.train import TrainResult, TrainSettings, train_channel

EMPTY_NOTE = "empty or constant -- interpolated only"
DECONVOLVED_NOTE = " (theoretical PSF: valid for raw data; this file looks deconvolved)"
BLUR_SOURCES = ("data", "theoretical", "bead")
# evenly spaced level-0 XY planes the noise model is fitted on
NOISE_PLANES = 16
# Laplace-scale values per channel kept (a strided subsample) for its median
SCALE_SAMPLES = 4_000_000
# Z planes per slab when the foreground mask of a stored channel is built
MASK_SLAB = 16
# output voxels per channel (strided columns, aligned on the whole image) that
# the plane-phase modulation is measured on
PHASE_SAMPLES = 64_000_000
# an output plane lies "at" an input plane, or "midway" between two, when its
# position is within this share of the input step of it
PHASE_TOLERANCE = 0.125


@dataclass(frozen=True)
class Analysis:
    """What the production path measures on a channel before training.

    Attributes
    ----------
    norm : Normalization or None
        Tissue percentiles p1 / p99.8 of the coarse level; ``None`` for an empty
        or constant channel (interpolated only).
    noise : NoiseModel or None
        ``None`` when the noise cannot be identified (noise matching off).
    threshold : float
        Otsu threshold of the coarse level (input units), the one
        ``noise.foreground`` applies; NaN without foreground.
    centre_um : tuple of float
        ``(y, x)`` um, from the centre of the first voxel, of the centre of the
        bounding box of the coarse foreground (of the stack without one).
    notes : tuple of str
        :data:`EMPTY_NOTE`, or why noise matching is off.
    """

    norm: Normalization | None
    noise: NoiseModel | None
    threshold: float
    centre_um: tuple[float, float]
    notes: tuple[str, ...]


def _otsu(vol: np.ndarray) -> float:
    """Otsu threshold of the non-zero values; NaN without a foreground.

    No foreground: fewer than ``MIN_FOREGROUND`` non-zero voxels, or all equal.
    """
    values = vol[vol != 0]
    if values.dtype.kind == "f":
        values = values[np.isfinite(values)]
    if values.size < MIN_FOREGROUND or values.min() == values.max():
        return math.nan
    return float(threshold_otsu(values))


def _centre(
    coarse: np.ndarray, coarse_um: Sequence[float], source: Source, thr: float
) -> tuple[float, float]:
    """``(y, x)`` um of the centre of the bounding box of the coarse foreground.

    A coarse voxel ``i`` of a level grown by ``g`` covers level-0 voxels ``i g``
    to ``(i + 1) g - 1``; its centre lies at ``((i + 0.5) g - 0.5) v0``.
    """
    _, ny, nx = source.shape_zyx
    _, dy, dx = source.voxel_um
    mask = coarse > thr if math.isfinite(thr) else np.zeros(coarse.shape, bool)
    if not mask.any():
        return (ny - 1) * dy / 2, (nx - 1) * dx / 2
    plane = mask.any(axis=0)
    centre = []
    for axis, step0, step in ((1, dy, coarse_um[1]), (0, dx, coarse_um[2])):
        idx = np.flatnonzero(plane.any(axis=axis))
        mid = (idx[0] + idx[-1]) / 2
        centre.append(((mid + 0.5) * step / step0 - 0.5) * step0)
    return centre[0], centre[1]


def _noise_planes(source: Source, c: int) -> np.ndarray:
    """Up to ``NOISE_PLANES`` evenly spaced level-0 XY planes of channel ``c``."""
    nz, ny, nx = source.shape_zyx
    zs = np.unique(np.linspace(0, nz - 1, min(NOISE_PLANES, nz)).round().astype(int))
    return np.stack([source.read(c, (z, 0, 0), (z + 1, ny, nx))[0] for z in zs])


def analyse(source: Source, c: int) -> Analysis:
    """Foreground, normalisation and noise model of one channel (spec 3.1).

    Parameters
    ----------
    source : Source
        The stack (read in the calling thread).
    c : int
        Channel index.

    Returns
    -------
    Analysis
        An empty channel has no normalisation and the note ``EMPTY_NOTE``; a
        channel whose noise model ``noise.noise_model`` refuses has no noise
        model and a note naming the reason.
    """
    coarse, coarse_um = source.coarse(c)
    thr = _otsu(coarse)
    centre = _centre(coarse, coarse_um, source, thr)
    try:
        norm = normalization(coarse)
    except ChannelError:
        return Analysis(None, None, thr, centre, (EMPTY_NOTE,))
    try:
        return Analysis(norm, noise_model(_noise_planes(source, c)), thr, centre, ())
    except ChannelError as exc:
        reason = str(exc)
        if reason.startswith("noise model: "):
            reason = reason[len("noise model: ") :]
        note = (
            f"noise model not identifiable ({reason}) -- noise matching takes the "
            "Z-floor estimate of the data blur fit"
        )
        return Analysis(norm, None, thr, centre, (note,))


@dataclass(frozen=True)
class NoiseChoice:
    """The noise a training matches, and where it comes from.

    Attributes
    ----------
    source : str
        ``"parametric"`` (the channel's ``noise.noise_model``), ``"z-floor"``
        (``blur.floor_noise`` of the data blur estimate) or ``"off"``.
    model : NoiseModel or None
        The model the degradation uses; ``None`` when off.
    reason : str
        Why it is off.
    floor : NoiseModel or None
        The Z-floor estimate, when one exists (reported beside a parametric
        model).
    """

    source: str
    model: NoiseModel | None
    reason: str = ""
    floor: NoiseModel | None = None

    def text(self) -> str:
        """``noise matching: parametric (a ..., b ...); Z-floor estimate b ...``."""
        if self.model is None:
            return f"noise matching: off ({self.reason})"
        if self.source == "z-floor":
            return f"noise matching: Z-floor estimate (b {self.model.b:.3g})"
        a, b = self.model.a, self.model.b
        text = f"noise matching: parametric (a {a:.3g}, b {b:.3g})"
        if self.floor is not None:
            text += f"; Z-floor estimate b {self.floor.b:.3g}"
        return text

    def as_dict(self) -> dict:
        """Plain values for the records: source, a, b, reason (, floor_b)."""
        d: dict = {"source": self.source}
        if self.model is not None:
            d.update(a=float(self.model.a), b=float(self.model.b))
        d["reason"] = self.reason
        if self.floor is not None and self.source == "parametric":
            d["floor_b"] = float(self.floor.b)
        return d


def noise_text(noise: Mapping) -> str:
    """The text of a recorded :meth:`NoiseChoice.as_dict` (``{}``: not recorded)."""
    source = noise.get("source")
    if source is None:
        return "noise matching: not recorded"
    if source == "off":
        return f"noise matching: off ({noise.get('reason', '')})"
    model = NoiseModel(float(noise.get("a", math.nan)), float(noise.get("b", math.nan)))
    floor = None
    if "floor_b" in noise:
        floor = NoiseModel(0.0, float(noise["floor_b"]))
    return NoiseChoice(str(source), model, "", floor).text()


def choose_noise(
    norm: Normalization,
    parametric: NoiseModel | None,
    data: BlurEstimate | None,
    voxel_um: Sequence[float],
    sigma_um: float,
    settings: TrainSettings,
) -> NoiseChoice:
    """The noise a training of this channel matches.

    The parametric model (spec 3.1) when it was identified; else the Z-floor
    estimate of the data blur fit (``blur.floor_noise`` at the trained
    ``sigma_um``), so that deconvolved data -- whose noise the parametric
    model cannot identify -- are not trained on noise-free inputs; else off,
    with the reason.  Off also when ``settings.noise_matching`` is off.

    Parameters
    ----------
    norm : Normalization
        The channel's normalisation.
    parametric : NoiseModel or None
        ``Analysis.noise``.
    data : BlurEstimate or None
        The channel's data blur estimate (its noise floors).
    voxel_um : sequence of float
        ``(dz, dy, dx)`` in um.
    sigma_um : float
        The ``sigma_extra`` trained for.
    settings : TrainSettings

    Returns
    -------
    NoiseChoice
    """
    if not settings.noise_matching:
        return NoiseChoice("off", None, "switched off in the settings")
    floor = None
    why = "no noise model and no data blur estimate to take the Z-floor from"
    if data is not None and data.source == "data":
        try:
            floor = floor_noise(data, voxel_um, norm, sigma_um)
        except CareIsoError:
            why = (
                "no noise model and no Z-floor in the data blur estimate (estimate it "
                "again)"
            )
    if parametric is not None:
        return NoiseChoice("parametric", parametric, "", floor)
    if floor is not None:
        return NoiseChoice("z-floor", floor, "", floor)
    return NoiseChoice("off", None, why)


def fit(
    vol: np.ndarray,
    voxel_um: Sequence[float],
    norm: Normalization,
    noise: NoiseModel | None,
    sigma_um: float,
    settings: TrainSettings,
    device: torch.device,
    stage: str = "train",
    progress: Callable[[str, int, int], None] | None = None,
) -> TrainResult:
    """Train one network on the normalised XY planes of a channel.

    The degradation is ``Degradation(sigma / xy, dz / xy, norm, noise)``: blur
    and sampling in pixels of the XY voxel, as along Z.

    Parameters
    ----------
    vol : np.ndarray
        ``(z, y, x)`` raw channel (level 0).
    voxel_um : sequence of float
        ``(dz, dy, dx)`` in um.
    norm, noise :
        Normalisation and noise model of the channel.
    sigma_um : float
        Chosen ``sigma_extra`` in um.
    settings : TrainSettings
    device : torch.device
    stage : str
        Stage name for ``progress``.
    progress : callable, optional
        ``progress(stage, epoch, max_epochs)`` after every epoch, and
        ``progress(stage, n, n)`` once training ends after ``n`` epochs (an
        early stop ends below ``max_epochs``; the bar must still read done).

    Returns
    -------
    TrainResult
    """
    dz, _, dx = voxel_um
    deg = Degradation(sigma_um / dx, dz / dx, norm, noise)
    last = [0]
    report = None
    if progress is not None:  # train_channel reports (epoch, total, losses)

        def report(epoch: int, total: int, *losses: float) -> None:
            last[0] = epoch
            progress(stage, epoch, total)

    result = train_channel(norm.forward(vol), deg, settings, NetConfig(), device, report)
    if progress is not None and last[0]:
        progress(stage, last[0], last[0])
    return result


class Meter:
    """Trust measures of a run, accumulated tile by tile (spec 5.2).

    Per tile: foreground (restored mean above the channel's coarse Otsu
    threshold), voxels with a large XZ / YZ disagreement, a strided sample of
    the Laplace scale (aligned on the whole image, at most about
    ``SCALE_SAMPLES`` voxels per channel), and the plane-phase modulation of the
    restoration and of linear interpolation (:meth:`phase`).  Per stored
    channel: the axial spectral excess on its foreground, read on the bins
    where the linear interpolation of the input stays at most 1
    (``quality.axial_excess`` with an ``Interpolated`` reference).

    The input channel is loaded once, on its first tile (the interpolation of
    the phase measure and the excess reference), and released by
    :meth:`stored`.

    Parameters
    ----------
    targets : mapping
        Per restored channel index its ``(threshold, norm)``.
    grid : ZGrid
        Z grid of the run.
    source : Source
        The stack (shape, XY voxel, the input channels); read in the calling
        thread.
    level : float
        Disagreement counts above ``level * norm.span``.
    """

    def __init__(
        self,
        targets: Mapping[int, tuple[float, Normalization]],
        grid: ZGrid,
        source: Source,
        level: float,
    ) -> None:
        _, ny, nx = source.shape_zyx
        self.targets = dict(targets)
        self.grid = grid
        self.source = source
        self.xy = source.voxel_um[2]
        self.level = level
        self.stride = max(1, math.ceil(math.sqrt(grid.n_out * ny * nx / SCALE_SAMPLES)))
        self.fg = dict.fromkeys(self.targets, 0)
        self.dis = dict.fromkeys(self.targets, 0)
        self.scale: dict = {c: [] for c in self.targets}
        voxels = grid.n_out * ny * nx
        self.phase_stride = max(1, math.ceil(math.sqrt(voxels / PHASE_SAMPLES)))
        self.at_plane, self.midway, self.window = phase_classes(grid)
        # per channel: high-pass energy and foreground voxels, at the input planes
        # and midway, of the restoration and of the interpolation
        self.energy = {c: np.zeros((2, 2)) for c in self.targets}
        self.voxels = {c: np.zeros((2, 2)) for c in self.targets}
        self._input: dict = {}

    def _channel_input(self, c: int) -> np.ndarray:
        """The input channel ``(n_in, y, x)``, loaded once."""
        if c not in self._input:
            self._input[c] = self.source.load(c)
        return self._input[c]

    def tile(self, c: int, tile: Tile, restored: Restored) -> None:
        """Count foreground and disagreement, sample the scale, accumulate the
        plane-phase energies of one tile."""
        threshold, norm = self.targets[c]
        fg = restored.mean > threshold
        n = int(np.count_nonzero(fg))
        if n == 0:
            return
        share = quality.disagreement_fraction(
            restored.disagreement, fg, norm, self.level
        )
        self.fg[c] += n
        self.dis[c] += int(round(share * n))
        s = self.stride
        oy, ox = (-tile.y0) % s, (-tile.x0) % s
        picked = restored.scale[:, oy::s, ox::s][fg[:, oy::s, ox::s]]
        self.scale[c].append(np.array(picked, dtype=np.float32))
        self._phase_tile(c, tile, restored.mean, fg)

    def _phase_tile(
        self, c: int, tile: Tile, mean: np.ndarray, fg: np.ndarray
    ) -> None:
        """High-pass energy by plane phase on strided columns of one tile."""
        s = self.phase_stride
        oy, ox = (-tile.y0) % s, (-tile.x0) % s
        mask = fg[:, oy::s, ox::s]
        if not mask.any():
            return
        block = self._channel_input(c)[
            :, tile.y0 + oy : tile.y1 : s, tile.x0 + ox : tile.x1 : s
        ]
        for row, values in enumerate(
            (mean[:, oy::s, ox::s], resample_z(block, self.grid))
        ):
            energy, count = phase_energy(values, mask, self.window)
            for col, planes in enumerate((self.at_plane, self.midway)):
                self.energy[c][row, col] += float(energy[planes].sum())
                self.voxels[c][row, col] += float(count[planes].sum())

    def phase(self, c: int) -> tuple[float, float]:
        """Plane-phase modulation of the restoration and of interpolation.

        Mean high-pass energy per foreground voxel on the output planes at the
        input planes over that midway between them (:func:`phase_energy`);
        1 is no modulation.  NaN without foreground in either class.
        """
        means = self.energy[c] / np.maximum(self.voxels[c], 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = means[:, 0] / means[:, 1]
        ok = (self.voxels[c] > 0).all(axis=1) & np.isfinite(ratios)
        return tuple(float(r) if k else math.nan for r, k in zip(ratios, ok))

    def stored(self, c: int, mean: np.ndarray) -> dict:
        """Axial spectral excess of a stored channel on its foreground.

        The reference is the linear interpolation of the input channel on the
        same grid; the input is released afterwards.
        """
        threshold = self.targets[c][0]
        mask = np.empty(mean.shape, dtype=bool)
        for z0 in range(0, mean.shape[0], MASK_SLAB):
            np.greater(
                mean[z0 : z0 + MASK_SLAB], threshold, out=mask[z0 : z0 + MASK_SLAB]
            )
        try:
            reference = quality.Interpolated(
                self._channel_input(c), self.grid.positions()
            )
            excess = quality.axial_excess(
                mean,
                mask,
                self.grid.dz_out,
                self.xy,
                self.grid.dz_in,
                reference=reference,
            )
        except CareIsoError as exc:
            return {
                "excess_median": math.nan,
                "excess_max": math.nan,
                "excess_note": f"axial excess not measured ({exc})",
            }
        finally:
            del mask
            self._input.pop(c, None)
        measured = {
            "excess_median": excess.median,
            "excess_max": excess.maximum,
            "excess_band": list(excess.band),
            "excess_kept_share": 1.0 - excess.excluded_share,
            "excess_interp_median": excess.reference_median,
            "excess_planes": list(excess.planes),
        }
        if not excess.kept.any():
            measured["excess_note"] = (
                "axial excess not measured (linear interpolation exceeds the "
                "lateral spectrum in every bin of the band)"
            )
        return measured

    def fraction(self, c: int) -> float:
        """Share of foreground voxels with a large disagreement (0 without any)."""
        return self.dis[c] / self.fg[c] if self.fg[c] else 0.0

    def median_scale(self, c: int) -> float:
        """Median Laplace scale of the sampled foreground (NaN without any)."""
        parts = self.scale[c]
        values = np.concatenate(parts) if parts else np.empty(0, np.float32)
        return float(np.median(values)) if values.size else math.nan


def phase_classes(grid: ZGrid) -> tuple[np.ndarray, np.ndarray, int]:
    """Output planes at the input planes, midway between them, and the window.

    An output plane is at an input plane when its position (in input planes)
    is within ``PHASE_TOLERANCE`` of an integer, midway when within it of a
    half-integer.  The high-pass window is ``2 round(dz_in / dz_out) + 1``
    planes (one input step on each side); planes closer than half a window to
    either end belong to neither class.
    """
    pos = grid.positions()
    frac = pos - np.floor(pos)
    window = 2 * max(1, int(round(grid.dz_in / grid.dz_out))) + 1
    inner = np.zeros(pos.size, dtype=bool)
    inner[window // 2 : pos.size - window // 2] = True
    at = inner & (np.minimum(frac, 1.0 - frac) <= PHASE_TOLERANCE)
    mid = inner & (np.abs(frac - 0.5) <= PHASE_TOLERANCE)
    return at, mid, window


def phase_energy(
    values: np.ndarray, mask: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray]:
    """Axial high-pass energy and foreground voxels per output plane.

    The high pass is ``v`` minus its moving average over ``window`` planes
    along Z (nearest at the ends); a second difference would vanish between
    the input planes of a linear interpolation and leave it no ratio.

    Parameters
    ----------
    values : np.ndarray
        ``(n_out, y, x)`` (strided) columns of a tile, spanning all of Z.
    mask : np.ndarray
        Their foreground (bool).
    window : int
        Planes of the moving average.

    Returns
    -------
    tuple of np.ndarray
        ``(n_out,)`` sums of the squared high pass over the foreground, and the
        foreground voxel counts.
    """
    v = np.asarray(values, dtype=np.float32)
    hp = v - ndimage.uniform_filter1d(v, window, axis=0, mode="nearest")
    hp *= hp
    hp *= mask
    return hp.sum(axis=(1, 2), dtype=np.float64), mask.sum(axis=(1, 2)).astype(
        np.float64
    )


def fmt(value: float, spec: str) -> str:
    """``value`` formatted by ``spec``; ``n/a`` when it is not a number."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "n/a"
    return "n/a" if math.isnan(v) else format(v, spec)


def held_text(held: Mapping) -> str:
    """Held-out PSNR / SSIM of CARE-iso and interpolation and the gain."""
    gain = held.get("gain_db", math.nan)
    text = (
        f"held-out PSNR {fmt(held.get('psnr_net'), '.2f')} / "
        f"{fmt(held.get('psnr_interp'), '.2f')} dB, SSIM "
        f"{fmt(held.get('ssim_net'), '.3f')} / {fmt(held.get('ssim_interp'), '.3f')} "
        f"(CARE-iso / interpolation), gain {fmt(gain, '+.2f')} dB"
    )
    if not gain > 0:  # also NaN
        text += " -- no gain over interpolation"
    return text


def verdict_line(
    label: str,
    verdict: str,
    why: Sequence[str],
    gain: float,
    excess: float,
    dis: float,
    noise: Mapping | None = None,
) -> str:
    """``<label>: ok (gain ..., excess ..., disagreement ... %)`` or ``check: ...``.

    A recorded noise choice that is off is appended: ``-- noise matching off
    (<reason>)``.
    """
    numbers = (
        f"gain {fmt(gain, '.1f')} dB, excess {fmt(excess, '.2f')}, disagreement "
        f"{fmt(100.0 * dis, '.1f')} %"
    )
    if verdict == "ok":
        line = f"{label}: ok ({numbers})"
    else:
        line = f"{label}: check: {'; '.join(why)} ({numbers})"
    if noise and noise.get("source") == "off":
        line += f" -- noise matching off ({noise.get('reason', '')})"
    return line


def measures(
    label: str,
    held: Mapping,
    own_stack: bool,
    measured: Mapping,
    meter: Meter,
    c: int,
    thresholds: Thresholds,
    clipped: str,
    noise: Mapping | None = None,
) -> tuple[dict, list[str]]:
    """Verdict and every trust measure of a restored channel.

    Parameters
    ----------
    label : str
        ``"ch <k> <stain>"``.
    held : mapping
        ``HeldOut.as_dict()`` of the channel's model.
    own_stack : bool
        The held-out test ran on another stack (a reused model).
    measured : mapping
        What :meth:`Meter.stored` returned for the channel.
    meter : Meter
        The run's accumulated tile measures.
    c : int
        Channel index.
    thresholds : Thresholds
        Verdict limits.
    clipped : str
        The clipped fractions, as text.
    noise : mapping, optional
        The model record's noise choice (:meth:`NoiseChoice.as_dict`); the
        verdict line says when it was off.

    Returns
    -------
    tuple
        The record's ``qc`` dict and the report lines.

    Notes
    -----
    The plane-phase modulation (:meth:`Meter.phase`) and the median Laplace
    scale are reported, not verdict criteria.  The Laplace scale is the
    network's own spread: on NA13 b3Tub it rose only from 0.026 to 0.031
    while the high-frequency power of the output rose 20 x under input noise
    the network had not been trained for -- it is not an error bar.
    """
    gain = float(held.get("gain_db", math.nan))
    excess = float(measured["excess_max"])
    dis = meter.fraction(c)
    scale = meter.median_scale(c)
    phase, phase_interp = meter.phase(c)
    verdict, why = quality.verdict(gain, excess, dis, thresholds)
    qc = {
        "verdict": verdict,
        "reasons": list(why),
        "gain_db": gain,
        "ssim_gain": float(held.get("ssim_gain", math.nan)),
        "gain_from": "own training stack" if own_stack else "this stack",
        "excess_median": float(measured["excess_median"]),
        "excess_max": excess,
        "disagreement_fraction": dis,
        "disagreement_level": thresholds.disagreement_level,
        "foreground_voxels": meter.fg[c],
        "median_scale": scale,
        "phase_ratio": phase,
        "phase_ratio_interp": phase_interp,
        "noise_matching": dict(noise or {}),
    }
    band = ""
    if "excess_band" in measured:
        for key in ("excess_band", "excess_planes"):
            qc[key] = list(measured[key])
        for key in ("excess_kept_share", "excess_interp_median"):
            qc[key] = float(measured[key])
        lo, hi = measured["excess_band"]
        z0, z1 = measured["excess_planes"]
        band = (
            f" over {lo:.3f}-{hi:.3f} um^-1 (bins where interpolation stays <= 1: "
            f"{100.0 * measured['excess_kept_share']:.0f} % of the band; "
            f"interpolation median {fmt(measured['excess_interp_median'], '.2f')}; "
            f"tissue planes {z0}-{z1 - 1})"
        )
    own = " on the model's own training stack" if own_stack else ""
    lines = [
        verdict_line(label, verdict, why, gain, excess, dis, noise),
        f"  {label}: {held_text(held)}{own}; axial excess median "
        f"{fmt(measured['excess_median'], '.2f')}, max {fmt(excess, '.2f')}{band}; "
        f"plane-phase modulation {fmt(phase, '.2f')} (interpolation "
        f"{fmt(phase_interp, '.2f')}; reported, not a verdict criterion); median "
        f"Laplace scale {fmt(scale, '.3g')} (input units; the network's own spread, "
        f"not an error bar: it does not react to input mismatch); {clipped}; "
        f"{noise_text(noise or {})}",
    ]
    if "excess_note" in measured:
        qc["excess_note"] = measured["excess_note"]
        lines.append(f"  {label}: {measured['excess_note']}")
    return qc, lines


# ------------------------------------------------------------ state and model


@dataclass
class Optics:
    """Optics of the acquisition, for the theoretical PSF (spec 2.2).

    Attributes
    ----------
    na : float
        Numerical aperture of the objective.
    immersion_ri, sample_ri : float
        Refractive index of the immersion medium and of the sample.
    pinhole_au : float
        Pinhole diameter in Airy units.
    ex_nm, em_nm : dict
        Excitation and emission wavelength in nm per channel index (int or str
        keys); a channel missing here takes the wavelength its file states.
    """

    na: float = 1.3
    immersion_ri: float = 1.518
    sample_ri: float = 1.45
    pinhole_au: float = 1.0
    ex_nm: dict = field(default_factory=dict)
    em_nm: dict = field(default_factory=dict)

    def inputs(self, c: int, ex_file: float | None, em_file: float | None) -> dict:
        """The inputs of channel ``c``'s theoretical PSF; ``{}`` without wavelengths."""
        waves = [
            _wavelength(t, c, f)
            for t, f in ((self.ex_nm, ex_file), (self.em_nm, em_file))
        ]
        if None in waves:
            return {}
        given = (self.na, self.immersion_ri, self.sample_ri, self.pinhole_au, *waves)
        keys = ("na", "immersion_ri", "sample_ri", "pinhole_au", "ex_nm", "em_nm")
        return {k: float(v) for k, v in zip(keys, given)}


def theoretical(inputs: Mapping) -> BlurEstimate:
    """``blur.estimate_theoretical`` of :meth:`Optics.inputs` (wavelengths in nm)."""
    return estimate_theoretical(
        inputs["na"],
        inputs["immersion_ri"],
        inputs["sample_ri"],
        inputs["ex_nm"] / 1000.0,
        inputs["em_nm"] / 1000.0,
        inputs["pinhole_au"],
    )


def _wavelength(table: dict, c: int, fallback: float | None) -> float | None:
    """Wavelength of channel ``c`` from ``table`` (int or str keys) or the file."""
    value = fallback
    for key in (c, str(c)):
        if key in table:
            value = table[key]
            break
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def file_digest(path: str | os.PathLike) -> str:
    """SHA-256 of a file (identifies a model file in a record)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Model:
    """A channel's network and what it was made for.

    Attributes
    ----------
    net : CareUNet
        On the session's device.
    record : ModelRecord
        The model file's record.
    path : Path
        The model file.
    digest : str
        SHA-256 of the model file.
    sigma_um : float
        The chosen ``sigma_extra`` it was trained for (or accepted for by
        ``check_reuse``).
    geometry : tuple of float
        ``(dz_in, xy)`` in um of the stack it was trained (or accepted) for:
        what ``model.check_reuse`` compares.  The output grid does not enter --
        it is always the XY voxel within 2 %, the spacing the network learns at.
    origin : str
        ``"trained"`` or ``"loaded"`` (reused with ``load_model``).
    settings : TrainSettings or None
        Training settings of a trained model.
    history : list of dict
        Loss per epoch of a trained model.
    seconds : float
        Training time.
    """

    net: CareUNet
    record: ModelRecord
    path: Path
    digest: str
    sigma_um: float
    geometry: tuple[float, float]
    origin: str
    settings: TrainSettings | None = None
    history: list = field(default_factory=list)
    seconds: float = 0.0


def save_trained(
    path: Path,
    result: TrainResult,
    settings: TrainSettings,
    state: ChannelState,
    grid: ZGrid,
    voxel_um: Sequence[float],
    noise: NoiseChoice,
) -> Model:
    """Write a trained network with its record; the :class:`Model` it becomes.

    Parameters
    ----------
    path : Path
        ``models/<name>_ch<k>_<stain>.pt``.
    result : TrainResult
        The training run.
    settings : TrainSettings
        Its settings.
    state : ChannelState
        The channel: index, stain and the chosen ``sigma_extra``.
    grid : ZGrid
        The Z grid it restores to (recorded as ``dz_out_um``).
    voxel_um : sequence of float
        ``(dz, dy, dx)`` of the training stack in um.
    noise : NoiseChoice
        The noise the training matched (recorded, not the requested setting).
    """
    dz, _, dx = voxel_um
    sigma_um = state.sigma_um
    record = ModelRecord(
        xy_um=dx,
        dz_in_um=dz,
        dz_out_um=grid.dz_out,
        sigma_extra_um=sigma_um,
        channel=state.index,
        stain=state.name,
        config=asdict(result.net.cfg),
        created=datetime.now().isoformat(timespec="seconds"),
        epochs=len(result.history),
        best_epoch=result.best_epoch,
        held_out=result.held_out.as_dict(),
        settings=settings.as_dict(),
        noise=noise.as_dict(),
    )
    path = save_model(path, result.net, record)
    model = Model(
        result.net, record, path, file_digest(path), sigma_um, (dz, dx), "trained"
    )
    model.settings, model.history = settings, list(result.history)
    model.seconds = result.seconds
    return model


@dataclass
class ChannelState:
    """One channel of the open stack and the decisions about it.

    Attributes
    ----------
    index : int
        Channel of the source.
    name : str
        Stain name.
    threshold : float
        Otsu threshold of the coarse level (input units).
    centre_um : tuple of float
        ``(y, x)`` centre of the coarse foreground (see :class:`Analysis`).
    norm, noise :
        Normalisation and noise model (``None``: see ``notes``).
    restore : bool
        Restored by CARE-iso, else linearly interpolated.
    notes : list of str
        Why the channel is interpolated only, or noise matching is off.
    blur : dict
        Source name -> ``BlurEstimate``.
    inputs : dict
        Source name -> the inputs of the estimate (optics, bead file).
    chosen : str or None
        The source the model is trained for.
    model : Model or None
        The channel's network.
    """

    index: int
    name: str
    threshold: float
    centre_um: tuple[float, float]
    norm: Normalization | None = None
    noise: NoiseModel | None = None
    restore: bool = False
    notes: list = field(default_factory=list)
    blur: dict = field(default_factory=dict)
    inputs: dict = field(default_factory=dict)
    chosen: str | None = None
    model: Model | None = None

    @classmethod
    def of(cls, source: Source, c: int) -> ChannelState:
        """Channel ``c`` analysed (:func:`analyse`); restored unless empty."""
        a = analyse(source, c)
        name = source.channels[c].name
        restore = a.norm is not None
        return cls(
            c, name, a.threshold, a.centre_um, a.norm, a.noise, restore, list(a.notes)
        )

    @property
    def label(self) -> str:
        return f"ch {self.index} {self.name}"

    @property
    def sigma_um(self) -> float | None:
        """``sigma_extra`` of the chosen blur estimate."""
        return None if self.chosen is None else self.blur[self.chosen].sigma_um

    def stale(self, geometry: tuple[float, float]) -> bool:
        """The model was made for another blur or another ``(dz_in, xy)``."""
        m = self.model
        return m is not None and (
            m.sigma_um != self.sigma_um or tuple(m.geometry) != tuple(geometry)
        )

    def lines(self) -> list[str]:
        """Restore or not, tissue range, noise model, notes."""
        notes = [f"{self.label}: {note}" for note in self.notes]
        if self.norm is None:
            return notes
        state = "restore" if self.restore else "interpolated only (restore off)"
        head = (
            f"{self.label}: {state}; tissue range {self.norm.p_low:g} to "
            f"{self.norm.p_high:g} (p1 / p99.8)"
        )
        if self.noise is not None:
            head += (
                f"; noise var {self.noise.a:.3g} I + {self.noise.b:.3g} (offset "
                "extrapolated to zero intensity)"
            )
        return [head] + notes

    def _floor_text(self, est: BlurEstimate, voxel_um: Sequence[float] | None) -> str:
        """``, Z-floor noise sd ... (Z samples) / ... (XY pixels)`` in input units."""
        if voxel_um is None or self.norm is None:
            return ""
        dz, _, dx = voxel_um
        sd = [
            math.sqrt(v / step) * self.norm.span
            if math.isfinite(v) and v >= 0
            else math.nan
            for v, step in ((est.noise_floor_z, dz), (est.noise_floor_xy, dx))
        ]
        return (
            f", Z-floor noise sd {fmt(sd[0], '.3g')} (Z samples) / "
            f"{fmt(sd[1], '.3g')} (XY pixels)"
        )

    def blur_lines(
        self, deconvolved: bool, voxel_um: Sequence[float] | None = None
    ) -> list[str]:
        """One line per blur estimate with its inputs and every warning.

        With ``voxel_um`` the data line also gives the Z-floor noise (input
        units) of the Z samples and of the XY pixels.
        """
        if not self.blur:
            return [f"{self.label}: no blur estimate yet"] if self.restore else []
        lines = []
        for name in (n for n in BLUR_SOURCES if n in self.blur):
            est, given = self.blur[name], self.inputs.get(name, {})
            text = f"{self.label}: {name:<11} sigma_extra {est.sigma_um:.3f} um"
            if name == "data":
                text += (
                    f", band {fmt(est.band[0], '.3f')}-{fmt(est.band[1], '.3f')} "
                    f"um^-1 ({est.n_bins} bins), residual {fmt(est.residual, '.3f')}, "
                    f"isotropy {fmt(est.isotropy, '.2f')}"
                )
                text += self._floor_text(est, voxel_um)
            elif name == "theoretical":
                text += (
                    f" (NA {fmt(given.get('na'), 'g')}, immersion "
                    f"{fmt(given.get('immersion_ri'), 'g')}, sample "
                    f"{fmt(given.get('sample_ri'), 'g')}, ex "
                    f"{fmt(given.get('ex_nm'), 'g')} / em "
                    f"{fmt(given.get('em_nm'), 'g')} nm, pinhole "
                    f"{fmt(given.get('pinhole_au'), 'g')} AU)"
                )
                if deconvolved:
                    text += DECONVOLVED_NOTE
            else:
                text += f" (bead {Path(str(given.get('path', '?'))).name})"
            if self.chosen == name:
                text += " (chosen)"
            lines.append(text + "".join(f"; warning: {w}" for w in est.warnings))
        return lines
