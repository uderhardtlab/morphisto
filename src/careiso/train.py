"""Training of one channel's network and the held-out test.

The XY planes of a channel are split into a contiguous held-out band (default
45-55 % of the depth) and the training planes around it.  Training pairs are
made fresh every step: random patches of the training planes, rotated and
flipped in-plane, degraded along their first axis by the forward model of
``careiso.degrade`` (input) and left untouched (target).  Validation patches
come from the held-out planes and are degraded once; their loss keeps the best
weights, lowers the learning rate on a plateau and stops early.  The held-out
test then degrades every held-out plane along y and along x and compares the
network with linear interpolation (the degraded input itself) against the
untouched planes.

Randomness: every stream (initial weights, training patches, training phases
and noise, validation patches, validation phases and noise, held-out test)
has its own seed derived from ``TrainSettings.seed`` by ``np.random.SeedSequence``;
the global random state of torch and numpy is neither used nor changed.  Phases
and noise come from CPU generators, so they do not depend on the device.  On
CUDA the network runs under bf16 autocast with deterministic cuDNN algorithms;
the forward model always runs outside autocast in float32.

Frames: pixels of a plane; ``planes`` are ``(n_z, Y, X)`` normalised
intensities (``noise.Normalization``).
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import operator
import time
from dataclasses import asdict, dataclass
from typing import Callable, Iterator

import numpy as np
import torch
from skimage.metrics import structural_similarity

from careiso import CareIsoError
from careiso.degrade import Degradation, degrade, reflect_pad
from careiso.model import (
    CareUNet,
    NetConfig,
    halo,
    laplace_nll,
    predict_planes,
    resolve_device,
)

# a patch is kept when this quantile of its pixels reaches the patch threshold
PATCH_QUANTILE = 0.99

# crops drawn per delivered patch, averaged over the life of a sampler, before
# the patch threshold is declared out of reach
MAX_DRAWS = 50

# crop starts are grouped into cells of this many pixels per side; a cell is a
# candidate when the union of its crops holds enough pixels over the threshold
CANDIDATE_STEP = 16

# smallest drop of the validation loss that ReduceLROnPlateau counts as progress,
# absolute (the Keras / CSBDeep default): the Laplace NLL turns negative, where
# torch's default relative threshold would count slightly worse epochs as better
LR_MIN_DELTA = 1e-4

# band edges are rounded to this many decimals before floor / ceil, so that
# 0.55 x 100 counts as 55 and not as 55.000000000000007
_BAND_DECIMALS = 9

# independent random streams derived from the seed of a run
_STREAM_INIT = 0
_STREAM_TRAIN_PATCHES = 1
_STREAM_TRAIN_NOISE = 2
_STREAM_VAL_PATCHES = 3
_STREAM_VAL_NOISE = 4
_STREAM_TEST = 5


class TrainError(CareIsoError):
    """Training cannot run with these planes or settings, or it diverged."""


def _band(band: tuple[float, float]) -> tuple[float, float]:
    """``band`` as two floats with ``0 <= b0 < b1 <= 1``."""
    try:
        b0, b1 = (float(v) for v in band)
    except (TypeError, ValueError):
        raise TrainError(f"held-out band must be two numbers, got {band!r}") from None
    if not (0.0 <= b0 < b1 <= 1.0):
        raise TrainError(f"held-out band must satisfy 0 <= b0 < b1 <= 1 ({b0}, {b1})")
    return b0, b1


def _stream_seed(seed: int, stream: int) -> int:
    """Seed of one independent random stream of a run."""
    return int(np.random.SeedSequence([seed, stream]).generate_state(1)[0])


def _cpu_generator(seed: int, stream: int) -> torch.Generator:
    """A CPU ``torch.Generator`` seeded for one stream of a run."""
    return torch.Generator().manual_seed(_stream_seed(seed, stream))


@contextlib.contextmanager
def _forward_model(device: torch.device) -> Iterator[None]:
    """No gradients and no autocast: the forward model stays float32."""
    with torch.no_grad(), torch.autocast(device.type, enabled=False):
        yield


@contextlib.contextmanager
def _deterministic(device: torch.device) -> Iterator[None]:
    """Deterministic cuDNN algorithms on CUDA (no benchmark); restored after."""
    if device.type != "cuda":
        yield
        return
    cudnn = torch.backends.cudnn
    saved = (cudnn.deterministic, cudnn.benchmark)
    cudnn.deterministic, cudnn.benchmark = True, False
    try:
        yield
    finally:
        cudnn.deterministic, cudnn.benchmark = saved


@dataclass(frozen=True)
class TrainSettings:
    """Settings of one training run.

    Parameters
    ----------
    patch : int
        Side of the square network input in pixels; a multiple of the
        network's size multiple.
    batch : int
        Patches per step.
    steps_per_epoch : int
        Optimiser steps per epoch.
    max_epochs : int
        Upper limit of epochs.
    patience : int
        Epochs without a lower validation loss before training stops.
    lr : float
        Initial learning rate of Adam.
    lr_factor : float
        Factor of ReduceLROnPlateau, in ``(0, 1)``.
    lr_patience : int
        Epochs without improvement before the learning rate drops.
    patch_threshold : float
        A patch is used when its 99th percentile (normalised) reaches this.
    held_out : tuple of float
        Fractions of the depth that bound the held-out band.
    noise_matching : bool
        Add the noise the blur removed (``Degradation.noise``); off trains
        without it.
    val_patches : int
        Validation patches drawn from the held-out planes.
    seed : int
        Seed of every random stream of the run, ``>= 0``.
    """

    patch: int = 128
    batch: int = 16
    steps_per_epoch: int = 200
    max_epochs: int = 100
    patience: int = 10
    lr: float = 4e-4
    lr_factor: float = 0.5
    lr_patience: int = 5
    patch_threshold: float = 0.2
    held_out: tuple[float, float] = (0.45, 0.55)
    noise_matching: bool = True
    val_patches: int = 256
    seed: int = 0

    def __post_init__(self) -> None:
        minimum = {
            "patch": 1,
            "batch": 1,
            "steps_per_epoch": 1,
            "max_epochs": 1,
            "patience": 1,
            "lr_patience": 0,
            "val_patches": 1,
            "seed": 0,
        }
        for name, low in minimum.items():
            value = getattr(self, name)
            try:
                value = operator.index(value)
            except TypeError:
                raise TrainError(f"{name} must be an integer ({value!r})") from None
            if value < low:
                raise TrainError(f"{name} must be >= {low} ({value})")
            object.__setattr__(self, name, value)
        for name in ("lr", "lr_factor", "patch_threshold"):
            object.__setattr__(self, name, float(getattr(self, name)))
        object.__setattr__(self, "noise_matching", bool(self.noise_matching))
        object.__setattr__(self, "held_out", _band(self.held_out))
        if not (math.isfinite(self.lr) and self.lr > 0.0):
            raise TrainError(f"lr must be positive and finite ({self.lr})")
        if not 0.0 < self.lr_factor < 1.0:
            raise TrainError(f"lr_factor must lie in (0, 1) ({self.lr_factor})")
        if not math.isfinite(self.patch_threshold):
            raise TrainError(f"patch_threshold must be finite ({self.patch_threshold})")

    def as_dict(self) -> dict:
        """Plain values (``held_out`` as a list); ``TrainSettings(**d)`` rebuilds."""
        d = asdict(self)
        d["held_out"] = list(self.held_out)
        return d


def split_planes(n_z: int, band: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the training planes and of the contiguous held-out band.

    The band is ``[floor(b0 n), max(floor(b0 n) + 1, ceil(b1 n)))`` (the products
    rounded to 9 decimals first); the training planes are all others.

    Parameters
    ----------
    n_z : int
        Planes of the stack.
    band : tuple of float
        ``(b0, b1)``, fractions of the depth, ``0 <= b0 < b1 <= 1``.

    Returns
    -------
    tuple of np.ndarray
        ``(train, held_out)``, int64, ascending, disjoint, together ``0 .. n_z-1``.

    Raises
    ------
    TrainError
        Invalid band, or no plane left for training.
    """
    b0, b1 = _band(band)
    n = operator.index(n_z)
    if n < 1:
        raise TrainError(f"need at least one plane ({n})")
    lo = math.floor(round(b0 * n, _BAND_DECIMALS))
    hi = max(lo + 1, math.ceil(round(b1 * n, _BAND_DECIMALS)))
    held = np.arange(lo, hi, dtype=np.int64)
    train = np.concatenate([np.arange(0, lo), np.arange(hi, n)]).astype(np.int64)
    if train.size == 0:
        raise TrainError(
            f"{n} planes: the held-out band {b0:g}-{b1:g} (planes {lo}..{hi - 1}) "
            "leaves none for training"
        )
    return train, held


class PatchSampler:
    """Random, augmented patches of a stack of planes.

    A patch is a square crop of side ``max(length, width)`` at a random
    position of a random plane, turned by a random multiple of 90 degrees and
    flipped or not (the eight symmetries of the square, equally likely), of
    which the centre ``length x width`` is kept when its 99th percentile reaches
    ``threshold``; otherwise it is drawn again.  A sampler draws at most 50 crops
    per patch it delivers, counted over its whole life (so a stack where 1 crop
    in 10 passes never fails by bad luck, while one where fewer than 1 in 50 pass
    is refused within its first batch).

    Crops are drawn only where one can pass (:attr:`candidates`, computed once):
    crop starts are grouped into cells of ``CANDIDATE_STEP`` pixels, and a cell
    is a candidate when the union of its crops holds at least the number of
    pixels over the threshold that a 99th percentile at the threshold needs.  A
    crop draws a candidate cell and a start inside it, all uniformly, so the
    crops that pass are uniform over every position that passes, as without the
    cells; planes without a candidate are never read.  The exact check of every
    crop stays.

    Parameters
    ----------
    planes : np.ndarray
        ``(n, Y, X)``; kept as float32 (copied only when it is not).
    length, width : int
        Patch size; ``length`` runs along dim 1 of the batch.
    threshold : float
        Smallest accepted 99th percentile.
    seed : int
        Seed of the sampler's own ``numpy`` generator.

    Raises
    ------
    TrainError
        Not a non-empty ``(n, Y, X)`` stack, or planes smaller than the crop.
    """

    def __init__(
        self, planes: np.ndarray, length: int, width: int, threshold: float, seed: int
    ) -> None:
        arr = np.asarray(planes, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[0] == 0:
            raise TrainError(
                f"planes must be a non-empty (n, Y, X) stack, got {arr.shape}"
            )
        if length < 1 or width < 1:
            raise TrainError(f"patch size must be >= 1 ({length} x {width})")
        side = max(length, width)
        _, ny, nx = arr.shape
        if ny < side or nx < side:
            raise TrainError(
                f"planes of {ny} x {nx} px are smaller than the {side} x {side} px "
                f"crop of a {length} x {width} px patch"
            )
        if not math.isfinite(threshold):
            raise TrainError(f"patch threshold must be finite ({threshold})")
        self.planes = arr
        self.length = int(length)
        self.width = int(width)
        self.threshold = float(threshold)
        self.side = side
        self._rng = np.random.default_rng(seed)
        self._draws = 0  # crops drawn over the life of the sampler
        self._kept = 0  # patches delivered in completed batches
        self.candidates = self._candidate_cells()

    def _candidate_cells(self) -> np.ndarray:
        """``(n, 3)`` int64 (plane, cell row, cell column) where a crop can pass.

        The 99th percentile of the ``length x width`` kept window (``np.quantile``,
        linear) reaches the threshold only when at least ``n - floor(0.99 (n -
        1)) - 1`` of its ``n`` pixels do; the kept window lies inside the square
        crop, and the crops of a cell inside the union of their squares (side
        ``side + CANDIDATE_STEP - 1``), counted with an integral image.
        """
        n, ny, nx = self.planes.shape
        s, g = self.side, CANDIDATE_STEP
        pixels = self.length * self.width
        need = max(1, pixels - math.floor(PATCH_QUANTILE * (pixels - 1)) - 1)
        lo_y = np.arange(0, ny - s + 1, g)
        lo_x = np.arange(0, nx - s + 1, g)
        hi_y = np.minimum(lo_y + s + g - 1, ny)
        hi_x = np.minimum(lo_x + s + g - 1, nx)
        found = []
        for p in range(n):
            hit = self.planes[p] >= self.threshold
            if not hit.any():
                continue
            table = np.zeros((ny + 1, nx + 1), np.int64)
            np.cumsum(np.cumsum(hit, axis=0, dtype=np.int64), axis=1, out=table[1:, 1:])
            counts = (
                table[np.ix_(hi_y, hi_x)]
                - table[np.ix_(lo_y, hi_x)]
                - table[np.ix_(hi_y, lo_x)]
                + table[np.ix_(lo_y, lo_x)]
            )
            cy, cx = np.nonzero(counts >= need)
            found.append(np.stack([np.full(cy.size, p), cy, cx], axis=1))
        if not found:
            return np.empty((0, 3), np.int64)
        return np.concatenate(found).astype(np.int64)

    def _positions(self, m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``m`` crop starts (plane, y0, x0) uniform over the candidate cells.

        A start drawn past the last valid one (cells at the far edges are
        shorter) is drawn again, which keeps every valid start equally likely.
        """
        _, ny, nx = self.planes.shape
        s, g, rng = self.side, CANDIDATE_STEP, self._rng
        planes, ys, xs = [], [], []
        got = 0
        while got < m:
            cell = self.candidates[rng.integers(0, len(self.candidates), size=m)]
            y0 = cell[:, 1] * g + rng.integers(0, g, size=m)
            x0 = cell[:, 2] * g + rng.integers(0, g, size=m)
            ok = (y0 <= ny - s) & (x0 <= nx - s)
            planes.append(cell[ok, 0])
            ys.append(y0[ok])
            xs.append(x0[ok])
            got += int(ok.sum())
        return tuple(np.concatenate(v)[:m] for v in (planes, ys, xs))

    def _crops(self, m: int) -> np.ndarray:
        """``m`` augmented candidate patches ``(m, length, width)``."""
        s, rng = self.side, self._rng
        plane, y0, x0 = self._positions(m)
        turns = rng.integers(0, 4, size=m)
        flips = rng.integers(0, 2, size=m)
        a = (s - self.length) // 2
        c = (s - self.width) // 2
        out = np.empty((m, self.length, self.width), dtype=np.float32)
        for j in range(m):
            sq = self.planes[plane[j], y0[j] : y0[j] + s, x0[j] : x0[j] + s]
            sq = np.rot90(sq, int(turns[j]))
            if flips[j]:
                sq = sq[:, ::-1]
            out[j] = sq[a : a + self.length, c : c + self.width]
        return out

    def batch(self, n: int) -> torch.Tensor:
        """``n`` patches that reach the threshold.

        Parameters
        ----------
        n : int
            Patches, ``>= 1``.

        Returns
        -------
        torch.Tensor
            float32 ``(n, length, width)`` on the CPU.

        Raises
        ------
        TrainError
            ``"no patch reaches the patch threshold 0.20 ..."`` when the sampler
            would need more than 50 crops per delivered patch.
        """
        if n < 1:
            raise TrainError(f"need at least one patch ({n})")
        if len(self.candidates) == 0:
            raise TrainError(
                f"no patch reaches the patch threshold {self.threshold:.2f}: no "
                f"{self.length} x {self.width} px window of the "
                f"{self.planes.shape[0]} planes holds 1 % of its pixels at or above "
                f"{self.threshold:.2f} -- lower the patch threshold or check the "
                "normalisation"
            )
        out = np.empty((n, self.length, self.width), dtype=np.float32)
        budget = MAX_DRAWS * (self._kept + n)
        filled = passed = drawn = 0
        while filled < n:
            m = min(n - filled, budget - self._draws)
            if m <= 0:
                raise TrainError(
                    f"no patch reaches the patch threshold {self.threshold:.2f} often "
                    f"enough: {passed} of {drawn} random crops had a 99th percentile "
                    f">= {self.threshold:.2f} (at most {MAX_DRAWS} draws per patch) -- "
                    "lower the patch threshold or check the normalisation"
                )
            crops = self._crops(m)
            self._draws += m
            drawn += m
            q = np.quantile(crops.reshape(m, -1), PATCH_QUANTILE, axis=1)
            good = crops[q >= self.threshold]
            passed += len(good)
            take = min(len(good), n - filled)
            out[filled : filled + take] = good[:take]
            filled += take
        self._kept += n
        return torch.from_numpy(out)


@dataclass(frozen=True)
class HeldOut:
    """Result of the held-out test (normalised units, data range 1).

    Parameters
    ----------
    psnr_net, psnr_interp : float
        PSNR ``10 log10(1 / MSE)`` of the network and of linear interpolation,
        the MSE pooled over all pixels of both orientations.
    ssim_net, ssim_interp : float
        SSIM averaged over planes and orientations.
    n_planes : int
        Held-out planes (each tested along y and along x).
    """

    psnr_net: float
    psnr_interp: float
    ssim_net: float
    ssim_interp: float
    n_planes: int

    def __post_init__(self) -> None:
        for name in ("psnr_net", "psnr_interp", "ssim_net", "ssim_interp"):
            object.__setattr__(self, name, float(getattr(self, name)))
        object.__setattr__(self, "n_planes", int(self.n_planes))

    @property
    def gain_db(self) -> float:
        """PSNR of the network minus that of interpolation, in dB."""
        return self.psnr_net - self.psnr_interp

    @property
    def ssim_gain(self) -> float:
        """SSIM of the network minus that of interpolation."""
        return self.ssim_net - self.ssim_interp

    def as_dict(self) -> dict:
        """The fields plus ``gain_db`` and ``ssim_gain``, all plain Python."""
        d = asdict(self)
        d["gain_db"] = self.gain_db
        d["ssim_gain"] = self.ssim_gain
        return d


@dataclass
class TrainResult:
    """Outcome of ``train_channel``.

    Parameters
    ----------
    net : CareUNet
        The best weights (lowest validation loss), in eval mode, on the device.
    history : list of dict
        One row per epoch: ``epoch`` (int, from 1), ``train_loss`` (mean over
        the epoch's steps), ``val_loss`` (after the epoch), ``lr`` (used in the
        epoch); plain Python numbers.
    best_epoch : int
        Epoch of the kept weights.
    held_out : HeldOut
        Held-out test of the kept weights.
    seconds : float
        Wall time of the whole call (training and held-out test).
    """

    net: CareUNet
    history: list
    best_epoch: int
    held_out: HeldOut
    seconds: float


def _psnr(sq_error: float, count: int) -> float:
    """``10 log10(1 / MSE)``; infinite for a zero error."""
    mse = sq_error / count
    return 10.0 * math.log10(1.0 / mse) if mse > 0.0 else math.inf


def held_out_test(
    net: CareUNet,
    val_planes: np.ndarray,
    deg: Degradation,
    device: torch.device,
    seed: int = 0,
) -> HeldOut:
    """Network against linear interpolation on degraded held-out planes.

    Every plane is reflect-padded by ``deg.margin`` along the degraded axis and
    degraded by ``degrade`` (phases and noise from a generator seeded by
    ``seed``) once along y and, transposed, once along x.  The interpolation
    result is the degraded plane itself; the network restores it with
    ``predict_planes`` (halo of the network).  Both are scored against the
    untouched plane: PSNR on the MSE pooled over all pixels of both
    orientations, SSIM (``data_range=1``) averaged over planes and orientations.

    Parameters
    ----------
    net : CareUNet
        On ``device``; set to eval mode.
    val_planes : np.ndarray
        ``(n, Y, X)`` normalised held-out planes.
    deg : Degradation
        The forward model the network was trained with.
    device : torch.device
        Where the degradation and the network run.
    seed : int
        Seed of the phases and the noise.

    Returns
    -------
    HeldOut
    """
    arr = np.asarray(val_planes, dtype=np.float32)
    if arr.ndim != 3 or 0 in arr.shape:
        raise TrainError(
            f"held-out planes must be (n, Y, X) and non-empty, got {arr.shape}"
        )
    net.eval()
    generator = _cpu_generator(seed, _STREAM_TEST)
    pad = halo(net.cfg)
    sq_net = sq_interp = 0.0
    ssim_net, ssim_interp = [], []
    count = 0
    for oriented in (arr, arr.transpose(0, 2, 1)):  # degraded along y, then x
        truth = np.ascontiguousarray(oriented)
        x = torch.from_numpy(truth).to(device)
        with _forward_model(device):
            low = degrade(reflect_pad(x, deg.margin, 1), deg, generator, truth.shape[1])
        interp = low.cpu().numpy()
        mu, _ = predict_planes(net, interp, device, pad=pad)
        sq_net += float(np.sum((mu.astype(np.float64) - truth) ** 2))
        sq_interp += float(np.sum((interp.astype(np.float64) - truth) ** 2))
        count += truth.size
        for t, r, i in zip(truth, mu, interp):
            ssim_net.append(structural_similarity(t, r, data_range=1.0))
            ssim_interp.append(structural_similarity(t, i, data_range=1.0))
    return HeldOut(
        psnr_net=_psnr(sq_net, count),
        psnr_interp=_psnr(sq_interp, count),
        ssim_net=float(np.mean(ssim_net)),
        ssim_interp=float(np.mean(ssim_interp)),
        n_planes=arr.shape[0],
    )


def _validation_loss(
    net: CareUNet, xs: torch.Tensor, ys: torch.Tensor, batch: int, amp: bool
) -> float:
    """Mean Laplace NLL of the network over the validation patches."""
    net.eval()
    total = torch.zeros((), dtype=torch.float64, device=xs.device)
    with torch.no_grad():
        for i in range(0, xs.shape[0], batch):
            x, y = xs[i : i + batch].unsqueeze(1), ys[i : i + batch].unsqueeze(1)
            with torch.autocast(xs.device.type, dtype=torch.bfloat16, enabled=amp):
                mu, b = net(x)
                loss = laplace_nll(mu, b, y)
            total += loss.double() * x.shape[0]
    return float(total) / xs.shape[0]


def _band_sampler(
    planes: np.ndarray, length: int, width: int, threshold: float, seed: int, what: str
) -> PatchSampler:
    """``PatchSampler`` whose refusals name the planes they were about."""
    try:
        return PatchSampler(planes, length, width, threshold, seed)
    except TrainError as exc:
        raise TrainError(f"{what}: {exc}") from None


def _patches(sampler: PatchSampler, n: int, what: str) -> torch.Tensor:
    """``sampler.batch(n)`` whose refusal names the planes it was about."""
    try:
        return sampler.batch(n)
    except TrainError as exc:
        raise TrainError(f"{what}: {exc}") from None


def train_channel(
    planes: np.ndarray,
    deg: Degradation,
    settings: TrainSettings = TrainSettings(),
    cfg: NetConfig = NetConfig(),
    device: torch.device | None = None,
    progress: Callable[[int, int, float, float], None] | None = None,
) -> TrainResult:
    """Train the network of one channel and run the held-out test.

    Each step draws ``batch`` patches of ``patch + 2 margin`` x ``patch`` pixels
    from the training planes, degrades them along dim 1 on the device (fresh
    phases and noise) and fits the Laplace NLL of the network on the degraded
    centre ``patch x patch`` against the untouched one (Adam).  After each epoch
    the loss of ``val_patches`` fixed validation patches of the held-out planes
    decides: the lowest keeps its weights, ReduceLROnPlateau lowers the rate,
    and ``patience`` epochs without a new lowest stop the run.

    Parameters
    ----------
    planes : np.ndarray
        ``(n_z, Y, X)`` normalised float32 XY planes of the channel.
    deg : Degradation
        Forward model; its noise is used only when ``settings.noise_matching``.
    settings : TrainSettings
        Run settings.
    cfg : NetConfig
        Network architecture.
    device : torch.device, optional
        Default ``resolve_device("auto")``.
    progress : callable, optional
        Called after every epoch as ``progress(epoch, max_epochs, train_loss,
        val_loss)``.

    Returns
    -------
    TrainResult

    Raises
    ------
    TrainError
        Too few planes, planes smaller than a patch crop, a patch size the
        network cannot take, no patch over the threshold, or a loss that is not
        finite.
    """
    start = time.perf_counter()
    arr = np.asarray(planes, dtype=np.float32)
    if arr.ndim != 3 or 0 in arr.shape:
        raise TrainError(f"planes must be (n_z, Y, X) and non-empty, got {arr.shape}")
    if settings.patch % cfg.multiple:
        raise TrainError(
            f"patch {settings.patch} must be a multiple of {cfg.multiple} "
            f"(network depth {cfg.depth})"
        )
    device = resolve_device("auto") if device is None else device
    amp = device.type == "cuda"
    used = deg if settings.noise_matching else dataclasses.replace(deg, noise=None)
    margin, side = used.margin, settings.patch
    length = side + 2 * margin
    train_idx, val_idx = split_planes(arr.shape[0], settings.held_out)
    band = f"held-out planes {val_idx[0]}..{val_idx[-1]}"
    seed = settings.seed
    threshold = settings.patch_threshold
    sampler = _band_sampler(
        arr[train_idx],
        length,
        side,
        threshold,
        _stream_seed(seed, _STREAM_TRAIN_PATCHES),
        "training planes",
    )
    val_planes = arr[val_idx]
    val_sampler = _band_sampler(
        val_planes,
        length,
        side,
        threshold,
        _stream_seed(seed, _STREAM_VAL_PATCHES),
        band,
    )
    val_noise = _cpu_generator(seed, _STREAM_VAL_NOISE)
    patches = _patches(val_sampler, settings.val_patches, band).to(device)
    with _forward_model(device):
        val_x = degrade(patches, used, val_noise, side)
    val_y = patches[:, margin : margin + side].contiguous()
    del patches

    # initial weights from the run's seed; only the global CPU generator draws
    # them, so only it is seeded (torch.manual_seed would also reseed every CUDA
    # generator) and the fork restores it afterwards
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(_stream_seed(seed, _STREAM_INIT))
        net = CareUNet(cfg)
    net.to(device)
    optimiser = torch.optim.Adam(net.parameters(), lr=settings.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser,
        mode="min",
        factor=settings.lr_factor,
        patience=settings.lr_patience,
        threshold=LR_MIN_DELTA,
        threshold_mode="abs",
    )
    noise = _cpu_generator(seed, _STREAM_TRAIN_NOISE)
    history: list = []
    best_loss, best_epoch, best_state = math.inf, 0, None
    with _deterministic(device):
        for epoch in range(1, settings.max_epochs + 1):
            lr = float(optimiser.param_groups[0]["lr"])
            net.train()
            total = torch.zeros((), dtype=torch.float64, device=device)
            for _ in range(settings.steps_per_epoch):
                batch = _patches(sampler, settings.batch, "training planes").to(device)
                with _forward_model(device):
                    x = degrade(batch, used, noise, side)
                y = batch[:, margin : margin + side]
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    mu, b = net(x.unsqueeze(1))
                    loss = laplace_nll(mu, b, y.unsqueeze(1))
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                optimiser.step()
                total += loss.detach().double()
            train_loss = float(total) / settings.steps_per_epoch
            val_loss = _validation_loss(net, val_x, val_y, settings.batch, amp)
            if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
                raise TrainError(
                    f"training diverged in epoch {epoch} (training loss {train_loss}, "
                    f"validation loss {val_loss}) -- lower the learning rate"
                )
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "lr": lr,
                }
            )
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                best_state = {
                    k: v.detach().clone() for k, v in net.state_dict().items()
                }
            scheduler.step(val_loss)
            if progress is not None:
                progress(epoch, settings.max_epochs, train_loss, val_loss)
            if epoch - best_epoch >= settings.patience:
                break
        net.load_state_dict(best_state)
        net.eval()
        held = held_out_test(net, val_planes, used, device, seed=seed)
    return TrainResult(
        net=net,
        history=history,
        best_epoch=best_epoch,
        held_out=held,
        seconds=time.perf_counter() - start,
    )
