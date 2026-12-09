"""2D restoration network of the isotropic reconstruction and its model files.

A residual U-Net (CSBDeep layout: ``depth`` pooling levels, ``convs`` convolutions
per level, nearest upsampling, concatenated skips) maps a degraded plane
``(1, H, W)`` to the parameters of a Laplace distribution per pixel: the mean
is the input plus a learned residual, the scale a softplus.  The network works
on normalised intensities (``noise.Normalization``) and has no notion of the
voxel size; the model record carries the geometry it was trained for and
``check_reuse`` refuses a stack that differs too much.

Numerics: on CUDA the network runs under bf16 autocast, but the residual add and
the scale are formed in float32 and every array returned by ``predict_planes``
is float32.  Frames: pixels of a plane; ``predict_planes`` takes ``(B, H, W)``.
"""

from __future__ import annotations

import functools
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from careiso import CareIsoError
from careiso.degrade import reflect_pad

# floor of the Laplace scale: keeps the NLL finite where the head says b = 0
B_FLOOR = 1e-3

# file layout of the model checkpoint (independent of the .careiso.json record)
MODEL_FORMAT = 1

# the share of the free VRAM one batch of planes may take
VRAM_SHARE = 0.45

# planes per batch on the CPU, where no memory query exists
CPU_PLANE_BATCH = 8

# Device bytes per pixel of one plane in flight in ``predict_planes``.  Measured
# once on the RTX 4090 (torch 2.5.0 + CUDA 12.1) for the default NetConfig, bf16
# autocast, no_grad: one 1024 x 1024 plane through predict_planes (pad 0, batch
# 1) peaked at 1085889024 B of ``torch.cuda.max_memory_allocated`` (weights,
# float32 input and outputs included) = 1035.6 B/px; x 1.25 = 1294.5, rounded
# up.  The peak is linear in the pixel count: 1029.9 to 1043.2 B/px for 256^2 x 8,
# 512^2 x 4, 1024^2 x 2 and 2048^2 x 1.
BYTES_PER_PX = 1295

# n_first of the network BYTES_PER_PX was measured for; the peak is dominated
# by the full-resolution levels, whose width is n_first, so it scales with it
_REF_N_FIRST = 32

# tolerances of check_reuse (relative to the model's training value)
XY_TOLERANCE = 0.02
Z_TOLERANCE = 0.02
SIGMA_TOLERANCE = 0.15


class DeviceError(CareIsoError):
    """The requested compute device is unknown or not available."""


class ReuseError(CareIsoError):
    """A trained model does not fit the geometry or blur of a stack."""


class ModelError(CareIsoError):
    """A network argument or a model file is not usable."""


@dataclass(frozen=True)
class NetConfig:
    """Shape of the U-Net.

    Parameters
    ----------
    depth : int
        Pooling levels; H and W must be multiples of ``2 ** depth``.
    n_first : int
        Filters of the first level (doubled per level).
    kernel : int
        Odd side of every convolution kernel.
    convs : int
        Convolutions per level.
    """

    depth: int = 2
    n_first: int = 32
    kernel: int = 5
    convs: int = 2

    def __post_init__(self) -> None:
        if self.depth < 1 or self.n_first < 1 or self.convs < 1:
            raise ModelError(
                f"depth, n_first and convs must be >= 1 "
                f"(depth {self.depth}, n_first {self.n_first}, convs {self.convs})"
            )
        if self.kernel < 1 or self.kernel % 2 == 0:
            raise ModelError(f"kernel must be odd and >= 1 ({self.kernel})")

    @property
    def multiple(self) -> int:
        """Size multiple the plane sides must have (``2 ** depth``)."""
        return 2**self.depth


def _conv_block(c_in: int, c_out: int, kernel: int, convs: int) -> nn.Sequential:
    """``convs`` times ``Conv2d(same padding) + ReLU``."""
    layers: list = []
    for i in range(convs):
        layers.append(
            nn.Conv2d(c_in if i == 0 else c_out, c_out, kernel, padding=kernel // 2)
        )
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class CareUNet(nn.Module):
    """Residual U-Net with a Laplace head.

    ``forward`` maps ``(B, 1, H, W)`` to ``(mu, b)``, both float32 and of the
    same shape; ``mu = x + head_mu`` and ``b = softplus(head_b) + 1e-3``.

    Parameters
    ----------
    cfg : NetConfig
        Architecture; kept as ``self.cfg``.
    """

    def __init__(self, cfg: NetConfig = NetConfig()) -> None:
        super().__init__()
        self.cfg = cfg
        n, depth = cfg.n_first, cfg.depth
        self.down = nn.ModuleList()
        c_in = 1
        for level in range(depth):
            self.down.append(_conv_block(c_in, n * 2**level, cfg.kernel, cfg.convs))
            c_in = n * 2**level
        self.pool = nn.MaxPool2d(2)
        self.bottom = _conv_block(c_in, n * 2**depth, cfg.kernel, cfg.convs)
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.up = nn.ModuleList()
        c_below = n * 2**depth
        for level in reversed(range(depth)):
            width = n * 2**level
            self.up.append(_conv_block(c_below + width, width, cfg.kernel, cfg.convs))
            c_below = width
        self.head = nn.Conv2d(n, 2, 1)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def _trunk(self, x: torch.Tensor) -> torch.Tensor:
        """Raw head output ``(B, 2, H, W)``: residual and unconstrained scale."""
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottom(x)
        for block, skip in zip(self.up, reversed(skips)):
            x = block(torch.cat([self.upsample(x), skip], dim=1))
        return self.head(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict mean and Laplace scale of every pixel.

        Parameters
        ----------
        x : torch.Tensor
            ``(B, 1, H, W)``, H and W multiples of ``cfg.multiple``.

        Returns
        -------
        tuple of torch.Tensor
            ``mu`` and ``b``, float32, ``(B, 1, H, W)``.  The residual add and
            the softplus are float32 also under bf16 autocast.
        """
        m = self.cfg.multiple
        if x.ndim != 4 or x.shape[1] != 1:
            raise ModelError(f"input must be (B, 1, H, W), got {tuple(x.shape)}")
        if x.shape[2] % m or x.shape[3] % m:
            raise ModelError(
                f"H and W must be a multiple of {m}, got {x.shape[2]} x {x.shape[3]}"
            )
        out = self._trunk(x)
        mu = x.float() + out[:, :1].float()
        b = F.softplus(out[:, 1:].float()) + B_FLOOR
        return mu, b


def laplace_nll(mu: torch.Tensor, b: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean negative log-likelihood of ``y`` under Laplace(``mu``, ``b``).

    Per pixel ``|y - mu| / b + log b`` (the constant ``log 2`` is dropped).

    Parameters
    ----------
    mu, b, y : torch.Tensor
        Same shape; ``b > 0``.

    Returns
    -------
    torch.Tensor
        Scalar.
    """
    return ((y - mu).abs() / b + torch.log(b)).mean()


@functools.lru_cache(maxsize=None)
def receptive_field(cfg: NetConfig) -> int:
    """Width in pixels of the input support of one output pixel, measured.

    A copy of the network with every weight 1 and every bias 0 gets an input
    of ones; all activations are positive, so the gradient of one output pixel
    is non-zero exactly on the pixels it depends on.  Max pooling would route
    the gradient to one pixel per window (all values tie), so the copy pools by
    averaging, which has the same support.  The support depends on the phase of
    the output pixel on the pooling grid; the widest over all phases is
    returned.  The global torch random state is left untouched (building the
    copy draws random initial weights, which are overwritten at once).

    Parameters
    ----------
    cfg : NetConfig
        Architecture.

    Returns
    -------
    int
        Width of the non-zero support, in pixels.
    """
    with torch.random.fork_rng(devices=[]):  # the initialisation draws numbers
        net = CareUNet(cfg).double()
    with torch.no_grad():
        for name, param in net.named_parameters():
            param.fill_(0.0 if name.endswith("bias") else 1.0)
    net.pool = nn.AvgPool2d(2)
    m = cfg.multiple
    size = m * math.ceil(256 / m)
    for _ in range(6):
        x = torch.ones(1, 1, size, size, dtype=torch.float64, requires_grad=True)
        out = net._trunk(x)
        centre = (size // 2 // m) * m
        widest, touches = 0, False
        for phase in range(m):
            pos = centre + phase
            (grad,) = torch.autograd.grad(
                out[0, :, pos, pos].sum(), x, retain_graph=True
            )
            hit = grad[0, 0] != 0
            for axis in (0, 1):
                idx = hit.any(dim=axis).nonzero().flatten()
                first, last = int(idx[0]), int(idx[-1])
                widest = max(widest, last - first + 1)
                touches = touches or first == 0 or last == size - 1
        if not touches:
            return widest
        size *= 2
    raise ModelError(f"receptive field of {cfg} exceeds {size // 2} pixels")


def halo(cfg: NetConfig) -> int:
    """Context pixels a tile needs on each side: ``rf / 2`` up to the multiple.

    Parameters
    ----------
    cfg : NetConfig
        Architecture.

    Returns
    -------
    int
        ``ceil(receptive_field / 2)`` rounded up to a multiple of
        ``cfg.multiple``.
    """
    half = -(-receptive_field(cfg) // 2)
    return -(-half // cfg.multiple) * cfg.multiple


def resolve_device(name: str = "auto") -> torch.device:
    """Turn a device name into a usable ``torch.device``.

    Parameters
    ----------
    name : str
        ``"auto"`` (CUDA if present, else CPU), ``"cpu"``, ``"cuda"`` or
        ``"cuda:N"``.

    Returns
    -------
    torch.device

    Raises
    ------
    DeviceError
        Unknown name, or CUDA asked for and not available.
    """
    key = str(name).strip().lower()
    if key == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        device = torch.device(key)
    except (RuntimeError, ValueError, TypeError) as exc:
        raise DeviceError(f"unknown device {name!r} (use auto, cpu or cuda)") from exc
    if device.type == "cpu":
        return device
    if device.type != "cuda":
        raise DeviceError(f"unknown device {name!r} (use auto, cpu or cuda)")
    if not torch.cuda.is_available():
        raise DeviceError(f"device {name!r} asked for but CUDA is not available")
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise DeviceError(
            f"device {name!r} asked for but only {torch.cuda.device_count()} "
            "CUDA device(s) exist"
        )
    return device


def device_line(device: torch.device) -> str:
    """Where training and restoration run, as one line for the notebook.

    Parameters
    ----------
    device : torch.device
        A device from :func:`resolve_device`.

    Returns
    -------
    str
        ``"device: <GPU name>, <free> of <total> GB free"`` on CUDA,
        ``"device: CPU ..."`` otherwise.
    """
    if device.type != "cuda":
        return "device: CPU (no CUDA GPU) -- training and restoration are slow"
    free, total = torch.cuda.mem_get_info(device)
    name = torch.cuda.get_device_name(device)
    return f"device: {name}, {free / 1e9:.1f} of {total / 1e9:.1f} GB free"


def plane_batch(cfg: NetConfig, h: int, w: int, device: torch.device) -> int:
    """Planes of ``h x w`` pixels that fit one inference batch.

    Parameters
    ----------
    cfg : NetConfig
        Architecture (the per-pixel memory scales with ``n_first``).
    h, w : int
        Size of one (padded) plane in pixels.
    device : torch.device
        CPU: 8 planes.  CUDA: ``floor(0.45 free / (h w BYTES_PER_PX))``.

    Returns
    -------
    int
        At least 1.
    """
    if device.type != "cuda":
        return CPU_PLANE_BATCH
    free, _ = torch.cuda.mem_get_info(device)
    per_plane = h * w * BYTES_PER_PX * cfg.n_first / _REF_N_FIRST
    return max(1, int(VRAM_SHARE * free // per_plane))


def _reflect_to(x: torch.Tensor, pad: int, extra: int, dim: int) -> torch.Tensor:
    """Reflect-pad ``pad`` planes on both sides and ``extra`` more at the end."""
    if extra == 0:
        return reflect_pad(x, pad, dim)
    padded = reflect_pad(x, pad + extra, dim)
    return padded.narrow(dim, extra, x.shape[dim] + 2 * pad + extra)


def predict_planes(
    net: CareUNet,
    planes: np.ndarray,
    device: torch.device,
    pad: int,
    batch: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the network on a stack of planes.

    Every plane is reflect-padded by ``pad`` on both axes (a pad larger than
    the plane reflects repeatedly), then at the end up to the size multiple of
    the network, predicted, and the pad is cropped again.  CUDA runs under bf16
    autocast; the returned arrays are float32 either way.

    Parameters
    ----------
    net : CareUNet
        On ``device`` (the net is not moved).
    planes : np.ndarray
        ``(B, H, W)`` normalised intensities.
    device : torch.device
        CPU or CUDA.
    pad : int
        Context pixels added on each side of both axes, ``>= 0``.
    batch : int, optional
        Planes per forward pass; default ``plane_batch`` of the padded size.

    Returns
    -------
    tuple of np.ndarray
        ``mu`` and ``b``, float32 ``(B, H, W)``.
    """
    arr = np.asarray(planes, dtype=np.float32)
    if arr.ndim != 3 or 0 in arr.shape:
        raise ModelError(f"planes must be (B, H, W) and non-empty, got {arr.shape}")
    if pad < 0:
        raise ModelError(f"pad must be >= 0 ({pad})")
    if batch is not None and batch < 1:
        raise ModelError(f"batch must be >= 1 ({batch})")
    net_device = next(net.parameters()).device
    if net_device.type != device.type:
        raise DeviceError(f"net is on {net_device}, not on {device}")
    n, h, w = arr.shape
    m = net.cfg.multiple
    extra_h = (-(h + 2 * pad)) % m
    extra_w = (-(w + 2 * pad)) % m
    if batch is None:
        batch = plane_batch(
            net.cfg, h + 2 * pad + extra_h, w + 2 * pad + extra_w, device
        )
    mu = np.empty((n, h, w), dtype=np.float32)
    b = np.empty((n, h, w), dtype=np.float32)
    amp = device.type == "cuda"
    with torch.no_grad():
        for i in range(0, n, batch):
            x = torch.from_numpy(np.ascontiguousarray(arr[i : i + batch])).to(device)
            x = _reflect_to(_reflect_to(x, pad, extra_h, 1), pad, extra_w, 2)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                out_mu, out_b = net(x.unsqueeze(1))
            window = (slice(None), 0, slice(pad, pad + h), slice(pad, pad + w))
            mu[i : i + batch] = out_mu[window].cpu().numpy()
            b[i : i + batch] = out_b[window].cpu().numpy()
    return mu, b


@dataclass
class ModelRecord:
    """What a trained model needs to be reused and audited.

    Parameters
    ----------
    xy_um : float
        Lateral voxel size it was trained on.
    dz_in_um : float
        Z step of the training stack.
    dz_out_um : float
        Z step it restores to.
    sigma_extra_um : float
        Extra axial blur (Gaussian sigma) it learned to undo.
    channel : int
        Channel index in the source file.
    stain : str
        Stain name of the channel.
    config : dict
        ``dataclasses.asdict(NetConfig)``.
    created : str
        ISO time stamp.
    epochs, best_epoch : int
        Epochs run and the epoch of the kept weights.
    held_out : dict
        Held-out test result.
    settings : dict
        Training settings (as requested).
    noise : dict
        The noise actually matched in training: ``source`` (``"parametric"``,
        ``"z-floor"`` or ``"off"``), ``a``, ``b`` (input units) and ``reason``
        (why it is off); ``{}`` in files written before it was recorded.
    """

    xy_um: float
    dz_in_um: float
    dz_out_um: float
    sigma_extra_um: float
    channel: int
    stain: str
    config: dict
    created: str
    epochs: int
    best_epoch: int
    held_out: dict
    settings: dict
    noise: dict = field(default_factory=dict)


def _plain(value: Any, where: str) -> Any:
    """``value`` as None, bool, int, float, str, str-keyed dicts, lists, tuples.

    The types ``torch.load(..., weights_only=True)`` reads back without
    surprises.  numpy scalars become Python scalars, arrays nested lists and
    paths strings; anything else is refused.

    Parameters
    ----------
    value : object
        A field of the record.
    where : str
        Location of ``value`` in the record, for the error message.

    Raises
    ------
    ModelError
        ``value`` (or something inside it) has another type.
    """
    if isinstance(value, np.generic):
        return _plain(value.item(), where)
    if isinstance(value, np.ndarray):
        return _plain(value.tolist(), where)
    if isinstance(value, os.PathLike):
        return _plain(os.fspath(value), where)
    if value is None:
        return None
    for kind in (bool, int, float, str):
        if isinstance(value, kind):
            return kind(value)
    if isinstance(value, dict):
        return {str(k): _plain(v, f"{where}[{k!r}]") for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        items = [_plain(v, f"{where}[{i}]") for i, v in enumerate(value)]
        return tuple(items) if isinstance(value, tuple) else items
    raise ModelError(
        f"{where}: a {type(value).__name__} cannot be stored in a model file "
        "(use numbers, strings, lists, dicts, arrays or paths)"
    )


def _net_config_of(config: dict) -> NetConfig:
    """``NetConfig`` from a record's config dict (missing keys: defaults)."""
    try:
        return NetConfig(**config)
    except TypeError as exc:
        raise ModelError(f"unusable network config {config!r}: {exc}") from exc


def save_model(path: str | os.PathLike, net: CareUNet, record: ModelRecord) -> Path:
    """Write the weights and the record to one file.

    The file holds only tensors, numbers, strings, lists and dicts, so
    ``torch.load(..., weights_only=True)`` reads it: numpy scalars in the
    record become Python scalars, arrays lists and paths strings, and a value
    of any other type is refused before anything is written.  The file is
    written to a temporary name and renamed.

    Parameters
    ----------
    path : path-like
        Target file (parent folders are created).
    net : CareUNet
        The trained network.
    record : ModelRecord
        Its description; ``record.config`` must describe ``net``.

    Returns
    -------
    pathlib.Path
        The file.

    Raises
    ------
    ModelError
        The record does not describe ``net`` or holds a value that cannot be
        stored.
    """
    if _net_config_of(record.config) != net.cfg:
        raise ModelError(
            f"record config {record.config} does not describe the network {net.cfg}"
        )
    payload = {
        "format": MODEL_FORMAT,
        "record": _plain(asdict(record), "record"),
        "state": {k: v.detach().cpu() for k, v in net.state_dict().items()},
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target)
    return target


def load_model(
    path: str | os.PathLike, device: torch.device
) -> tuple[CareUNet, ModelRecord]:
    """Read a model file written by ``save_model``.

    Parameters
    ----------
    path : path-like
        Model file.
    device : torch.device
        Where the returned network lives.

    Returns
    -------
    tuple
        The network in eval mode and its ``ModelRecord``.

    Raises
    ------
    ModelError
        Missing, unreadable or foreign file.
    """
    source = Path(path)
    if not source.is_file():
        raise ModelError(f"model file {source} does not exist")
    try:
        payload = torch.load(source, map_location="cpu", weights_only=True)
    except Exception as exc:  # unpickling errors come in many types
        raise ModelError(f"cannot read model file {source}: {exc}") from exc
    if (
        not isinstance(payload, dict)
        or payload.get("format") != MODEL_FORMAT
        or not {"record", "state"} <= set(payload)
    ):
        raise ModelError(
            f"{source} is not a careiso model file (format {MODEL_FORMAT})"
        )
    try:
        record = ModelRecord(**payload["record"])
        net = CareUNet(_net_config_of(record.config))
        net.load_state_dict(payload["state"])
    except (TypeError, RuntimeError) as exc:
        raise ModelError(f"{source} does not hold a usable model: {exc}") from exc
    return net.to(device).eval(), record


def _relative(new: float, reference: float) -> float:
    """``|new - reference| / reference``; infinite for a zero reference."""
    diff = abs(new - reference)
    if reference == 0.0:
        return 0.0 if diff == 0.0 else math.inf
    return diff / abs(reference)


def check_reuse(
    record: ModelRecord, xy_um: float, dz_in_um: float, sigma_extra_um: float
) -> None:
    """Refuse a stack whose geometry or blur differs too much from training.

    Tolerances, relative to the model's values: XY voxel 2 %, input Z step 2 %,
    extra blur sigma 15 %.  A value that is not a number is refused.

    Parameters
    ----------
    record : ModelRecord
        The model.
    xy_um, dz_in_um, sigma_extra_um : float
        The stack's lateral voxel, Z step and extra axial blur sigma.

    Raises
    ------
    ReuseError
        One line naming the quantity, both values and the difference.
    """
    label = f"model ch{record.channel}_{record.stain}.pt"
    checks = (
        ("XY voxel", xy_um, record.xy_um, XY_TOLERANCE),
        ("Z step", dz_in_um, record.dz_in_um, Z_TOLERANCE),
        ("extra blur sigma", sigma_extra_um, record.sigma_extra_um, SIGMA_TOLERANCE),
    )
    for name, new, trained, tolerance in checks:
        pct = 100.0 * _relative(float(new), float(trained))
        if not pct <= 100.0 * tolerance:
            raise ReuseError(
                f"{label}: {name} {new:.3f} um differs from {trained:.3f} um "
                f"by {pct:.1f} % (> {100.0 * tolerance:g} %)"
            )
