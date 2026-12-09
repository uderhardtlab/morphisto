"""The ``.careiso.json`` record: what a restoration did and how far to trust it.

One record per restored stack, written next to the output: the source file
(path, modification time, geometry), the output grid, per channel the stain,
the restore flag, normalisation, noise model, blur estimates and the chosen
one, the model, the trust measures and the verdict; the run and the report
lines.  The session restores its choices from it (``Load saved``).

The file is plain ASCII JSON (``ensure_ascii``).  JSON has no NaN or infinity,
and several measures can be either (a PSF estimate has no fit band, a perfect
held-out PSNR is infinite, an unmeasured spectral excess is NaN), so every
non-finite float is written as ``null`` and read back as NaN.  For that rule to
be exact, ``None`` is refused inside the nested values (leave the key out
instead); only the optional fields of the two dataclasses themselves may be
``None``.  numpy scalars and arrays become Python numbers and lists, tuples
lists, paths strings, and dict keys strings.

The ``*_entry`` functions give the layout of the parts of a record: source,
grid, blur estimates, a channel and its model.  :func:`model_from_entry` gives
a recorded model back only while its file is the one the record describes
(SHA-256), so a model replaced since is never restored silently.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from careiso import FORMAT_VERSION, CareIsoError
from careiso.blur import BlurEstimate
from careiso.channel import ChannelState, Model, file_digest
from careiso.geometry import ZGrid
from careiso.model import load_model
from careiso.train import TrainSettings

if TYPE_CHECKING:
    from careiso.source import Source

# folder next to the input that holds output, models and record
RESULTS_FOLDER = "X_confocal_restoration"
# characters of a file name that are kept by safe_name
_UNSAFE = re.compile(r"[^A-Za-z0-9_+\-.]")


class RecordError(CareIsoError):
    """A record cannot be written or read (the message says why)."""


def safe_name(text: str) -> str:
    """``text`` with every character but letters, digits and ``_ + - .`` as ``_``.

    Parameters
    ----------
    text : str
        A stain or file name.

    Returns
    -------
    str
        Usable in a file name on every platform; the same length as ``text``.
    """
    return _UNSAFE.sub("_", str(text))


@dataclass
class ChannelRecord:
    """What happened to one channel.

    Attributes
    ----------
    index : int
        Channel of the source file.
    name : str
        Stain name.
    restore : bool
        Restored by CARE-iso (else linearly interpolated).
    norm : dict or None
        ``{"p_low", "p_high"}`` in input units; ``None`` for an empty channel.
    noise : dict or None
        ``{"a", "b"}`` of ``var = a I + b``; ``None`` when not identifiable.
    blur : dict
        Per source (``"data"``, ``"theoretical"``, ``"bead"``) its estimate.
    chosen_blur : str or None
        The source the model is trained for.
    model_path : str or None
        The model file.
    model : dict or None
        Training geometry, settings, epochs, held-out test, what it was made for.
    qc : dict or None
        Trust measures and verdict of the last run (or of a validation).
    note : str
        Why the channel is interpolated only, or noise matching is off.
    """

    index: int
    name: str
    restore: bool
    norm: dict | None
    noise: dict | None
    blur: dict
    chosen_blur: str | None
    model_path: str | None
    model: dict | None
    qc: dict | None
    note: str


@dataclass
class CareIsoRecord:
    """The record of one restored (or validated) stack.

    Attributes
    ----------
    format_version : int
        Layout of the file (``careiso.FORMAT_VERSION``).
    created : str
        ISO time stamp.
    source : dict
        Path, name, modification time, shape, voxel size, dtype, extents.
    grid : dict
        Output Z grid (``n_in``, ``dz_in``, ``n_out``, ``dz_out``, ``target_step``).
    channels : list of ChannelRecord
        One per source channel.
    thresholds : dict
        Verdict limits (``quality.Thresholds.as_dict()``).
    run : dict or None
        Seconds, device, tiles, lowest free RAM, files; ``None`` before a run.
    report : list of str
        Report lines of the run.
    """

    format_version: int
    created: str
    source: dict
    grid: dict
    channels: list
    thresholds: dict
    run: dict | None
    report: list


def _plain(value: Any, where: str, nested: bool) -> Any:
    """``value`` as JSON types; non-finite floats as ``None``.

    Parameters
    ----------
    value : object
        A field of the record, or something inside one.
    where : str
        Its location, for the error message.
    nested : bool
        ``value`` lies inside a field: ``None`` is refused there, because it
        would read back as NaN.

    Raises
    ------
    RecordError
        ``None`` inside a field, or a type JSON cannot hold.
    """
    if isinstance(value, np.ndarray):
        value = value.tolist()
    elif isinstance(value, np.generic):
        value = value.item()
    elif isinstance(value, os.PathLike):
        value = os.fspath(value)
    if value is None:
        if nested:
            raise RecordError(
                f"{where}: None cannot be stored inside the record (it would read "
                "back as NaN) -- leave the key out"
            )
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return {str(k): _plain(v, f"{where}.{k}", True) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v, f"{where}[{i}]", True) for i, v in enumerate(value)]
    raise RecordError(
        f"{where}: a {type(value).__name__} cannot be stored in the record "
        "(numbers, strings, lists, dicts, arrays or paths)"
    )


def _as_json(rec: CareIsoRecord) -> dict:
    """The record as a JSON-ready dict (see :func:`_plain`)."""
    if not isinstance(rec, CareIsoRecord):
        raise RecordError(f"not a CareIsoRecord: {type(rec).__name__}")
    out = {}
    for f in fields(CareIsoRecord):
        value = getattr(rec, f.name)
        if f.name == "channels":
            out["channels"] = [_channel_json(ch, i) for i, ch in enumerate(value)]
        else:
            out[f.name] = _plain(value, f.name, False)
    return out


def _channel_json(ch: ChannelRecord, i: int) -> dict:
    if not isinstance(ch, ChannelRecord):
        raise RecordError(f"channels[{i}]: not a ChannelRecord ({type(ch).__name__})")
    return {
        f.name: _plain(getattr(ch, f.name), f"channels[{i}].{f.name}", False)
        for f in fields(ChannelRecord)
    }


def write_record(path: str | os.PathLike, rec: CareIsoRecord) -> Path:
    """Write a record as ASCII JSON with LF line endings.

    The text is checked completely before anything is written, then written to
    a temporary name and renamed onto ``path``.

    Parameters
    ----------
    path : path-like
        Target file (parent folders are created).
    rec : CareIsoRecord
        The record.

    Returns
    -------
    pathlib.Path

    Raises
    ------
    RecordError
        A value that cannot be stored (the message names where it is).
    """
    text = json.dumps(_as_json(rec), ensure_ascii=True, allow_nan=False, indent=1)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    with open(tmp, "w", encoding="ascii", newline="\n") as fh:
        fh.write(text + "\n")
    os.replace(tmp, target)
    return target


def _nan(value: Any) -> Any:
    """``None`` inside a field back to NaN (it was a non-finite float)."""
    if value is None:
        return math.nan
    if isinstance(value, dict):
        return {k: _nan(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_nan(v) for v in value]
    return value


def _field(value: Any) -> Any:
    """A field as read: ``None`` stays ``None``, nulls inside become NaN."""
    return None if value is None else _nan(value)


def read_record(path: str | os.PathLike) -> CareIsoRecord:
    """Read a record written by :func:`write_record`.

    Parameters
    ----------
    path : path-like
        A ``.careiso.json`` file.

    Returns
    -------
    CareIsoRecord
        ``null`` inside a field reads back as NaN.

    Raises
    ------
    RecordError
        A missing or unreadable file, not a careiso record, another format
        version, or missing fields.
    """
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        reason = getattr(exc, "strerror", None) or exc
        raise RecordError(f"cannot read record {source} ({reason})") from None
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise RecordError(
            f"{source.name} is not a careiso record (not JSON: {exc})"
        ) from None
    if not isinstance(data, dict) or "format_version" not in data:
        raise RecordError(f"{source.name} is not a careiso record")
    version = data["format_version"]
    if version != FORMAT_VERSION:
        raise RecordError(
            f"{source.name}: record format version {version}, this version of "
            f"careiso reads version {FORMAT_VERSION}"
        )
    try:
        channels = [
            ChannelRecord(**{k: _field(v) for k, v in ch.items()})
            for ch in data["channels"]
        ]
        return CareIsoRecord(
            format_version=int(version),
            created=str(data["created"]),
            source=_field(data["source"]),
            grid=_field(data["grid"]),
            channels=channels,
            thresholds=_field(data["thresholds"]),
            run=_field(data["run"]),
            report=[str(line) for line in data["report"]],
        )
    except (KeyError, TypeError, AttributeError) as exc:
        raise RecordError(
            f"{source.name} is not a complete careiso record (missing or wrong "
            f"field {exc})"
        ) from None


# ------------------------------------------------------------ record entries


def timestamp() -> str:
    """ISO time stamp of a record (seconds)."""
    return datetime.now().isoformat(timespec="seconds")


def grid_entry(grid: ZGrid) -> dict:
    """``n_in``, ``dz_in``, ``n_out``, ``dz_out`` of a Z grid."""
    return {
        "n_in": grid.n_in,
        "dz_in": grid.dz_in,
        "n_out": grid.n_out,
        "dz_out": grid.dz_out,
    }


def source_entry(source: Source, name: str, override: Sequence | None = None) -> dict:
    """Path, name, modification time, shape, voxel, dtype, channels, extents.

    Parameters
    ----------
    source : Source
        An opened file.
    name : str
        Output name.
    override : sequence of float, optional
        The voxel size the file was opened with, if one was given.
    """
    path = Path(source.path)
    d = {
        "path": str(path.resolve()),
        "name": name,
        "shape_zyx": list(source.shape_zyx),
        "voxel_um": list(source.voxel_um),
        "dtype": str(source.dtype),
        "deconvolved": bool(source.deconvolved),
        "channels": [m.name for m in source.channels],
        "ext_min": list(source.geometry.ext_min),
    }
    if source.geometry.ext_max is not None:
        d["ext_max"] = list(source.geometry.ext_max)
    try:
        d["mtime"] = path.stat().st_mtime
    except OSError:
        pass
    if override is not None:
        d["voxel_override"] = list(override)
    return d


def blur_entry(est: BlurEstimate, inputs: Mapping) -> dict:
    """A blur estimate without its plot data, with the inputs it came from.

    The noise floors of a data estimate are kept (the Z-floor noise of a
    channel without a parametric noise model); a PSF estimate's are NaN (null).
    """
    return {
        "sigma_um": est.sigma_um,
        "band": list(est.band),
        "n_bins": est.n_bins,
        "residual": est.residual,
        "isotropy": est.isotropy,
        "at_bound": est.at_bound,
        "warnings": list(est.warnings),
        "noise_floor_z": est.noise_floor_z,
        "noise_floor_xy": est.noise_floor_xy,
        "inputs": dict(inputs),
    }


def blur_from_entry(source: str, entry: Mapping) -> BlurEstimate:
    """The estimate of :func:`blur_entry` back (``plot`` empty; floors NaN when
    the entry has none).

    Raises
    ------
    KeyError, TypeError, ValueError
        An entry without ``sigma_um`` or with values that are not numbers.
    """
    nan = math.nan
    return BlurEstimate(
        source=source,
        sigma_um=float(entry["sigma_um"]),
        band=tuple(float(v) for v in entry.get("band", [nan, nan])),
        n_bins=int(entry.get("n_bins", 0)),
        residual=float(entry.get("residual", nan)),
        isotropy=float(entry.get("isotropy", nan)),
        at_bound=bool(entry.get("at_bound", False)),
        warnings=tuple(str(w) for w in entry.get("warnings", [])),
        plot={},
        noise_floor_z=float(entry.get("noise_floor_z", nan)),
        noise_floor_xy=float(entry.get("noise_floor_xy", nan)),
    )


def run_section(path: str | os.PathLike) -> tuple[dict | None, list, dict]:
    """Run section, report and QC per channel of a restoration record on disk.

    ``(None, [], {})`` when there is no such file, it is not a readable
    record, it has no run, or it is a validation record.
    """
    try:
        saved = read_record(path) if Path(path).is_file() else None
    except RecordError:
        saved = None
    if saved is None or saved.run is None or saved.run.get("kind") == "validation":
        return None, [], {}
    qcs = {cr.index: cr.qc for cr in saved.channels if cr.qc is not None}
    return saved.run, list(saved.report), qcs


def model_entry(model: Model) -> dict:
    """A model: its file and SHA-256, what it was made for, record, losses."""
    return {
        "origin": model.origin,
        "file": model.path.name,
        "sha256": model.digest,
        "made_for": {
            "sigma_um": model.sigma_um,
            "dz_in_um": model.geometry[0],
            "xy_um": model.geometry[1],
        },
        "record": asdict(model.record),
        "history": model.history,
        "seconds": model.seconds,
    }


def model_from_entry(
    path: str | os.PathLike, entry: Mapping, device: torch.device
) -> Model:
    """The model a record names, while its file is the one the record describes.

    Parameters
    ----------
    path : path-like
        The recorded ``model_path``.
    entry : mapping
        The recorded :func:`model_entry`.
    device : torch.device
        Where the network goes.

    Raises
    ------
    RecordError
        One line: the file is missing, its SHA-256 differs from the record's
        ("model file changed since the record was written"), the entry does not
        say what the model was made for, or the file is not a usable model.
    """
    model_path = Path(path)
    if not model_path.is_file():
        raise RecordError(f"model file {model_path} is missing")
    digest = file_digest(model_path)
    if digest != entry.get("sha256"):
        raise RecordError(
            f"model file changed since the record was written ({model_path.name})"
        )
    try:
        made = entry["made_for"]
        sigma = float(made["sigma_um"])
        geometry = (float(made["dz_in_um"]), float(made["xy_um"]))
    except (KeyError, TypeError, ValueError):
        raise RecordError(
            "the record does not say what the model was made for"
        ) from None
    try:
        net, record = load_model(model_path, device)
    except CareIsoError as exc:
        raise RecordError(f"model not loaded ({exc})") from None
    origin = str(entry.get("origin", "loaded"))
    model = Model(net, record, model_path, digest, sigma, geometry, origin)
    if origin == "trained":
        try:
            model.settings = TrainSettings(**record.settings)
        except (TypeError, CareIsoError):
            model.settings = None
    model.history = list(entry.get("history", []))
    model.seconds = float(entry.get("seconds", 0.0))
    return model


def channel_entry(state: ChannelState, qc: dict | None) -> ChannelRecord:
    """The record of a channel: decisions, estimates, model and ``qc``."""
    model = state.model
    return ChannelRecord(
        index=state.index,
        name=state.name,
        restore=state.restore,
        norm=None if state.norm is None else asdict(state.norm),
        noise=None if state.noise is None else asdict(state.noise),
        blur={n: blur_entry(e, state.inputs.get(n, {})) for n, e in state.blur.items()},
        chosen_blur=state.chosen,
        model_path=None if model is None else str(model.path.resolve()),
        model=None if model is None else model_entry(model),
        qc=qc,
        note="; ".join(state.notes),
    )
