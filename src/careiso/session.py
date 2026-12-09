"""Notebook-facing session of the isotropic reconstruction (CARE-iso).

A :class:`CareIsoSession` holds one stack and what has been decided about it,
and runs the steps of the notebook:

1. LOAD -- :meth:`~CareIsoSession.open`, :meth:`~CareIsoSession.set_restore`
   (the one place the channels are picked: steps 2-5 act on
   :attr:`~CareIsoSession.restored_channels`),
   :meth:`~CareIsoSession.set_target_step`;
2. BLUR MODEL -- :meth:`~CareIsoSession.estimate_blur`,
   :meth:`~CareIsoSession.choose_blur`, :meth:`~CareIsoSession.blur_figure`;
3. TRAIN -- :meth:`~CareIsoSession.train` or :meth:`~CareIsoSession.load_model`,
   :meth:`~CareIsoSession.loss_figure`;
4. PREVIEW -- :meth:`~CareIsoSession.preview` and its figure and napari layers;
5. RESTORE -- :meth:`~CareIsoSession.size_line`, :meth:`~CareIsoSession.run`,
   :meth:`~CareIsoSession.save`, :meth:`~CareIsoSession.load`;
6. VALIDATE (FINE-Z) -- :meth:`~CareIsoSession.validate` (on its own stack; it
   uses the session's verdict limits for its production guards).

The session holds the state, checks the order of the steps and composes the
report; what happens to a channel is :mod:`careiso.channel`, the fine-Z
validation :mod:`careiso.validate`, the plots and layers
:mod:`careiso.figures`, the record layout :mod:`careiso.record`.

Every step returns the lines to show.  A step that cannot run raises a
:class:`careiso.CareIsoError` whose message is one line -- the step to run
first, or what was refused and why -- and leaves the session as it was;
:func:`say` prints the lines or that one line.  Any other exception is a defect
and keeps its traceback.

Stale settings are never used silently: every model keeps the ``sigma_extra``
and the Z grid it was made for, and preview, size line and run refuse a channel
whose chosen blur or grid has changed since; a saved record restores a model
only while its file is the one the record describes.  Every trust measure of a
channel goes into the report lines and into the record.

Frames: um, axes (z, y, x).  Progress callbacks are called as
``progress(stage, done, total)``.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import psutil

from careiso import FORMAT_VERSION, CareIsoError, figures
from careiso import record as rec
from careiso.blur import estimate_from_bead, estimate_from_data
from careiso.channel import (
    BLUR_SOURCES,
    EMPTY_NOTE,
    ChannelState,
    Meter,
    Model,
    Optics,
    choose_noise,
    file_digest,
    fit,
    held_text,
    measures,
    noise_text,
    save_trained,
    theoretical,
)
from careiso.figures import ViewerLayer
from careiso.geometry import GridError, ZGrid, resample_z, z_grid
from careiso.model import NetConfig, check_reuse, halo, load_model, resolve_device
from careiso.predict import ChannelJob, Restored, plan_run, restore_array, run_restore
from careiso.quality import TRUE_EXCESS_LIMIT, Thresholds
from careiso.source import Source, open_source
from careiso.train import TrainSettings
from careiso.validate import validate_fine_z

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = ["STEPS", "CareIsoSession", "Optics", "SessionError", "ViewerLayer", "say"]

STEPS = {
    "open": "1. LOAD",
    "blur": "2. BLUR MODEL",
    "model": "3. TRAIN",
    "preview": "4. PREVIEW",
    "run": "5. RESTORE",
    "validate": "6. VALIDATE (FINE-Z)",
}
# the output Z step may differ from the XY voxel by this share at most
STEP_TOLERANCE = 0.02
# (dz, dy, dx) in um the notebook's Microscope block starts from (NA13)
DEFAULT_VOXEL_UM = (2.0, 0.461, 0.461)
# an .ims voxel size further than this share from the entered one is named
VOXEL_MISMATCH = 0.01
# an output name holds letters, digits and _ + - .
NAME_PATTERN = re.compile(r"[A-Za-z0-9_+\-.]+")
GB = 1e9


class SessionError(CareIsoError):
    """A step that cannot run now: a missing step, a stale model, a bad input."""


def say(call: Callable[[], Sequence[str] | str | None]) -> bool:
    """Run a step and print its lines, or the one line of its refusal.

    Parameters
    ----------
    call : callable
        A step without arguments, e.g. ``lambda: session.train(settings)``,
        returning a list of lines (or one line, or ``None``).

    Returns
    -------
    bool
        ``True`` when the step ran, ``False`` when it was refused -- so the
        notebook shows a step's figure only after the step.

    Notes
    -----
    A :class:`careiso.CareIsoError` prints ``str(exc)`` alone, on one line.
    Any other exception propagates with its traceback.
    """
    try:
        lines = call()
    except CareIsoError as exc:
        print(str(exc).replace("\n", " "))
        return False
    if lines is not None:
        for line in [lines] if isinstance(lines, str) else lines:
            print(line)
    return True


@dataclass
class _File:
    """The open stack and the decisions about it."""

    source: Source
    name: str
    results_dir: Path
    target_step: float
    grid: ZGrid
    channels: list  # of ChannelState
    voxel_override: tuple | None


@dataclass
class _Preview:
    channel: ChannelState
    interp: np.ndarray
    restored: Restored
    grid: ZGrid
    origin_um: tuple[float, float, float]  # (z, y, x) of the crop's first voxel


def _labels(channels: Sequence[ChannelState]) -> str:
    return ", ".join(ch.label for ch in channels)


def _geometry(f: _File) -> tuple[float, float]:
    """``(dz_in, xy)`` of the open stack: what a model is made for."""
    return f.source.voxel_um[0], f.source.voxel_um[2]


def _grid_line(grid: ZGrid) -> str:
    return (
        f"Z grid   {grid.n_in} planes at {grid.dz_in:.4g} um -> {grid.n_out} "
        f"planes at {grid.dz_out:.4g} um"
    )


def _span(c_um: float, size_um: float, step: float, n: int, axis: str) -> tuple:
    """Pixel range ``[lo, hi)`` of ``size_um`` around ``c_um``, clipped."""
    top = (n - 1) * step
    if not 0.0 <= c_um <= top:
        raise SessionError(
            f"crop centre {axis} {c_um:.1f} um lies outside the stack (0 to "
            f"{top:.1f} um)"
        )
    half = size_um / 2.0 / step
    lo = max(0, int(math.floor(c_um / step - half + 0.5)))
    hi = min(n, int(math.floor(c_um / step + half + 0.5)))
    return lo, max(hi, lo + 1)


class CareIsoSession:
    """State and steps of the CARE-iso notebook for one stack.

    Parameters
    ----------
    device : str
        ``"auto"`` (CUDA if present, else CPU), ``"cpu"`` or ``"cuda"``.

    Attributes
    ----------
    device : torch.device
        Where training and restoration run.
    thresholds : Thresholds
        Verdict limits of the last run (or of the loaded record).
    proposed_thresholds : Thresholds or None
        Limits proposed by the last fine-Z validation (``None``: none proposed).
    throughput : float or None
        Output voxels per second measured by the last preview.
    """

    def __init__(self, device: str = "auto") -> None:
        self.device = resolve_device(device)
        self.thresholds = Thresholds()
        self.proposed_thresholds: Thresholds | None = None
        self.throughput: float | None = None
        self._file: _File | None = None
        self._preview: _Preview | None = None
        self._last: tuple | None = None  # (run, report, qc per channel)
        self._stale = False  # decisions changed since that run
        self._validated: list = []
        self._validation_ran = False

    @property
    def source(self) -> Source | None:
        """The open stack."""
        return None if self._file is None else self._file.source

    @property
    def name(self) -> str | None:
        """Output name (``<name>_iso.ims``, ``<name>.careiso.json``)."""
        return None if self._file is None else self._file.name

    @property
    def results_dir(self) -> Path | None:
        """``<input folder>/X_confocal_restoration``."""
        return None if self._file is None else self._file.results_dir

    @property
    def grid(self) -> ZGrid | None:
        """Output Z grid."""
        return None if self._file is None else self._file.grid

    @property
    def target_step(self) -> float | None:
        """Output Z step as set (um); ``None`` when it follows the XY voxel."""
        if self._file is None:
            return None
        step = self._file.target_step
        return None if step == self._file.source.voxel_um[2] else step

    @property
    def voxel_override(self) -> tuple[float, float, float] | None:
        """``(dz, dy, dx)`` the stack was opened with (a TIFF), else ``None``."""
        if self._file is None or self._file.voxel_override is None:
            return None
        return tuple(float(v) for v in self._file.voxel_override)

    @property
    def restored_channels(self) -> list[int]:
        """Indices of the channels set to restore: what steps 2-5 act on."""
        if self._file is None:
            return []
        return [ch.index for ch in self._file.channels if ch.restore]

    @property
    def restored_choices(self) -> list[tuple[str, int]]:
        """``(label, index)`` of the channels set to restore: the options of
        every later channel choice of the notebook (``[]`` without one)."""
        if self._file is None:
            return []
        return [(ch.label, ch.index) for ch in self._file.channels if ch.restore]

    @property
    def has_blur_spectra(self) -> bool:
        """A data blur estimate with spectra exists (:meth:`blur_figure`)."""
        return self._file is not None and any(
            "data" in ch.blur and ch.blur["data"].plot for ch in self._file.channels
        )

    @property
    def has_loss_curves(self) -> bool:
        """A trained model with a loss history exists (:meth:`loss_figure`)."""
        return self._file is not None and any(
            ch.model is not None and ch.model.history for ch in self._file.channels
        )

    @property
    def has_validation_spectra(self) -> bool:
        """The last validation scored a channel (:meth:`validation_figure`)."""
        return bool(self._validated)

    @property
    def restore_flags(self) -> list[bool | None]:
        """Per channel of the open stack (``[]`` without one): ``True`` restored,
        ``False`` interpolated only by choice, ``None`` empty or constant (it
        cannot be restored)."""
        if self._file is None:
            return []
        return [None if ch.norm is None else ch.restore for ch in self._file.channels]

    def close(self) -> None:
        """Release the open stack; the session is as new (thresholds kept)."""
        if self._file is not None:
            self._file.source.close()
        self._file, self._preview, self._last, self.throughput = None, None, None, None
        self._stale = False

    # ------------------------------------------------------------ prerequisites

    def _need_file(self) -> _File:
        if self._file is None:
            raise SessionError(f"run {STEPS['open']} first")
        return self._file

    def _restored(self) -> list[ChannelState]:
        chans = [ch for ch in self._need_file().channels if ch.restore]
        if not chans:
            raise SessionError(
                f"no channel is set to restore -- choose channels in {STEPS['open']}"
            )
        return chans

    @staticmethod
    def _need_blur(chans: Sequence[ChannelState]) -> None:
        missing = [ch for ch in chans if ch.chosen is None]
        if missing:
            raise SessionError(
                f"run {STEPS['blur']} first (no blur model for {_labels(missing)})"
            )

    def _need_models(self, chans: Sequence[ChannelState]) -> None:
        missing = [ch for ch in chans if ch.model is None]
        if missing:
            raise SessionError(
                f"run {STEPS['model']} first (no model for {_labels(missing)})"
            )
        for ch in chans:
            if ch.stale(_geometry(self._file)):
                raise SessionError(
                    f"{ch.label}: blur model or voxel size changed since training -- "
                    f"run {STEPS['model']} again"
                )

    def _channel(self, channel: int) -> ChannelState:
        chans = self._need_file().channels
        try:
            c = int(channel)
        except (TypeError, ValueError):
            c = -1
        if not 0 <= c < len(chans) or c != channel:
            raise SessionError(
                f"channel {channel} does not exist (channels 0 to {len(chans) - 1})"
            )
        return chans[c]

    def _results(self) -> Path:
        """The results folder, created."""
        folder = self._need_file().results_dir
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise SessionError(
                f"cannot create the results folder {folder} ({exc.strerror or exc})"
            ) from None
        return folder

    def _touch(self) -> None:
        """A decision changed: the last run describes an earlier state.

        The run, its report and its QC are kept -- they describe the output on
        disk -- and written to the record marked ``"stale": true``.
        """
        self._stale = self._last is not None

    # ------------------------------------------------------------ 1. LOAD

    def open(
        self, path, voxel_um=None, name: str | None = None, entered_voxel_um=None
    ) -> list[str]:
        """Open a stack (step 1).

        Parameters
        ----------
        path : str or Path
            ``.ims``, ``.tif`` or ``.tiff``.
        voxel_um : sequence of float, optional
            ``(dz, dy, dx)`` in um; required for TIFF, overrides an Imaris file.
        name : str, optional
            Output name (letters, digits, ``_ + - .``); default the file stem.
        entered_voxel_um : sequence of float, optional
            ``(dz, dy, dx)`` in um as entered (the notebook's Microscope
            block), compared with the file's own voxel size when ``voxel_um``
            is not given; ignored when an axis is not positive (not entered).

        Returns
        -------
        list of str
            File, shape, voxel and anisotropy -- followed by one line naming
            both sizes when the file's differs from the entered one by more
            than ``VOXEL_MISMATCH`` (1 %) on any axis -- output, Z grid,
            ``looks deconvolved`` when flagged, one line per channel and its
            notes.
        """
        new = self._opened(path, voxel_um, name)
        self.close()
        self._file = new
        note = None
        if voxel_um is None and entered_voxel_um is not None:
            note = _voxel_note(new.source.voxel_um, entered_voxel_um)
        return self._open_lines(new, note)

    def _opened(self, path, voxel_um, name: str | None) -> _File:
        """A new stack analysed, not yet the session's (the caller commits)."""
        path = Path(path)
        if name is None:
            name = rec.safe_name(path.stem)
        elif not NAME_PATTERN.fullmatch(str(name)):
            raise SessionError(
                f"output name {name!r} may hold only letters, digits and _ + - ."
            )
        source = open_source(path, voxel_um)
        try:
            nz, _, _ = source.shape_zyx
            dz, _, dx = source.voxel_um
            try:
                grid = z_grid(nz, dz, dx)
            except GridError as exc:
                raise SessionError(
                    f"{path.name}: no axial resolution to gain ({exc})"
                ) from None
            channels = [ChannelState.of(source, c) for c in range(len(source.channels))]
        except BaseException:
            source.close()
            raise
        override = None if voxel_um is None else tuple(source.voxel_um)
        results = path.parent / rec.RESULTS_FOLDER
        return _File(source, str(name), results, dx, grid, channels, override)

    @staticmethod
    def _open_lines(f: _File, voxel_note: str | None = None) -> list[str]:
        src = f.source
        nz, ny, nx = src.shape_zyx
        dz, dy, dx = src.voxel_um
        lines = [
            f"file     {src.path}",
            f"shape    {nz} x {ny} x {nx} (z, y, x), {src.dtype}, "
            f"{len(f.channels)} channels",
            f"voxel    {dz:.4g} x {dy:.4g} x {dx:.4g} um (z, y, x), anisotropy "
            f"{dz / dx:.2f}",
            *([voxel_note] if voxel_note else []),
            f"output   {f.results_dir / (f.name + '_iso.ims')}",
            _grid_line(f.grid),
        ]
        if src.deconvolved:
            lines.append(
                "looks deconvolved (file name or channel description): the blur "
                "from the data applies; a theoretical PSF overstates it"
            )
        return lines + [line for ch in f.channels for line in ch.lines()]

    def set_restore(self, channels: Sequence[int]) -> list[str]:
        """Restore exactly these channels; the others are interpolated only.

        An empty or constant channel stays interpolated only, with its note.

        Returns
        -------
        list of str
            One line per channel (and its notes).
        """
        f = self._need_file()
        wanted = {self._channel(c).index for c in channels}
        for ch in f.channels:
            on = ch.index in wanted and ch.norm is not None
            if on != ch.restore:
                ch.restore = on
                self._touch()
        return [line for ch in f.channels for line in ch.lines()]

    def set_target_step(self, step_um: float | None) -> list[str]:
        """Output Z step in um (``None``: the XY voxel).

        CARE-iso learns at the XY pixel spacing, so the output step must stay
        within ``STEP_TOLERANCE`` (2 %) of the XY voxel; the grid only moves
        by a plane or so, and the models stay valid.

        Raises
        ------
        GridError
            A step that is not finer than the input Z step (one line).
        SessionError
            A step whose output grid is more than 2 % off the XY voxel.
        """
        f = self._need_file()
        nz = f.source.shape_zyx[0]
        dz, _, dx = f.source.voxel_um
        try:
            step = dx if step_um is None else float(step_um)
        except (TypeError, ValueError):
            raise SessionError(f"target step must be a number ({step_um!r})") from None
        grid = z_grid(nz, dz, step)
        nearest = z_grid(nz, dz, dx)
        if grid != nearest and abs(grid.dz_out - dx) > STEP_TOLERANCE * dx:
            raise SessionError(
                f"CARE-iso restores onto the XY voxel {dx:.3f} um; a step of "
                f"{step:.3f} um would feed the network differently sampled planes"
            )
        f.target_step = step
        if grid != f.grid:
            f.grid = grid
            self._touch()
        return [_grid_line(grid)]

    # ------------------------------------------------------------ 2. BLUR MODEL

    def estimate_blur(
        self,
        source: str = "data",
        optics: Optics | None = None,
        bead_path=None,
        bead_voxel_um=None,
    ) -> list[str]:
        """Estimate ``sigma_extra`` of every restored channel from one source.

        ``"data"`` fits level 0 of each channel (spec 2.1); ``"theoretical"``
        reduces the computed confocal PSF of ``optics`` with each channel's
        wavelengths (spec 2.2; refused naming a channel without wavelengths);
        ``"bead"`` reduces one bead stack for all (spec 2.3; its voxel size
        defaults to the stack's).  The first estimate of a channel becomes its
        chosen one.  A channel whose estimate fails keeps what it had and gets
        a line saying why.

        Returns
        -------
        list of str
            Failures, then one line per channel and source with its warnings.
        """
        f = self._need_file()
        if source not in BLUR_SOURCES:
            raise SessionError(
                f"blur source {source!r} unknown ({', '.join(BLUR_SOURCES)})"
            )
        chans, src = self._restored(), f.source
        if source == "data":
            work = [(ch, {"noise_matched": ch.noise is not None}) for ch in chans]
        elif source == "theoretical":
            optics = Optics() if optics is None else optics
            work = []
            for ch in chans:
                meta = src.channels[ch.index]
                inputs = optics.inputs(ch.index, meta.ex_nm, meta.em_nm)
                if not inputs:
                    raise SessionError(
                        f"{ch.label}: no excitation / emission wavelength for the "
                        "theoretical PSF -- enter them (nm)"
                    )
                work.append((ch, inputs))
        else:
            if bead_path is None:
                raise SessionError("the bead source needs bead_path (a 3D TIFF)")
            voxel = src.voxel_um if bead_voxel_um is None else bead_voxel_um
            bead = estimate_from_bead(bead_path, voxel)
            inputs = {"path": str(Path(bead_path).resolve()), "voxel_um": list(voxel)}
            work = [(ch, inputs) for ch in chans]

        lines, cache = [], {}
        for ch, inputs in work:
            try:
                if source == "data":
                    data = src.load(ch.index)
                    est = estimate_from_data(data, src.voxel_um, ch.norm, ch.noise)
                elif source == "theoretical":
                    key = tuple(inputs.values())
                    if key not in cache:
                        cache[key] = theoretical(inputs)
                    est = cache[key]
                else:
                    est = bead
            except CareIsoError as exc:
                lines.append(f"{ch.label}: {source} blur not estimated ({exc})")
                continue
            ch.blur[source], ch.inputs[source] = est, inputs
            ch.chosen = source if ch.chosen is None else ch.chosen
            self._touch()
        return lines + self._blur_table(f)

    @staticmethod
    def _blur_table(f: _File) -> list[str]:
        deconvolved, voxel = f.source.deconvolved, f.source.voxel_um
        return [line for ch in f.channels for line in ch.blur_lines(deconvolved, voxel)]

    def choose_blur(self, channel: int, source: str) -> list[str]:
        """Train channel ``channel`` for the estimate of ``source``.

        Returns
        -------
        list of str
            The blur table, and a line when the channel's model is now stale.
        """
        f = self._need_file()
        ch = self._channel(channel)
        if source not in ch.blur:
            raise SessionError(
                f"{ch.label}: no {source} blur estimate -- run {STEPS['blur']} with "
                f"source {source} first"
            )
        if ch.chosen != source:
            ch.chosen = source
            self._touch()
        lines = self._blur_table(f)
        if ch.stale(_geometry(f)):
            lines.append(
                f"{ch.label}: its model was made for sigma_extra "
                f"{ch.model.sigma_um:.3f} um -- run {STEPS['model']} again"
            )
        return lines

    def blur_figure(self) -> Figure:
        """Spectra of the data estimates: P_z, the model at the fit, P_x and P_y."""
        rows = [
            (
                ch.label,
                ch.blur["data"],
                {n: e.sigma_um for n, e in ch.blur.items() if n != "data"},
                ch.chosen,
            )
            for ch in self._need_file().channels
            if "data" in ch.blur and ch.blur["data"].plot
        ]
        if not rows:
            raise SessionError(
                f"no blur spectra to show -- run {STEPS['blur']} with source data"
            )
        return figures.blur_spectra(rows)

    # ------------------------------------------------------------ 3. TRAIN

    def train(
        self,
        settings: TrainSettings = TrainSettings(),
        progress: Callable[[str, int, int], None] | None = None,
    ) -> list[str]:
        """Train a model for every restored channel that needs one.

        An existing model is kept only when it is current (made for the chosen
        ``sigma_extra`` and the grid) and either was loaded with
        :meth:`load_model` or was trained with settings equal to ``settings``;
        every other channel is trained (``channel.fit`` on level 0) and saved
        to ``models/<name>_ch<k>_<stain>.pt``.  A channel whose training fails
        has no model afterwards; the others go on.

        Parameters
        ----------
        settings : TrainSettings
        progress : callable, optional
            ``progress("train ch <k> <stain>", epoch, max_epochs)``.

        Returns
        -------
        list of str
            One line per channel: epochs, best epoch, held-out PSNR / SSIM of
            CARE-iso and interpolation, the gain; or why its model was kept.
        """
        f = self._need_file()
        chans = self._restored()
        self._need_blur(chans)
        if not isinstance(settings, TrainSettings):
            raise SessionError("settings must be a TrainSettings")
        lines = []
        voxel = f.source.voxel_um
        for ch in chans:
            m = ch.model
            noise = choose_noise(
                ch.norm, ch.noise, ch.blur.get("data"), voxel, ch.sigma_um, settings
            )
            if m is not None and not ch.stale(_geometry(f)):
                if m.origin == "loaded":
                    lines.append(
                        f"{ch.label}: model kept: loaded ({m.path.name}, current); "
                        f"{held_text(m.record.held_out)} on its own training stack; "
                        f"{noise_text(m.record.noise)}"
                    )
                    continue
                if m.settings == settings and m.record.noise == noise.as_dict():
                    lines.append(
                        f"{ch.label}: model kept: same settings ({m.path.name} is up "
                        f"to date); {held_text(m.record.held_out)}; {noise.text()}"
                    )
                    continue
            vol = f.source.load(ch.index)
            try:
                result = fit(
                    vol,
                    voxel,
                    ch.norm,
                    noise.model,
                    ch.sigma_um,
                    settings,
                    self.device,
                    f"train {ch.label}",
                    progress,
                )
            except CareIsoError as exc:
                if ch.model is not None:
                    ch.model = None
                    self._touch()
                lines.append(f"{ch.label}: not trained ({exc}) -- no model")
                continue
            finally:
                del vol
            path = self._results() / "models"
            path /= f"{f.name}_ch{ch.index}_{rec.safe_name(ch.name)}.pt"
            ch.model = save_trained(path, result, settings, ch, f.grid, voxel, noise)
            self._touch()
            n = len(result.history)
            lines.append(
                f"{ch.label}: {n} epoch{'s' if n != 1 else ''} (best "
                f"{result.best_epoch}), {held_text(result.held_out.as_dict())}; "
                f"{result.seconds:.0f} s -> models/{path.name}; {noise.text()}"
            )
        return lines

    def load_model(self, channel: int, path) -> list[str]:
        """Reuse a saved model for a channel instead of training (spec 3.3).

        Refused in one line when the model's XY voxel or input Z step differ
        by more than 2 % or its ``sigma_extra`` by more than 15 % from this
        stack's; a refusal leaves the channel's model as it was.

        Returns
        -------
        list of str
            The model and the held-out test of its own training.
        """
        f = self._need_file()
        ch = self._channel(channel)
        if ch.norm is None:
            raise SessionError(f"{ch.label}: {EMPTY_NOTE}, nothing to restore")
        self._need_blur([ch])
        net, record = load_model(path, self.device)
        dz, _, dx = f.source.voxel_um
        check_reuse(record, dx, dz, ch.sigma_um)
        path = Path(path)
        digest = file_digest(path)
        ch.model = Model(net, record, path, digest, ch.sigma_um, (dz, dx), "loaded")
        self._touch()
        line = (
            f"{ch.label}: model {path.name} loaded (made for ch {record.channel} "
            f"{record.stain}: XY {record.xy_um:.3f} um, Z step {record.dz_in_um:.3f} "
            f"um, sigma_extra {record.sigma_extra_um:.3f} um); "
            f"{held_text(record.held_out)} on its own training stack"
        )
        if not ch.restore:
            line += f" -- restore is off for this channel ({STEPS['open']})"
        return [line]

    def loss_figure(self) -> Figure:
        """Training and validation loss per epoch of the trained channels."""
        rows = [
            (ch.label, ch.model.history, ch.model.record.best_epoch)
            for ch in self._need_file().channels
            if ch.model is not None and ch.model.history
        ]
        if not rows:
            raise SessionError(f"no loss curves -- run {STEPS['model']} first")
        return figures.loss_curves(rows)

    # ------------------------------------------------------------ 4. PREVIEW

    def preview(
        self,
        centre_um: tuple[float, float] | None = None,
        size_um: float = 100.0,
        channel: int | None = None,
    ) -> list[str]:
        """Restore a crop of one channel and measure the throughput.

        Parameters
        ----------
        centre_um : tuple of float, optional
            ``(y, x)`` in um measured from the centre of the first voxel (index
            times voxel size, as napari shows a layer scaled by the voxel size;
            not the file's world frame); default the centre of the bounding box
            of the channel's coarse foreground.
        size_um : float
            Edge of the crop in x and y (clipped to the stack); all of Z.
        channel : int, optional
            Default the first restored channel.

        Returns
        -------
        list of str
            The crop, the time and throughput, and the size line.
        """
        f = self._need_file()
        if channel is None:
            ch = self._restored()[0]
        else:
            ch = self._channel(channel)
            if ch.norm is None:
                raise SessionError(f"{ch.label}: {EMPTY_NOTE}")
            if not ch.restore:
                raise SessionError(
                    f"{ch.label} is not set to restore -- preview a restored channel "
                    f"({_labels(self._restored())}) or tick it in {STEPS['open']} "
                    f"and run {STEPS['blur']} and {STEPS['model']}"
                )
        self._need_blur([ch])
        self._need_models([ch])
        try:
            size = float(size_um)
        except (TypeError, ValueError):
            size = math.nan
        if not (math.isfinite(size) and size > 0):
            raise SessionError(f"crop size must be a positive number ({size_um!r})")
        try:
            cy, cx = ch.centre_um if centre_um is None else map(float, centre_um)
        except (TypeError, ValueError):
            raise SessionError(
                f"crop centre must be (y, x) in um ({centre_um!r})"
            ) from None
        src = f.source
        nz, ny, nx = src.shape_zyx
        _, dy, dx = src.voxel_um
        y0, y1 = _span(cy, size, dy, ny, "y")
        x0, x1 = _span(cx, size, dx, nx, "x")
        block = src.read(ch.index, (0, y0, x0), (nz, y1, x1))
        start = time.perf_counter()
        restored = restore_array(block, ch.model.net, ch.norm, f.grid, self.device)
        seconds = max(time.perf_counter() - start, 1e-9)
        self.throughput = f.grid.n_out * (y1 - y0) * (x1 - x0) / seconds
        origin = (0.0, y0 * dy, x0 * dx)
        interp = resample_z(block, f.grid)
        self._preview = _Preview(ch, interp, restored, f.grid, origin)
        lines = [
            f"preview {ch.label}: y {y0}-{y1}, x {x0}-{x1} px ({(y1 - y0) * dy:.1f} x "
            f"{(x1 - x0) * dx:.1f} um around y {cy:.1f}, x {cx:.1f} um), "
            f"{f.grid.n_out} output planes; {seconds:.1f} s, "
            f"{self.throughput:.3g} output voxels/s"
        ]
        try:
            lines.append(self.size_line())
        except CareIsoError as exc:
            lines.append(f"size: {exc}")
        return lines

    def _shown(self) -> tuple:
        """The preview's channel, maps, output voxel and tissue range."""
        if self._preview is None:
            raise SessionError(f"run {STEPS['preview']} first")
        pv = self._preview
        voxel = (pv.grid.dz_out, *self._need_file().source.voxel_um[1:])
        tissue = (pv.channel.norm.p_low, pv.channel.norm.p_high)
        return pv.channel, pv.interp, pv.restored, voxel, tissue

    def preview_figure(self) -> Figure:
        """XY / XZ / YZ of interpolation, CARE-iso, Laplace scale, disagreement."""
        ch, interp, restored, voxel, tissue = self._shown()
        return figures.preview_panels(ch.label, interp, restored, voxel, tissue)

    def preview_layers(self) -> list[ViewerLayer]:
        """The preview as napari layers: output voxel scale, translated to the crop.

        ``translate`` is the crop's first voxel in the stack's frame (from the
        centre of the first voxel), so a point picked on these layers is a
        valid ``centre_um`` of :meth:`preview`.
        """
        ch, interp, restored, voxel, tissue = self._shown()
        origin = self._preview.origin_um
        return figures.preview_layers(ch.name, interp, restored, voxel, tissue, origin)

    # ------------------------------------------------------------ 5. RESTORE

    def _plan(self, qc: bool):
        """Run plan (``plan_run`` with this ``qc`` and the networks' config)."""
        f = self._need_file()
        chans = self._restored()
        self._need_blur(chans)
        self._need_models(chans)
        jobs = [
            (
                ChannelJob(ch.index, ch.model.net, ch.norm)
                if ch.restore
                else ChannelJob(ch.index, None, None)
            )
            for ch in f.channels
        ]
        configs = [job.net.cfg for job in jobs if job.net is not None]
        cfg = max(configs, key=halo) if configs else NetConfig()  # the widest halo
        plan = plan_run(f.source, f.grid, jobs, f.results_dir, qc, cfg, self.throughput)
        return plan, jobs

    def size_line(self, qc: bool = False) -> str:
        """Output voxels, GB, disk, RAM and (after a preview) the expected time."""
        return self._plan(bool(qc))[0].line

    def _description(self) -> str:
        """``careiso: restored ch 0 Iba1 (sigma_extra 0.92 um; models ...)``."""
        chans = [ch for ch in self._file.channels if ch.restore]
        sigmas = ", ".join(f"{ch.sigma_um:.2f}" for ch in chans)
        models = ", ".join(ch.model.path.name for ch in chans)
        text = (
            f"careiso: restored {_labels(chans)} (sigma_extra {sigmas} um; models "
            f"{models})"
        )
        if len(chans) < len(self._file.channels):
            text += "; others interpolated"
        return text

    def run(
        self,
        qc: bool = False,
        thresholds: Thresholds | None = None,
        progress: Callable[[str, int, int], None] | None = None,
    ) -> list[str]:
        """Restore the stack, measure every channel, write output and record.

        Parameters
        ----------
        qc : bool
            Also write ``<name>_iso_qc.ims`` (Laplace scale and disagreement).
        thresholds : Thresholds, optional
            Verdict limits; default :attr:`thresholds` (those of the last run or
            of the loaded record).
        progress : callable, optional
            ``progress(stage, done, total)`` (stages of ``predict.run_restore``).

        Returns
        -------
        list of str
            The run, per channel the verdict and every trust measure, the limits,
            the description and the record file.
        """
        thresholds = self.thresholds if thresholds is None else thresholds
        if not isinstance(thresholds, Thresholds):
            raise SessionError("thresholds must be a Thresholds")
        qc = bool(qc)
        plan, jobs = self._plan(qc)
        if not plan.fits:
            raise SessionError(plan.line)
        f = self._file
        src, grid = f.source, f.grid
        results = self._results()
        out = results / f"{f.name}_iso.ims"
        qc_path = results / f"{f.name}_iso_qc.ims" if qc else None
        chans = [ch for ch in f.channels if ch.restore]
        targets = {ch.index: (ch.threshold, ch.norm) for ch in chans}
        meter = Meter(targets, grid, src, thresholds.disagreement_level)
        description = self._description()
        lowest = [psutil.virtual_memory().available]

        def step(stage: str, done: int, total: int) -> None:
            lowest[0] = min(lowest[0], psutil.virtual_memory().available)
            if progress is not None:
                progress(stage, done, total)

        result = run_restore(
            src,
            jobs,
            grid,
            out,
            plan,
            self.device,
            qc_path=qc_path,
            channel_names=[m.name for m in src.channels],
            channel_colors=[m.color for m in src.channels],
            description=description,
            measure_tile=meter.tile,
            measure=meter.stored,
            progress=step,
        )
        lowest[0] = min(lowest[0], psutil.virtual_memory().available)

        _, ny, nx = src.shape_zyx
        report = [
            f"{out.name}: {grid.n_out} x {ny} x {nx}, {len(f.channels)} channels "
            f"({len(chans)} restored) in {result.seconds:.0f} s on {self.device}; "
            f"{plan.n_tiles} tile(s) of {plan.tile} px per channel; lowest free RAM "
            f"{lowest[0] / GB:.1f} GB"
        ]
        if result.removed:
            report.append(
                "removed temporaries of killed runs: " + ", ".join(result.removed)
            )
        if qc_path is not None:
            report.append(f"QC file {qc_path.name}: Laplace scale and disagreement")
        qcs = {}
        for ch in f.channels:
            low, high = result.clipped[ch.index]
            clipped = f"clipped {100 * low:.3f} % low, {100 * high:.3f} % high"
            if ch.restore:
                held, own = ch.model.record.held_out, ch.model.origin == "loaded"
                measured = result.measures[ch.index]
                qcs[ch.index], lines = measures(
                    ch.label,
                    held,
                    own,
                    measured,
                    meter,
                    ch.index,
                    thresholds,
                    clipped,
                    ch.model.record.noise,
                )
                report.extend(lines)
            else:
                qcs[ch.index] = {}
                why = "empty or constant" if ch.norm is None else "restore off"
                report.append(f"{ch.label}: interpolated only ({why}); {clipped}")
            qcs[ch.index]["clipped"] = [low, high]
        report.append(_limits_line(thresholds))
        report.append(f"description: {description}")

        run_info = {
            "seconds": result.seconds,
            "device": str(self.device),
            "tiles": plan.n_tiles,
            "tile_px": plan.tile,
            "halo_px": plan.halo,
            "planned_ram_gb": plan.ram_gb,
            "lowest_free_ram_gb": lowest[0] / GB,
            "plan": plan.line,
            "output": str(out.resolve()),
            "description": description,
            "qc_scales": result.qc_scales,
        }
        if qc_path is not None:
            run_info["qc_file"] = str(qc_path.resolve())
        self.thresholds = thresholds
        self._last, self._stale = (run_info, report, qcs), False
        return report + [f"record {self._write_record()[0]}"]

    def _write_record(self) -> tuple[Path, str | None]:
        """Write ``<name>.careiso.json``; the file and a note on a stale run.

        The run section, report and QC are those of the last run (of this
        session or of the loaded record); without one, those of the record
        already on disk.  They describe the output on disk and are never
        dropped: when decisions changed since, they are written marked
        ``"stale": true`` and the note says so.
        """
        f = self._file
        path = self._results() / f"{f.name}.careiso.json"
        if self._last is not None:
            (run, report, qcs), stale = self._last, self._stale
        else:
            run, report, qcs = rec.run_section(path)
            stale = run is not None
        note = None
        if run is not None and stale:
            run = {**run, "stale": True}
            output = Path(str(run.get("output", f"{f.name}_iso.ims"))).name
            note = (
                "note: the run section, report and QC of the record describe the "
                f"earlier output {output}; decisions changed since -- run "
                f"{STEPS['run']} to restore with them"
            )
        record = rec.CareIsoRecord(
            FORMAT_VERSION,
            rec.timestamp(),
            rec.source_entry(f.source, f.name, f.voxel_override),
            {**rec.grid_entry(f.grid), "target_step": f.target_step},
            [rec.channel_entry(ch, qcs.get(ch.index)) for ch in f.channels],
            self.thresholds.as_dict(),
            run,
            list(report),
        )
        return rec.write_record(path, record), note

    def save(self) -> Path:
        """Write ``<name>.careiso.json`` without running.

        The run section of the output on disk is kept (marked stale when the
        decisions changed since); :meth:`save_lines` also says so.

        Returns
        -------
        pathlib.Path
        """
        self._need_file()
        return self._write_record()[0]

    def save_lines(self) -> list[str]:
        """:meth:`save`, as lines to show: the file, and a note on a stale run."""
        self._need_file()
        path, note = self._write_record()
        return [f"record {path}"] + ([note] if note else [])

    def load(self, path) -> list[str]:
        """Restore a session from a record: the source, choices, blur, models.

        The source is opened again (normalisation and noise come from the file
        as it is now); blur estimates come back without their plot data; a
        model comes back only while its file is the one the record describes.
        A record whose source no longer matches (shape, voxel size, dtype,
        channel names) is refused and the session stays as it was.

        The run section, report and QC of the record come back with it (they
        describe the output on disk), marked stale when anything could not be
        restored as recorded: a model missing, changed or made for another
        blur, a channel now empty, a source file modified since.

        Returns
        -------
        list of str
            The lines of 1. LOAD, notes, models restored, the blur table.
        """
        path = Path(path)
        saved = rec.read_record(path)
        if (saved.run or {}).get("kind") == "validation":
            raise SessionError(
                f"{path.name} is the record of a fine-Z validation "
                f"({STEPS['validate']}) -- load the record of a restoration"
            )
        try:
            src_path, name = saved.source["path"], saved.source["name"]
        except (KeyError, TypeError):
            raise SessionError(
                f"{path.name}: the record names no source file"
            ) from None
        new = self._opened(src_path, saved.source.get("voxel_override"), name)
        try:
            lines, changed = self._apply(saved, new, path)
            thresholds = Thresholds.from_dict(saved.thresholds)
        except BaseException:
            new.source.close()
            raise
        self.close()
        self._file, self.thresholds = new, thresholds
        if saved.run is not None:
            qcs = {cr.index: cr.qc for cr in saved.channels if cr.qc is not None}
            self._last = (saved.run, list(saved.report), qcs)
            self._stale = changed or bool(saved.run.get("stale", False))
        return self._open_lines(new) + lines

    def _apply(
        self, saved: rec.CareIsoRecord, f: _File, path: Path
    ) -> tuple[list[str], bool]:
        """Put the decisions of a record onto a freshly opened stack.

        Returns the lines and whether anything differs from the record.
        """
        src, recorded = f.source, saved.source
        file = Path(src.path).name
        have = [list(src.shape_zyx), list(src.voxel_um), str(src.dtype)]
        have += [[m.name for m in src.channels], list(range(len(src.channels)))]
        want = [recorded.get(k) for k in ("shape_zyx", "voxel_um", "dtype")]
        want += [recorded.get("channels"), [cr.index for cr in saved.channels]]
        if have != want:
            raise SessionError(
                f"{file} no longer matches {path.name} (shape, voxel size, dtype or "
                f"channel names differ) -- open it with {STEPS['open']}"
            )
        lines = []
        try:
            changed = Path(src.path).stat().st_mtime != recorded.get("mtime")
        except OSError:
            changed = False
        changed = changed and "mtime" in recorded
        if changed:
            lines.append(
                f"note: {file} was modified after {path.name} was written: "
                "normalisation and noise come from the file as it is now, blur "
                f"estimates and models from the record -- run {STEPS['blur']} and "
                f"{STEPS['model']} again if its data changed"
            )
        target = float(saved.grid.get("target_step", f.target_step))
        if target != f.target_step:
            f.grid = z_grid(src.shape_zyx[0], src.voxel_um[0], target)
            f.target_step = target
        for cr in saved.channels:
            ch = f.channels[int(cr.index)]
            if cr.restore and ch.norm is None:
                lines.append(f"{ch.label}: {EMPTY_NOTE} now, not restored")
                changed = True
            ch.restore = bool(cr.restore) and ch.norm is not None
            try:
                for source, entry in cr.blur.items():
                    ch.blur[source] = rec.blur_from_entry(source, entry)
                    ch.inputs[source] = dict(entry.get("inputs", {}))
            except (KeyError, TypeError, ValueError):
                raise SessionError(
                    f"{path.name}: unusable blur estimate of {ch.label}"
                ) from None
            if cr.chosen_blur in ch.blur:
                ch.chosen = cr.chosen_blur
            if cr.model_path:
                line, restored = self._restore_model(f, ch, cr)
                lines.append(line)
                changed = changed or not restored
        lines += [f"restored from {path.name}"] + self._blur_table(f)
        return lines, changed

    def _restore_model(
        self, f: _File, ch: ChannelState, cr: rec.ChannelRecord
    ) -> tuple[str, bool]:
        """A recorded model back onto its channel: a line, and whether usable."""
        again = f"run {STEPS['model']}"
        try:
            ch.model = rec.model_from_entry(cr.model_path, cr.model or {}, self.device)
        except CareIsoError as exc:
            return f"{ch.label}: {exc} -- {again}", False
        line = f"{ch.label}: model {ch.model.path.name} restored ({ch.model.origin})"
        if ch.stale(_geometry(f)):
            return (
                f"{line} -- made for another blur or voxel size: {again} again",
                False,
            )
        return line, True

    # ------------------------------------------------------------ 6. VALIDATE

    def validate(
        self,
        fine_path,
        dz_production: float,
        channels: Sequence[int],
        settings: TrainSettings = TrainSettings(),
        voxel_um=None,
        progress: Callable[[str, int, int], None] | None = None,
    ) -> list[str]:
        """Check the production path against a fine-Z stack (spec 5.1).

        :func:`careiso.validate.validate_fine_z` on the session's device with
        its thresholds: per channel blur from the coarse planes, training,
        restoration onto the fine grid, PSNR / SSIM / NRMSE of CARE-iso and of
        interpolation on the intermediate planes (data range ``p_high -
        p_low``), spectral excess, blur check, production guards and a
        threshold proposal (:attr:`proposed_thresholds`).  Writes ``<fine
        name>.careiso.json`` in the fine stack's results folder; the open stack
        of steps 1-5 is not touched.

        Returns
        -------
        list of str
        """
        result = validate_fine_z(
            fine_path,
            dz_production,
            channels,
            settings,
            self.device,
            self.thresholds,
            voxel_um=voxel_um,
            progress=progress,
        )
        self.proposed_thresholds = result.proposed
        self._validated = list(result.spectra)
        self._validation_ran = True
        return list(result.lines)

    def validation_figure(self) -> Figure:
        """Spectral excess against the fine stack of CARE-iso and interpolation."""
        if not self._validated:
            if self._validation_ran:
                raise SessionError(
                    "no channel of the last validation was scored -- nothing to plot"
                )
            raise SessionError(f"run {STEPS['validate']} first")
        return figures.validation_spectra(self._validated, TRUE_EXCESS_LIMIT)


def _voxel_note(file_um: Sequence[float], entered_um: Sequence[float]) -> str | None:
    """The line naming a file voxel size that differs from the entered one.

    ``None`` when every axis agrees within ``VOXEL_MISMATCH`` or the entered
    size is incomplete (an axis not a positive number: nothing entered).
    """
    try:
        entered = [float(v) for v in entered_um]
    except (TypeError, ValueError):
        return None
    if len(entered) != 3 or not all(math.isfinite(v) and v > 0 for v in entered):
        return None
    file = [float(v) for v in file_um]
    if all(abs(f - e) <= VOXEL_MISMATCH * f for f, e in zip(file, entered)):
        return None
    return (
        f"file voxel {' x '.join(f'{v:.3f}' for v in file)} um differs from the "
        f"entered {' x '.join(f'{v:.3f}' for v in entered)} um -- using the file's "
        "(switch to 'as entered' to override)"
    )


def _limits_line(th: Thresholds) -> str:
    """The verdict limits of a run, provisional until a fine-Z validation."""
    line = (
        f"verdict limits: gain > {th.min_gain_db:g} dB, spectral excess <= "
        f"{th.max_excess:g}, disagreement <= {100.0 * th.max_disagreement:g} % of "
        f"the foreground (above {th.disagreement_level:g} x tissue range)"
    )
    if th == Thresholds():
        line += f" -- provisional until {STEPS['validate']}"
    return line
