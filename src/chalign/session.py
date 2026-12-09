"""
src/chalign/session.py
State of one channel-alignment session, driven by
``notebooks/X_channel_alignment.ipynb``.

The notebook holds widgets and calls these methods; everything it shows is
computed here.  Results are written to
``<workspace>/X_channel_alignment/<file stem>/``:

* ``displacement_map.csv`` -- one row per (block, moving channel): position,
  displacement, confidence, outcome, geometry descriptors;
* ``displacement_map.json`` -- file, channels with wavelengths, all
  parameters, measurement noise, model tables and physical summaries;
* ``plots/*.png`` -- the figures, when saved.
"""

from __future__ import annotations

import json
import math
import platform
import re
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

import fusion_pipeline as fp

from . import blockmatch as bm
from . import descriptors as ds
from . import diagnose as dg
from . import export as ex
from . import fiducials as fd
from . import field as fl
from . import psf as psfm
from . import warp
from . import spots as sp
from .volume import MUVI_CHANNELS, ChannelInfo, ImsVolume

NOTEBOOK = "X_channel_alignment"
RESULT_NAME = "displacement_map"
MIN_PSF_INLIERS = 150          # below this, PSF tuning scores are noise-dominated
FIDUCIAL_NAME = "fiducials"
# coarse blocks per inlier a prior fit needs: about a third of the coarse blocks
# pass cleaning (knee crop: 128 of 391 at block 200 um, 5 of 15 at block 320 um)
MIN_BLOCKS_PER_INLIER = 3


# quick-path verdict: 3D held-out error of the field over the 3D measurement noise
# of the map (1 = the field explains everything the measurement resolves)
VERDICT_OK = 1.5
VERDICT_USABLE = 3.0
DET_RANGE = (0.8, 1.25)      # det(J) outside: the field folds or compresses tissue
# whole-level previews above this are refused (float32: ~2 GB; knee crop: level 1
# passes, level 0 at 2.4 Gvoxel does not); Review ROI shows full resolution in a box
PREVIEW_MAX_VOXELS = 512_000_000
# coarse (block, max shift) um tried in turn on volumes too thin for the default
COARSE_LADDER = ((300.0, 60.0), (200.0, 40.0), (120.0, 24.0))


@dataclass
class Verdict:
    """Quality of one channel's alignment: ``level`` is ``"ok"``, ``"usable"``,
    ``"check"`` or ``"failed"``; ``text`` says why and where to look next."""

    level: str
    text: str


@dataclass
class AlignmentReport:
    """What :meth:`ChannelAlignmentSession.run_alignment` did: one line per
    step and channel, and a verdict per moving channel."""

    lines: list[str]
    verdicts: dict[int, Verdict]


def psf_choice(psf: str | Sequence[float] | None) -> str | tuple[float, float] | None:
    """The ``psf`` argument of :meth:`ChannelAlignmentSession.run_alignment`, checked:
    ``"auto"``, None (also ``"none"``) or a signed ``(z_um, xy_um)`` blur."""
    wrong = f"psf must be 'auto', 'none' or (z_um, xy_um), not {psf!r}"
    if psf is None:
        return None
    if isinstance(psf, str):
        key = psf.strip().lower()
        if key in ("auto", "none"):
            return "auto" if key == "auto" else None
        raise ValueError(wrong)
    vals = tuple(float(v) for v in psf)
    if len(vals) != 2:
        raise ValueError(wrong)
    return vals


def verdict(field_report: dict | None, noise_um: Sequence[float],
            prior_kind: str) -> Verdict:
    """Judge a fitted field by its held-out blocks against the map's measurement noise.

    Parameters
    ----------
    field_report : dict or None
        ``field.fit_channel`` report; None when the fit was refused.
    noise_um : (z, y, x)
        Measurement noise of the map (``blockmatch.measurement_noise``).
    prior_kind : {"affine", "translation", "none"}
    """
    if field_report is None:
        return Verdict("failed", "too few inliers for a field -- see D2 (representation, "
                                 "block size)")
    pooled = field_report.get("holdout_cv")          # every block scored once
    held = (pooled or field_report.get("holdout", {})).get("block", {})
    num = float(np.linalg.norm(held.get("robust_sd_um", [np.nan] * 3)))
    den = float(np.linalg.norm(np.asarray(noise_um, float)))
    ratio = num / den if held.get("n", 0) and den > 0 else float("nan")
    if not np.isfinite(ratio):
        level, text = "check", ("unscored: no held-out blocks -- see D4 explore"
                                if not held.get("n", 0) else
                                "unscored: no noise estimate (too few non-overlapping "
                                "inlier pairs) -- see D4 explore")
    else:
        score = f"held-out / noise {ratio:.1f}" + (f", {held['n']} blocks" if pooled else "")
        if ratio <= VERDICT_OK:
            level, text = "ok", f"at noise level ({score}) -- ready to export (step 3)"
        elif ratio <= VERDICT_USABLE:
            level, text = "usable", (f"local structure remains ({score}) -- see D5 diagnose "
                                     "/ D8 field fit")
        else:
            level, text = "check", (f"field does not explain the map ({score}) -- see D4 "
                                    "explore")
    warnings = []
    if prior_kind == "translation":
        warnings.append("translation prior only -- see D1")
    elif prior_kind == "none":
        warnings.append("no prior -- see D1")
    lo, hi = field_report.get("jacobian_det_min"), field_report.get("jacobian_det_max")
    if lo is not None and hi is not None and (lo < DET_RANGE[0] or hi > DET_RANGE[1]):
        warnings.append(f"det(J) {lo:.2f}-{hi:.2f}: the field folds or compresses tissue")
    return Verdict(level, "; ".join([text, *warnings]))


@dataclass
class MaskParams:
    """Specimen mask on a coarse pyramid level."""

    target_um: float = 15.0
    smooth_um: float = 30.0
    closing_um: float = 60.0
    fill_holes: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def coarse_defaults() -> bm.MatchParams:
    """Coarse pass for the prior: a few um per voxel, large blocks, wide search."""
    return bm.MatchParams(level=2, block_um=(300.0, 300.0, 300.0),
                          spacing_um=(100.0, 100.0, 100.0), max_shift_um=60.0,
                          smooth_um=4.0, highpass_um=60.0, representation="gradient",
                          gradient_um=6.0, max_blocks=600)


def fine_defaults() -> bm.MatchParams:
    """Full-resolution pass around the prior: level 0, 110 um blocks, +-8 um search,
    1500 blocks (spacing: resolve with ``with_auto_spacing``)."""
    return bm.MatchParams(level=0, block_um=(110.0, 110.0, 110.0),
                          spacing_um=(110.0, 110.0, 110.0), max_shift_um=8.0,
                          whitening=0.8, smooth_um=1.0, highpass_um=25.0,
                          representation="log", gradient_um=1.5, max_zero_fraction=0.02,
                          max_blocks=1500)


def auto_radius(clean: bm.CleanParams, spacing_um) -> bm.CleanParams:
    """Neighbourhood radius 0 means 1.75 grid spacings."""
    if clean.neighbour_radius_um > 0:
        return clean
    return replace(clean, neighbour_radius_um=1.75 * float(np.max(spacing_um)))


@dataclass
class ChannelAlignmentSession:
    """One file, one reference channel, any number of moving channels."""

    volume: ImsVolume | None = None
    ref_channel: int = 0
    moving_channels: list[int] = field(default_factory=list)
    geometry: ds.AcquisitionGeometry = field(default_factory=ds.AcquisitionGeometry)
    mask_params: MaskParams = field(default_factory=MaskParams)
    match_params: bm.MatchParams = field(default_factory=bm.MatchParams)
    clean_params: bm.CleanParams = field(default_factory=bm.CleanParams)
    prior_params: bm.MatchParams = field(default_factory=coarse_defaults)
    prior_model: str = "affine"
    priors: dict = field(default_factory=dict)
    prior_table: pd.DataFrame | None = None
    use_prior: bool = True
    backend: str = "auto"                 # block matching: auto / processes / threads
    mask: np.ndarray | None = None
    mask_level: int | None = None
    mask_source: tuple | None = None      # mask settings and channels the mask came from
    grid: pd.DataFrame | None = None
    raw: pd.DataFrame | None = None
    table: pd.DataFrame | None = None
    noise: dict = field(default_factory=dict)
    diagnoses: dict = field(default_factory=dict)
    # phase 2: PSF matching and fiducials
    psf_tune_params: psfm.PsfTuneParams = field(default_factory=psfm.PsfTuneParams)
    psf_blur: dict = field(default_factory=dict)          # channel -> signed (z, xy) um
    psf_tables: dict = field(default_factory=dict)
    use_psf_blur: bool = True
    spot_params: sp.SpotParams = field(default_factory=sp.SpotParams)
    fid_params: fd.FiducialParams = field(default_factory=fd.FiducialParams)
    spots: dict = field(default_factory=dict)
    fiducials: dict = field(default_factory=dict)         # channel -> match table
    fid_models: dict = field(default_factory=dict)        # channel -> AffinePrior
    fid_reports: dict = field(default_factory=dict)
    fid_diagnoses: dict = field(default_factory=dict)
    # phase 3: fitted fields
    field_params: fl.FieldParams = field(default_factory=fl.FieldParams)
    fields: dict = field(default_factory=dict)            # channel -> SplineField
    field_reports: dict = field(default_factory=dict)
    field_cv: dict = field(default_factory=dict)
    field_measurements: dict = field(default_factory=dict)
    out_dir: Path | None = None
    viewer: object = None
    log: list[str] = field(default_factory=list)

    # -- loading --------------------------------------------------------------

    def open(self, path: str | Path, out_dir: str | Path | None = None) -> None:
        """Open a file; forget everything computed for a previous one."""
        if self.volume is not None:
            self.volume.close()
        bm.shutdown_workers()                  # worker processes hold the old file
        self.volume = ImsVolume(path)
        self.mask = self.grid = self.raw = self.table = self.prior_table = None
        self.mask_source = None
        self.noise, self.diagnoses, self.priors = {}, {}, {}
        self.psf_blur, self.psf_tables, self.spots, self.fiducials = {}, {}, {}, {}
        self.fid_models, self.fid_reports, self.fid_diagnoses = {}, {}, {}
        self.fields, self.field_reports, self.field_cv, self.field_measurements = {}, {}, {}, {}
        if out_dir is not None:
            self.out_dir = Path(out_dir) / self.volume.path.stem

    def require(self, *what: str) -> None:
        needs = {
            "volume": (self.volume, "load a file (step 1)"),
            "mask": (self.mask, "build the specimen mask (step 1, or run step 2)"),
            "raw": (self.raw, "measure the displacement map (step 2, or D2)"),
            "table": (self.table, "measure the displacement map (step 2, or D2)"),
        }
        missing = [msg for key in what for obj, msg in [needs[key]] if obj is None]
        if missing:
            raise RuntimeError("; ".join(missing))

    @property
    def channels(self) -> list[ChannelInfo]:
        return self.volume.channels if self.volume is not None else []

    def assign_wavelengths(self, channel: int, line: int) -> ChannelInfo:
        """Set the wavelengths of *channel* to one lightsheet line.

        *line* is a key of ``volume.MUVI_CHANNELS`` (0-3: 488 / 561 / 642 /
        785 nm excitation with the matching emission band); a negative value
        reverts to the wavelengths inferred from the file.  The values are
        recorded with the results only.
        """
        self.require("volume")
        c, line = int(channel), int(line)
        if line < 0:
            ch = replace(self.volume.inferred_channels[c])
        else:
            ex, em = MUVI_CHANNELS[line]
            ch = replace(self.volume.channels[c], ex_nm=float(ex), em_nm=float(em),
                         source="user")
        self.volume.channels[c] = ch
        return ch

    def restore_wavelengths(self, records: Sequence[dict]) -> None:
        """Re-apply user-assigned wavelengths from saved channel records."""
        self.require("volume")
        for rec in records:
            c = int(rec["index"])
            if rec.get("source") == "user" and c < len(self.volume.channels):
                self.volume.channels[c] = replace(
                    self.volume.channels[c], ex_nm=rec.get("ex_nm"), em_nm=rec.get("em_nm"),
                    source="user")

    def describe_file(self) -> list[str]:
        v = self.volume
        lines = [f"{v.path.name}"]
        for d in v.levels:
            n = np.prod(d["shape_zyx"]) * v.n_channels
            lines.append(
                f"  level {d['level']}: {' x '.join(str(s) for s in d['shape_zyx'])} voxels, "
                f"{' x '.join(f'{x:.3f}' for x in d['voxel_um'])} um "
                f"({n / 1e9:.2f} Gvoxel all channels)")
        ext = v.extent_um(0)
        lines.append(f"  extent z, y, x: {ext[0]:.0f} x {ext[1]:.0f} x {ext[2]:.0f} um")
        return lines

    # -- mask -----------------------------------------------------------------

    def build_mask(self, channels: Sequence[int] | None = None,
                   log: Callable[[str], None] = print) -> dict:
        """Specimen mask from the mean of percentile-normalised channels."""
        self.require("volume")
        p = self.mask_params
        level = self.volume.pick_level(p.target_um)
        channels = list(channels) if channels else [self.ref_channel, *self.moving_channels]
        acc = None
        for c in channels:
            vol = self.volume.load(c, level).astype(np.float32)
            hi = float(np.percentile(vol[vol > 0], 99.5)) if (vol > 0).any() else 1.0
            vol /= max(hi, 1e-6)
            acc = vol if acc is None else acc + vol
        acc /= len(channels)
        voxel = self.volume.voxel(level)
        mask, thr = fp.specimen_mask(acc, voxel_um=voxel, smooth_um=p.smooth_um,
                                     closing_um=p.closing_um, fill_holes=p.fill_holes)
        self.mask, self.mask_level = mask, level
        self.mask_source = self._mask_key(channels)
        frac = float(mask.mean())
        vol_mm3 = float(mask.sum() * np.prod(voxel) / 1e9)
        log(f"specimen mask on level {level} ({' x '.join(f'{x:.1f}' for x in voxel)} um): "
            f"{100 * frac:.1f}% of the volume, {vol_mm3:.2f} mm3")
        return {"level": level, "fraction": frac, "volume_mm3": vol_mm3}

    def _mask_key(self, channels: Sequence[int] | None = None) -> tuple:
        chans = channels if channels else [self.ref_channel, *self.moving_channels]
        return (tuple(sorted(asdict(self.mask_params).items())),
                tuple(int(c) for c in chans))

    def mask_is_current(self) -> bool:
        """A mask exists and was built from the current mask settings and channels
        (a mask set from outside, with no such record, counts as current)."""
        if self.mask is None:
            return False
        return self.mask_source is None or self.mask_source == self._mask_key()

    @property
    def mask_voxel(self) -> np.ndarray:
        return self.volume.voxel(self.mask_level)

    @property
    def mask_origin(self) -> np.ndarray:
        return self.volume.origin(self.mask_level)

    # -- coarse prior ---------------------------------------------------------

    @property
    def centre_um(self) -> np.ndarray:
        return self.volume.origin(0) + self.volume.extent_um(0) / 2.0

    def with_auto_spacing(self, params: bm.MatchParams) -> bm.MatchParams:
        """*params* with the spacing that fits about ``max_blocks`` blocks in the
        specimen mask (see ``blockmatch.auto_spacing``)."""
        self.require("volume", "mask")
        s = bm.auto_spacing(self.volume, params, self.mask, self.mask_voxel,
                            self.mask_origin)
        return replace(params, spacing_um=(s, s, s))

    def estimate_prior(self, workers: int | None = None,
                       progress: Callable[[int, int], None] | None = None) -> list[str]:
        """Coarse block matching and a robust smooth fit per moving channel.

        The fit becomes the search centre of the fine pass, so the fine search
        range only has to cover the deviation from it.
        """
        self.require("volume", "mask")
        if not self.moving_channels:
            raise RuntimeError("select at least one moving channel")
        p = self.prior_params
        grid = bm.plan_grid(self.volume, p, self.mask, self.mask_voxel, self.mask_origin)
        lines = [f"coarse pass: level {p.level}, {len(grid)} blocks of "
                 f"{' x '.join(f'{v:.0f}' for v in p.block_um)} um inside the specimen"]
        need = bm.MIN_PRIOR_INLIERS[self.prior_model]
        if len(grid) < MIN_BLOCKS_PER_INLIER * need:
            ext = " x ".join(f"{v:.0f}" for v in self.volume.extent_um(0))
            lines.append(f"  WARNING: only {len(grid)} blocks fit the specimen ({ext} um); an "
                         f"{self.prior_model} prior needs {need} inliers and typically a third "
                         "of the blocks pass -- reduce Spacing (Block only for an axis "
                         "thinner than ~0.5 mm, keeping it ~5x Max shift)")
        raw = bm.measure(self.volume, grid, self.ref_channel, self.moving_channels, p,
                         workers=workers, progress=progress, backend=self.backend,
                         log=print)
        table = bm.clean(raw, auto_radius(self.clean_params, p.spacing_um), p.max_shift_um)
        self.prior_table = table
        self.priors = {}
        for c in self.moving_channels:
            d = table[table["channel"] == c]
            rejected = d.loc[~d["inlier"], "reject"].value_counts()
            lines.append(f"  ch{c}: {int(d['inlier'].sum())}/{len(d)} inlier blocks"
                         + ("; rejected: " + ", ".join(f"{why} {n}" for why, n in
                                                      rejected.items())
                            if len(rejected) else ""))
            prior = None
            for model in dict.fromkeys((self.prior_model, "translation")):
                try:
                    prior = bm.fit_prior(d, self.centre_um, model)
                    break
                except ValueError as exc:
                    lines.append(f"        {exc}")
            if prior is None:
                lines[-1] += " -- no prior, fine search starts at zero"
                continue
            if model != self.prior_model:
                lines[-1] += " -- translation prior instead"
            self.priors[int(c)] = prior
            t, g = prior.coef[0], prior.coef[1:4]
            lines.append(f"        offset at centre z, y, x {t[0]:+.2f} {t[1]:+.2f} "
                         f"{t[2]:+.2f} um")
            if model == "affine":
                lines.append("        gradient (um/mm), rows d/dz d/dy d/dx, cols uz uy ux: "
                             + "; ".join(" ".join(f"{v:+.2f}" for v in row) for row in g))
        self.log.extend(lines)
        return lines

    # -- measurement ----------------------------------------------------------

    def plan(self) -> pd.DataFrame:
        self.require("volume", "mask")
        self.grid = bm.plan_grid(self.volume, self.match_params, self.mask,
                                 self.mask_voxel, self.mask_origin)
        return self.grid

    def plan_summary(self) -> list[str]:
        g = self.grid
        p = self.match_params
        voxel = self.volume.voxel(p.level)
        n = np.array([g["n_z"].iloc[0], g["n_y"].iloc[0], g["n_x"].iloc[0]]) if len(g) \
            else bm.block_voxels(p.block_um, voxel)
        itemsize = np.dtype(self.volume.read(self.ref_channel, p.level, (0, 0, 0),
                                             (1, 1, 1)).dtype).itemsize
        reads = len(g) * (1 + len(self.moving_channels)) * np.prod(n) * itemsize
        lines = [f"{len(g)} blocks of {n[0]} x {n[1]} x {n[2]} voxels at level {p.level} "
                 f"({' x '.join(f'{b * v:.0f}' for b, v in zip(n, voxel))} um), "
                 f"{len(self.moving_channels)} moving channel(s): ~{reads / 1e9:.1f} GB read"]
        for issue in bm.check_params(p, voxel):
            lines.append("WARNING: " + issue)
        return lines

    def measure(self, workers: int | None = None,
                progress: Callable[[int, int], None] | None = None) -> pd.DataFrame:
        """Block matching on the planned grid, then cleaning and description."""
        self.require("volume", "mask")
        if not self.moving_channels:
            raise RuntimeError("select at least one moving channel")
        if self.ref_channel in self.moving_channels:
            raise RuntimeError("the reference channel cannot also be a moving channel")
        if self.grid is None:
            self.plan()
        t0 = time.time()
        priors = self.priors if self.use_prior else None
        self.raw = bm.measure(self.volume, self.grid, self.ref_channel,
                              self.moving_channels, self.match_params,
                              workers=workers, progress=progress, priors=priors,
                              blur=self.blur_dict(), backend=self.backend, log=print)
        self.log.append(f"measured {len(self.grid)} blocks in {time.time() - t0:.0f} s")
        self.reclean()
        return self.table

    def reclean(self) -> pd.DataFrame:
        """Re-run outlier rejection and geometry description (cheap)."""
        self.require("volume", "mask", "raw")
        clean = auto_radius(self.clean_params, self.match_params.spacing_um)
        table = bm.clean(self.raw, clean, self.match_params.max_shift_um)
        table = ds.describe(table, self.mask, self.mask_voxel, self.mask_origin,
                            self.geometry, self.volume.extent_um(0))
        self.table = table
        self.noise = {int(c): bm.measurement_noise(table[table["channel"] == c],
                                                   self.match_params.block_um,
                                                   self.centre_um)
                      for c in self.moving_channels}
        self.diagnoses = {}
        return table

    def describe_again(self) -> None:
        """Recompute geometry columns after changing the acquisition geometry."""
        self.require("table")
        self.table = ds.describe(self.table, self.mask, self.mask_voxel, self.mask_origin,
                                 self.geometry, self.volume.extent_um(0))
        self.diagnoses = {}

    def counts(self) -> pd.DataFrame:
        self.require("table")
        return bm.summary_counts(self.table)

    def channel_lines(self, channel: int) -> list[str]:
        """Inlier statistics of one channel."""
        d = self.table[(self.table["channel"] == channel) & self.table["inlier"]]
        if not len(d):
            return [f"ch{channel}: no inlier blocks"]
        disp = d[bm.DISP_COLS].to_numpy(float)
        med = np.median(disp, axis=0)
        p95 = np.percentile(np.linalg.norm(disp, axis=1), 95)
        sig = self.noise.get(int(channel), {}).get("sigma_um", [np.nan] * 3)
        return [
            f"ch{channel} {self.volume.channels[channel].name}: {len(d)} inlier blocks",
            f"  median displacement z, y, x: {med[0]:+.2f} {med[1]:+.2f} {med[2]:+.2f} um; "
            f"95th percentile |u| {p95:.2f} um",
            f"  ncc after shift: median {d['ncc_after'].median():.2f} "
            f"(before {d['ncc_before'].median():.2f}); "
            f"measurement noise z, y, x: {sig[0]:.2f} {sig[1]:.2f} {sig[2]:.2f} um",
        ]

    # -- PSF matching ---------------------------------------------------------

    def blur_dict(self) -> dict | None:
        """``{channel: (ref_sigma, mov_sigma)}`` for block matching, or None."""
        if not self.use_psf_blur or not self.psf_blur:
            return None
        return {int(c): psfm.blur_pair(*zxy) for c, zxy in self.psf_blur.items()}

    def psf_lines(self) -> list[str]:
        if not self.psf_blur:
            return ["no PSF matching (tune it in D7, or every channel is used as is)"]
        return [f"ch{c}: {psfm.describe(*zxy)}" for c, zxy in sorted(self.psf_blur.items())]

    def set_psf_blur(self, z_um: float, xy_um: float,
                     channels: Sequence[int] | None = None) -> list[str]:
        """Set the PSF-matching blur by hand (signed: + blurs the reference)."""
        for c in (channels or self.moving_channels):
            self.psf_blur[int(c)] = (float(z_um), float(xy_um))
        self.log.append("PSF matching set manually: " + "; ".join(self.psf_lines()))
        return self.psf_lines()

    def tune_psf(self, workers: int | None = None,
                 log: Callable[[str], None] = print,
                 channels: Sequence[int] | None = None,
                 seed_from_fiducials: bool = True,
                 progress: Callable[[int, int], None] | None = None) -> dict:
        """Coordinate search for the PSF-matching blur of every moving channel.

        Uses the fine-pass parameters and grid (D2) on a subset of
        blocks, with the prior; starts from the fiducial estimate when one
        exists.
        """
        self.require("volume", "mask")
        if self.grid is None:
            self.plan()
        clean = auto_radius(self.clean_params, self.match_params.spacing_um)
        for c in (self.moving_channels if channels is None else channels):
            start = (0.0, 0.0)
            est = psfm.from_fiducials(self.fid_reports.get(int(c), {}).get("psf")) \
                if seed_from_fiducials else None
            if est is not None:
                start = (round(est[0] * 2) / 2, round(est[1] * 2) / 2)
                log(f"ch{c}: fiducial estimate {psfm.describe(*est)}")
            log(f"ch{c}: scoring blurs on {min(len(self.grid), self.psf_tune_params.max_blocks)}"
                " blocks")
            best, table = psfm.tune(
                self.volume, self.grid, self.ref_channel, int(c), self.match_params, clean,
                self.centre_um, self.psf_tune_params,
                prior=self.priors.get(int(c)) if self.use_prior else None,
                start=start, workers=workers, log=log, backend=self.backend,
                progress=progress)
            self.psf_tables[int(c)] = table
            if not np.isfinite(table["cv_robust_um"]).any():
                self.psf_blur.pop(int(c), None)
                continue
            self.psf_blur[int(c)] = tuple(float(v) for v in best)
            base = table[(table["z_um"] == 0) & (table["xy_um"] == 0)]
            b = table.iloc[0]
            gain = f" (none: {base['cv_robust_um'].iloc[0]:.3f} um)" if len(base) else ""
            log(f"ch{c}: best {psfm.describe(*best)} -> residual "
                f"{b['cv_robust_um']:.3f} um{gain}")
            if int(table["inliers"].median()) < MIN_PSF_INLIERS:
                log(f"  WARNING: only ~{int(table['inliers'].median())} inlier blocks scored "
                    "each candidate; the choice is uncertain (on the knee crop a 60-block "
                    "tuning picked the opposite of the full-volume optimum). Prefer the "
                    "setting tuned on a larger volume of the same acquisition (Set manually).")
        self.log.append("PSF matching: " + "; ".join(self.psf_lines()))
        return self.psf_blur

    # -- quick path ---------------------------------------------------------------

    def prior_kind(self, channel: int) -> str:
        """``"affine"``, ``"translation"`` or ``"none"`` for a channel's prior."""
        prior = self.priors.get(int(channel))
        if prior is None:
            return "none"
        coef = getattr(prior, "coef", None)
        if coef is not None and not np.asarray(coef)[1:].any():
            return "translation"
        return "affine"

    def coarse_for_specimen(self) -> tuple[bm.MatchParams, str | None]:
        """Coarse-pass defaults on the ~3.5 um level, with a smaller block where
        the volume is too thin for the default one (block, then max shift at a
        fifth of it: 300 / 60, 200 / 40, 120 / 24 um).

        Returns the parameters and a report note when the block was reduced.
        """
        self.require("volume")
        base = replace(coarse_defaults(), level=self.volume.pick_level(3.5))
        voxel = self.volume.voxel(base.level)
        shape = self.volume.shape(base.level)
        extent = shape * voxel
        for block, shift in COARSE_LADDER:
            p = replace(base, block_um=(block,) * 3, max_shift_um=shift)
            n = bm.block_voxels(p.block_um, voxel)
            if (n + 2 * bm.margin_voxels(p, voxel, n) <= shape).all() \
                    and not bm.check_params(p, voxel):
                if block == COARSE_LADDER[0][0]:
                    return p, None
                axis = "zyx"[int(np.argmin(extent))]
                return p, (f"coarse block {block:.0f} um / max shift {shift:.0f} um: the "
                           f"volume is {np.min(extent) / 1000:.2f} mm along {axis}")
        raise RuntimeError(f"the volume ({' x '.join(f'{v:.0f}' for v in extent)} um) is "
                           "too thin for a coarse prior, even with 120 um blocks -- see D1")

    def run_alignment(self, psf: str | tuple[float, float] | None = "auto",
                      coarse: bm.MatchParams | None = None,
                      fine: bm.MatchParams | None = None,
                      field: fl.FieldParams | None = None,
                      workers: int | None = None,
                      progress: Callable[[str, int, int], None] | None = None,
                      log: Callable[[str], None] = print) -> AlignmentReport:
        """Quick path: mask, coarse prior, fine map, PSF matching, field, verdict.

        Uses the channels, geometry and mask settings of the session and the
        library defaults (``coarse_defaults``, ``fine_defaults``,
        ``FieldParams``), both grids with automatic spacing; *coarse*, *fine*
        and *field* override the defaults.  Starts clean: the prior and the
        PSF matching of an earlier run or of the diagnostic sections are
        replaced.

        Parameters
        ----------
        psf : "auto", (z_um, xy_um) or None
            ``"auto"`` tunes each channel whose first map has at least
            ``MIN_PSF_INLIERS`` inlier blocks, on a subset sized to hold about
            1.5 times that many, and skips the others; a pair sets that blur
            (positive blurs the reference); None matches the channels as they
            are.
        progress : callable, optional
            ``progress(stage, done, total)``, stage ``"prior"``, ``"map"``,
            ``"psf"`` (candidate blurs scored) or ``"map (PSF matched)"``.
        log : callable
            Receives every report line as it is produced.

        Returns
        -------
        AlignmentReport
        """
        self.require("volume")
        if not self.moving_channels:
            raise RuntimeError("select at least one moving channel (step 1)")
        psf = psf_choice(psf)
        lines: list[str] = []

        def say(label: str, text: str) -> None:
            lines.append(f"{label:<8}{text}")
            log(lines[-1])

        def stage(name: str):
            if progress is None:
                return None
            return lambda done, total: progress(name, done, total)

        def quiet(_msg: str) -> None:
            return None

        moving = [int(c) for c in self.moving_channels]
        # start clean: nothing the diagnostic sections set reaches the quick path
        self.priors, self.psf_blur, self.psf_tables = {}, {}, {}
        self.use_prior = self.use_psf_blur = True
        self.prior_model = "affine"
        self.clean_params = bm.CleanParams()
        self.psf_tune_params = psfm.PsfTuneParams()

        if not self.mask_is_current():
            info = self.build_mask(log=quiet)
            say("mask", f"level {info['level']} ({np.mean(self.mask_voxel):.0f} um): "
                        f"{100 * info['fraction']:.0f}% of the volume, "
                        f"{info['volume_mm3']:.2f} mm3")
        else:
            say("mask", f"existing mask on level {self.mask_level}: "
                        f"{100 * self.mask.mean():.0f}% of the volume")

        if coarse is None:
            coarse, note = self.coarse_for_specimen()
            if note:
                say("prior", note)
        self.prior_params = self.with_auto_spacing(coarse)
        if len(bm.plan_grid(self.volume, self.prior_params, self.mask, self.mask_voxel,
                            self.mask_origin)) == 0:
            raise RuntimeError("no coarse block fits inside the specimen mask -- check the "
                               "mask (step 1) or see D1")
        spacing = self.prior_params.spacing_um[0]
        for line in self.estimate_prior(workers=workers, progress=stage("prior")):
            if "WARNING" in line:
                say("prior", line.strip())
        for c in moving:
            d = self.prior_table[self.prior_table["channel"] == c]
            n_in, kind = int(d["inlier"].sum()), self.prior_kind(c)
            if kind == "none":
                say("prior", f"ch{c}: none -- {n_in} of {len(d)} blocks are inliers (auto "
                             f"spacing {spacing:.0f} um); the fine search starts at zero")
            else:
                t = self.priors[c].coef[0]
                say("prior", f"ch{c}: {kind} from {n_in} of {len(d)} blocks (auto spacing "
                             f"{spacing:.0f} um); offset z {t[0]:+.1f}, y {t[1]:+.1f}, "
                             f"x {t[2]:+.1f} um")

        self.match_params = self.with_auto_spacing(fine or fine_defaults())
        self.grid = None
        self.plan()
        if len(self.grid) == 0:
            raise RuntimeError("no block of the map fits inside the specimen mask -- check "
                               "the mask (step 1) or see D2")
        self.measure(workers=workers, progress=stage("map"))
        if psf == "auto":
            for c in moving:
                d = self.table[self.table["channel"] == c]
                n_in = int(d["inlier"].sum())
                if n_in < MIN_PSF_INLIERS:
                    say("psf", f"ch{c}: skipped -- {n_in} inliers, {MIN_PSF_INLIERS} needed "
                               "to tune (enter a known value, e.g. 4, -1 for 561/642)")
                    continue
                subset = min(len(self.grid),
                             math.ceil(1.5 * MIN_PSF_INLIERS * len(d) / n_in))
                self.psf_tune_params = replace(self.psf_tune_params, max_blocks=subset)
                self.tune_psf(workers=workers, log=quiet, channels=[c],
                              seed_from_fiducials=False, progress=stage("psf"))
                if c in self.psf_blur:
                    say("psf", f"ch{c}: tuned on {subset} blocks -- "
                               f"{psfm.describe(*self.psf_blur[c])}")
                else:
                    say("psf", f"ch{c}: not tuned -- the candidates could not be scored")
        elif psf is not None:
            self.set_psf_blur(float(psf[0]), float(psf[1]))
            for c in moving:
                say("psf", f"ch{c}: set -- {psfm.describe(*self.psf_blur[c])}")
        if any(np.any(np.asarray(v, float) != 0) for v in self.psf_blur.values()):
            self.measure(workers=workers, progress=stage("map (PSF matched)"))
        spacing = self.match_params.spacing_um[0]
        for c in moving:
            d = self.table[self.table["channel"] == c]
            noise = self.noise.get(c, {}).get("sigma_um", [np.nan] * 3)
            say("map", f"ch{c}: {len(d)} blocks (auto spacing {spacing:.0f} um), "
                       f"{int(d['inlier'].sum())} inliers; noise z {noise[0]:.2f}, "
                       f"y {noise[1]:.2f}, x {noise[2]:.2f} um")

        # fiducials are not part of the quick path (D6 / D8 bring them in)
        self.field_params = replace(field or fl.FieldParams(), use_fiducials=False)
        messages: list[str] = []
        self.fit_fields(log=messages.append)
        for c in moving:
            report = self.field_reports.get(c)
            if report is None:
                why = [m.split(": ", 1)[1] for m in messages if m.startswith(f"ch{c}: ")]
                say("field", f"ch{c}: not fitted -- {why[-1] if why else 'no measurements'}")
                continue
            meas = fl.measurements(self.table, None, c, False)
            report["holdout_cv"] = fl.blocked_holdout(
                meas, self.centre_um, self.field_params,
                self.noise.get(c, {}).get("sigma_um"))
            held = report["holdout_cv"]["block"]
            sd = held["robust_sd_um"]
            say("field", f"ch{c}: held-out z {sd[0]:.2f}, y {sd[1]:.2f}, x {sd[2]:.2f} um "
                         f"(all {held['n']} blocks, {report['holdout_cv']['folds']} folds); "
                         f"det(J) {report['jacobian_det_min']:.2f}-"
                         f"{report['jacobian_det_max']:.2f}")

        verdicts = {}
        for c in moving:
            verdicts[c] = verdict(self.field_reports.get(c),
                                  self.noise.get(c, {}).get("sigma_um", [np.nan] * 3),
                                  self.prior_kind(c))
            say("verdict", f"ch{c}: {verdicts[c].text}")
        self.log.append("run alignment: " + "; ".join(
            f"ch{c} {v.level}" for c, v in verdicts.items()))
        return AlignmentReport(lines, verdicts)

    # -- fiducials --------------------------------------------------------------

    def collect_fiducials(self, workers: int | None = None,
                          progress: Callable[[int, int], None] | None = None,
                          log: Callable[[str], None] = print) -> dict:
        """Spots in every channel, matched per moving channel (see fiducials.py)."""
        self.require("volume", "mask")
        f = self.fid_params
        grid_params = bm.MatchParams(level=f.level, block_um=f.block_um,
                                     spacing_um=f.spacing_um, max_blocks=f.max_blocks,
                                     max_shift_um=f.match_radius_um, seed=f.seed)
        grid = bm.plan_grid(self.volume, grid_params, self.mask, self.mask_voxel,
                            self.mask_origin)
        log(f"{len(grid)} blocks of {' x '.join(f'{v:.0f}' for v in f.block_um)} um "
            f"at level {f.level}")
        t0 = time.time()
        priors = self.priors if self.use_prior else None
        self.spots = fd.collect(self.volume, grid, self.ref_channel, self.moving_channels,
                                f, self.spot_params, priors, workers=workers,
                                progress=progress)
        log(f"spots collected in {time.time() - t0:.0f} s")
        for c, df in self.spots.items():
            if len(df):
                log(f"  ch{c}: {len(df)} spots, median sigma z, y, x "
                    f"{' '.join(f'{v:.2f}' for v in df[['sz_um', 'sy_um', 'sx_um']].median())} um")
        self.fiducials, self.fid_models, self.fid_reports = {}, {}, {}
        for c in self.moving_channels:
            table, model, lines = fd.match_channel(
                self.spots.get(self.ref_channel, pd.DataFrame()),
                self.spots.get(int(c), pd.DataFrame()), int(c), self.centre_um, f,
                priors.get(int(c)) if priors else None)
            for line in lines:
                log(line)
            if len(table):
                table = ds.describe(table, self.mask, self.mask_voxel, self.mask_origin,
                                    self.geometry, self.volume.extent_um(0))
            self.fiducials[int(c)] = table
            report = {"pairs": int(len(table)),
                      "chance": float(table.attrs.get("chance", np.nan)),
                      "inliers": int(table["inlier"].sum()) if len(table) else 0}
            if model is not None:
                self.fid_models[int(c)] = model
                report["holdout"] = fd.holdout_report(table, model)
                report["psf"] = fd.psf_difference(table)
                h = report["holdout"]
                if h.get("n", 0):
                    log(f"  held-out fiducials ({h['n']}) under the fiducial affine: median "
                        f"{h['median_um']:.2f} um, 95th pct {h['p95_um']:.2f} um, robust SD "
                        f"z {h['robust_sd_um'][0]:.2f}, y {h['robust_sd_um'][1]:.2f}, "
                        f"x {h['robust_sd_um'][2]:.2f} um")
                if int(c) in self.diagnoses:
                    hb = fd.holdout_report(table, self.diagnoses[int(c)].affine_model())
                    report["holdout_block_affine"] = hb
                    if hb.get("n", 0):
                        log(f"  same fiducials under the block-map affine (D5): "
                            f"median {hb['median_um']:.2f} um, 95th pct {hb['p95_um']:.2f} um")
                ps = report["psf"]
                if "delta_um2" in ps:
                    log(f"  PSF difference s_mov^2 - s_ref^2 (z, y, x): "
                        f"{' '.join(f'{v:+.2f}' for v in ps['delta_um2'])} um2 -> blur "
                        f"{psfm.describe(*psfm.from_fiducials(ps))}")
            if report["pairs"] and report["pairs"] < 3 * max(report["chance"], 1.0):
                log(f"  WARNING: ch{c} matches are not clearly above chance -- this channel "
                    "pair shares few point-like structures; rely on block matching")
            self.fid_reports[int(c)] = report
        self.log.append("fiducials: " + "; ".join(
            f"ch{c} {r['inliers']} inliers (chance {r['chance']:.1f})"
            for c, r in self.fid_reports.items()))
        return self.fid_reports

    def fiducials_as_prior(self) -> list[str]:
        """Use the fiducial affine fits as the search centre of the fine pass."""
        lines = []
        for c, m in self.fid_models.items():
            self.priors[int(c)] = m
            lines.append(f"ch{c}: prior <- fiducial affine (offset z, y, x "
                         f"{' '.join(f'{v:+.2f}' for v in m.coef[0])} um)")
        return lines or ["no fiducial models"]

    def diagnose_fiducials(self, fold_um: float = 300.0, tolerance: float = 0.05,
                           log: Callable[[str], None] = print) -> dict:
        """Model ladder on the training fiducials (held-out ones excluded)."""
        ext = self.volume.extent_um(0)
        half_field = float(np.max(ext[1:])) / 2.0 / 1000.0
        self.fid_diagnoses = {}
        for c, table in self.fiducials.items():
            train = table[table["inlier"] & ~table["holdout"]] if len(table) else table
            if len(train) < 12:
                log(f"ch{c}: {len(train)} training fiducials -- too few for a model ladder")
                continue
            try:
                self.fid_diagnoses[int(c)] = dg.diagnose(
                    train.assign(inlier=True), self.centre_um, half_field,
                    tiled=self.geometry.tile_pitch_um is not None, fold_um=fold_um,
                    tolerance=tolerance, seed=self.fid_params.seed)
            except (ValueError, KeyError, IndexError) as exc:
                log(f"ch{c}: {exc}")
        return self.fid_diagnoses

    # -- field fit ------------------------------------------------------------

    def fit_fields(self, log: Callable[[str], None] = print) -> dict:
        """Affine + B-spline field per moving channel from the block map (and
        the fiducials, when enabled); scored on held-out measurements."""
        self.require("table")
        self.fields, self.field_reports, self.field_cv = {}, {}, {}
        for c in self.moving_channels:
            meas = fl.measurements(self.table, self._fiducial_table(),
                                   int(c), self.field_params.use_fiducials)
            n_src = meas["source"].value_counts().to_dict() if len(meas) else {}
            log(f"ch{c}: " + ", ".join(f"{n} {s}s" for s, n in n_src.items()))
            noise = self.noise.get(int(c), {}).get("sigma_um")
            try:
                fld, table, cv, report = fl.fit_channel(meas, self.centre_um,
                                                        self.field_params, noise, log=log)
            except ValueError as exc:
                log(f"ch{c}: {exc}")
                continue
            self.fields[int(c)] = fld
            self.field_reports[int(c)] = report
            self.field_cv[int(c)] = cv
            self.field_measurements[int(c)] = table
            for line in fl.report_lines(int(c), report):
                log(line)
        self.log.append("fields: " + "; ".join(
            f"ch{c} lambda {r['lambda']:g}" for c, r in self.field_reports.items()))
        return self.fields

    def fields_as_prior(self) -> list[str]:
        """Use the fitted fields as the search centre of the next fine pass.

        The refinement loop for pixel-level accuracy: with the field as prior
        the residual is small, so the fine pass can run on the full grid
        (raise Max blocks) with a small Max shift; fit the field again on
        that denser map.
        """
        lines = []
        for c, fld in self.fields.items():
            self.priors[int(c)] = fld
            lines.append(f"ch{c}: prior <- fitted field (lambda {fld.info.get('lambda')})")
        return lines or ["no fitted fields"]

    # -- export -----------------------------------------------------------------

    def export_path(self, addition: str = "aligned") -> Path:
        """``<stem>_<addition>.ims`` in the notebook's results folder.  Characters
        other than letters, digits and ``_ + -`` in *addition* become ``-``; an
        addition with nothing left becomes ``aligned``."""
        self.require("volume")
        base = self.out_dir.parent if self.out_dir is not None else self.volume.path.parent
        add = re.sub(r"[^A-Za-z0-9_+-]+", "-", addition).strip("-_ ") or "aligned"
        return base / f"{self.volume.path.stem}_{add}.ims"

    def export_rows(self) -> list[dict]:
        """Default output table: every channel of the file, the reference and
        the channels with a field ticked, each moving channel on its own field."""
        self.require("volume")
        rows = []
        for ch in self.channels:
            own = int(ch.index) in self.fields
            rows.append({"channel": int(ch.index), "name": ch.name,
                         "include": ch.index == self.ref_channel or own,
                         "field_of": int(ch.index) if own else None})
        return rows

    def roi_from_points(self, pts_um: np.ndarray, level: int) -> tuple | None:
        """Index box (lo, hi) at *level* spanning napari points (um), or None."""
        pts = np.asarray(pts_um, float).reshape(-1, 3)
        if len(pts) < 2:
            return None
        lo = np.floor(self.volume.um_to_index(level, pts.min(0))).astype(int)
        hi = np.ceil(self.volume.um_to_index(level, pts.max(0))).astype(int) + 1
        shape = self.volume.shape(level)
        return np.clip(lo, 0, shape - 1), np.clip(hi, 1, shape)

    def export(self, rows: Sequence[dict], out_path: str | Path, level: int = 0,
               roi_idx: tuple | None = None, order: int = 1,
               n_threads: int | None = None,
               progress: Callable[[int, int], None] | None = None) -> Path:
        """Write the aligned channels (see ``export.export_aligned``)."""
        self.require("volume")
        chans = []
        for r in rows:
            if not r.get("include"):
                continue
            f_of = r.get("field_of")
            if f_of is not None and int(f_of) not in self.fields:
                raise RuntimeError(f"no field for ch{f_of} -- fit it in D8")
            chans.append(ex.ExportChannel(int(r["channel"]),
                                          self.fields[int(f_of)] if f_of is not None else None,
                                          r.get("name", ""), None if f_of is None else int(f_of)))
        sidecar = {
            "reference_channel": self.ref_channel,
            "results_folder": str(self.out_dir) if self.out_dir else None,
            "psf_blur": {str(c): list(v) for c, v in self.psf_blur.items()},
            "field_reports": {str(c): r for c, r in self.field_reports.items()},
            "channels_info": [c.to_dict() for c in self.channels],
        }
        t0 = time.time()
        out = ex.export_aligned(self.volume.path, out_path, chans, level=level, roi_idx=roi_idx,
                                order=order, n_threads=n_threads, progress=progress,
                                sidecar=sidecar)
        self.log.append(f"exported {Path(out).name} ({len(chans)} channels, level {level}) "
                        f"in {time.time() - t0:.0f} s")
        return Path(out)

    def _fiducial_table(self) -> pd.DataFrame | None:
        tabs = [t for t in self.fiducials.values() if len(t)]
        return pd.concat(tabs, ignore_index=True) if tabs else None

    def check_box(self, channel: int, centre_um, size_um, level: int = 0) -> dict:
        """Reference, unaligned and aligned moving data of one box."""
        self.require("volume")
        if int(channel) not in self.fields:
            raise RuntimeError(f"no field for ch{channel} -- fit it first")
        return warp.check_box(self.volume, self.ref_channel, int(channel),
                              self.fields[int(channel)], centre_um, size_um, level)

    def check_preview_level(self, level: int) -> None:
        """Refuse a whole-level preview too large to resample and show."""
        self.require("volume")
        n = int(np.prod(self.volume.shape(level), dtype=np.int64))
        if n > PREVIEW_MAX_VOXELS:
            raise RuntimeError(f"level {level} holds {n / 1e6:.0f} Mvoxel per channel -- "
                               "choose a coarser preview level (Review ROI shows full "
                               "resolution in a box)")

    def aligned_preview(self, channel: int, level: int) -> tuple:
        """A whole (coarse) level of the moving channel through its field."""
        self.require("volume")
        if int(channel) not in self.fields:
            raise RuntimeError(f"no field for ch{channel} -- fit it first")
        self.check_preview_level(level)
        shape = self.volume.shape(level)
        data = warp.warp_region(self.volume, int(channel), level, (0, 0, 0), shape,
                                self.fields[int(channel)])
        return data, tuple(self.volume.voxel(level)), tuple(self.volume.origin(level))

    # -- diagnosis ------------------------------------------------------------

    def diagnose(self, fold_um: float = 300.0, tolerance: float = 0.05,
                 log: Callable[[str], None] = print) -> dict:
        """Model ladder per moving channel; channels with too few inliers are
        reported through *log* and skipped."""
        self.require("table")
        ext = self.volume.extent_um(0)
        centre = self.centre_um
        if self.geometry.tile_pitch_um is not None:
            half_field = float(np.max(self.geometry.tile_pitch_um)) / 2.0 / 1000.0
        else:
            half_field = float(np.max(ext[1:])) / 2.0 / 1000.0
        self.diagnoses = {}
        for c in self.moving_channels:
            d = self.table[self.table["channel"] == c]
            try:
                self.diagnoses[int(c)] = dg.diagnose(
                    d, centre, half_field, tiled=self.geometry.tile_pitch_um is not None,
                    fold_um=fold_um, tolerance=tolerance, seed=self.match_params.seed)
            except ValueError as exc:
                log(f"ch{c}: {exc} -- relax the cleaning or measure more blocks")
        return self.diagnoses

    # -- persistence ----------------------------------------------------------

    def save(self, figures: dict | None = None) -> Path:
        """Write the table, the metadata and optional figures."""
        self.require("table")
        if self.out_dir is None:
            raise RuntimeError("no output folder -- load the file through step 1")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        csv = self.out_dir / f"{RESULT_NAME}.csv"
        self.table.to_csv(csv, index=False)
        if self.fiducials:
            pd.concat([t for t in self.fiducials.values() if len(t)] or [pd.DataFrame()],
                      ignore_index=True).to_csv(self.out_dir / f"{FIDUCIAL_NAME}.csv",
                                                index=False)
        for c, fld in self.fields.items():
            fld.save(self.out_dir / f"field_ch{c}.json")
        meta = {
            "file": str(self.volume.path),
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "reference_channel": self.ref_channel,
            "moving_channels": self.moving_channels,
            "channels": [c.to_dict() for c in self.volume.channels],
            "levels": self.volume.levels,
            "geometry": self.geometry.to_dict(),
            "mask": {**self.mask_params.to_dict(), "level": self.mask_level},
            "match": self.match_params.to_dict(),
            "clean": self.clean_params.to_dict(),
            "prior": {"params": self.prior_params.to_dict(), "model": self.prior_model,
                      "used": self.use_prior,
                      "fits": {str(c): p.to_dict() for c, p in self.priors.items()}},
            "noise": self.noise,
            "psf": {"params": self.psf_tune_params.to_dict(), "used": self.use_psf_blur,
                    "blur": {str(c): list(v) for c, v in self.psf_blur.items()},
                    "tables": {str(c): t.to_dict(orient="records")
                               for c, t in self.psf_tables.items()}},
            "fiducials": {"spot": self.spot_params.to_dict(),
                          "params": self.fid_params.to_dict(),
                          "reports": {str(c): r for c, r in self.fid_reports.items()},
                          "models": {str(c): m.to_dict() for c, m in self.fid_models.items()}},
            "field": {"params": self.field_params.to_dict(),
                      "reports": {str(c): r for c, r in self.field_reports.items()},
                      "cv": {str(c): t.to_dict(orient="records")
                             for c, t in self.field_cv.items()}},
            "diagnosis": {str(c): {"recommended": d.recommended, "summary": d.summary,
                                   "table": d.table.to_dict(orient="records"),
                                   "coefficients": d.coefficients}
                          for c, d in self.diagnoses.items()},
            "log": self.log,
            "versions": _versions(),
        }
        (self.out_dir / f"{RESULT_NAME}.json").write_text(
            json.dumps(meta, indent=2, default=_json_default), encoding="utf-8")
        if figures:
            plots = self.out_dir / "plots"
            plots.mkdir(exist_ok=True)
            for name, fig in figures.items():
                fig.savefig(plots / f"{name}.png", dpi=150)
        return csv

    def load_results(self, folder: str | Path | None = None) -> dict:
        """Restore a saved displacement map (the file must already be open)."""
        self.require("volume")
        folder = Path(folder) if folder else self.out_dir
        meta = json.loads((folder / f"{RESULT_NAME}.json").read_text(encoding="utf-8"))
        if Path(meta["file"]).name != self.volume.path.name:
            raise RuntimeError(f"saved results belong to {Path(meta['file']).name}")
        self.restore_wavelengths(meta.get("channels", []))
        self.ref_channel = int(meta["reference_channel"])
        self.moving_channels = [int(c) for c in meta["moving_channels"]]
        geo = dict(meta["geometry"])
        if geo.get("tile_pitch_um") is not None:
            geo["tile_pitch_um"] = tuple(geo["tile_pitch_um"])
        geo["tile_offset_um"] = tuple(geo.get("tile_offset_um", (0.0, 0.0)))
        self.geometry = ds.AcquisitionGeometry(**geo)
        mp = dict(meta["match"])
        for k in ("block_um", "spacing_um"):
            mp[k] = tuple(mp[k])
        self.match_params = bm.MatchParams(**mp)
        self.clean_params = bm.CleanParams(**meta["clean"])
        prior = meta.get("prior")
        if prior:
            pp = dict(prior["params"])
            for k in ("block_um", "spacing_um"):
                pp[k] = tuple(pp[k])
            self.prior_params = bm.MatchParams(**pp)
            self.prior_model = prior["model"]
            self.use_prior = bool(prior.get("used", True))
            self.priors = {int(c): bm.AffinePrior.from_dict(d)
                           for c, d in prior["fits"].items()}
        ps = meta.get("psf")
        if ps:
            self.psf_tune_params = psfm.PsfTuneParams(**{
                k: tuple(v) if isinstance(v, list) else v for k, v in ps["params"].items()})
            self.use_psf_blur = bool(ps.get("used", True))
            self.psf_blur = {int(c): tuple(v) for c, v in ps["blur"].items()}
            self.psf_tables = {int(c): pd.DataFrame(t) for c, t in ps.get("tables", {}).items()}
        fm = meta.get("fiducials")
        if fm:
            self.spot_params = sp.SpotParams(**{
                k: tuple(v) if isinstance(v, list) else v for k, v in fm["spot"].items()})
            self.fid_params = fd.FiducialParams(**{
                k: tuple(v) if isinstance(v, list) else v for k, v in fm["params"].items()})
            self.fid_reports = {int(c): r for c, r in fm.get("reports", {}).items()}
            self.fid_models = {int(c): bm.AffinePrior.from_dict(d)
                               for c, d in fm.get("models", {}).items()}
            fcsv = folder / f"{FIDUCIAL_NAME}.csv"
            if fcsv.exists():
                ft = pd.read_csv(fcsv)
                self.fiducials = {int(c): g.reset_index(drop=True)
                                  for c, g in ft.groupby("channel")}
        fm = meta.get("field")
        if fm:
            self.field_params = fl.FieldParams(**{
                k: tuple(v) if isinstance(v, list) else v for k, v in fm["params"].items()})
            self.field_reports = {int(c): r for c, r in fm.get("reports", {}).items()}
            self.field_cv = {int(c): pd.DataFrame(t) for c, t in fm.get("cv", {}).items()}
            self.fields = {}
            for c in self.field_reports:
                fpath = folder / f"field_ch{c}.json"
                if fpath.exists():
                    self.fields[int(c)] = fl.SplineField.load(fpath)
        mask_meta = dict(meta["mask"])
        mask_meta.pop("level", None)
        self.mask_params = MaskParams(**mask_meta)
        self.build_mask(log=lambda _msg: None)
        table = pd.read_csv(folder / f"{RESULT_NAME}.csv")
        keep = [c for c in table.columns if c not in ("inlier", "reject")]
        self.raw = table[keep[:keep.index("status") + 1]] if "status" in keep else table
        self.reclean()
        return meta


def _versions() -> dict:
    import importlib

    out = {"python": platform.python_version(), "machine": platform.node()}
    for name in ("numpy", "scipy", "pandas", "h5py", "napari", "SimpleITK"):
        try:
            out[name] = importlib.import_module(name).__version__
        except Exception:
            pass
    return out


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


# ----------------------------------------------------------------------------
# Notebook helpers (formatting and parsing only)
# ----------------------------------------------------------------------------

def parse_triplet(text: str, name: str = "value") -> tuple[float, float, float]:
    """``"80"`` -> (80, 80, 80); ``"120, 80, 80"`` -> (120, 80, 80) as z, y, x."""
    parts = [p for p in str(text).replace(";", ",").split(",") if p.strip()]
    try:
        vals = [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"{name}: '{text}' is not one number or three (z, y, x)") from exc
    if len(vals) == 1:
        return (vals[0],) * 3
    if len(vals) == 3:
        return tuple(vals)
    raise ValueError(f"{name}: '{text}' is not one number or three (z, y, x)")


def parse_pair(text: str, name: str = "value") -> tuple[float, float] | None:
    """Blank -> None; ``"2900"`` -> (2900, 2900); ``"2900, 2100"`` -> (y, x)."""
    parts = [p for p in str(text).replace(";", ",").split(",") if p.strip()]
    if not parts:
        return None
    try:
        vals = [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"{name}: '{text}' is not one number or two (y, x)") from exc
    if len(vals) == 1:
        return (vals[0], vals[0])
    if len(vals) == 2:
        return (vals[0], vals[1])
    raise ValueError(f"{name}: '{text}' is not one number or two (y, x)")


def parse_blur(text: str) -> tuple[float, float] | None:
    """Known PSF blur ``"z, xy"`` (um, signed; positive blurs the reference):
    blank -> None; anything but two numbers is an error."""
    parts = [p for p in str(text).replace(";", ",").split(",") if p.strip()]
    if not parts:
        return None
    try:
        vals = [float(p) for p in parts]
    except ValueError:
        vals = []
    if len(vals) != 2:
        raise ValueError(f"PSF blur '{text}': enter two numbers, z, xy (um), e.g. 4, -1")
    return vals[0], vals[1]


def parse_spacing(text: str, name: str = "Spacing") -> tuple[float, float, float] | None:
    """``"auto"`` -> None (automatic spacing), else :func:`parse_triplet`."""
    return None if str(text).strip().lower() == "auto" else parse_triplet(text, name)


def level_options(volume: ImsVolume) -> list[tuple[str, int]]:
    return [(f"L{d['level']} ({np.mean(d['voxel_um']):.2f} um)", d["level"])
            for d in volume.levels]


def channel_table_html(channels: Sequence[ChannelInfo]) -> str:
    """HTML table of the file's channels and wavelengths."""
    def nm(v):
        return f"{v:.0f}" if v else "-"

    rows = "".join(
        f"<tr><td>{c.index}</td><td>{c.name}</td><td>{nm(c.ex_nm)}</td>"
        f"<td>{nm(c.em_nm)}</td><td>{c.source or '-'}</td></tr>" for c in channels)
    return ("<table style='border-collapse:collapse;font-size:12px'>"
            "<tr><th>ch</th><th>name</th><th>ex (nm)</th><th>em (nm)</th>"
            f"<th>wavelengths from</th></tr>{rows}</table>")


def wavelength_options() -> list[tuple[str, int]]:
    """Dropdown options for :meth:`ChannelAlignmentSession.assign_wavelengths`:
    ``("as inferred", -1)``, then one ``"ex / em nm"`` entry per lightsheet line."""
    return [("as inferred", -1)] + [(f"{ex:.0f} / {em:.0f} nm", line)
                                    for line, (ex, em) in sorted(MUVI_CHANNELS.items())]


def assigned_line(channel: ChannelInfo) -> int:
    """The lightsheet line a channel was assigned to, -1 when not assigned."""
    if channel.source == "user":
        for line, (ex, em) in MUVI_CHANNELS.items():
            if (channel.ex_nm, channel.em_nm) == (ex, em):
                return line
    return -1


def suggest_check_centre(session: ChannelAlignmentSession, channel: int) -> np.ndarray:
    """Where a full-resolution check is most informative: the well-correlated
    measurement with the largest local (spline) correction of the field."""
    fld = session.fields.get(int(channel))
    meas = session.field_measurements.get(int(channel))
    if fld is None or meas is None or not len(meas):
        return session.centre_um
    # among measurements with at least median quality (shared structure to see)
    good = meas[meas["quality"] >= meas["quality"].median()]
    pos = good[bm.POS_COLS].to_numpy(float)
    local = np.linalg.norm(fld.local_part(pos), axis=1)
    return pos[int(np.argmax(local))]
