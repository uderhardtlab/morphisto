"""Fine-Z validation of CARE-iso against a gold-standard stack (spec 5.1).

A stack of the same optics and stains acquired at a fine Z step ``s_f`` gives
the truth on the planes a production acquisition skips.  Its planes ``0, k,
2k, ...`` (``k = round(dz_production / s_f)``) are what a coarse acquisition
records; they go through the production path of :mod:`careiso.channel` --
analysis, blur from the data, training -- and are restored onto the fine grid.
Per channel the result is scored on the intermediate planes against the fine
stack and against linear interpolation, the axial spectral excess against the
fine stack is measured, the blur estimated on the coarse stack is set beside
the same fit on the fine stack (both values and their difference, not judged),
the production guards run on the restored stack, and thresholds for the guards
are proposed.  The record goes to ``<fine name>.careiso.json`` in the fine
stack's results folder.  Frames: um, axes (z, y, x).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from careiso import FORMAT_VERSION, CareIsoError, quality
from careiso.blur import estimate_from_data
from careiso.channel import (
    Analysis,
    analyse,
    choose_noise,
    fit,
    fmt,
    held_text,
    verdict_line,
)
from careiso.geometry import ZGrid, resample_z, z_grid
from careiso.noise import foreground
from careiso.predict import restore_array
from careiso.quality import Thresholds, ValidationError
from careiso.record import (
    RESULTS_FOLDER,
    CareIsoRecord,
    ChannelRecord,
    blur_entry,
    grid_entry,
    safe_name,
    source_entry,
    timestamp,
    write_record,
)
from careiso.source import Source, array_source, open_source
from careiso.train import TrainSettings


@dataclass(frozen=True)
class Validation:
    """Outcome of :func:`validate_fine_z`.

    Attributes
    ----------
    lines : list of str
        Report lines, the record file last.
    proposed : Thresholds or None
        Limits every scored channel passes, or ``None`` (the lines say why).
    spectra : list of tuple
        Per scored channel ``(label, excess of CARE-iso, excess of
        interpolation)`` against the fine stack (``None`` when not measured).
    record : Path
        The record file.
    """

    lines: list
    proposed: Thresholds | None
    spectra: list
    record: Path


def validate_fine_z(
    fine_path,
    dz_production: float,
    channels: Sequence[int],
    settings: TrainSettings,
    device: torch.device,
    thresholds: Thresholds,
    voxel_um=None,
    progress: Callable[[str, int, int], None] | None = None,
) -> Validation:
    """Run the production path on the coarse planes of a fine stack and score it.

    Parameters
    ----------
    fine_path : str or Path
        The fine-Z stack (``.ims``, or TIFF with ``voxel_um``).
    dz_production : float
        Z step of the production stacks (um); ``k s_f`` within 1 %.
    channels : sequence of int
        Channels to validate.
    settings : TrainSettings
        Training settings of the production path.
    device : torch.device
        Where training and restoration run.
    thresholds : Thresholds
        Limits of the production guards on the restored stack.
    voxel_um : sequence of float, optional
        ``(dz, dy, dx)`` of the fine stack, as for ``open_source``.
    progress : callable, optional
        ``progress("validate ch <k> <stain>", epoch, max_epochs)``.

    Returns
    -------
    Validation

    Raises
    ------
    CareIsoError
        One line: an unreadable file, a fine step that does not divide the
        production step (``quality.coarse_planes``), unknown channels.  A
        channel that cannot be scored is reported and the others go on.
    """
    try:
        dz_prod = float(dz_production)
    except (TypeError, ValueError):
        raise ValidationError(
            f"production step must be a number ({dz_production!r})"
        ) from None
    if not isinstance(settings, TrainSettings):
        raise ValidationError("settings must be a TrainSettings")
    start = time.perf_counter()
    with open_source(fine_path, voxel_um) as fine:
        nz = fine.shape_zyx[0]
        s_f = fine.voxel_um[0]
        k, keep, n_trunc = quality.coarse_planes(nz, s_f, dz_prod)
        grid = z_grid(len(keep), k * s_f, s_f)
        picked = _picked(channels, fine)
        lines = [
            f"fine-Z {Path(fine.path).name}: {nz} planes at {s_f:.4g} um; coarse "
            f"stack = planes 0, {k}, {2 * k}, ... ({len(keep)} planes at "
            f"{k * s_f:.4g} um, production step {dz_prod:.4g} um); scored on the "
            f"{n_trunc - len(keep)} planes in between"
        ]
        records, proposals, spectra, unscored = {}, {}, [], []
        notes = {c: "not validated" for c in range(len(fine.channels))}
        for c in picked:
            label = f"ch {c} {fine.channels[c].name}"
            try:
                scored = _score(
                    fine,
                    c,
                    label,
                    k,
                    keep,
                    n_trunc,
                    grid,
                    settings,
                    device,
                    thresholds,
                    progress,
                )
            except CareIsoError as exc:
                notes[c] = f"not scored ({exc})"
                lines.append(f"{label}: {notes[c]}")
                unscored.append(label)
                continue
            channel_lines, records[c], proposals[label], excess = scored
            lines.extend(channel_lines)
            spectra.append(excess)
        proposed, line = _combine(proposals, thresholds, unscored)
        lines.append(line)

        run = {
            "kind": "validation",
            "production_step_um": dz_prod,
            "fine_step_um": s_f,
            "k": k,
            "coarse_step_um": k * s_f,
            "n_fine": nz,
            "n_used": n_trunc,
            "n_coarse": len(keep),
            "scored_planes": n_trunc - len(keep),
            "channels": picked,
            "seconds": time.perf_counter() - start,
            "device": str(device),
        }
        if proposed is not None:
            run["proposed"] = proposed.as_dict()
        none = dict(norm=None, noise=None, blur={}, chosen_blur=None, model_path=None)
        channel_records = [
            records.get(c)
            or ChannelRecord(
                c, m.name, False, **none, model=None, qc=None, note=notes[c]
            )
            for c, m in enumerate(fine.channels)
        ]
        name = safe_name(Path(fine.path).stem)
        rec = CareIsoRecord(
            FORMAT_VERSION,
            timestamp(),
            source_entry(fine, name),
            {**grid_entry(grid), "target_step": s_f},
            channel_records,
            thresholds.as_dict(),
            run,
            list(lines),
        )
        folder = Path(fine.path).parent / RESULTS_FOLDER
        path = write_record(folder / f"{name}.careiso.json", rec)
    return Validation(lines + [f"record {path}"], proposed, spectra, path)


def _picked(channels: Sequence[int], fine: Source) -> list[int]:
    """The distinct channels to validate, ascending; refuses unknown ones."""
    n_ch = len(fine.channels)
    picked = []
    for c in channels:
        if not (isinstance(c, (int, np.integer)) and 0 <= c < n_ch):
            raise ValidationError(
                f"channel {c} does not exist in {Path(fine.path).name} (channels "
                f"0 to {n_ch - 1})"
            )
        picked.append(int(c))
    if not picked:
        raise ValidationError("choose at least one channel to validate")
    return sorted(set(picked))


def _score(
    fine: Source,
    c: int,
    label: str,
    k: int,
    keep: np.ndarray,
    n_trunc: int,
    grid: ZGrid,
    settings: TrainSettings,
    device: torch.device,
    th: Thresholds,
    progress: Callable[[str, int, int], None] | None,
) -> tuple[list[str], ChannelRecord, Thresholds | str, tuple]:
    """Production path and scores of one channel of a fine-Z stack.

    Returns the report lines, the channel's record, the proposed thresholds
    (or why none) and its spectral excess for the figure.
    """
    _, ny, nx = fine.shape_zyx
    s_f, dy, dx = fine.voxel_um
    truth = fine.read(c, (0, 0, 0), (n_trunc, ny, nx))
    coarse = np.ascontiguousarray(truth[keep])
    coarse_um = (k * s_f, dy, dx)
    a = analyse(array_source(coarse[None], coarse_um), 0)
    if a.norm is None:
        raise ValidationError("empty or constant")
    lines = [f"{label}: {note}" for note in a.notes]
    est = estimate_from_data(coarse, coarse_um, a.norm, a.noise)
    noise = choose_noise(a.norm, a.noise, est, coarse_um, est.sigma_um, settings)
    result = fit(
        coarse,
        coarse_um,
        a.norm,
        noise.model,
        est.sigma_um,
        settings,
        device,
        f"validate {label}",
        progress,
    )
    restored = restore_array(coarse, result.net, a.norm, grid, device)
    interp = resample_z(coarse, grid)
    care = quality.score_intermediate(truth, restored.mean, k, a.norm.span)
    linear = quality.score_intermediate(truth, interp, k, a.norm.span)
    held = result.held_out.as_dict()
    lines += [
        f"{label}: trained on the coarse stack: {len(result.history)} epochs "
        f"(best {result.best_epoch}), {held_text(held)}; {noise.text()}",
        f"{label}: CARE-iso      PSNR {fmt(care['psnr'], '.2f')} dB, SSIM "
        f"{care['ssim']:.3f}, NRMSE {care['nrmse']:.3f} (intermediate planes)",
        f"{label}: interpolation PSNR {fmt(linear['psnr'], '.2f')} dB, SSIM "
        f"{linear['ssim']:.3f}, NRMSE {linear['nrmse']:.3f} (CARE-iso "
        f"{fmt(care['psnr'] - linear['psnr'], '+.2f')} dB, SSIM "
        f"{care['ssim'] - linear['ssim']:+.3f})",
    ]
    qc = {"care": care, "interpolation": linear, "sigma_coarse_um": est.sigma_um}

    excess = (label, None, None)
    true_max = math.nan
    try:
        mask = foreground(truth)
        fx = quality.fine_excess(restored.mean, truth, mask, s_f, k * s_f)
        fx_lin = quality.fine_excess(interp, truth, mask, s_f, k * s_f)
    except CareIsoError as exc:
        qc["fine_excess_note"] = f"spectral excess not measured ({exc})"
        lines.append(f"{label}: {qc['fine_excess_note']}")
    else:
        true_max = fx.maximum
        excess = (label, fx, fx_lin)
        qc.update(
            fine_excess_median=fx.median,
            fine_excess_max=fx.maximum,
            interp_excess_max=fx_lin.maximum,
            fine_excess_band=list(fx.band),
        )
        lines.append(
            f"{label}: spectral excess against the fine stack above "
            f"{fx.band[0]:.3f} um^-1: median {fx.median:.2f}, max "
            f"{fx.maximum:.2f} (interpolation: max {fx_lin.maximum:.2f})"
        )
    lines.append(_blur_check(label, est.sigma_um, truth, fine.voxel_um, a, qc))

    mask = restored.mean > a.threshold
    try:
        reference = quality.Interpolated(coarse, grid.positions())
        ax = quality.axial_excess(
            restored.mean, mask, s_f, dx, k * s_f, reference=reference
        )
        ex_median, ex_max = ax.median, ax.maximum
        qc.update(
            excess_kept_share=1.0 - ax.excluded_share,
            excess_interp_median=ax.reference_median,
            excess_planes=list(ax.planes),
        )
    except CareIsoError as exc:
        ex_median = ex_max = math.nan
        qc["excess_note"] = f"axial excess not measured ({exc})"
    dis = quality.disagreement_fraction(
        restored.disagreement, mask, a.norm, th.disagreement_level
    )
    scale = quality.median_scale(restored.scale, mask)
    gain = result.held_out.gain_db
    verdict, why = quality.verdict(gain, ex_max, dis, th)
    guards = verdict_line(
        f"{label}: production guards", verdict, why, gain, ex_max, dis, noise.as_dict()
    )
    lines.append(f"{guards}; median Laplace scale {fmt(scale, '.3g')}")
    if "excess_note" in qc:
        lines.append(f"{label}: {qc['excess_note']}")
    qc.update(
        gain_db=gain,
        excess_median=ex_median,
        excess_max=ex_max,
        disagreement_fraction=dis,
        median_scale=scale,
        verdict=verdict,
        reasons=list(why),
    )

    proposal = quality.propose_thresholds(gain, ex_max, dis, care, linear, true_max)
    if proposal is None:
        if not (care["psnr"] > linear["psnr"] and care["ssim"] > linear["ssim"]):
            proposal = "CARE-iso did not beat interpolation on PSNR and SSIM"
        elif not all(math.isfinite(v) for v in (gain, ex_max, dis, true_max)):
            proposal = "a measure is not available"
        else:
            proposal = (
                f"spectral excess against the fine stack {true_max:.2f} > "
                f"{quality.TRUE_EXCESS_LIMIT:g}"
            )
        qc["proposal_note"] = proposal
    else:
        qc["proposed"] = proposal.as_dict()

    model = {
        "origin": "validation",
        "record": {
            "xy_um": dx,
            "dz_in_um": k * s_f,
            "dz_out_um": grid.dz_out,
            "sigma_extra_um": est.sigma_um,
            "epochs": len(result.history),
            "best_epoch": result.best_epoch,
            "held_out": held,
            "settings": settings.as_dict(),
            "noise": noise.as_dict(),
        },
        "history": result.history,
        "seconds": result.seconds,
    }
    record = ChannelRecord(
        c,
        fine.channels[c].name,
        True,
        {"p_low": a.norm.p_low, "p_high": a.norm.p_high},
        None if a.noise is None else {"a": a.noise.a, "b": a.noise.b},
        {"data": blur_entry(est, {"noise_matched": a.noise is not None})},
        "data",
        None,
        model,
        qc,
        "; ".join(a.notes),
    )
    return lines, record, proposal, excess


def _blur_check(
    label: str,
    coarse_sigma: float,
    truth: np.ndarray,
    voxel_um: Sequence[float],
    a: Analysis,
    qc: dict,
) -> str:
    """Coarse-stack ``sigma_extra`` beside the same fit on the fine stack.

    Both values and their difference go into ``qc`` and the line; they are not
    judged (on the phantom the fine-stack fit itself is off by up to 10 %).
    """
    try:
        measured = estimate_from_data(truth, voxel_um, a.norm, a.noise)
    except CareIsoError as exc:
        qc["sigma_fine_um"] = math.nan
        qc["blur_note"] = f"not measured on the fine stack ({exc})"
        return (
            f"{label}: blur check: sigma_extra {coarse_sigma:.3f} um estimated on "
            f"the coarse stack; {qc['blur_note']}"
        )
    fine_sigma = measured.sigma_um
    qc["sigma_fine_um"] = fine_sigma
    diff = coarse_sigma - fine_sigma
    rel = f", {100.0 * diff / fine_sigma:+.1f} %" if fine_sigma > 0 else ""
    return (
        f"{label}: blur check: sigma_extra {coarse_sigma:.3f} um estimated on the "
        f"coarse stack, {fine_sigma:.3f} um measured on the fine stack (difference "
        f"{diff:+.3f} um{rel})"
    )


def _combine(
    proposals: Mapping[str, Thresholds | str],
    th: Thresholds,
    unscored: Sequence[str] = (),
) -> tuple[Thresholds | None, str]:
    """One set of thresholds that every validated channel passes, or why none.

    Proposed only when every validated channel was scored and gave a proposal;
    then the most permissive of each limit (lowest gain, highest excess and
    disagreement).

    Parameters
    ----------
    proposals : mapping
        Per scored channel label its proposal, or why it gave none.
    th : Thresholds
        The limits in use (their disagreement level is kept).
    unscored : sequence of str
        Labels of validated channels that could not be scored.
    """
    if unscored:
        return None, (
            f"no thresholds proposed: {', '.join(unscored)} not scored (a proposal "
            "needs every validated channel)"
        )
    if not proposals:
        return None, "no thresholds proposed: no channel was scored"
    refused = [f"{label}: {p}" for label, p in proposals.items() if isinstance(p, str)]
    if refused:
        return None, "no thresholds proposed (" + "; ".join(refused) + ")"
    ps = list(proposals.values())
    t = Thresholds(
        min_gain_db=min(p.min_gain_db for p in ps),
        max_excess=max(p.max_excess for p in ps),
        max_disagreement=max(p.max_disagreement for p in ps),
        disagreement_level=th.disagreement_level,
    )
    return t, (
        f"proposed thresholds: gain > {t.min_gain_db:.2f} dB, spectral excess <= "
        f"{t.max_excess:.3f}, disagreement <= {100.0 * t.max_disagreement:.1f} % -- "
        "Accept thresholds to use them for the restoration"
    )
