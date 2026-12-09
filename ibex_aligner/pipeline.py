from __future__ import annotations

"""
IBEX Alignment Pipeline -- Orchestrator
========================================

Runs the full 3-stage registration pipeline for a list of IMS rounds:

  Round 1 (fixed) -----------------------------------------+
  Round 2 (moving) -> [Coarse -> Affine -> Deform] -> aligned Round 2
  Round 3 (moving) -> [Coarse -> Affine -> Deform] -> aligned Round 3
  ...

Each round is aligned to Round 1 (reference).
Transforms are derived from the nuclear (DAPI) channel and
then applied to ALL other channels.

The IMS pyramid is exploited natively:
  - Coarse registration at the coarsest level (tiny, fast)
  - Affine registration at an intermediate level
  - Deformable registration at full (or near-full) resolution

Output: registered volumes saved as TIF stacks or new IMS files.
"""

import functools
import numpy as np
import logging
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


def imagej_calibration(
    voxel_size_zyx: Optional[tuple], metadata: dict,
) -> tuple[tuple[float, float], dict]:
    """``resolution`` and ``metadata`` for ``tifffile.imwrite(imagej=True)``
    that carry the voxel size (um): pixels per um in X and Y, the Z spacing
    and the unit.  Without a voxel size: (1, 1) and *metadata* unchanged."""
    if not voxel_size_zyx:
        return (1.0, 1.0), dict(metadata)
    z, y, x = (float(v) for v in voxel_size_zyx)
    return (1.0 / x, 1.0 / y), {**metadata, "spacing": z, "unit": "um"}


@dataclass
class PipelineConfig:
    """All configuration for the alignment pipeline."""

    # -- Registration stages ---------------------------------------------------
    use_coarse: bool = True          # Phase correlation + CPD
    use_affine: bool = True          # SimpleITK affine
    use_deformable: bool = True      # Deformable (Demons / B-spline / SyN)
    use_per_slice: bool = False      # Per-slice 2D phase correlation (for pre-aligned data)

    # -- Coarse stage ----------------------------------------------------------
    coarse_pyramid_level: int = 3    # Level 3 balances speed vs reliability
    coarse_use_cpd: bool = True
    coarse_upsample_factor: int = 10

    # -- Affine stage ----------------------------------------------------------
    affine_pyramid_level: int = -1   # -1 = auto (one level above coarsest)
    affine_metric: str = "MattesMutualInformation"
    affine_n_iterations: int = 200
    affine_shrink_factors: list = field(
        default_factory=lambda: [4, 2, 1]
    )
    affine_smoothing_sigmas: list = field(
        default_factory=lambda: [2.0, 1.0, 0.0]
    )
    affine_sampling_percentage: float = 0.2

    # -- Deformable stage ------------------------------------------------------
    deformable_method: str = "bspline"   # "demons" | "bspline" | "syn"
    deformable_pyramid_level: int = 0    # 0 = full resolution
    # Demons
    demons_iterations: list = field(
        default_factory=lambda: [200, 100, 50]
    )
    demons_smoothing_sigma: float = 2.0
    # B-spline
    bspline_control_point_spacing_um: float = 50.0
    bspline_iterations: int = 100
    bspline_shrink_factors: list = field(
        default_factory=lambda: [4, 2, 1]
    )
    bspline_smoothing_sigmas: list = field(
        default_factory=lambda: [2.0, 1.0, 0.0]
    )
    # SyN
    syn_metric: str = "CC"
    syn_level_iters: list = field(
        default_factory=lambda: [200, 100, 50, 25]
    )
    syn_sigma_diff: float = 3.0

    # -- Unified method (takes precedence over booleans when set) -------------
    method: str = ""  # "per_slice", "rigid", "rigid+perslice",
                       # "rigid+flow", "rigid+block", "rigid+affine",
                       # "affine", "deformable"
                       # "" = fall back to boolean flags

    # -- Rigid landmark --------------------------------------------------------
    rigid_pyramid_level: int = 0
    rigid_output_level: int = -1        # -1 = same as registration
    brightness_percentile: float = 95.0
    match_distance_um: float = 15.0
    ransac_iterations: int = 200
    inlier_threshold_um: float = 3.0
    surface_depth_um: float = 25.0
    surface_bin: int = 8
    surface_median: int = 9
    surface_threshold: float = 0.2

    # -- Per-slice refinement (rigid+perslice) ---------------------------------
    max_shift: float = 3.0

    # -- Optical flow (rigid+flow) ---------------------------------------------
    flow_method: str = "tvl1"
    tvl1_attachment: float = 15.0
    flow_spatial_sigma: float = 2.0
    flow_smoothing_sigma_z: float = 8.0

    # -- Block matching (rigid+block) ------------------------------------------
    block_size: int = 128
    block_overlap: float = 0.5
    tps_smoothing: float = 1.0
    block_smoothing_sigma_z: float = 8.0

    # -- Per-slice affine (rigid+affine) ---------------------------------------
    affine_feature_method: str = "centroids"
    affine_ransac_threshold: float = 3.0
    affine_smoothing_sigma_z: float = 5.0

    # -- CLAHE -----------------------------------------------------------------
    use_clahe: bool = True
    clahe_clip: float = 0.01

    # -- Per-slice stage -------------------------------------------------------
    per_slice_pyramid_level: int = 2     # Level for per-slice registration
    per_slice_smoothing_sigma: float = 8.0
    per_slice_optimize_z: bool = True
    per_slice_z_search_range: float = 1.5
    per_slice_output_level: int = -1     # -1 = same as registration level

    # -- I/O -------------------------------------------------------------------
    nuclear_channel_index: Optional[int] = None   # None = auto-detect
    output_dir: str = "./ibex_aligned"
    output_format: str = "tif"                    # "tif" | "npy"
    save_displacement_fields: bool = True
    save_intermediate: bool = False               # Save after each stage
    log_to_file: bool = True    # ibex_alignment.log in output_dir; False: the
                                # caller logs (A_alignment: alignment_io.log_to)

    # -- Callbacks -------------------------------------------------------------
    on_deformable_iteration: Optional[callable] = None  # f(iter, metric, max_iter)
    on_progress: Optional[callable] = None  # f(stage: str, detail: str, pct: float)

    # -- Sequential alignment --------------------------------------------------
    sequential: bool = False    # Align each round to the previous registered
                                # round instead of always to the reference

    # -- Merge output ----------------------------------------------------------
    save_merged: bool = False   # Write one multi-channel TIF per round
    save_fixed: bool = False    # Copy reference channels to output dir

    # -- QC --------------------------------------------------------------------
    launch_napari_qc: bool = False


@dataclass
class RoundResult:
    """Results for a single round alignment."""
    round_index: int
    ims_path: Path
    coarse_transform: Optional[object] = None
    affine_transform: Optional[object] = None
    deformable_transform: Optional[object] = None
    per_slice_result: Optional[object] = None
    rigid_result: Optional[object] = None       # RigidResult
    combined_result: Optional[object] = None    # CombinedResult
    displacement_field: Optional[np.ndarray] = None
    registered_channels: dict = field(default_factory=dict)  # {ch_idx: np.ndarray}
    timing: dict = field(default_factory=dict)
    _sequential_nuc_path: Optional[Path] = None  # reg-level nuclear for chaining


class IBEXAligner:
    """
    Main IBEX alignment pipeline class.

    Usage
    -----
    aligner = IBEXAligner(
        reference_ims="round1.ims",
        moving_ims=["round2.ims", "round3.ims"],
        config=PipelineConfig(deformable_method="bspline"),
    )
    results = aligner.run()
    """

    def __init__(
        self,
        reference_ims: str | Path,
        moving_ims: list[str | Path],
        config: Optional[PipelineConfig] = None,
    ):
        self.reference_path = Path(reference_ims)
        self.moving_paths = [Path(p) for p in moving_ims]
        self.config = config or PipelineConfig()
        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._setup_logging()
        self._validate_inputs()
        self._n_rounds = len(self.moving_paths)

    def _progress(self, stage: str, detail: str, pct: float) -> None:
        """Fire the on_progress callback if configured."""
        if self.config.on_progress is not None:
            self.config.on_progress(stage, detail, pct)

    def _round_progress(self, stage: str, detail: str, frac: float) -> None:
        """Report progress within the current round.

        Parameters
        ----------
        frac : float
            Fraction complete within this round (0.0 -- 1.0).
        """
        i = getattr(self, "_current_round_idx", 0)
        n = max(self._n_rounds, 1)
        pct = (i + frac) / n * 100
        self._progress(stage, detail, pct)

    # -- Public API ------------------------------------------------------------

    def run(self) -> list[RoundResult]:
        """
        Run the full alignment pipeline for all moving rounds.
        Returns a list of RoundResult objects.
        """
        logger.info("=" * 70)
        logger.info("IBEX ALIGNMENT PIPELINE")
        logger.info(f"  Reference: {self.reference_path.name}")
        logger.info(f"  Moving rounds: {[p.name for p in self.moving_paths]}")
        method = self.config.method
        if method:
            logger.info(f"  Method: {method}")
        elif self.config.use_per_slice:
            logger.info("  Method: per-slice 2D phase correlation")
        else:
            logger.info(
                f"  Method: coarse={self.config.use_coarse} | "
                f"affine={self.config.use_affine} | "
                f"deformable={self.config.use_deformable} "
                f"({self.config.deformable_method})"
            )
        logger.info("=" * 70)

        if self.config.sequential:
            logger.info("  Mode: SEQUENTIAL (each round aligned to previous)")

        # Resolve nuclear channel index once for sequential tracking
        nuc_ch_resolved = self.config.nuclear_channel_index
        if nuc_ch_resolved is None and self.config.sequential:
            from ibex_aligner.io.ims_reader import IMSReader
            with IMSReader(self.reference_path) as rdr:
                nuc_ch_resolved = rdr.find_nuclear_channel()

        results = []
        prev_nuc_path = None  # registered nuclear from previous round
        for i, moving_path in enumerate(self.moving_paths):
            logger.info(f"\n{'-'*60}")
            if self.config.sequential and i > 0:
                logger.info(
                    f"Aligning Round {i+2}: {moving_path.name} "
                    f"(to Round {i+1})"
                )
            else:
                logger.info(f"Aligning Round {i+2}: {moving_path.name}")
            logger.info(f"{'-'*60}")
            self._current_round_idx = i
            self._progress(
                "round", f"Round {i+2}: {moving_path.stem}",
                i / self._n_rounds * 100,
            )
            result = self._align_one_round(
                moving_path, round_index=i + 2,
                fixed_override_path=prev_nuc_path,
            )
            results.append(result)

            # For sequential: use this round's registered nuclear at
            # the REGISTRATION level as the fixed target for the next
            # round. Using the reg-level volume directly avoids the
            # IMS-vs-zoom Z profile mismatch that occurs when
            # resampling the output-level TIF back to reg level.
            if self.config.sequential:
                prev_nuc_path = getattr(
                    result, "_sequential_nuc_path", None,
                )
                if prev_nuc_path is None:
                    prev_nuc_path = result.registered_channels.get(
                        nuc_ch_resolved,
                        list(result.registered_channels.values())[0],
                    )

        logger.info("\n" + "=" * 70)
        logger.info("PIPELINE COMPLETE")
        for r in results:
            total = sum(r.timing.values())
            logger.info(f"  Round {r.round_index}: {total:.1f}s | {r.timing}")
        logger.info("=" * 70)

        # -- Save fixed channels / merged output --------------------------------
        if self.config.save_fixed or self.config.save_merged:
            self._save_fixed_and_merged(results)

        if self.config.launch_napari_qc:
            self._launch_napari_qc(results)

        return results

    # -- Per-round alignment ---------------------------------------------------

    def _align_one_round(
        self,
        moving_path: Path,
        round_index: int,
        fixed_override_path: Optional[Path] = None,
    ) -> RoundResult:
        from ibex_aligner.io.ims_reader import IMSReader

        result = RoundResult(round_index=round_index, ims_path=moving_path)
        cfg = self.config

        with (
            IMSReader(self.reference_path) as ref_reader,
            IMSReader(moving_path) as mov_reader,
        ):
            # Auto-detect pyramid levels
            n_levels = ref_reader.n_levels
            coarse_level = cfg.coarse_pyramid_level
            if coarse_level < 0:
                coarse_level = n_levels - 1

            affine_level = cfg.affine_pyramid_level
            if affine_level < 0:
                affine_level = max(0, n_levels - 2)

            deform_level = cfg.deformable_pyramid_level

            # Detect nuclear channel
            nuc_ch = cfg.nuclear_channel_index
            if nuc_ch is None:
                nuc_ch = ref_reader.find_nuclear_channel()
            logger.info(
                f"Nuclear channel: {nuc_ch} "
                f"('{ref_reader.metadata.channel_names[nuc_ch]}')"
            )

            voxel_size_ref = ref_reader.voxel_size

            # -- Resolve method from unified field or legacy booleans ----------
            method = cfg.method
            if not method:
                if cfg.use_per_slice:
                    method = "per_slice"
                elif cfg.use_deformable:
                    method = "deformable"
                elif cfg.use_affine:
                    method = "affine"

            if method and (method.startswith("rigid") or method == "per_slice"):
                return self._align_rigid_path(
                    ref_reader, mov_reader, nuc_ch, result, method,
                    fixed_override_path=fixed_override_path,
                )

            # -- STAGE 1: COARSE (Phase Corr + CPD) ---------------------------
            if cfg.use_coarse:
                t0 = time.time()
                coarse_vs = ref_reader.voxel_size_at_level(coarse_level)

                logger.info(
                    f"\n[Stage 1] Coarse registration at pyramid level "
                    f"{coarse_level} (voxel: "
                    f"{coarse_vs.z:.2f}x{coarse_vs.y:.2f}x{coarse_vs.x:.2f}um)"
                )

                fixed_coarse = ref_reader.get_channel(nuc_ch, level=coarse_level)
                moving_coarse = mov_reader.get_channel(
                    nuc_ch, level=coarse_level
                )

                logger.info(
                    f"  Volume shapes: fixed={fixed_coarse.shape} "
                    f"moving={moving_coarse.shape}"
                )

                from ibex_aligner.registration.coarse import coarse_register
                rigid = coarse_register(
                    fixed_coarse,
                    moving_coarse,
                    voxel_size_zyx=(coarse_vs.z, coarse_vs.y, coarse_vs.x),
                    pyramid_level=coarse_level,
                    use_cpd=cfg.coarse_use_cpd,
                    upsample_factor=cfg.coarse_upsample_factor,
                )
                # Scale to full resolution
                rigid_fullres = rigid.to_full_resolution(full_res_level=0)
                result.coarse_transform = rigid_fullres

                result.timing["coarse"] = time.time() - t0
                logger.info(
                    f"  Translation: "
                    f"{rigid_fullres.translation_um().round(2)} um | "
                    f"Done in {result.timing['coarse']:.1f}s"
                )

                if cfg.save_intermediate:
                    self._save_preview(
                        fixed_coarse, moving_coarse, rigid,
                        name=f"round{round_index}_stage1_coarse",
                        level=coarse_level,
                    )
            else:
                rigid_fullres = None

            # -- STAGE 2: AFFINE -----------------------------------------------
            affine_vs = ref_reader.voxel_size_at_level(affine_level)
            sitk_affine_transform = None

            if cfg.use_affine:
                t0 = time.time()
                logger.info(
                    f"\n[Stage 2] Affine registration at pyramid level "
                    f"{affine_level} (voxel: "
                    f"{affine_vs.z:.2f}x{affine_vs.y:.2f}x{affine_vs.x:.2f}um)"
                )

                fixed_affine = ref_reader.get_channel(
                    nuc_ch, level=affine_level
                )
                moving_affine = mov_reader.get_channel(
                    nuc_ch, level=affine_level
                )
                logger.info(
                    f"  Volume shapes: fixed={fixed_affine.shape} "
                    f"moving={moving_affine.shape}"
                )

                # Scale rigid to affine pyramid level
                rigid_for_affine = None
                if rigid_fullres is not None:
                    from ibex_aligner.registration.coarse import RigidTransform
                    scale_factor = 2 ** affine_level
                    rigid_for_affine = RigidTransform(
                        translation=rigid_fullres.translation / scale_factor,
                        rotation=rigid_fullres.rotation,
                        scale=rigid_fullres.scale,
                        level_used=affine_level,
                        voxel_size_at_level=(
                            affine_vs.z, affine_vs.y, affine_vs.x
                        ),
                    )

                from ibex_aligner.registration.affine import affine_register
                sitk_affine_transform, _ = affine_register(
                    fixed_affine,
                    moving_affine,
                    voxel_size_zyx=(
                        affine_vs.z, affine_vs.y, affine_vs.x
                    ),
                    initial_rigid=rigid_for_affine,
                    metric=cfg.affine_metric,
                    n_iterations=cfg.affine_n_iterations,
                    shrink_factors=cfg.affine_shrink_factors,
                    smoothing_sigmas=cfg.affine_smoothing_sigmas,
                    sampling_percentage=cfg.affine_sampling_percentage,
                )
                result.affine_transform = sitk_affine_transform
                result.timing["affine"] = time.time() - t0
                logger.info(
                    f"  Affine done in {result.timing['affine']:.1f}s"
                )

            # -- STAGE 3: DEFORMABLE -------------------------------------------
            final_transform = None
            if cfg.use_deformable:
                t0 = time.time()
                deform_vs = ref_reader.voxel_size_at_level(deform_level)

                logger.info(
                    f"\n[Stage 3] Deformable ({cfg.deformable_method}) "
                    f"at pyramid level {deform_level} (voxel: "
                    f"{deform_vs.z:.2f}x{deform_vs.y:.2f}x{deform_vs.x:.2f}um)"
                )

                fixed_deform = ref_reader.get_channel(
                    nuc_ch, level=deform_level
                )
                moving_deform = mov_reader.get_channel(
                    nuc_ch, level=deform_level
                )

                affine_for_deform = sitk_affine_transform

                if cfg.deformable_method == "demons":
                    from ibex_aligner.registration.deformable import (
                        demons_register,
                    )
                    final_transform, _ = demons_register(
                        fixed_deform,
                        moving_deform,
                        voxel_size_zyx=(
                            deform_vs.z, deform_vs.y, deform_vs.x
                        ),
                        initial_transform=affine_for_deform,
                        n_iterations=cfg.demons_iterations,
                        smoothing_sigma=cfg.demons_smoothing_sigma,
                        on_iteration=cfg.on_deformable_iteration,
                    )

                elif cfg.deformable_method == "bspline":
                    from ibex_aligner.registration.deformable import (
                        bspline_register,
                    )
                    final_transform, _ = bspline_register(
                        fixed_deform,
                        moving_deform,
                        voxel_size_zyx=(
                            deform_vs.z, deform_vs.y, deform_vs.x
                        ),
                        initial_transform=affine_for_deform,
                        control_point_spacing_um=(
                            cfg.bspline_control_point_spacing_um
                        ),
                        n_iterations=cfg.bspline_iterations,
                        shrink_factors=cfg.bspline_shrink_factors,
                        smoothing_sigmas=cfg.bspline_smoothing_sigmas,
                        on_iteration=cfg.on_deformable_iteration,
                    )

                elif cfg.deformable_method == "syn":
                    from ibex_aligner.registration.deformable import (
                        syn_register,
                    )
                    fwd, inv, _ = syn_register(
                        fixed_deform,
                        moving_deform,
                        voxel_size_zyx=(
                            deform_vs.z, deform_vs.y, deform_vs.x
                        ),
                        metric=cfg.syn_metric,
                        level_iters=cfg.syn_level_iters,
                        sigma_diff=cfg.syn_sigma_diff,
                    )
                    result.displacement_field = fwd
                    final_transform = fwd

                result.deformable_transform = final_transform
                result.timing["deformable"] = time.time() - t0
                logger.info(
                    f"  Deformable done in "
                    f"{result.timing['deformable']:.1f}s"
                )

                # Save displacement field
                if (
                    cfg.save_displacement_fields
                    and cfg.deformable_method != "syn"
                ):
                    try:
                        import SimpleITK as sitk
                        if hasattr(final_transform, "GetDisplacementField"):
                            field_path = (
                                self.output_dir
                                / f"round{round_index}_displacement.mha"
                            )
                            sitk.WriteImage(
                                sitk.Cast(
                                    final_transform.GetDisplacementField(),
                                    sitk.sitkVectorFloat32,
                                ),
                                str(field_path),
                            )
                            logger.info(
                                f"  Saved displacement field: {field_path}"
                            )
                    except ImportError:
                        logger.warning(
                            "SimpleITK not available, skipping displacement "
                            "field save."
                        )

            # -- STAGE 4: PER-SLICE 2D (for pre-aligned data) -----------------
            per_slice_res = None
            if cfg.use_per_slice:
                t0 = time.time()
                ps_level = cfg.per_slice_pyramid_level
                ps_vs = ref_reader.voxel_size_at_level(ps_level)
                logger.info(
                    f"\n[Stage 4] Per-slice 2D phase correlation "
                    f"at pyramid level {ps_level} (voxel: "
                    f"{ps_vs.z:.2f}x{ps_vs.y:.2f}x{ps_vs.x:.2f}um)"
                )

                fixed_ps = ref_reader.get_channel(nuc_ch, level=ps_level)
                moving_ps = mov_reader.get_channel(nuc_ch, level=ps_level)

                from ibex_aligner.registration.per_slice import (
                    per_slice_register,
                )
                per_slice_res, _ = per_slice_register(
                    fixed_ps,
                    moving_ps,
                    smoothing_sigma=cfg.per_slice_smoothing_sigma,
                    optimize_z=cfg.per_slice_optimize_z,
                    z_search_range=cfg.per_slice_z_search_range,
                )
                result.per_slice_result = per_slice_res
                result.timing["per_slice"] = time.time() - t0
                logger.info(
                    f"  Per-slice done in "
                    f"{result.timing['per_slice']:.1f}s | "
                    f"Pearson: {per_slice_res.pearson_before:.4f} -> "
                    f"{per_slice_res.pearson_after:.4f}"
                )

            # -- APPLY TRANSFORMS TO ALL CHANNELS ------------------------------
            t0 = time.time()
            logger.info(
                f"\n[Apply] Transforming all "
                f"{mov_reader.n_channels} channels..."
            )

            # Determine the output resolution level
            ps_xy_scale = 1.0
            ps_z_scale = 1.0
            if per_slice_res is not None:
                reg_level = cfg.per_slice_pyramid_level
                out_level = cfg.per_slice_output_level
                if out_level < 0:
                    out_level = reg_level
                apply_level = out_level

                if out_level != reg_level:
                    reg_shape = ref_reader.shape_at_level(reg_level)
                    out_shape = ref_reader.shape_at_level(out_level)
                    ps_xy_scale = out_shape[1] / reg_shape[1]
                    ps_z_scale = out_shape[0] / reg_shape[0]
                    logger.info(
                        f"  Applying at level {out_level} "
                        f"(XY scale: {ps_xy_scale:.2f}x, "
                        f"Z scale: {ps_z_scale:.2f}x)"
                    )
            else:
                apply_level = deform_level
            apply_vs = ref_reader.voxel_size_at_level(apply_level)

            fixed_reference = ref_reader.get_channel(
                nuc_ch, level=apply_level
            )

            for ch in range(mov_reader.n_channels):
                ch_name = mov_reader.metadata.channel_names[ch]
                logger.info(f"  Channel {ch}: {ch_name}")

                moving_ch = mov_reader.get_channel(ch, level=apply_level)

                if per_slice_res is not None:
                    from ibex_aligner.registration.per_slice import (
                        apply_per_slice_to_channel,
                    )
                    registered = apply_per_slice_to_channel(
                        moving_ch, per_slice_res,
                        xy_scale=ps_xy_scale,
                        z_scale=ps_z_scale,
                    )
                elif (
                    cfg.deformable_method == "syn"
                    and result.displacement_field is not None
                ):
                    from ibex_aligner.registration.deformable import (
                        apply_displacement_field_dipy,
                    )
                    registered = apply_displacement_field_dipy(
                        moving_ch,
                        result.displacement_field,
                        voxel_size_zyx=(
                            apply_vs.z, apply_vs.y, apply_vs.x
                        ),
                    )
                elif final_transform is not None:
                    from ibex_aligner.registration.deformable import (
                        apply_displacement_field_sitk,
                    )
                    registered = apply_displacement_field_sitk(
                        moving_ch,
                        final_transform,
                        fixed_reference,
                        voxel_size_zyx=(
                            apply_vs.z, apply_vs.y, apply_vs.x
                        ),
                    )
                elif sitk_affine_transform is not None:
                    from ibex_aligner.registration.affine import (
                        apply_affine_to_volume,
                    )
                    registered = apply_affine_to_volume(
                        moving_ch,
                        sitk_affine_transform,
                        fixed_reference,
                        voxel_size_zyx=(
                            apply_vs.z, apply_vs.y, apply_vs.x
                        ),
                    )
                else:
                    registered = moving_ch

                saved_path = self._save_channel(
                    registered, round_index, ch, ch_name, apply_level
                )
                # Store path instead of array to free RAM immediately
                result.registered_channels[ch] = saved_path
                del registered

            result.timing["apply"] = time.time() - t0
            logger.info(
                f"  Applied transforms in {result.timing['apply']:.1f}s"
            )

        return result

    # -- Rigid / per-slice path ------------------------------------------------

    def _align_rigid_path(
        self,
        ref_reader,
        mov_reader,
        nuc_ch: int,
        result: RoundResult,
        method: str,
        fixed_override_path: Optional[Path] = None,
    ) -> RoundResult:
        """
        Handle rigid-based and per-slice registration methods.

        Mirrors the dispatch pattern from tile_pipeline._align_one_tile but
        operates on whole volumes (no tiling needed for small IMS stacks).

        Parameters
        ----------
        fixed_override_path : Path, optional
            When running in sequential mode, path to the previous round's
            registered nuclear channel.  This volume replaces the reference
            IMS channel as the fixed target for registration.
        """
        from ibex_aligner.registration.per_slice import (
            per_slice_register,
            apply_per_slice_to_channel,
        )
        from ibex_aligner.registration.rigid_landmark import (
            rigid_landmark_register,
            apply_rigid_to_channel,
            apply_combined_to_channel,
            RigidResult,
            CombinedResult,
        )

        cfg = self.config
        t0 = time.time()

        # Determine registration and output levels
        if method == "per_slice":
            reg_level = cfg.per_slice_pyramid_level
            out_level_cfg = cfg.per_slice_output_level
        else:
            reg_level = cfg.rigid_pyramid_level
            out_level_cfg = cfg.rigid_output_level

        out_level = out_level_cfg if out_level_cfg >= 0 else reg_level
        reg_vs = ref_reader.voxel_size_at_level(reg_level)
        voxel_size_zyx = (reg_vs.z, reg_vs.y, reg_vs.x)

        logger.info(
            f"\n[{method}] Registration at pyramid level {reg_level} "
            f"(voxel: {reg_vs.z:.2f}x{reg_vs.y:.2f}x{reg_vs.x:.2f}um)"
        )

        # Load nuclear channel -- sequential override or reference IMS
        if fixed_override_path is not None:
            import tifffile
            logger.info(
                f"  Sequential: using {fixed_override_path.name} as fixed"
            )
            fixed_full = (
                tifffile.imread(str(fixed_override_path))
                if fixed_override_path.suffix == ".tif"
                else np.load(str(fixed_override_path))
            )
            # Downsample to registration level if output was at higher res
            reg_shape = ref_reader.shape_at_level(reg_level)
            if fixed_full.shape != reg_shape:
                from scipy.ndimage import zoom
                factors = tuple(
                    r / f for r, f in zip(reg_shape, fixed_full.shape)
                )
                logger.info(
                    f"  Resampling override {fixed_full.shape} -> "
                    f"{reg_shape} (factors {tuple(f'{f:.3f}' for f in factors)})"
                )
                fixed = zoom(
                    fixed_full.astype(np.float32), factors, order=1,
                )
                del fixed_full
            else:
                fixed = fixed_full.astype(np.float32)
        else:
            fixed = ref_reader.get_channel(nuc_ch, level=reg_level)
        moving = mov_reader.get_channel(nuc_ch, level=reg_level)

        if fixed.shape != moving.shape:
            min_shape = tuple(
                min(f, m) for f, m in zip(fixed.shape, moving.shape)
            )
            logger.warning(
                f"  Shape mismatch: fixed={fixed.shape} vs "
                f"moving={moving.shape}, cropping to {min_shape}"
            )
            fixed = fixed[: min_shape[0], : min_shape[1], : min_shape[2]]
            moving = moving[: min_shape[0], : min_shape[1], : min_shape[2]]

        # Surface-masked CLAHE preprocessing: compute tissue surface on
        # original intensities, run CLAHE, then zero noise above surface
        # and apply depth focus taper. Transforms are computed on the
        # prepared volumes and applied to original intensities.
        #
        # Sequential override: when aligning to a previous round's
        # registered output, disable depth focus on the fixed volume.
        # The registered fixed may have tissue at a different Z than
        # the moving (due to inter-round drift), and independent
        # depth-focus windows can create non-overlapping Z bands that
        # cripple the baseline Pearson and landmark matching.
        is_sequential = fixed_override_path is not None
        if cfg.use_clahe and method != "per_slice":
            from ibex_aligner.utils.preprocessing import prepare_for_registration
            fixed_reg, surface_z_fixed = prepare_for_registration(
                fixed, voxel_size_zyx,
                clahe_clip=cfg.clahe_clip,
                surface_bin=cfg.surface_bin,
                surface_median=cfg.surface_median,
                surface_threshold=cfg.surface_threshold,
                focus_depth_um=cfg.surface_depth_um,
            )
            moving_reg, surface_z_moving = prepare_for_registration(
                moving, voxel_size_zyx,
                clahe_clip=cfg.clahe_clip,
                surface_bin=cfg.surface_bin,
                surface_median=cfg.surface_median,
                surface_threshold=cfg.surface_threshold,
                focus_depth_um=cfg.surface_depth_um,
            )
        else:
            fixed_reg = fixed
            moving_reg = moving
            surface_z_fixed = None
            surface_z_moving = None

        self._round_progress("preprocess", "Preprocessing done", 0.10)

        # --- Method dispatch ---
        if method == "per_slice":
            reg_result, _ = per_slice_register(
                fixed_reg,
                moving_reg,
                smoothing_sigma=cfg.per_slice_smoothing_sigma,
                optimize_z=cfg.per_slice_optimize_z,
                z_search_range=cfg.per_slice_z_search_range,
            )
            result.per_slice_result = reg_result
            apply_fn = apply_per_slice_to_channel

        elif method.startswith("rigid"):
            # Surface maps are pre-computed by prepare_for_registration;
            # pass them through to avoid double computation.
            rigid_result, rigid_registered = rigid_landmark_register(
                fixed_reg,
                moving_reg,
                voxel_size_zyx=voxel_size_zyx,
                brightness_percentile=cfg.brightness_percentile,
                match_distance_um=cfg.match_distance_um,
                inlier_threshold_um=cfg.inlier_threshold_um,
                surface_depth_um=cfg.surface_depth_um,
                surface_bin=cfg.surface_bin,
                surface_median=cfg.surface_median,
                surface_threshold=cfg.surface_threshold,
                precomputed_surface_fixed=surface_z_fixed,
                precomputed_surface_moving=surface_z_moving,
            )

            # Quality gate: if rigid degraded Pearson, replace with
            # identity so refinement works on the original moving volume.
            rigid_skipped = (
                rigid_result.pearson_after < rigid_result.pearson_before
            )
            if rigid_skipped:
                logger.warning(
                    f"  Rigid degraded Pearson "
                    f"({rigid_result.pearson_before:.4f} -> "
                    f"{rigid_result.pearson_after:.4f}), "
                    f"falling back to identity"
                )
                rigid_result = RigidResult(
                    translation=np.zeros(3),
                    rotation=np.eye(3),
                    voxel_size_zyx=voxel_size_zyx,
                    pearson_before=rigid_result.pearson_before,
                    pearson_after=rigid_result.pearson_before,
                    n_landmarks_fixed=rigid_result.n_landmarks_fixed,
                    n_landmarks_moving=rigid_result.n_landmarks_moving,
                    n_matched=rigid_result.n_matched,
                    n_inliers=rigid_result.n_inliers,
                )
                rigid_registered = moving_reg

            result.rigid_result = rigid_result
            self._round_progress(
                "rigid",
                f"Rigid: Pearson {rigid_result.pearson_before:.4f} -> "
                f"{rigid_result.pearson_after:.4f}",
                0.30,
            )

            if method == "rigid":
                reg_result = rigid_result
                apply_fn = apply_rigid_to_channel

            elif method == "rigid+perslice":
                ps_result, _ = per_slice_register(
                    fixed_reg,
                    rigid_registered,
                    smoothing_sigma=cfg.per_slice_smoothing_sigma,
                    optimize_z=cfg.per_slice_optimize_z,
                    z_search_range=cfg.per_slice_z_search_range,
                    max_shift=cfg.max_shift,
                )
                pearson_ok = (
                    ps_result.pearson_after >= rigid_result.pearson_after
                )
                if not pearson_ok:
                    logger.warning(
                        f"  Per-slice refinement degraded Pearson "
                        f"({ps_result.pearson_after:.4f} < "
                        f"{rigid_result.pearson_after:.4f}), "
                        f"using rigid-only result"
                    )
                reg_result = CombinedResult(
                    rigid=rigid_result,
                    refinement=ps_result,
                    pearson_before=rigid_result.pearson_before,
                    pearson_after_rigid=rigid_result.pearson_after,
                    pearson_after=(
                        ps_result.pearson_after if pearson_ok
                        else rigid_result.pearson_after
                    ),
                    refinement_applied=pearson_ok,
                )
                result.combined_result = reg_result
                apply_fn = apply_combined_to_channel

            elif method == "rigid+flow":
                from advanced_registration import (
                    optical_flow_register,
                    apply_flow_to_channel,
                )
                flow_result, _ = optical_flow_register(
                    fixed_reg,
                    rigid_registered,
                    method=cfg.flow_method,
                    smoothing_sigma_z=cfg.flow_smoothing_sigma_z,
                    optimize_z=cfg.per_slice_optimize_z,
                    z_search_range=cfg.per_slice_z_search_range,
                    use_clahe=False,
                    clahe_clip=cfg.clahe_clip,
                    tvl1_attachment=cfg.tvl1_attachment,
                    spatial_sigma=cfg.flow_spatial_sigma,
                )
                pearson_ok = (
                    flow_result.pearson_after >= rigid_result.pearson_after
                )
                if not pearson_ok:
                    logger.warning(
                        f"  Optical flow refinement degraded Pearson "
                        f"({flow_result.pearson_after:.4f} < "
                        f"{rigid_result.pearson_after:.4f}), "
                        f"using rigid-only result"
                    )
                reg_result = CombinedResult(
                    rigid=rigid_result,
                    refinement=flow_result,
                    pearson_before=rigid_result.pearson_before,
                    pearson_after_rigid=rigid_result.pearson_after,
                    pearson_after=(
                        flow_result.pearson_after if pearson_ok
                        else rigid_result.pearson_after
                    ),
                    refinement_applied=pearson_ok,
                )
                result.combined_result = reg_result
                apply_fn = functools.partial(
                    apply_combined_to_channel,
                    refinement_apply_fn=apply_flow_to_channel,
                )

            elif method == "rigid+block":
                from advanced_registration import (
                    block_match_register,
                    apply_block_to_channel,
                )
                block_result, _ = block_match_register(
                    fixed_reg,
                    rigid_registered,
                    block_size=cfg.block_size,
                    overlap=cfg.block_overlap,
                    tps_smoothing=cfg.tps_smoothing,
                    smoothing_sigma_z=cfg.block_smoothing_sigma_z,
                    optimize_z=cfg.per_slice_optimize_z,
                    z_search_range=cfg.per_slice_z_search_range,
                    use_clahe=False,
                    clahe_clip=cfg.clahe_clip,
                )
                pearson_ok = (
                    block_result.pearson_after >= rigid_result.pearson_after
                )
                if not pearson_ok:
                    logger.warning(
                        f"  Block-match refinement degraded Pearson "
                        f"({block_result.pearson_after:.4f} < "
                        f"{rigid_result.pearson_after:.4f}), "
                        f"using rigid-only result"
                    )
                reg_result = CombinedResult(
                    rigid=rigid_result,
                    refinement=block_result,
                    pearson_before=rigid_result.pearson_before,
                    pearson_after_rigid=rigid_result.pearson_after,
                    pearson_after=(
                        block_result.pearson_after if pearson_ok
                        else rigid_result.pearson_after
                    ),
                    refinement_applied=pearson_ok,
                )
                result.combined_result = reg_result
                apply_fn = functools.partial(
                    apply_combined_to_channel,
                    refinement_apply_fn=apply_block_to_channel,
                )

            elif method == "rigid+affine":
                from advanced_registration import (
                    per_slice_affine_register,
                    apply_affine_to_channel as apply_psaffine_to_channel,
                )
                affine_result, _ = per_slice_affine_register(
                    fixed_reg,
                    rigid_registered,
                    feature_method=cfg.affine_feature_method,
                    smoothing_sigma_z=cfg.affine_smoothing_sigma_z,
                    optimize_z=cfg.per_slice_optimize_z,
                    z_search_range=cfg.per_slice_z_search_range,
                    use_clahe=False,
                    clahe_clip=cfg.clahe_clip,
                    ransac_threshold=cfg.affine_ransac_threshold,
                )
                pearson_ok = (
                    affine_result.pearson_after >= rigid_result.pearson_after
                )
                if not pearson_ok:
                    logger.warning(
                        f"  Per-slice affine refinement degraded Pearson "
                        f"({affine_result.pearson_after:.4f} < "
                        f"{rigid_result.pearson_after:.4f}), "
                        f"using rigid-only result"
                    )
                reg_result = CombinedResult(
                    rigid=rigid_result,
                    refinement=affine_result,
                    pearson_before=rigid_result.pearson_before,
                    pearson_after_rigid=rigid_result.pearson_after,
                    pearson_after=(
                        affine_result.pearson_after if pearson_ok
                        else rigid_result.pearson_after
                    ),
                    refinement_applied=pearson_ok,
                )
                result.combined_result = reg_result
                apply_fn = functools.partial(
                    apply_combined_to_channel,
                    refinement_apply_fn=apply_psaffine_to_channel,
                )

            else:
                raise ValueError(f"Unknown method: {method}")

        result.timing["registration"] = time.time() - t0
        logger.info(
            f"  Pearson: {reg_result.pearson_before:.4f} -> "
            f"{reg_result.pearson_after:.4f} "
            f"({reg_result.pearson_after - reg_result.pearson_before:+.4f}) "
            f"[{result.timing['registration']:.1f}s]"
        )

        self._round_progress(
            "refinement",
            f"Registration done: Pearson "
            f"{reg_result.pearson_before:.4f} -> "
            f"{reg_result.pearson_after:.4f}",
            0.60,
        )

        # -- Apply transforms to all channels ----------------------------------
        t0 = time.time()
        n_ch = mov_reader.n_channels
        logger.info(f"\n[Apply] Transforming all {n_ch} channels...")

        xy_scale = 1.0
        z_scale = 1.0
        if out_level != reg_level:
            reg_shape = ref_reader.shape_at_level(reg_level)
            out_shape = ref_reader.shape_at_level(out_level)
            xy_scale = out_shape[1] / reg_shape[1]
            z_scale = out_shape[0] / reg_shape[0]
            logger.info(
                f"  Applying at level {out_level} "
                f"(XY scale: {xy_scale:.2f}x, Z scale: {z_scale:.2f}x)"
            )

        # For sequential chaining: apply the transform to the nuclear
        # channel at the REGISTRATION level and save separately.
        # This avoids resampling the output-level TIF back to reg level,
        # which produces different Z profiles than native IMS pyramids.
        nuc_ch_for_seq = cfg.nuclear_channel_index
        if nuc_ch_for_seq is None:
            nuc_ch_for_seq = nuc_ch
        if cfg.sequential:
            nuc_reg_level = mov_reader.get_channel(
                nuc_ch_for_seq, level=reg_level,
            )
            # For the sequential reference, apply ONLY the rigid
            # transform (no flow/refinement).  Flow deformations are
            # specific to each round pair and compound if chained,
            # causing progressive warping in later rounds.
            if hasattr(reg_result, "rigid"):
                nuc_registered_reg = apply_rigid_to_channel(
                    nuc_reg_level, reg_result.rigid,
                    xy_scale=1.0, z_scale=1.0,
                )
            else:
                nuc_registered_reg = apply_fn(
                    nuc_reg_level, reg_result,
                    xy_scale=1.0, z_scale=1.0,
                )
            # Match reference grid shape so the next round can load
            # the seq_nuclear without zoom resampling (IMS files may
            # have different pyramid shapes at the same level).
            ref_reg_shape = ref_reader.shape_at_level(reg_level)
            if nuc_registered_reg.shape != ref_reg_shape:
                logger.info(
                    f"  seq_nuclear: reshaping "
                    f"{nuc_registered_reg.shape} -> {ref_reg_shape}"
                )
                matched = np.zeros(
                    ref_reg_shape, dtype=nuc_registered_reg.dtype,
                )
                crop = tuple(
                    slice(0, min(s, r))
                    for s, r in zip(
                        nuc_registered_reg.shape, ref_reg_shape,
                    )
                )
                matched[crop] = nuc_registered_reg[crop]
                nuc_registered_reg = matched
            seq_path = self._save_channel(
                nuc_registered_reg, result.round_index,
                nuc_ch_for_seq, "seq_nuclear", reg_level,
            )
            result._sequential_nuc_path = seq_path
            del nuc_reg_level, nuc_registered_reg

        for ch in range(n_ch):
            ch_name = mov_reader.metadata.channel_names[ch]
            logger.info(f"  Channel {ch}: {ch_name}")

            self._round_progress(
                "apply",
                f"Applying ch {ch+1}/{n_ch}: {ch_name}",
                0.60 + 0.40 * ch / max(n_ch, 1),
            )

            moving_ch = mov_reader.get_channel(ch, level=out_level)
            registered = apply_fn(
                moving_ch, reg_result,
                xy_scale=xy_scale, z_scale=z_scale,
            )

            saved_path = self._save_channel(
                registered, result.round_index, ch, ch_name, out_level,
            )
            result.registered_channels[ch] = saved_path
            del registered

        result.timing["apply"] = time.time() - t0
        logger.info(
            f"  Applied transforms in {result.timing['apply']:.1f}s"
        )

        return result

    # -- I/O helpers -----------------------------------------------------------

    def _save_fixed_and_merged(self, results: list) -> None:
        """Save reference channels and optionally merged multi-channel TIFs.

        When ``save_fixed`` is True, each reference channel is written to the
        output directory as ``round1_ch{N}_{name}.tif``.

        When ``save_merged`` is True, one multi-channel file is written per
        round containing all registered channels.  A merged file for the
        reference round is also produced with the original (unregistered)
        channels.  Naming follows tile-pipeline convention:
        ``round{N}_merged.tif`` with axes (Z, C, Y, X) for ImageJ.
        """
        from ibex_aligner.io.ims_reader import IMSReader
        import tifffile

        cfg = self.config

        # Determine output level from first result
        r0 = results[0]
        first_path = list(r0.registered_channels.values())[0]
        reg_vol = tifffile.imread(str(first_path)) if first_path.suffix == ".tif" else np.load(str(first_path))
        reg_shape = reg_vol.shape
        del reg_vol

        with IMSReader(self.reference_path) as reader:
            nuc_ch = cfg.nuclear_channel_index
            if nuc_ch is None:
                nuc_ch = reader.find_nuclear_channel()
            ch_names_ref = reader.metadata.channel_names

            # Find pyramid level matching output shape
            out_level = 0
            for lvl in range(reader.metadata.n_resolution_levels):
                if reader.shape_at_level(lvl)[1] == reg_shape[1]:
                    out_level = lvl
                    break

            # Save individual fixed channels
            if cfg.save_fixed:
                logger.info("\n[Save] Writing reference channels...")
                for ch in range(reader.n_channels):
                    vol = reader.get_channel(ch, level=out_level)
                    self._save_channel(vol, 1, ch, ch_names_ref[ch], out_level)
                    del vol

            # Merged reference file
            if cfg.save_merged:
                logger.info("\n[Merge] Writing merged files...")
                ref_channels = []
                for ch in range(reader.n_channels):
                    ref_channels.append(
                        reader.get_channel(ch, level=out_level)
                    )
                merged_ref = np.stack(ref_channels, axis=0)  # (C, Z, Y, X)
                del ref_channels
                self._save_merged(
                    merged_ref, ch_names_ref, round_index=1,
                    level=out_level,
                )
                del merged_ref

        # Merged moving files
        if cfg.save_merged:
            for r in results:
                ch_vols = []
                ch_names = []
                with IMSReader(r.ims_path) as reader:
                    mov_ch_names = reader.metadata.channel_names
                for ch_idx in sorted(r.registered_channels.keys()):
                    p = r.registered_channels[ch_idx]
                    vol = (
                        tifffile.imread(str(p))
                        if p.suffix == ".tif"
                        else np.load(str(p))
                    )
                    ch_vols.append(vol)
                    ch_names.append(mov_ch_names[ch_idx])
                    del vol
                merged = np.stack(ch_vols, axis=0)  # (C, Z, Y, X)
                del ch_vols
                self._save_merged(
                    merged, ch_names, r.round_index, level=out_level,
                )
                del merged

    def _save_merged(
        self,
        stack: np.ndarray,
        channel_names: list[str],
        round_index: int,
        level: Optional[int] = None,
    ) -> Path:
        """Save a multi-channel stack as one file.

        Parameters
        ----------
        stack : np.ndarray
            (C, Z, Y, X) volume.
        channel_names : list of str
            Name per channel.
        round_index : int
            Round number for the filename.
        level : int, optional
            Pyramid level of the stack: the TIF carries its voxel size.

        Returns
        -------
        Path
            Saved file path.
        """
        fname = f"round{round_index}_merged"

        if self.config.output_format == "tif":
            try:
                import tifffile
                path = self.output_dir / f"{fname}.tif"
                # ImageJ expects (Z, C, Y, X)
                zcyx = np.moveaxis(
                    stack.astype(np.float32), 0, 1
                )
                resolution, metadata = imagej_calibration(
                    self._voxel_size_um(level), {"axes": "ZCYX"},
                )
                tifffile.imwrite(
                    str(path), zcyx, imagej=True,
                    resolution=resolution, metadata=metadata,
                )
                logger.info(
                    f"    Saved merged: {path.name} "
                    f"({stack.shape[0]}ch, {stack.shape[1]}z)"
                )
                return path
            except ImportError:
                logger.warning(
                    "tifffile not installed, saving merged as .npy"
                )

        path = self.output_dir / f"{fname}.npy"
        np.save(str(path), stack.astype(np.float32))
        logger.info(f"    Saved merged: {path.name}")
        return path

    def _save_channel(
        self,
        volume: np.ndarray,
        round_index: int,
        ch_index: int,
        ch_name: str,
        level: int,
    ) -> Path:
        """Save a registered channel volume to disk. Returns the saved path."""
        safe_name = ch_name.replace(" ", "_").replace("/", "-")
        fname = f"round{round_index}_ch{ch_index}_{safe_name}"

        if self.config.output_format == "tif":
            try:
                import tifffile
                path = self.output_dir / f"{fname}.tif"
                resolution, metadata = imagej_calibration(
                    self._voxel_size_um(level), {"axes": "ZYX"},
                )
                tifffile.imwrite(
                    str(path),
                    volume.astype(np.float32),
                    imagej=True,
                    resolution=resolution,
                    metadata=metadata,
                )
                logger.info(f"    Saved: {path}")
                return path
            except ImportError:
                logger.warning("tifffile not installed, saving as .npy")
                path = self.output_dir / f"{fname}.npy"
                np.save(str(path), volume)
                return path
        else:
            path = self.output_dir / f"{fname}.npy"
            np.save(str(path), volume.astype(np.float32))
            logger.info(f"    Saved: {path}")
            return path

    def _voxel_size_um(self, level: Optional[int]) -> Optional[tuple]:
        """(z, y, x) voxel size in um of the reference at pyramid *level*
        (the grid the registered volumes are written on); None when
        unknown."""
        if level is None:
            return None
        cache = self.__dict__.setdefault("_voxel_cache", {})
        if level not in cache:
            try:
                from ibex_aligner.io.ims_reader import IMSReader
                with IMSReader(self.reference_path) as reader:
                    vs = reader.voxel_size_at_level(level)
                cache[level] = (float(vs.z), float(vs.y), float(vs.x))
            except Exception as exc:        # written uncalibrated, as before
                logger.warning(f"    No voxel size for level {level}: {exc}")
                cache[level] = None
        return cache[level]

    def _save_preview(self, fixed, moving, transform, name, level):
        """Save a max-projection preview PNG for QC."""
        pass  # TODO: napari screenshot or matplotlib

    def _validate_inputs(self):
        if not self.reference_path.exists():
            raise FileNotFoundError(
                f"Reference IMS not found: {self.reference_path}"
            )
        for p in self.moving_paths:
            if not p.exists():
                raise FileNotFoundError(f"Moving IMS not found: {p}")

    def _setup_logging(self):
        if not self.config.log_to_file:     # the caller keeps the log
            return
        log_path = self.output_dir
        log_path.mkdir(parents=True, exist_ok=True)
        log_file = log_path / "ibex_alignment.log"

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(log_file),
            ],
        )
        logger.info(f"Logging to {log_file}")

    def _launch_napari_qc(self, results: list[RoundResult]):
        """Open napari with fixed + all registered rounds for visual QC."""
        try:
            import napari
            from ibex_aligner.io.ims_reader import IMSReader

            viewer = napari.Viewer(title="IBEX Alignment QC")

            with IMSReader(self.reference_path) as reader:
                nuc_ch = (
                    self.config.nuclear_channel_index
                    or reader.find_nuclear_channel()
                )
                fixed_vol = reader.get_channel(nuc_ch, level=0)

            viewer.add_image(
                fixed_vol, name="Round 1 (fixed)",
                colormap="blue", blending="additive",
            )

            colormaps = ["red", "green", "yellow", "magenta", "cyan"]
            for i, result in enumerate(results):
                if nuc_ch in result.registered_channels:
                    ch_ref = result.registered_channels[nuc_ch]
                    # Load from disk path if saved to free RAM
                    if isinstance(ch_ref, Path):
                        if ch_ref.suffix == ".npy":
                            vol = np.load(str(ch_ref))
                        else:
                            import tifffile
                            vol = tifffile.imread(str(ch_ref))
                    else:
                        vol = ch_ref
                    viewer.add_image(
                        vol,
                        name=f"Round {result.round_index} (registered)",
                        colormap=colormaps[i % len(colormaps)],
                        blending="additive",
                    )

            napari.run()
        except ImportError:
            logger.warning("napari not installed -- skipping QC viewer.")
        except Exception as e:
            logger.warning(f"napari QC failed: {e}")
