from __future__ import annotations

"""
Tile-Based IBEX Registration Pipeline
=======================================

Registers corresponding IMS tiles across IBEX rounds independently,
capturing local drift that a single global correction cannot.

Each IBEX round lives in its own folder containing 10-50 IMS tile files.
Tiles are matched by the shared "Image N" suffix and registered using
per-slice 2D phase correlation.

Output modes:
  - **per-round** (default): one multi-channel TIF per moving tile.
  - **merged**: one TIF per tile index containing reference channels +
    all aligned moving channels.  Stitch once in Imaris with everything
    already combined.

Usage
-----
::

    aligner = TileAligner(
        reference_folder=Path("data/IBEX1"),
        moving_folders=[Path("data/IBEX2"), Path("data/IBEX3")],
        config=TileConfig(pyramid_level=2, merge_rounds=True),
    )
    summary = aligner.run()
"""

import functools
import time
import logging
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Union
from concurrent.futures import ThreadPoolExecutor, as_completed

from ibex_aligner.tile_discovery import (
    discover_tiles,
    match_tiles,
    TileMatch,
    TileInfo,
)
from ibex_aligner.io.ims_reader import IMSReader
from ibex_aligner.registration.per_slice import (
    per_slice_register,
    apply_per_slice_to_channel,
    PerSliceResult,
)
from ibex_aligner.registration.rigid_landmark import (
    rigid_landmark_register,
    apply_rigid_to_channel,
    apply_combined_to_channel,
    RigidResult,
    CombinedResult,
    rotation_angles_deg,
)

try:
    from advanced_registration import (
        optical_flow_register, apply_flow_to_channel,
        block_match_register, apply_block_to_channel,
        per_slice_affine_register, apply_affine_to_channel,
    )
    HAS_ADVANCED = True
except ImportError:
    HAS_ADVANCED = False

logger = logging.getLogger(__name__)


@dataclass
class TileConfig:
    """
    Configuration for tile-based registration.

    Methods
    -------
    "rigid" : Rigid landmark only.
    "per_slice" : Per-slice 2D phase correlation only.
    "rigid+perslice" : Rigid + per-slice refinement.
    "rigid+flow" : Rigid + dense optical flow refinement.
    "rigid+block" : Rigid + block matching + TPS refinement.
    "rigid+affine" : Rigid + per-slice affine (RANSAC) refinement.
    """

    method: str = "rigid"

    # Common
    pyramid_level: int = 2
    output_level: int = -1  # -1 = same as pyramid_level

    # Per-slice parameters
    smoothing_sigma: float = 8.0
    optimize_z: bool = True
    z_search_range: float = 3.0
    refinement_max_shift: float = 3.0  # max XY shift (px) for per-slice refinement stage

    # Rigid landmark parameters
    brightness_percentile: float = 95.0
    ransac_inlier_threshold: float = 3.0
    match_distance_um: float = 15.0
    surface_depth_um: float = 0.0  # 0 = no filter, e.g. 25 = within 25 um of surface
    surface_bin: int = 8
    surface_median: int = 9
    surface_threshold: float = 0.2

    # Optical flow
    flow_method: str = "tvl1"
    tvl1_attachment: float = 15.0
    flow_spatial_sigma: float = 2.0
    flow_smoothing_sigma_z: float = 8.0

    # Block match
    block_size: int = 128
    block_overlap: float = 0.5
    tps_smoothing: float = 1.0
    block_smoothing_sigma_z: float = 8.0

    # Per-slice affine
    affine_feature_method: str = "centroids"
    affine_ransac_threshold: float = 3.0
    affine_smoothing_sigma_z: float = 5.0

    # Shared advanced preprocessing
    use_clahe: bool = True
    clahe_clip: float = 0.01

    # I/O
    nuclear_channel_index: Optional[int] = None  # None = auto-detect
    nuclear_channel_name: Optional[str] = None   # match by substring, e.g. "Ch1-T3"
    output_dir: str = "./ibex_tile_aligned"
    output_format: str = "tif"

    # Merge: combine reference + all aligned moving rounds into one file
    # per tile, so Imaris only needs to stitch once.
    merge_rounds: bool = False

    # Sequential: align each round to the previous round's registered
    # nuclear channel instead of always to the reference.
    sequential: bool = False

    # Save reference channels to output dir (mirroring whole-volume mode)
    save_fixed: bool = False

    # Channel rename map: IMS name -> user-assigned name.
    # Applied to merged output filenames and TIF metadata.
    channel_rename: Optional[dict] = None

    # Parallelism
    max_workers: int = 1  # >1 for concurrent tiles

    # Callbacks
    on_tile_done: Optional[callable] = None  # f(tile_idx, n_total, result)


@dataclass
class TileResult:
    """Result for a single tile pair (one moving round)."""

    tile_index: int
    ref_path: Path
    mov_path: Path
    round_name: str
    registration_result: Union[PerSliceResult, RigidResult, CombinedResult]
    timing_s: float
    channel_names: list = field(default_factory=list)

    @property
    def per_slice_result(self) -> Optional[PerSliceResult]:
        """Backwards-compatible accessor."""
        if isinstance(self.registration_result, PerSliceResult):
            return self.registration_result
        return None

    @property
    def rigid_result(self) -> Optional[RigidResult]:
        """Accessor for rigid result."""
        if isinstance(self.registration_result, RigidResult):
            return self.registration_result
        return None

    @property
    def combined_result(self) -> Optional[CombinedResult]:
        """Accessor for combined rigid + per-slice result."""
        if isinstance(self.registration_result, CombinedResult):
            return self.registration_result
        return None

    @property
    def pearson_before(self) -> float:
        return self.registration_result.pearson_before

    @property
    def pearson_after(self) -> float:
        return self.registration_result.pearson_after


@dataclass
class TileSummary:
    """Aggregate results across all tiles and rounds."""

    results: list[TileResult]
    n_tiles: int
    n_rounds: int
    mean_pearson_before: float
    mean_pearson_after: float
    mean_delta: float
    total_time_s: float


class TileAligner:
    """
    Tile-based IBEX registration pipeline.

    Discovers tiles in round folders, matches them by index,
    and registers each pair independently using per-slice 2D
    phase correlation.

    Parameters
    ----------
    reference_folder : Path
        Folder containing IMS tiles for the reference round.
    moving_folders : Path or list[Path]
        One or more folders containing IMS tiles for moving rounds.
        A single Path is accepted for backwards compatibility.
    config : TileConfig, optional
    """

    def __init__(
        self,
        reference_folder: Path,
        moving_folders: Union[Path, list[Path]],
        config: Optional[TileConfig] = None,
        *,
        moving_folder: Optional[Path] = None,
    ):
        self.reference_folder = Path(reference_folder)
        self.config = config or TileConfig()
        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Accept both old (moving_folder=) and new (moving_folders=) API
        if moving_folder is not None and isinstance(moving_folders, Path):
            # Old kwarg used
            self.moving_folders = [Path(moving_folder)]
        elif isinstance(moving_folders, (str, Path)):
            self.moving_folders = [Path(moving_folders)]
        else:
            self.moving_folders = [Path(p) for p in moving_folders]

        self._nuclear_channel: Optional[int] = self.config.nuclear_channel_index

    def run(self) -> TileSummary:
        """
        Run tile-based registration for all matched tile pairs
        across all moving rounds.

        Returns
        -------
        TileSummary
        """
        t_start = time.time()
        cfg = self.config

        # Discover reference tiles once
        ref_tiles = discover_tiles(self.reference_folder)

        # Per-round: discover, match, register
        all_results: list[TileResult] = []
        # tile_index -> {round_name: (PerSliceResult, mov_reader_path)}
        # Used for merge mode to collect results before writing.
        round_data: dict[int, list[dict]] = {}

        # Sequential mode: track per-tile registered nuclear volumes
        # from the previous round so the next round aligns to them.
        # Maps tile_index -> np.ndarray (registered nuclear at reg level)
        prev_round_nuclear: dict[int, np.ndarray] = {}

        if cfg.sequential:
            logger.info("  Mode: SEQUENTIAL (each round aligned to previous)")

        for round_idx, mov_folder in enumerate(self.moving_folders):
            mov_tiles = discover_tiles(mov_folder)
            matches = match_tiles(ref_tiles, mov_tiles)

            if not matches:
                logger.warning(
                    f"No matching tiles for {mov_folder.name}, skipping."
                )
                continue

            logger.info("=" * 60)
            logger.info("TILE-BASED IBEX REGISTRATION")
            logger.info(f"  Reference: {self.reference_folder}")
            logger.info(f"  Moving:    {mov_folder}")
            if cfg.sequential and round_idx > 0:
                logger.info(f"  Sequential: aligning to round {round_idx}")
            logger.info(f"  Tiles:     {len(matches)}")
            logger.info(f"  Method:    {cfg.method}")
            logger.info(f"  Level:     {cfg.pyramid_level}")
            logger.info(f"  Merge:     {cfg.merge_rounds}")
            logger.info(f"  Output:    {self.output_dir}")
            logger.info("=" * 60)

            n_total = len(matches) * len(self.moving_folders)

            # Track this round's nuclear channels for sequential chaining
            current_round_nuclear: dict[int, np.ndarray] = {}

            for i, match in enumerate(matches):
                logger.info(
                    f"\n--- {mov_folder.name} / Tile {match.tile_index} "
                    f"({i + 1}/{len(matches)}) ---"
                )

                # Sequential: use previous round's registered nuclear
                fixed_override = None
                if cfg.sequential and round_idx > 0:
                    fixed_override = prev_round_nuclear.get(
                        match.tile_index
                    )
                    if fixed_override is not None:
                        logger.info(
                            f"  Sequential: using round {round_idx} "
                            f"tile {match.tile_index} as fixed"
                        )
                    else:
                        logger.warning(
                            f"  Sequential: no previous result for "
                            f"tile {match.tile_index}, using reference"
                        )

                result, aligned_stack, seq_nuclear = self._align_one_tile(
                    match, fixed_override=fixed_override,
                )
                all_results.append(result)

                # Capture nuclear channel at REGISTRATION level for
                # sequential chaining.  Using the reg-level volume
                # directly avoids the IMS-vs-zoom Z profile mismatch
                # that occurs when resampling output-level data back.
                if cfg.sequential:
                    current_round_nuclear[match.tile_index] = (
                        seq_nuclear
                    )

                # In non-merge mode, save immediately per round
                if not cfg.merge_rounds:
                    self._save_tile(
                        aligned_stack,
                        channel_names=result.channel_names,
                        filename_stem=f"{match.moving.path.stem}_aligned",
                        voxel_size_zyx=self._output_voxel_size(
                            match.reference.path,
                        ),
                    )

                # Collect for merge -- save to disk to avoid
                # holding all aligned stacks in RAM simultaneously
                if cfg.merge_rounds:
                    tmp_path = (
                        self.output_dir
                        / f".tmp_{mov_folder.name}_tile{match.tile_index}.npy"
                    )
                    np.save(str(tmp_path), aligned_stack)
                    round_data.setdefault(match.tile_index, []).append(
                        {
                            "round_name": mov_folder.name,
                            "mov_path": match.moving.path,
                            "ref_path": match.reference.path,
                            "result": result.registration_result,
                            "aligned_path": tmp_path,
                            "channel_names": result.channel_names,
                        }
                    )
                    del aligned_stack

                if cfg.on_tile_done:
                    cfg.on_tile_done(
                        match.tile_index, n_total, result
                    )

            # Update sequential chain for next round
            if cfg.sequential:
                prev_round_nuclear = current_round_nuclear

        # Merge mode: write one file per tile with all rounds combined
        if cfg.merge_rounds and round_data:
            self._write_merged(ref_tiles, round_data)

        # Save reference channels if requested
        if cfg.save_fixed:
            self._save_fixed_channels(ref_tiles)

        total_time = time.time() - t_start
        summary = self._build_summary(
            all_results, len(self.moving_folders), total_time
        )
        self._log_summary(summary)
        return summary

    # ------------------------------------------------------------------
    # Core registration
    # ------------------------------------------------------------------

    def _align_one_tile(
        self,
        match: TileMatch,
        fixed_override: Optional[np.ndarray] = None,
    ) -> tuple[TileResult, np.ndarray]:
        """
        Register one tile pair and return the aligned CZYX stack.

        Parameters
        ----------
        match : TileMatch
            Reference/moving tile pair.
        fixed_override : np.ndarray, optional
            When running in sequential mode, the previous round's registered
            nuclear channel for this tile.  Replaces the reference IMS
            channel as the fixed target for registration.

        Returns
        -------
        (TileResult, aligned_stack)
            aligned_stack has shape (C, Z, Y, X).
        """
        t0 = time.time()
        cfg = self.config

        with (
            IMSReader(match.reference.path) as ref_reader,
            IMSReader(match.moving.path) as mov_reader,
        ):
            nuc_ch = self._resolve_nuclear_channel(ref_reader)

            if fixed_override is not None:
                # Sequential mode: use provided volume as fixed target
                fixed = fixed_override.astype(np.float32)
                # Resample if shape differs from registration level
                reg_shape = ref_reader.shape_at_level(cfg.pyramid_level)
                if fixed.shape != reg_shape:
                    from scipy.ndimage import zoom
                    factors = tuple(
                        r / f for r, f in zip(reg_shape, fixed.shape)
                    )
                    logger.info(
                        f"  Resampling override {fixed.shape} -> "
                        f"{reg_shape}"
                    )
                    fixed = zoom(fixed, factors, order=1)
            else:
                fixed = ref_reader.get_channel(
                    nuc_ch, level=cfg.pyramid_level,
                )
            moving = mov_reader.get_channel(nuc_ch, level=cfg.pyramid_level)

            # IMS pyramids can downsample Z differently across files
            if fixed.shape != moving.shape:
                min_shape = tuple(
                    min(f, m) for f, m in zip(fixed.shape, moving.shape)
                )
                logger.warning(
                    f"  Shape mismatch: fixed={fixed.shape} vs "
                    f"moving={moving.shape}, cropping to {min_shape}"
                )
                fixed = fixed[: min_shape[0], : min_shape[1], : min_shape[2]]
                moving = moving[
                    : min_shape[0], : min_shape[1], : min_shape[2]
                ]

            # --- Surface-masked CLAHE preprocessing for registration ---
            # Compute tissue surface on original intensities, run CLAHE,
            # then zero noise above surface and apply depth focus taper.
            # Transforms are computed on prepared volumes and applied
            # to original intensities via apply_fn.
            if cfg.use_clahe:
                from ibex_aligner.utils.preprocessing import prepare_for_registration
                vs = ref_reader.voxel_size_at_level(cfg.pyramid_level)
                prep_voxel = (vs.z, vs.y, vs.x)
                fixed_reg, surface_z_fixed = prepare_for_registration(
                    fixed, prep_voxel,
                    clahe_clip=cfg.clahe_clip,
                    surface_bin=cfg.surface_bin,
                    surface_median=cfg.surface_median,
                    surface_threshold=cfg.surface_threshold,
                    focus_depth_um=cfg.surface_depth_um,
                )
                moving_reg, surface_z_moving = prepare_for_registration(
                    moving, prep_voxel,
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

            # --- Method dispatch ---
            if cfg.method.startswith("rigid"):
                vs = ref_reader.voxel_size_at_level(cfg.pyramid_level)
                voxel_size_zyx = (vs.z, vs.y, vs.x)
                rigid_result, rigid_registered = rigid_landmark_register(
                    fixed_reg,
                    moving_reg,
                    voxel_size_zyx=voxel_size_zyx,
                    brightness_percentile=cfg.brightness_percentile,
                    match_distance_um=cfg.match_distance_um,
                    inlier_threshold_um=cfg.ransac_inlier_threshold,
                    surface_depth_um=cfg.surface_depth_um,
                    surface_bin=cfg.surface_bin,
                    surface_median=cfg.surface_median,
                    surface_threshold=cfg.surface_threshold,
                    precomputed_surface_fixed=surface_z_fixed,
                    precomputed_surface_moving=surface_z_moving,
                )

                # Quality gate: if rigid degraded Pearson, replace
                # with identity so refinement works on original data.
                if rigid_result.pearson_after < rigid_result.pearson_before:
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

                if cfg.method == "rigid+perslice":
                    # Stage 2: per-slice refinement on rigid result
                    ps_result, _ = per_slice_register(
                        fixed_reg,
                        rigid_registered,
                        smoothing_sigma=cfg.smoothing_sigma,
                        optimize_z=cfg.optimize_z,
                        z_search_range=cfg.z_search_range,
                        max_shift=cfg.refinement_max_shift,
                    )
                    pearson_improved = (
                        ps_result.pearson_after >= rigid_result.pearson_after
                    )
                    if not pearson_improved:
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
                            ps_result.pearson_after if pearson_improved
                            else rigid_result.pearson_after
                        ),
                        refinement_applied=pearson_improved,
                    )
                    apply_fn = apply_combined_to_channel

                elif cfg.method == "rigid+flow":
                    if not HAS_ADVANCED:
                        raise ImportError(
                            "advanced_registration package not found. "
                            "Ensure it is on the Python path."
                        )
                    flow_result, _ = optical_flow_register(
                        fixed_reg,
                        rigid_registered,
                        method=cfg.flow_method,
                        smoothing_sigma_z=cfg.flow_smoothing_sigma_z,
                        optimize_z=cfg.optimize_z,
                        z_search_range=cfg.z_search_range,
                        use_clahe=False,  # already CLAHE'd at top level
                        clahe_clip=cfg.clahe_clip,
                        tvl1_attachment=cfg.tvl1_attachment,
                        spatial_sigma=cfg.flow_spatial_sigma,
                    )
                    pearson_improved = (
                        flow_result.pearson_after >= rigid_result.pearson_after
                    )
                    if not pearson_improved:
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
                            flow_result.pearson_after if pearson_improved
                            else rigid_result.pearson_after
                        ),
                        refinement_applied=pearson_improved,
                    )
                    apply_fn = functools.partial(
                        apply_combined_to_channel,
                        refinement_apply_fn=apply_flow_to_channel,
                    )

                elif cfg.method == "rigid+block":
                    if not HAS_ADVANCED:
                        raise ImportError(
                            "advanced_registration package not found. "
                            "Ensure it is on the Python path."
                        )
                    block_result, _ = block_match_register(
                        fixed_reg,
                        rigid_registered,
                        block_size=cfg.block_size,
                        overlap=cfg.block_overlap,
                        tps_smoothing=cfg.tps_smoothing,
                        smoothing_sigma_z=cfg.block_smoothing_sigma_z,
                        optimize_z=cfg.optimize_z,
                        z_search_range=cfg.z_search_range,
                        use_clahe=False,  # already CLAHE'd at top level
                        clahe_clip=cfg.clahe_clip,
                    )
                    pearson_improved = (
                        block_result.pearson_after >= rigid_result.pearson_after
                    )
                    if not pearson_improved:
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
                            block_result.pearson_after if pearson_improved
                            else rigid_result.pearson_after
                        ),
                        refinement_applied=pearson_improved,
                    )
                    apply_fn = functools.partial(
                        apply_combined_to_channel,
                        refinement_apply_fn=apply_block_to_channel,
                    )

                elif cfg.method == "rigid+affine":
                    if not HAS_ADVANCED:
                        raise ImportError(
                            "advanced_registration package not found. "
                            "Ensure it is on the Python path."
                        )
                    affine_result, _ = per_slice_affine_register(
                        fixed_reg,
                        rigid_registered,
                        feature_method=cfg.affine_feature_method,
                        smoothing_sigma_z=cfg.affine_smoothing_sigma_z,
                        optimize_z=cfg.optimize_z,
                        z_search_range=cfg.z_search_range,
                        use_clahe=False,  # already CLAHE'd at top level
                        clahe_clip=cfg.clahe_clip,
                        ransac_threshold=cfg.affine_ransac_threshold,
                    )
                    pearson_improved = (
                        affine_result.pearson_after >= rigid_result.pearson_after
                    )
                    if not pearson_improved:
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
                            affine_result.pearson_after if pearson_improved
                            else rigid_result.pearson_after
                        ),
                        refinement_applied=pearson_improved,
                    )
                    apply_fn = functools.partial(
                        apply_combined_to_channel,
                        refinement_apply_fn=apply_affine_to_channel,
                    )

                else:
                    # Plain rigid
                    reg_result = rigid_result
                    apply_fn = apply_rigid_to_channel
            else:
                reg_result, _ = per_slice_register(
                    fixed_reg,
                    moving_reg,
                    smoothing_sigma=cfg.smoothing_sigma,
                    optimize_z=cfg.optimize_z,
                    z_search_range=cfg.z_search_range,
                )
                apply_fn = apply_per_slice_to_channel

            # Output level + scale factors
            out_level = cfg.output_level if cfg.output_level >= 0 else cfg.pyramid_level

            xy_scale = 1.0
            z_scale = 1.0
            if out_level != cfg.pyramid_level:
                reg_shape = ref_reader.shape_at_level(cfg.pyramid_level)
                out_shape = ref_reader.shape_at_level(out_level)
                xy_scale = out_shape[1] / reg_shape[1]
                z_scale = out_shape[0] / reg_shape[0]

            # Apply correction to every channel
            corrected = []
            for ch in range(mov_reader.n_channels):
                ch_data = mov_reader.get_channel(ch, level=out_level)
                corrected.append(
                    apply_fn(
                        ch_data, reg_result,
                        xy_scale=xy_scale,
                        z_scale=z_scale,
                    )
                )

            aligned_stack = np.stack(corrected, axis=0)  # (C, Z, Y, X)

            # Sequential chaining: apply transform at reg level to
            # the nuclear channel.  When output_level == pyramid_level
            # this is just a copy from aligned_stack.
            seq_nuclear = None
            if cfg.sequential:
                # For the sequential reference, apply ONLY the rigid
                # transform (no flow/refinement).  Flow deformations
                # are specific to each round pair and compound if
                # chained, causing progressive warping in later rounds.
                nuc_reg = mov_reader.get_channel(
                    nuc_ch, level=cfg.pyramid_level,
                )
                if hasattr(reg_result, "rigid"):
                    seq_nuclear = apply_rigid_to_channel(
                        nuc_reg, reg_result.rigid,
                        xy_scale=1.0, z_scale=1.0,
                    )
                else:
                    seq_nuclear = apply_fn(
                        nuc_reg, reg_result,
                        xy_scale=1.0, z_scale=1.0,
                    )
                # Match reference grid shape so the next round can
                # load without zoom resampling (IMS files may have
                # different pyramid shapes at the same level).
                ref_reg_shape = ref_reader.shape_at_level(
                    cfg.pyramid_level,
                )
                if seq_nuclear.shape != ref_reg_shape:
                    logger.info(
                        f"  seq_nuclear: reshaping "
                        f"{seq_nuclear.shape} -> {ref_reg_shape}"
                    )
                    matched = np.zeros(
                        ref_reg_shape, dtype=seq_nuclear.dtype,
                    )
                    crop = tuple(
                        slice(0, min(s, r))
                        for s, r in zip(
                            seq_nuclear.shape, ref_reg_shape,
                        )
                    )
                    matched[crop] = seq_nuclear[crop]
                    seq_nuclear = matched

            # Cache channel names while reader is still open (item 10)
            mov_channel_names = list(mov_reader.metadata.channel_names)

        timing = time.time() - t0
        logger.info(
            f"  Tile {match.tile_index}: "
            f"Pearson {reg_result.pearson_before:.4f} -> "
            f"{reg_result.pearson_after:.4f} "
            f"({reg_result.pearson_after - reg_result.pearson_before:+.4f}) "
            f"[{timing:.1f}s]"
        )

        result = TileResult(
            tile_index=match.tile_index,
            ref_path=match.reference.path,
            mov_path=match.moving.path,
            round_name=match.moving.round_name,
            registration_result=reg_result,
            timing_s=timing,
            channel_names=mov_channel_names,
        )
        return result, aligned_stack, seq_nuclear

    # ------------------------------------------------------------------
    # Merge: ref channels + all aligned moving channels -> one file
    # ------------------------------------------------------------------

    def _write_merged(
        self,
        ref_tiles: list[TileInfo],
        round_data: dict[int, list[dict]],
    ) -> None:
        """
        For each tile index, write one TIF with:
          [ref_ch0, ref_ch1, ..., mov1_ch0, mov1_ch1, ..., mov2_ch0, ...]

        Channel names are prefixed with the round folder name.
        """
        cfg = self.config
        out_level = cfg.output_level if cfg.output_level >= 0 else cfg.pyramid_level

        ref_map = {t.tile_index: t for t in ref_tiles}
        n_merged = 0

        for tile_idx in sorted(round_data.keys()):
            ref_tile = ref_map.get(tile_idx)
            if ref_tile is None:
                continue

            logger.info(f"\n  Merging tile {tile_idx}...")

            # Load reference channels at output level
            rename = cfg.channel_rename or {}
            with IMSReader(ref_tile.path) as ref_reader:
                ref_channels = []
                ref_names = []
                ref_round = ref_tile.round_name
                for ch in range(ref_reader.n_channels):
                    ref_channels.append(
                        ref_reader.get_channel(ch, level=out_level)
                    )
                    ims_name = ref_reader.metadata.channel_names[ch]
                    ch_label = rename.get(ims_name, ims_name)
                    ref_names.append(f"{ref_round}_{ch_label}")

            # Collect aligned moving stacks in folder order
            all_channels = list(ref_channels)
            all_names = list(ref_names)

            for entry in round_data[tile_idx]:
                mov_round = entry["round_name"]
                # Load memory-mapped to avoid holding all stacks in RAM
                mov_stack = np.load(
                    str(entry["aligned_path"]), mmap_mode="r",
                )  # (C, Z, Y, X)
                mov_ch_names = entry.get(
                    "channel_names",
                    self._get_channel_names(entry["mov_path"]),
                )

                # Ensure Z dimensions match (crop to min)
                ref_z = all_channels[0].shape[0]
                mov_z = mov_stack.shape[1]
                if mov_z != ref_z:
                    min_z = min(ref_z, mov_z)
                    logger.warning(
                        f"    Z mismatch in merge: ref={ref_z} vs "
                        f"{mov_round}={mov_z}, cropping to {min_z}"
                    )
                    if ref_z > min_z:
                        all_channels = [c[:min_z] for c in all_channels]
                    mov_stack = mov_stack[:, :min_z]

                for ch in range(mov_stack.shape[0]):
                    all_channels.append(mov_stack[ch])
                    raw = (
                        mov_ch_names[ch] if ch < len(mov_ch_names)
                        else f"ch{ch}"
                    )
                    ch_label = rename.get(raw, raw)
                    all_names.append(f"{mov_round}_{ch_label}")

            merged = np.stack(all_channels, axis=0)  # (C, Z, Y, X)

            # Release mmap references before deleting temp files
            del all_channels, mov_stack

            # Use the tile index from the reference filename
            self._save_tile(
                merged,
                channel_names=all_names,
                filename_stem=f"Image_{tile_idx:02d}_merged",
                voxel_size_zyx=self._output_voxel_size(ref_tile.path),
            )
            del merged

            # Clean up temp files for this tile
            import gc
            gc.collect()
            for entry in round_data[tile_idx]:
                tmp = entry.get("aligned_path")
                if tmp is not None and tmp.exists():
                    try:
                        tmp.unlink()
                    except PermissionError:
                        logger.warning(f"    Could not delete {tmp.name}")

            n_merged += 1

        logger.info(f"  Merged {n_merged} tiles")

    def _save_fixed_channels(self, ref_tiles: list[TileInfo]) -> None:
        """Save reference channels to the output directory."""
        cfg = self.config
        out_level = (
            cfg.output_level if cfg.output_level >= 0 else cfg.pyramid_level
        )

        logger.info("\nSaving reference channels...")
        for tile in ref_tiles:
            with IMSReader(tile.path) as reader:
                channels = []
                names = []
                for ch in range(reader.n_channels):
                    channels.append(
                        reader.get_channel(ch, level=out_level)
                    )
                    ims_name = reader.metadata.channel_names[ch]
                    rename = cfg.channel_rename or {}
                    names.append(rename.get(ims_name, ims_name))

            stack = np.stack(channels, axis=0)
            stem = tile.path.stem
            self._save_tile(
                stack, channel_names=names,
                filename_stem=f"{stem}_reference",
                voxel_size_zyx=self._output_voxel_size(tile.path),
            )
        logger.info(f"  Saved {len(ref_tiles)} reference tiles")

    # ------------------------------------------------------------------
    # I/O helpers
    # ------------------------------------------------------------------

    def _output_voxel_size(self, ims_path: Path) -> Optional[tuple]:
        """(z, y, x) voxel size in um of *ims_path* at the output level;
        None when unknown (the TIF is then written uncalibrated)."""
        cfg = self.config
        level = cfg.output_level if cfg.output_level >= 0 else cfg.pyramid_level
        try:
            with IMSReader(ims_path) as reader:
                vs = reader.voxel_size_at_level(level)
            return (float(vs.z), float(vs.y), float(vs.x))
        except Exception as exc:
            logger.warning(f"    No voxel size in {Path(ims_path).name}: {exc}")
            return None

    def _get_channel_names(self, ims_path: Path) -> list[str]:
        """Read channel names from an IMS file without loading data."""
        with IMSReader(ims_path) as reader:
            return list(reader.metadata.channel_names)

    def _resolve_nuclear_channel(self, reader: IMSReader) -> int:
        """Return nuclear channel index, auto-detecting and caching."""
        if self._nuclear_channel is not None:
            return self._nuclear_channel

        # Match by name substring if provided
        if self.config.nuclear_channel_name:
            pattern = self.config.nuclear_channel_name.lower()
            for i, name in enumerate(reader.metadata.channel_names):
                if pattern in name.lower():
                    logger.info(
                        f"Nuclear channel matched by name: "
                        f"{i} ('{name}')"
                    )
                    self._nuclear_channel = i
                    return i
            logger.warning(
                f"No channel matching '{self.config.nuclear_channel_name}' "
                f"in {reader.metadata.channel_names}, falling back to auto-detect."
            )

        self._nuclear_channel = reader.find_nuclear_channel()
        return self._nuclear_channel

    def _save_tile(
        self,
        stack: np.ndarray,
        channel_names: list[str],
        filename_stem: str,
        voxel_size_zyx: Optional[tuple] = None,
    ) -> None:
        """
        Save a multi-channel tile as a single file.

        Parameters
        ----------
        stack : (C, Z, Y, X) array
        channel_names : per-channel labels
        filename_stem : output filename without extension
        voxel_size_zyx : (z, y, x) in um, optional -- the TIF carries it
        """
        if self.config.output_format == "tif":
            try:
                import tifffile
                from ibex_aligner.pipeline import imagej_calibration

                path = self.output_dir / f"{filename_stem}.tif"
                # ImageJ requires TZCYXS axis order;
                # stack is (C, Z, Y, X) -> transpose to (Z, C, Y, X)
                zcyx = np.moveaxis(stack, 0, 1).astype(np.float32)
                metadata = {"axes": "ZCYX"}
                if channel_names:
                    metadata["Labels"] = list(channel_names)
                resolution, metadata = imagej_calibration(
                    voxel_size_zyx, metadata,
                )
                tifffile.imwrite(
                    str(path), zcyx, imagej=True,
                    resolution=resolution, metadata=metadata,
                )
                logger.info(
                    f"    Saved: {path.name} "
                    f"({stack.shape[0]}ch, {stack.shape[1]}z)"
                )
            except ImportError:
                logger.warning("tifffile not installed, saving as .npy")
                np.save(
                    str(self.output_dir / f"{filename_stem}.npy"), stack
                )
        else:
            path = self.output_dir / f"{filename_stem}.npy"
            np.save(str(path), stack.astype(np.float32))
            logger.info(f"    Saved: {path.name}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    @staticmethod
    def _build_summary(
        results: list[TileResult],
        n_rounds: int,
        total_time: float,
    ) -> TileSummary:
        """Aggregate per-tile results into a summary."""
        befores = [r.pearson_before for r in results]
        afters = [r.pearson_after for r in results]
        deltas = [a - b for a, b in zip(afters, befores)]

        tile_indices = {r.tile_index for r in results}

        return TileSummary(
            results=results,
            n_tiles=len(tile_indices),
            n_rounds=n_rounds,
            mean_pearson_before=float(np.mean(befores)),
            mean_pearson_after=float(np.mean(afters)),
            mean_delta=float(np.mean(deltas)),
            total_time_s=total_time,
        )

    @staticmethod
    def _log_summary(summary: TileSummary) -> None:
        """Log the final summary."""
        logger.info("\n" + "=" * 60)
        logger.info("TILE REGISTRATION SUMMARY")
        logger.info(f"  Tiles:               {summary.n_tiles}")
        logger.info(f"  Moving rounds:       {summary.n_rounds}")
        logger.info(
            f"  Mean Pearson before: {summary.mean_pearson_before:.4f}"
        )
        logger.info(
            f"  Mean Pearson after:  {summary.mean_pearson_after:.4f}"
        )
        logger.info(
            f"  Mean delta:          {summary.mean_delta:+.4f}"
        )
        logger.info(f"  Total time:          {summary.total_time_s:.1f}s")
        logger.info("=" * 60)
