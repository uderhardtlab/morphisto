from __future__ import annotations

"""
Stage 3 -- Deformable (Non-linear) Registration
================================================

Two backends available (auto-selected):

1. SimpleITK Demons (fast, good for small deformations)
   - Symmetric diffeomorphic demons
   - GPU preprocessing, CPU registration (C++ optimized)
   - Best for: minor local tissue distortions

2. SimpleITK SyN-like via B-spline (robust, invertible)
   - B-spline free-form deformation field
   - Captures larger local deformations
   - Best for: significant tissue deformation between rounds

3. DIPY Symmetric Diffeomorphic (optional, true SyN)
   - Full SyN with Cross-Correlation or Expectation-Maximization
   - Invertible, topology-preserving
   - Best for: publication-quality registration

Output: Dense 3D displacement field that can be applied to ALL channels.
"""

import numpy as np
import logging
from typing import Optional
from pathlib import Path

logger = logging.getLogger(__name__)

try:
    import SimpleITK as sitk
    HAS_SITK = True
except ImportError:
    HAS_SITK = False

from ibex_aligner.utils.preprocessing import HAS_CUPY
if HAS_CUPY:
    import cupy as cp


# -- Demons (fast, small deformations) ----------------------------------------

def demons_register(
    fixed_vol: np.ndarray,
    moving_vol: np.ndarray,
    voxel_size_zyx: tuple,
    initial_transform: Optional["sitk.Transform"] = None,
    n_iterations: list = None,
    smoothing_sigma: float = 2.0,
    on_iteration: Optional[callable] = None,
) -> tuple["sitk.DisplacementFieldTransform", np.ndarray]:
    """
    Symmetric diffeomorphic Demons registration.

    Parameters
    ----------
    fixed_vol, moving_vol : (Z, Y, X) already affine-registered volumes
    voxel_size_zyx : physical voxel size
    initial_transform : optional affine initializer
    n_iterations : iterations per level [200, 100, 50]
    smoothing_sigma : displacement field smoothing (um)

    Returns
    -------
    disp_field_transform : SimpleITK DisplacementFieldTransform
    registered_vol : (Z, Y, X) deformably registered volume
    """
    if not HAS_SITK:
        raise ImportError("SimpleITK required.")
    if n_iterations is None:
        n_iterations = [200, 100, 50]

    from ibex_aligner.utils.preprocessing import percentile_normalize
    from ibex_aligner.registration.affine import numpy_to_sitk, sitk_to_numpy

    logger.info("--- Demons Deformable Registration ---")

    fixed_n = percentile_normalize(fixed_vol).astype(np.float32)
    moving_n = percentile_normalize(moving_vol).astype(np.float32)
    fixed_itk = numpy_to_sitk(fixed_n, voxel_size_zyx)
    moving_itk = numpy_to_sitk(moving_n, voxel_size_zyx)

    # Apply initial transform if provided (resample moving first)
    if initial_transform is not None:
        moving_itk = sitk.Resample(
            moving_itk, fixed_itk, initial_transform,
            sitk.sitkLinear, 0.0, sitk.sitkFloat32,
        )

    # Symmetric Demons filter
    demons = sitk.FastSymmetricForcesDemonsRegistrationFilter()
    demons.SetNumberOfIterations(n_iterations[-1])
    demons.SetMaximumRMSError(0.01)
    demons.SetSmoothDisplacementField(True)
    demons.SetSmoothUpdateField(True)
    demons.SetStandardDeviations(smoothing_sigma)
    demons.SetUpdateFieldStandardDeviations(smoothing_sigma)

    logger.info(
        f"  Demons iterations={n_iterations} | sigma_field={smoothing_sigma}um"
    )

    # Multi-resolution via pyramid
    fixed_cast = sitk.Cast(fixed_itk, sitk.sitkFloat32)
    moving_cast = sitk.Cast(moving_itk, sitk.sitkFloat32)

    # Build multi-resolution pyramid manually
    displacement_field = None
    for level, n_iter in enumerate(n_iterations):
        shrink = 2 ** (len(n_iterations) - 1 - level)
        if shrink > 1:
            fixed_level = sitk.Shrink(fixed_cast, [shrink] * 3)
            moving_level = sitk.Shrink(moving_cast, [shrink] * 3)
        else:
            fixed_level = fixed_cast
            moving_level = moving_cast

        demons.SetNumberOfIterations(n_iter)
        if displacement_field is not None:
            # Upsample previous field
            displacement_field = sitk.Resample(
                displacement_field, fixed_level, sitk.Transform(),
                sitk.sitkLinear, 0.0,
            )
            displacement_field = sitk.Cast(
                displacement_field, sitk.sitkVectorFloat64
            )
            demons.SetInitialDisplacementField(displacement_field)

        displacement_field = demons.Execute(fixed_level, moving_level)
        total_iters = sum(n_iterations)
        completed = sum(n_iterations[:level + 1])
        logger.info(
            f"  Level {level} (shrink={shrink}): "
            f"RMS={demons.GetRMSChange():.4f} | "
            f"Metric={demons.GetMetric():.4f}"
        )
        if on_iteration is not None:
            on_iteration(completed, demons.GetMetric(), total_iters)

    # Upsample to full resolution if needed
    if displacement_field.GetSize() != fixed_cast.GetSize():
        displacement_field = sitk.Resample(
            displacement_field, fixed_cast, sitk.Transform(),
            sitk.sitkLinear, 0.0,
        )

    disp_transform = sitk.DisplacementFieldTransform(
        sitk.Cast(displacement_field, sitk.sitkVectorFloat64)
    )

    registered_itk = sitk.Resample(
        moving_cast, fixed_cast, disp_transform,
        sitk.sitkLinear, 0.0, sitk.sitkFloat32,
    )
    registered_vol = sitk_to_numpy(registered_itk)

    return disp_transform, registered_vol


# -- B-Spline FFD (larger deformations) ---------------------------------------

def bspline_register(
    fixed_vol: np.ndarray,
    moving_vol: np.ndarray,
    voxel_size_zyx: tuple,
    initial_transform: Optional["sitk.Transform"] = None,
    control_point_spacing_um: float = 50.0,
    n_iterations: int = 100,
    shrink_factors: list = None,
    smoothing_sigmas: list = None,
    on_iteration: Optional[callable] = None,
) -> tuple["sitk.Transform", np.ndarray]:
    """
    B-spline free-form deformation registration.
    Good for larger non-linear deformations (e.g. tissue folding).

    control_point_spacing_um : B-spline grid spacing in um.
        Smaller = more flexible but more regularization needed (50-100um typical).
    """
    if not HAS_SITK:
        raise ImportError("SimpleITK required.")
    if shrink_factors is None:
        shrink_factors = [4, 2, 1]
    if smoothing_sigmas is None:
        smoothing_sigmas = [2.0, 1.0, 0.0]

    from ibex_aligner.utils.preprocessing import percentile_normalize
    from ibex_aligner.registration.affine import numpy_to_sitk, sitk_to_numpy

    logger.info("--- B-Spline FFD Deformable Registration ---")

    fixed_n = percentile_normalize(fixed_vol).astype(np.float32)
    moving_n = percentile_normalize(moving_vol).astype(np.float32)
    fixed_itk = numpy_to_sitk(fixed_n, voxel_size_zyx)
    moving_itk = numpy_to_sitk(moving_n, voxel_size_zyx)

    # Define B-spline grid (minimum 2 intervals per axis to avoid
    # degenerate spacing when shrink factors are applied)
    transform_domain_mesh_size = [
        max(2, int(s * sp / control_point_spacing_um))
        for s, sp in zip(fixed_itk.GetSize(), fixed_itk.GetSpacing())
    ]
    logger.info(
        f"  B-spline mesh size: {transform_domain_mesh_size} | "
        f"Spacing: {control_point_spacing_um}um"
    )

    initial_bspline = sitk.BSplineTransformInitializer(
        image1=fixed_itk,
        transformDomainMeshSize=transform_domain_mesh_size,
        order=3,
    )

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=64)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.1, seed=42)
    reg.SetInterpolator(sitk.sitkLinear)

    reg.SetOptimizerAsLBFGSB(
        gradientConvergenceTolerance=1e-5,
        numberOfIterations=n_iterations,
        maximumNumberOfCorrections=5,
        maximumNumberOfFunctionEvaluations=1000,
        costFunctionConvergenceFactor=1e7,
    )

    reg.SetShrinkFactorsPerLevel(shrinkFactors=shrink_factors)
    reg.SetSmoothingSigmasPerLevel(smoothingSigmas=smoothing_sigmas)
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

    # Pre-apply affine by resampling (CompositeTransform can't compute
    # Jacobian in-place, so we bake the affine into the moving image first)
    if initial_transform is not None:
        moving_itk = sitk.Resample(
            moving_itk, fixed_itk, initial_transform,
            sitk.sitkLinear, 0.0, sitk.sitkFloat32,
        )
        logger.info("  Pre-applied affine transform to moving image.")

    reg.SetInitialTransform(initial_bspline, inPlace=True)

    def _log():
        iteration = reg.GetOptimizerIteration()
        metric = reg.GetMetricValue()
        logger.debug(f"  Iter {iteration} | {metric:.6f}")
        if on_iteration is not None:
            on_iteration(iteration, metric, n_iterations)

    reg.AddCommand(sitk.sitkIterationEvent, _log)

    final_bspline = reg.Execute(
        sitk.Cast(fixed_itk, sitk.sitkFloat32),
        sitk.Cast(moving_itk, sitk.sitkFloat32),
    )
    logger.info(
        f"  B-spline done | Final metric: {reg.GetMetricValue():.6f}"
    )

    # Compose affine + B-spline for applying to other channels
    composite = sitk.CompositeTransform(3)
    if initial_transform is not None:
        composite.AddTransform(initial_transform)
    composite.AddTransform(final_bspline)

    # Resample original (un-resampled) moving image with full composite
    moving_orig_itk = numpy_to_sitk(moving_n, voxel_size_zyx)
    registered_itk = sitk.Resample(
        sitk.Cast(moving_orig_itk, sitk.sitkFloat32),
        sitk.Cast(fixed_itk, sitk.sitkFloat32),
        composite,
        sitk.sitkLinear,
        0.0,
        sitk.sitkFloat32,
    )

    return composite, sitk_to_numpy(registered_itk)


# -- DIPY SyN (highest quality, optional) -------------------------------------

def syn_register(
    fixed_vol: np.ndarray,
    moving_vol: np.ndarray,
    voxel_size_zyx: tuple,
    metric: str = "CC",
    level_iters: list = None,
    sigma_diff: float = 3.0,
    radius: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Symmetric Diffeomorphic Normalization (SyN) via DIPY.
    True topology-preserving registration with invertible displacement fields.

    Parameters
    ----------
    fixed_vol, moving_vol : (Z, Y, X) volumes (after affine pre-alignment)
    voxel_size_zyx : physical spacing (um)
    metric : 'CC' (cross-correlation, robust) or 'EM' (expectation-maximization)
    level_iters : iterations per resolution level [200, 100, 50, 25]
    sigma_diff : diffusion regularization sigma (higher = smoother field)
    radius : CC metric neighborhood radius (voxels)

    Returns
    -------
    forward_field : (Z, Y, X, 3) forward displacement field [dz, dy, dx]
    inverse_field : (Z, Y, X, 3) inverse displacement field
    registered_vol : (Z, Y, X) registered moving volume
    """
    try:
        from dipy.align.imwarp import SymmetricDiffeomorphicRegistration
        from dipy.align.metrics import CCMetric, EMMetric, SSDMetric
    except ImportError:
        raise ImportError(
            "DIPY required for SyN registration. Install with: pip install dipy"
        )

    if level_iters is None:
        level_iters = [200, 100, 50, 25]

    from ibex_aligner.utils.preprocessing import percentile_normalize

    logger.info("--- SyN Diffeomorphic Registration (DIPY) ---")

    fixed_n = percentile_normalize(fixed_vol).astype(np.float64)
    moving_n = percentile_normalize(moving_vol).astype(np.float64)

    # Set up metric
    if metric == "CC":
        metric_obj = CCMetric(3, sigma_diff=sigma_diff, radius=radius)
    elif metric == "EM":
        metric_obj = EMMetric(3, smooth=sigma_diff)
    else:
        metric_obj = SSDMetric(3)

    # Physical spacing -- DIPY expects voxel_size as a 1D array
    vox = np.array(voxel_size_zyx)

    sdr = SymmetricDiffeomorphicRegistration(
        metric=metric_obj,
        level_iters=level_iters,
        step_length=0.25,
        ss_sigma_factor=0.2,
        opt_tol=1e-5,
        inv_iter=40,
        inv_tol=1e-3,
    )

    logger.info(
        f"  Metric={metric} | Levels={level_iters} | "
        f"sigma_diff={sigma_diff} | radius={radius}"
    )

    mapping = sdr.optimize(
        static=fixed_n,
        moving=moving_n,
        static_affine=np.diag([*vox, 1]),
        moving_affine=np.diag([*vox, 1]),
    )

    registered_vol = mapping.transform(moving_n).astype(np.float32)
    forward_field = mapping.get_forward_field()   # (Z, Y, X, 3)
    inverse_field = mapping.get_backward_field()  # (Z, Y, X, 3)

    logger.info("  SyN registration complete.")

    return forward_field, inverse_field, registered_vol


# -- Displacement field application -------------------------------------------

def apply_displacement_field_sitk(
    volume: np.ndarray,
    transform: "sitk.Transform",
    reference: np.ndarray,
    voxel_size_zyx: tuple,
) -> np.ndarray:
    """Apply a SimpleITK displacement/B-spline transform to any channel volume."""
    from ibex_aligner.registration.affine import numpy_to_sitk, sitk_to_numpy
    vol_itk = numpy_to_sitk(volume.astype(np.float32), voxel_size_zyx)
    ref_itk = numpy_to_sitk(reference.astype(np.float32), voxel_size_zyx)
    out_itk = sitk.Resample(
        vol_itk, ref_itk, transform,
        sitk.sitkLinear, 0.0, sitk.sitkFloat32,
    )
    return sitk_to_numpy(out_itk)


def apply_displacement_field_dipy(
    volume: np.ndarray,
    forward_field: np.ndarray,
    voxel_size_zyx: tuple,
) -> np.ndarray:
    """Apply a DIPY forward displacement field (Z, Y, X, 3) to any channel volume."""
    from scipy.ndimage import map_coordinates
    shape = volume.shape
    z_coords = (
        np.arange(shape[0])[:, None, None]
        + forward_field[..., 0] / voxel_size_zyx[0]
    )
    y_coords = (
        np.arange(shape[1])[None, :, None]
        + forward_field[..., 1] / voxel_size_zyx[1]
    )
    x_coords = (
        np.arange(shape[2])[None, None, :]
        + forward_field[..., 2] / voxel_size_zyx[2]
    )

    coords = np.stack(
        [
            np.broadcast_to(z_coords, shape),
            np.broadcast_to(y_coords, shape),
            np.broadcast_to(x_coords, shape),
        ],
        axis=0,
    )

    return map_coordinates(volume, coords, order=1, mode="constant", cval=0.0)


def save_displacement_field(
    field: np.ndarray,
    path: str | Path,
    voxel_size_zyx: tuple,
):
    """Save a (Z, Y, X, 3) displacement field as a SimpleITK image (.nii.gz or .mha)."""
    if not HAS_SITK:
        np.save(str(path) + ".npy", field)
        logger.info(f"Saved displacement field (numpy): {path}.npy")
        return

    field_sitk = sitk.GetImageFromArray(field.astype(np.float32), isVector=True)
    vz, vy, vx = voxel_size_zyx
    field_sitk.SetSpacing((float(vx), float(vy), float(vz)))
    sitk.WriteImage(field_sitk, str(path))
    logger.info(f"Saved displacement field: {path}")
