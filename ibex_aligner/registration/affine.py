"""
Stage 2 -- Affine Registration
================================

Uses SimpleITK with the Mattes Mutual Information metric and gradient descent.
Starts from the coarse rigid transform to avoid local minima.

Why Mutual Information?
  - Robust across intensity differences between IBEX rounds (different antibodies
    affect local autofluorescence and nuclear morphology subtly)
  - Works even when contrast changes between rounds
  - More robust than cross-correlation for multi-modal-like differences

GPU acceleration: preprocessing on CuPy, registration on SimpleITK (CPU but
highly optimized C++). For full GPU registration, see deformable.py (ANTs/dipy).
"""

import numpy as np
import logging
from typing import Optional

logger = logging.getLogger(__name__)

try:
    import SimpleITK as sitk
    HAS_SITK = True
except ImportError:
    HAS_SITK = False
    logger.warning("SimpleITK not found -- affine registration unavailable.")

from ibex_aligner.registration.coarse import RigidTransform


def numpy_to_sitk(
    volume: np.ndarray,
    voxel_size_zyx: tuple,
) -> "sitk.Image":
    """
    Convert (Z, Y, X) numpy array to SimpleITK Image with correct spacing.
    SimpleITK uses (X, Y, Z) convention for spacing!
    """
    img = sitk.GetImageFromArray(volume.astype(np.float32))
    vz, vy, vx = voxel_size_zyx
    img.SetSpacing((float(vx), float(vy), float(vz)))  # ITK: (X, Y, Z)
    return img


def sitk_to_numpy(img: "sitk.Image") -> np.ndarray:
    """Convert SimpleITK Image back to (Z, Y, X) numpy array."""
    return sitk.GetArrayFromImage(img)


def rigid_transform_to_sitk(
    rigid: RigidTransform,
    fixed_image: "sitk.Image",
    voxel_size_zyx: tuple,
) -> "sitk.Transform":
    """
    Convert our RigidTransform (voxel-space) to a SimpleITK Euler3DTransform
    (physical space, mm units -- ITK convention).
    """
    # phase_correlation_3d returns d where fixed[x] = moving[x + d].
    # SimpleITK resamples result[x] = moving[T(x)], so T(x) = x + d,
    # meaning translation = +d in physical units.
    vz, vy, vx = voxel_size_zyx
    tx, ty, tz = (
        rigid.translation[2] * vx,
        rigid.translation[1] * vy,
        rigid.translation[0] * vz,
    )

    transform = sitk.Euler3DTransform()

    # Extract rotation angles from rotation matrix (Tait-Bryan ZYX)
    R = rigid.rotation
    try:
        angle_y = np.arcsin(-R[2, 0])
        cos_y = np.cos(angle_y)
        if abs(cos_y) > 1e-6:
            angle_x = np.arctan2(R[2, 1] / cos_y, R[2, 2] / cos_y)
            angle_z = np.arctan2(R[1, 0] / cos_y, R[0, 0] / cos_y)
        else:
            angle_x = np.arctan2(-R[1, 2], R[1, 1])
            angle_z = 0.0
    except Exception:
        angle_x = angle_y = angle_z = 0.0

    # Set center of rotation to image center
    size = fixed_image.GetSize()
    spacing = fixed_image.GetSpacing()
    origin = fixed_image.GetOrigin()
    center = [origin[i] + spacing[i] * size[i] / 2.0 for i in range(3)]
    transform.SetCenter(center)
    transform.SetRotation(float(angle_x), float(angle_y), float(angle_z))
    transform.SetTranslation((float(tx), float(ty), float(tz)))

    return transform


def affine_register(
    fixed_vol: np.ndarray,
    moving_vol: np.ndarray,
    voxel_size_zyx: tuple,
    initial_rigid: Optional[RigidTransform] = None,
    metric: str = "MattesMutualInformation",
    n_iterations: int = 200,
    shrink_factors: list = None,
    smoothing_sigmas: list = None,
    sampling_percentage: float = 0.2,
) -> tuple["sitk.Transform", np.ndarray]:
    """
    Multi-scale affine registration using SimpleITK.

    Parameters
    ----------
    fixed_vol, moving_vol : (Z, Y, X) nuclear channel volumes (same voxel size)
    voxel_size_zyx : physical voxel size (um) -- (vz, vy, vx)
    initial_rigid : RigidTransform from coarse stage (applied as initializer)
    metric : 'MattesMutualInformation' or 'MeanSquares' or 'Correlation'
    n_iterations : optimizer iterations per level
    shrink_factors : multi-scale levels [8, 4, 2, 1] (coarse to fine)
    smoothing_sigmas : Gaussian blur at each scale [4, 2, 1, 0]
    sampling_percentage : fraction of voxels used for metric (faster)

    Returns
    -------
    sitk_transform : the fitted SimpleITK AffineTransform
    registered_vol : (Z, Y, X) numpy array of registered moving volume
    """
    if not HAS_SITK:
        raise ImportError(
            "SimpleITK is required. Install with: pip install SimpleITK"
        )

    if shrink_factors is None:
        shrink_factors = [8, 4, 2, 1]
    if smoothing_sigmas is None:
        smoothing_sigmas = [4.0, 2.0, 1.0, 0.0]

    from ibex_aligner.utils.preprocessing import percentile_normalize

    logger.info("--- Affine Registration (SimpleITK) ---")

    # Normalize
    fixed_n = percentile_normalize(fixed_vol).astype(np.float32)
    moving_n = percentile_normalize(moving_vol).astype(np.float32)

    fixed_itk = numpy_to_sitk(fixed_n, voxel_size_zyx)
    moving_itk = numpy_to_sitk(moving_n, voxel_size_zyx)

    # Registration method
    reg = sitk.ImageRegistrationMethod()

    # Metric
    if metric == "MattesMutualInformation":
        reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=64)
        reg.SetMetricSamplingStrategy(reg.RANDOM)
        reg.SetMetricSamplingPercentage(sampling_percentage, seed=42)
    elif metric == "MeanSquares":
        reg.SetMetricAsMeanSquares()
    elif metric == "Correlation":
        reg.SetMetricAsCorrelation()
    else:
        raise ValueError(f"Unknown metric: {metric}")

    # Interpolator
    reg.SetInterpolator(sitk.sitkLinear)

    # Optimizer
    reg.SetOptimizerAsGradientDescent(
        learningRate=1.0,
        numberOfIterations=n_iterations,
        convergenceMinimumValue=1e-6,
        convergenceWindowSize=20,
    )
    reg.SetOptimizerScalesFromPhysicalShift()

    # Multi-resolution
    reg.SetShrinkFactorsPerLevel(shrinkFactors=shrink_factors)
    reg.SetSmoothingSigmasPerLevel(smoothingSigmas=smoothing_sigmas)
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

    # Initialize with coarse rigid transform if available
    initial_transform = sitk.AffineTransform(3)
    if initial_rigid is not None:
        try:
            rigid_sitk = rigid_transform_to_sitk(
                initial_rigid, fixed_itk, voxel_size_zyx
            )
            # Convert rigid to affine
            initial_transform.SetMatrix(rigid_sitk.GetMatrix())
            initial_transform.SetTranslation(rigid_sitk.GetTranslation())
            initial_transform.SetCenter(rigid_sitk.GetCenter())
            logger.info("Initialized affine from coarse rigid transform.")
        except Exception as e:
            logger.warning(
                f"Could not apply rigid initializer ({e}), "
                "starting from identity."
            )

    reg.SetInitialTransform(initial_transform, inPlace=False)

    # Progress logging callback
    def _log_progress():
        logger.debug(
            f"  Iter {reg.GetOptimizerIteration():4d} | "
            f"Metric {reg.GetMetricValue():.6f} | "
            f"LR {reg.GetOptimizerLearningRate():.6f}"
        )

    reg.AddCommand(sitk.sitkIterationEvent, _log_progress)

    # Run registration
    logger.info(
        f"  Metric={metric} | Levels={shrink_factors} | "
        f"Iters/level={n_iterations} | Sampling={sampling_percentage:.0%}"
    )
    try:
        final_transform = reg.Execute(
            sitk.Cast(fixed_itk, sitk.sitkFloat32),
            sitk.Cast(moving_itk, sitk.sitkFloat32),
        )
        logger.info(
            f"  Affine converged in {reg.GetOptimizerIteration()} iterations | "
            f"Final metric: {reg.GetMetricValue():.6f} | "
            f"Stop: {reg.GetOptimizerStopConditionDescription()}"
        )
    except Exception as e:
        logger.error(f"Affine registration failed: {e}")
        raise

    # Apply transform to full moving volume
    registered_itk = sitk.Resample(
        sitk.Cast(moving_itk, sitk.sitkFloat32),
        sitk.Cast(fixed_itk, sitk.sitkFloat32),
        final_transform,
        sitk.sitkLinear,
        0.0,
        sitk.sitkFloat32,
    )
    registered_vol = sitk_to_numpy(registered_itk)

    return final_transform, registered_vol


def apply_affine_to_volume(
    volume: np.ndarray,
    transform: "sitk.Transform",
    reference: np.ndarray,
    voxel_size_zyx: tuple,
) -> np.ndarray:
    """
    Apply a precomputed affine SimpleITK transform to any channel volume.
    Used to propagate the nuclear-channel-derived transform to all other channels.
    """
    if not HAS_SITK:
        raise ImportError("SimpleITK is required.")

    vol_itk = numpy_to_sitk(volume.astype(np.float32), voxel_size_zyx)
    ref_itk = numpy_to_sitk(reference.astype(np.float32), voxel_size_zyx)

    registered_itk = sitk.Resample(
        vol_itk, ref_itk, transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32
    )
    return sitk_to_numpy(registered_itk)
