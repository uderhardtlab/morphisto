"""Deformation magnitude computation from alignment results."""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def deformation_magnitude_map(
    combined_result,
    voxel_size_zyx: tuple[float, float, float],
    include_rigid: bool = False,
) -> np.ndarray:
    """Compute per-voxel deformation magnitude in physical units.

    Converts the dense displacement fields stored in a refinement result
    (OpticalFlowResult or BlockMatchResult) to a scalar magnitude volume
    in micrometers.

    Parameters
    ----------
    combined_result : CombinedResult
        Alignment result containing ``.rigid`` and ``.refinement`` with
        ``displacement_y``, ``displacement_x``, and ``global_dz`` attrs.
    voxel_size_zyx : tuple of float
        Physical voxel spacing (vz, vy, vx) in micrometers at the
        registration resolution level.
    include_rigid : bool, optional
        If True, add the rigid-body displacement at each voxel position
        via ``d(p) = (R - I) @ p + t``.  Default False -- local/non-rigid
        deformation is usually more informative.

    Returns
    -------
    np.ndarray
        Float32 volume (Z, Y, X) of deformation magnitudes in um.

    Raises
    ------
    AttributeError
        If the refinement object lacks dense displacement fields.
    """
    ref = combined_result.refinement
    vz, vy, vx = voxel_size_zyx

    # --- Non-rigid component (dense per-voxel) ---
    dy_um = ref.displacement_y.astype(np.float32) * vy
    dx_um = ref.displacement_x.astype(np.float32) * vx
    dz_um = np.float32(ref.global_dz * vz)

    nz, ny, nx = dy_um.shape
    logger.info(
        "Computing deformation magnitude for volume %dx%dx%d "
        "(include_rigid=%s)",
        nz, ny, nx, include_rigid,
    )

    if include_rigid:
        rigid = combined_result.rigid
        R = rigid.rotation  # (3,3), physical/um space
        t_vox = rigid.translation  # (3,) [dz, dy, dx] in voxels
        t_um = np.array([t_vox[0] * vz, t_vox[1] * vy, t_vox[2] * vx],
                        dtype=np.float64)

        # Rigid displacement at position p: (R - I) @ p + t
        # Build coordinate grids in um (center of volume as origin for
        # numerical stability -- the offset cancels in (R-I)@p).
        zc = (np.arange(nz, dtype=np.float64) - nz / 2) * vz
        yc = (np.arange(ny, dtype=np.float64) - ny / 2) * vy
        xc = (np.arange(nx, dtype=np.float64) - nx / 2) * vx

        R_minus_I = R - np.eye(3)

        # Compute (R-I)@p column by column to avoid full meshgrid
        # Result shape: d_rigid[axis] is (Z, Y, X)
        d_rigid_z = (
            R_minus_I[0, 0] * zc[:, None, None]
            + R_minus_I[0, 1] * yc[None, :, None]
            + R_minus_I[0, 2] * xc[None, None, :]
            + t_um[0]
        ).astype(np.float32)

        d_rigid_y = (
            R_minus_I[1, 0] * zc[:, None, None]
            + R_minus_I[1, 1] * yc[None, :, None]
            + R_minus_I[1, 2] * xc[None, None, :]
            + t_um[1]
        ).astype(np.float32)

        d_rigid_x = (
            R_minus_I[2, 0] * zc[:, None, None]
            + R_minus_I[2, 1] * yc[None, :, None]
            + R_minus_I[2, 2] * xc[None, None, :]
            + t_um[2]
        ).astype(np.float32)

        dz_um = dz_um + d_rigid_z
        dy_um = dy_um + d_rigid_y
        dx_um = dx_um + d_rigid_x

    magnitude = np.sqrt(dz_um ** 2 + dy_um ** 2 + dx_um ** 2)

    logger.info(
        "Deformation (um): mean=%.3f, median=%.3f, 95th=%.3f, max=%.3f",
        magnitude.mean(), np.median(magnitude),
        np.percentile(magnitude, 95), magnitude.max(),
    )

    return magnitude
