"""PSF generation: Gibson-Lanni model via psfmodels, with Gaussian fallback."""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from scipy.ndimage import gaussian_filter, convolve
from scipy.optimize import curve_fit
import logging

from .io import VoxelSize
from .utils import pad_to_odd

logger = logging.getLogger(__name__)

try:
    import psfmodels

    HAS_PSFMODELS = True
except ImportError:
    HAS_PSFMODELS = False


@dataclass
class MicroscopeParams:
    numerical_aperture: float  # e.g. 1.3
    emission_wavelength_um: float  # e.g. 0.525
    immersion_ri: float  # e.g. 1.515 (oil)
    sample_ri: float  # e.g. 1.38 (fixed tissue)
    voxel_size: VoxelSize
    pinhole_au: float = 1.0
    pinhole_radius_um: float = field(init=False, default=0.0)

    def __post_init__(self) -> None:
        airy_radius_um = 0.61 * self.emission_wavelength_um / self.numerical_aperture
        self.pinhole_radius_um = self.pinhole_au * airy_radius_um


def compute_psf(
    params: MicroscopeParams,
    psf_shape: tuple[int, int, int] = (63, 63, 63),
    normalize: bool = True,
) -> np.ndarray:
    """Compute a 3D PSF matched to the acquisition parameters.

    Uses the Gibson-Lanni model via ``psfmodels`` if installed,
    otherwise falls back to a diffraction-limited Gaussian
    approximation.

    Parameters
    ----------
    params : MicroscopeParams
    psf_shape : tuple[int, int, int]
        (Z, Y, X) -- will be forced to odd.
    normalize : bool
        Divide by sum so PSF integrates to 1.0.

    Returns
    -------
    np.ndarray  float32, shape psf_shape
    """
    # Force odd dimensions
    psf_shape = tuple(s + 1 - s % 2 for s in psf_shape)

    if HAS_PSFMODELS:
        psf = _gibson_lanni(params, psf_shape, pz=0.0)
    else:
        logger.warning(
            "psfmodels not installed -- using Gaussian approximation. "
            "Install psfmodels for accurate Gibson-Lanni PSFs."
        )
        psf = _gaussian_psf(params, psf_shape, pz=0.0)

    psf = np.clip(psf, 0.0, None)

    # Finite pinhole disc convolution (Task 7)
    psf = _apply_pinhole_disc(psf, params)

    if normalize and psf.sum() > 0:
        psf /= psf.sum()

    # Verify peak is near center
    peak = np.unravel_index(psf.argmax(), psf.shape)
    center = tuple(s // 2 for s in psf.shape)
    offset = np.array(peak) - np.array(center)
    if np.any(np.abs(offset) > 2):
        logger.warning(
            f"PSF peak at {peak}, expected near {center} -- "
            f"centering via roll."
        )
        for ax in range(3):
            psf = np.roll(psf, -offset[ax], axis=ax)

    return psf.astype(np.float32)


def compute_confocal_psf(
    params: MicroscopeParams,
    excitation_wavelength_um: float,
    psf_shape: tuple[int, int, int] = (63, 63, 63),
    normalize: bool = True,
) -> np.ndarray:
    """Compute confocal PSF as illumination x detection.

    For confocal with pinhole <= 1 AU, the effective PSF is the product
    of h_ill(lambda_exc) and h_det(lambda_em).  This is narrower than
    the widefield PSF and matches the model Huygens Professional uses.

    Parameters
    ----------
    params : MicroscopeParams
        ``emission_wavelength_um`` is the detection wavelength.
    excitation_wavelength_um : float
        Illumination wavelength in microns.
    psf_shape : tuple[int, int, int]
        (Z, Y, X) -- forced to odd.
    normalize : bool
        Divide by sum so PSF integrates to 1.0.

    Returns
    -------
    np.ndarray  float32, shape psf_shape
    """
    from dataclasses import replace

    psf_shape = tuple(s + 1 - s % 2 for s in psf_shape)

    # Detection PSF at emission wavelength
    if HAS_PSFMODELS:
        psf_det = _gibson_lanni(params, psf_shape, pz=0.0)
    else:
        psf_det = _gaussian_psf(params, psf_shape, pz=0.0)

    # Pinhole acts on the detection path only -- convolve before
    # multiplying with illumination PSF (physically correct order).
    psf_det = _apply_pinhole_disc(psf_det, params)

    # Illumination PSF at excitation wavelength
    exc_params = replace(params, emission_wavelength_um=excitation_wavelength_um)
    if HAS_PSFMODELS:
        psf_ill = _gibson_lanni(exc_params, psf_shape, pz=0.0)
    else:
        psf_ill = _gaussian_psf(exc_params, psf_shape, pz=0.0)

    psf = psf_ill * psf_det
    psf = np.clip(psf, 0.0, None)

    if normalize and psf.sum() > 0:
        psf /= psf.sum()

    peak = np.unravel_index(psf.argmax(), psf.shape)
    center = tuple(s // 2 for s in psf_shape)
    offset = np.array(peak) - np.array(center)
    if np.any(np.abs(offset) > 2):
        logger.warning(
            f"Confocal PSF peak at {peak}, expected near {center} -- "
            f"centering via roll."
        )
        for ax in range(3):
            psf = np.roll(psf, -offset[ax], axis=ax)

    lat, axl = psf_fwhm_um(psf, params.voxel_size)
    logger.info(
        f"Confocal PSF: exc={excitation_wavelength_um * 1000:.0f}nm "
        f"em={params.emission_wavelength_um * 1000:.0f}nm "
        f"lat_FWHM={lat:.3f}um ax_FWHM={axl:.3f}um"
    )

    return psf.astype(np.float32)


def compute_psf_stack(
    params: MicroscopeParams,
    image_shape: tuple[int, int, int],
    n_depths: int = 5,
    psf_shape: tuple[int, int, int] = (63, 63, 63),
    placement: str = "uniform",
) -> list[tuple[tuple[int, int], np.ndarray]]:
    """Compute depth-dependent PSFs for spherical aberration correction.

    Divides the image Z-range into ``n_depths`` zones and computes a
    Gibson-Lanni PSF at the center depth of each zone. Deeper PSFs are
    broader due to RI mismatch between immersion and sample.

    Parameters
    ----------
    params : MicroscopeParams
    image_shape : tuple
        (nZ, nY, nX) of the image to be deconvolved.
    n_depths : int
        Number of depth zones.
    psf_shape : tuple
        (Z, Y, X) box size for each PSF.
    placement : str
        ``"uniform"`` for equal-width zones (default), ``"adaptive"``
        for sqrt spacing that places more zones near the coverslip
        where spherical aberration changes fastest.

    Returns
    -------
    list of ((z_start, z_end), psf) tuples
        z_start/z_end are slice indices; psf is float32, sum-normalized.
    """
    psf_shape = tuple(s + 1 - s % 2 for s in psf_shape)
    nz = image_shape[0]
    zones = _compute_zone_boundaries(nz, n_depths, placement)
    stack = []

    for d, (z_start, z_end) in enumerate(zones):
        z_center = (z_start + z_end) / 2.0
        pz_um = z_center * params.voxel_size.z_um

        if HAS_PSFMODELS:
            psf = _gibson_lanni(params, psf_shape, pz=pz_um)
        else:
            psf = _gaussian_psf(params, psf_shape, pz=pz_um)

        psf = np.clip(psf, 0.0, None)

        # Finite pinhole disc convolution (Task 7)
        psf = _apply_pinhole_disc(psf, params)

        if psf.sum() > 0:
            psf /= psf.sum()

        # Center the peak
        peak = np.unravel_index(psf.argmax(), psf.shape)
        center = tuple(s // 2 for s in psf.shape)
        offset = np.array(peak) - np.array(center)
        if np.any(np.abs(offset) > 2):
            for ax in range(3):
                psf = np.roll(psf, -offset[ax], axis=ax)

        stack.append(((z_start, z_end), psf.astype(np.float32)))
        lat, axl = psf_fwhm_um(psf, params.voxel_size)
        logger.info(
            f"Depth zone {d}: z=[{z_start},{z_end}] pz={pz_um:.1f}um "
            f"lat_FWHM={lat:.3f}um ax_FWHM={axl:.3f}um"
        )

    return stack


def compute_confocal_psf_stack(
    params: MicroscopeParams,
    excitation_wavelength_um: float,
    image_shape: tuple[int, int, int],
    n_depths: int = 5,
    psf_shape: tuple[int, int, int] = (63, 63, 63),
    placement: str = "uniform",
) -> list[tuple[tuple[int, int], np.ndarray]]:
    """Depth-variant confocal PSFs for spherical aberration correction.

    Like ``compute_psf_stack`` but uses the confocal (illumination x
    detection) model at each depth.

    Parameters
    ----------
    params : MicroscopeParams
    excitation_wavelength_um : float
        Illumination wavelength in microns.
    image_shape : tuple
        (nZ, nY, nX) of the image to be deconvolved.
    n_depths : int
        Number of depth zones.
    psf_shape : tuple
        (Z, Y, X) box size for each PSF.
    placement : str
        ``"uniform"`` for equal-width zones (default), ``"adaptive"``
        for sqrt spacing that places more zones near the coverslip.

    Returns
    -------
    list of ((z_start, z_end), psf) tuples
    """
    from dataclasses import replace

    psf_shape = tuple(s + 1 - s % 2 for s in psf_shape)
    nz = image_shape[0]
    zones = _compute_zone_boundaries(nz, n_depths, placement)
    stack = []

    exc_params = replace(params, emission_wavelength_um=excitation_wavelength_um)

    for d, (z_start, z_end) in enumerate(zones):
        z_center = (z_start + z_end) / 2.0
        pz_um = z_center * params.voxel_size.z_um

        if HAS_PSFMODELS:
            psf_det = _gibson_lanni(params, psf_shape, pz=pz_um)
            psf_ill = _gibson_lanni(exc_params, psf_shape, pz=pz_um)
        else:
            psf_det = _gaussian_psf(params, psf_shape, pz=pz_um)
            psf_ill = _gaussian_psf(exc_params, psf_shape, pz=pz_um)

        # Pinhole on detection path only (before product with illumination)
        psf_det = _apply_pinhole_disc(psf_det, params)

        psf = psf_ill * psf_det
        psf = np.clip(psf, 0.0, None)

        if psf.sum() > 0:
            psf /= psf.sum()

        peak = np.unravel_index(psf.argmax(), psf.shape)
        center = tuple(s // 2 for s in psf.shape)
        offset = np.array(peak) - np.array(center)
        if np.any(np.abs(offset) > 2):
            for ax in range(3):
                psf = np.roll(psf, -offset[ax], axis=ax)

        stack.append(((z_start, z_end), psf.astype(np.float32)))
        lat, axl = psf_fwhm_um(psf, params.voxel_size)
        logger.info(
            f"Confocal depth zone {d}: z=[{z_start},{z_end}] "
            f"pz={pz_um:.1f}um "
            f"lat_FWHM={lat:.3f}um ax_FWHM={axl:.3f}um"
        )

    return stack


def load_bead_psf(path: str, voxel_size: VoxelSize) -> np.ndarray:
    """Load an experimentally measured PSF from TIFF.

    Normalizes and ensures odd dimensions.
    """
    import tifffile

    psf = tifffile.imread(str(path)).astype(np.float32)
    if psf.ndim != 3:
        raise ValueError(f"Expected 3D PSF, got {psf.ndim}D shape {psf.shape}")

    psf = pad_to_odd(psf)
    psf = np.clip(psf, 0.0, None)
    if psf.sum() > 0:
        psf /= psf.sum()

    logger.info(
        f"Loaded bead PSF: {psf.shape}, "
        f"voxel={voxel_size.z_um:.3f}x{voxel_size.y_um:.3f}x"
        f"{voxel_size.x_um:.3f}um"
    )
    return psf


def psf_fwhm_um(
    psf: np.ndarray, voxel_size: VoxelSize,
) -> tuple[float, float]:
    """Measure lateral and axial FWHM (um) from central profiles.

    When the PSF was computed with a finite pinhole (pinhole_au >= 0.3),
    the returned FWHM includes the pinhole broadening contribution.

    Returns
    -------
    tuple[float, float]
        (lateral_fwhm_um, axial_fwhm_um)
    """
    cz, cy, cx = [s // 2 for s in psf.shape]

    lateral_profile = psf[cz, cy, :]
    axial_profile = psf[:, cy, cx]

    lat_fwhm_px = _fwhm_pixels(lateral_profile)
    ax_fwhm_px = _fwhm_pixels(axial_profile)

    return (lat_fwhm_px * voxel_size.x_um, ax_fwhm_px * voxel_size.z_um)


def compute_lightsheet_psf(
    voxel_size: VoxelSize,
    mode: str = "gaussian",
    sigma_lateral_um: float = 0.3,
    sigma_axial_um: float = 1.3,
    params: MicroscopeParams | None = None,
    sheet_fwhm_um: float = 4.0,
    axial_axis: int = 0,
    psf_shape: tuple[int, int, int] | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """Compute a 3D PSF for (fused) light-sheet volumes.

    Two modes:

    ``"gaussian"``
        Anisotropic Gaussian defined directly by ``sigma_lateral_um`` /
        ``sigma_axial_um`` in sample space -- the same PSF model the Luxendo
        LuxProcessor deconvolution uses (its defaults are 0.3 / 1.3 um).
        Appropriate for fused, resampled output volumes where the
        diffraction detail is already lost to interpolation.

    ``"physical"``
        Widefield detection PSF (Gibson-Lanni via psfmodels when installed,
        Gaussian approximation otherwise; no pinhole) multiplied by the
        Gaussian axial intensity profile of the light sheet
        (``sheet_fwhm_um``).  Requires ``params``.  Meant for near-native-
        resolution volumes.

    Parameters
    ----------
    voxel_size : VoxelSize
        Voxel size of the volume to be deconvolved (z, y, x in um).
    axial_axis : int
        Volume axis (0=Z, 1=Y, 2=X) that corresponds to the detection-
        objective axis.  In Luxendo fused sample space the stack sweep
        ("depth") direction is written as file Z, so 0 is the default.
    psf_shape : tuple or None
        (Z, Y, X) box size, forced odd.  ``None`` sizes the box
        automatically to ~8 sigma per axis (min 9 voxels).
    """
    if axial_axis not in (0, 1, 2):
        raise ValueError(f"axial_axis must be 0, 1 or 2, got {axial_axis}")

    vox = voxel_size.to_tuple()  # (z, y, x)

    if mode == "gaussian":
        sigma_um = [sigma_lateral_um] * 3
        sigma_um[axial_axis] = sigma_axial_um
        sigma_px = [s / v for s, v in zip(sigma_um, vox)]

        if psf_shape is None:
            psf_shape = tuple(max(9, int(np.ceil(8 * s)) | 1) for s in sigma_px)
        psf_shape = tuple(s + 1 - s % 2 for s in psf_shape)

        psf = np.zeros(psf_shape, dtype=np.float32)
        psf[tuple(s // 2 for s in psf_shape)] = 1.0
        psf = gaussian_filter(psf, sigma=sigma_px).astype(np.float32)

    elif mode == "physical":
        if params is None:
            raise ValueError("mode='physical' requires MicroscopeParams")
        aniso = max(vox) / min(vox) - 1.0
        if axial_axis != 0 and aniso > 0.01:
            logger.warning(
                "physical PSF with axial_axis=%d on anisotropic voxels: the "
                "axis permutation is only exact for isotropic volumes.",
                axial_axis,
            )
        # Compute in canonical orientation (axial = Z), permute afterwards.
        from dataclasses import replace

        det_params = replace(params, pinhole_au=0.0)
        if psf_shape is None:
            half_um = max(4.0 * sheet_fwhm_um, 3.0)
            n_ax = max(9, int(np.ceil(2 * half_um / vox[axial_axis])) | 1)
            n_lat = max(15, int(np.ceil(4.0 / min(vox))) | 1)
            shape_canonical = (n_ax, n_lat, n_lat)
        else:
            perm = _axial_permutation(axial_axis)
            shape_canonical = tuple(psf_shape[p] for p in perm)
        shape_canonical = tuple(s + 1 - s % 2 for s in shape_canonical)

        if HAS_PSFMODELS:
            psf = _gibson_lanni(det_params, shape_canonical, pz=0.0)
        else:
            logger.warning(
                "psfmodels not installed -- Gaussian widefield approximation."
            )
            psf = _gaussian_psf(det_params, shape_canonical, pz=0.0)

        # Light-sheet axial confinement: multiply by sheet intensity profile
        sheet_sigma_um = sheet_fwhm_um / 2.355
        nz = shape_canonical[0]
        z_um = (np.arange(nz) - nz // 2) * vox[axial_axis]
        sheet = np.exp(-0.5 * (z_um / sheet_sigma_um) ** 2).astype(np.float32)
        psf = psf * sheet[:, None, None]

        if axial_axis != 0:
            psf = np.moveaxis(psf, 0, axial_axis)
    else:
        raise ValueError(f"Unknown mode {mode!r}")

    psf = np.clip(psf, 0.0, None)
    if normalize and psf.sum() > 0:
        psf /= psf.sum()

    logger.info(
        "Lightsheet PSF (%s): shape=%s axial_axis=%d "
        "lat_FWHM=%.3f um ax_FWHM=%.3f um",
        mode, psf.shape, axial_axis,
        _lightsheet_lat_fwhm(psf, axial_axis, vox),
        _lightsheet_ax_fwhm(psf, axial_axis, vox),
    )
    return psf.astype(np.float32)


def _lightsheet_lat_fwhm(
    psf: np.ndarray, axial_axis: int, vox: tuple[float, float, float],
) -> float:
    """Lateral FWHM (um) of a PSF whose axial direction is *axial_axis*."""
    canonical = np.moveaxis(psf, axial_axis, 0)
    lat_axes = [a for a in range(3) if a != axial_axis]
    cz, cy, cx = [s // 2 for s in canonical.shape]
    return _fwhm_pixels(canonical[cz, cy, :]) * vox[lat_axes[1]]


def _lightsheet_ax_fwhm(
    psf: np.ndarray, axial_axis: int, vox: tuple[float, float, float],
) -> float:
    """Axial FWHM (um) of a PSF whose axial direction is *axial_axis*."""
    canonical = np.moveaxis(psf, axial_axis, 0)
    cz, cy, cx = [s // 2 for s in canonical.shape]
    return _fwhm_pixels(canonical[:, cy, cx]) * vox[axial_axis]


def _axial_permutation(axial_axis: int) -> tuple[int, int, int]:
    """Permutation mapping volume axes -> canonical (axial-first) axes."""
    lat = [a for a in range(3) if a != axial_axis]
    return (axial_axis, lat[0], lat[1])


# ---------------------------------------------------------------------------
# Internal
# ---------------------------------------------------------------------------


def _compute_zone_boundaries(
    nz: int, n_depths: int, placement: str,
) -> list[tuple[int, int]]:
    """Compute (z_start, z_end) boundaries for depth zones.

    Parameters
    ----------
    nz : int
        Total number of Z slices.
    n_depths : int
        Number of depth zones.
    placement : str
        ``"uniform"`` for equal-width zones, ``"adaptive"`` for sqrt
        spacing (denser near z=0 where spherical aberration changes
        fastest).

    Returns
    -------
    list of (z_start, z_end) tuples
    """
    if placement == "adaptive" and n_depths > 1:
        # Zone centres via sqrt spacing -- denser near coverslip (z=0)
        t = np.linspace(0, 1, n_depths) ** 0.5
        z_centres = t * nz
        # Derive boundaries from midpoints between centres
        midpoints = (z_centres[:-1] + z_centres[1:]) / 2.0
        boundaries: list[tuple[int, int]] = []
        for d in range(n_depths):
            z_start = 0 if d == 0 else int(np.round(midpoints[d - 1]))
            z_end = nz if d == n_depths - 1 else int(np.round(midpoints[d]))
            boundaries.append((z_start, z_end))
        return boundaries

    # Default: uniform spacing
    slab_size = max(1, nz // n_depths)
    boundaries = []
    for d in range(n_depths):
        z_start = d * slab_size
        z_end = min(z_start + slab_size, nz) if d < n_depths - 1 else nz
        boundaries.append((z_start, z_end))
    return boundaries


def _make_disc_kernel(radius_px: float) -> np.ndarray:
    """Create a filled disc kernel normalized to sum=1.

    Parameters
    ----------
    radius_px : float
        Radius of the disc in pixels.

    Returns
    -------
    np.ndarray
        2D float32 array with disc mask, normalized so sum == 1.
    """
    r = int(np.ceil(radius_px)) + 1
    size = 2 * r + 1
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    disc = (x ** 2 + y ** 2 <= radius_px ** 2).astype(np.float32)
    return disc / disc.sum()


def _apply_pinhole_disc(psf: np.ndarray, params: MicroscopeParams) -> np.ndarray:
    """Convolve each XY slice of the PSF with a pinhole disc kernel.

    Skipped when pinhole_au < 0.3 (sub-pixel disc, negligible effect).
    """
    if params.pinhole_au < 0.3:
        return psf
    radius_px = params.pinhole_radius_um / params.voxel_size.x_um
    if radius_px < 0.5:
        return psf
    disc = _make_disc_kernel(radius_px)
    for z in range(psf.shape[0]):
        psf[z] = convolve(psf[z], disc, mode="constant")
    return psf


def _gibson_lanni(
    params: MicroscopeParams, shape: tuple, pz: float = 0.0,
) -> np.ndarray:
    """Gibson-Lanni PSF via psfmodels.

    Parameters
    ----------
    pz : float
        Depth into sample from coverslip (um). Controls spherical
        aberration -- PSF broadens with increasing depth.
    """
    nz, ny, nx = shape

    psf = psfmodels.make_psf(
        nz, nx,
        dxy=params.voxel_size.x_um,
        dz=params.voxel_size.z_um,
        pz=pz,
        NA=params.numerical_aperture,
        wvl=params.emission_wavelength_um,
        ns=params.sample_ri,
        ni=params.immersion_ri,
        ni0=params.immersion_ri,
        model="vectorial",
    )
    if psf.shape[1] != ny:
        psf = _resize_center(psf, shape)
    return psf


def _gaussian_psf(
    params: MicroscopeParams, shape: tuple, pz: float = 0.0,
) -> np.ndarray:
    """Diffraction-limited Gaussian approximation with depth broadening.

    At pz > 0, the axial PSF broadens due to spherical aberration from
    RI mismatch. Broadening factor: 1 + 0.02 * |dn| * pz (empirical).
    """
    lam = params.emission_wavelength_um
    na = params.numerical_aperture
    ni = params.immersion_ri

    fwhm_lateral_um = 0.51 * lam / na
    fwhm_axial_um = 2.0 * ni * lam / (na ** 2)

    # Depth-dependent broadening from RI mismatch
    dn = abs(params.sample_ri - ni)
    depth_factor = 1.0 + 0.02 * dn * pz
    fwhm_axial_um *= depth_factor
    fwhm_lateral_um *= (1.0 + 0.005 * dn * pz)  # lateral broadens less

    sigma_lateral_um = fwhm_lateral_um / 2.355
    sigma_axial_um = fwhm_axial_um / 2.355

    sigma_z = sigma_axial_um / params.voxel_size.z_um
    sigma_y = sigma_lateral_um / params.voxel_size.y_um
    sigma_x = sigma_lateral_um / params.voxel_size.x_um

    psf = np.zeros(shape, dtype=np.float32)
    center = tuple(s // 2 for s in shape)
    psf[center] = 1.0
    psf = gaussian_filter(psf, sigma=(sigma_z, sigma_y, sigma_x))
    return psf


def _resize_center(array: np.ndarray, target_shape: tuple) -> np.ndarray:
    """Crop or zero-pad array symmetrically to target_shape."""
    result = np.zeros(target_shape, dtype=array.dtype)
    slices_src = []
    slices_dst = []
    for s, t in zip(array.shape, target_shape):
        if s >= t:
            start = (s - t) // 2
            slices_src.append(slice(start, start + t))
            slices_dst.append(slice(0, t))
        else:
            start = (t - s) // 2
            slices_src.append(slice(0, s))
            slices_dst.append(slice(start, start + s))
    result[tuple(slices_dst)] = array[tuple(slices_src)]
    return result


def _fwhm_pixels(profile: np.ndarray) -> float:
    """Measure FWHM of a 1D profile in pixels via interpolation."""
    peak = profile.max()
    if peak <= 0:
        return 0.0
    profile = profile / peak
    half_max = 0.5

    # Find interpolated crossings of half-max
    above = profile >= half_max
    if not above.any():
        return 0.0

    # Left crossing: last index below half-max before the peak
    peak_idx = np.argmax(profile)
    left = 0.0
    for i in range(peak_idx, 0, -1):
        if profile[i - 1] < half_max:
            # Linear interpolation between i-1 and i
            frac = (half_max - profile[i - 1]) / (profile[i] - profile[i - 1] + 1e-12)
            left = (i - 1) + frac
            break

    right = float(len(profile) - 1)
    for i in range(peak_idx, len(profile) - 1):
        if profile[i + 1] < half_max:
            frac = (half_max - profile[i + 1]) / (profile[i] - profile[i + 1] + 1e-12)
            right = (i + 1) - frac
            break

    return max(right - left, 0.0)
