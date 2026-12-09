"""Cell segmentation with nuclei seeds for dual-channel pipeline."""

import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from typing import Optional, Tuple, Dict, Any, List, Iterable, Sequence
from scipy import ndimage
from skimage import filters, segmentation, morphology, measure

import class_colors
import review_highlight

# Import FlagCategory for extended flagging support
try:
    from boundary_refinement import FlagCategory, ShapeMetrics
except ImportError:
    from .boundary_refinement import FlagCategory, ShapeMetrics


def fill_nuclear_holes(
    intensity: np.ndarray,
    nuclei: np.ndarray,
    dilation_radius: int = 3,
) -> np.ndarray:
    """
    Fill nuclear voids in an intensity volume with local median signal.

    Nuclei appear as dark holes in membrane/cytoplasm channels.  This
    fills them so Cellpose sees continuous boundaries and the watershed
    landscape has meaningful gradients across nuclear regions.

    Uses bbox-local dilation per label (via ``find_objects``) instead
    of full-volume operations, making it fast even with thousands of
    nuclei.

    Parameters
    ----------
    intensity : np.ndarray
        (Z, Y, X) intensity volume (membrane / cytoplasm channel).
    nuclei : np.ndarray
        (Z, Y, X) integer label array (nuclei seeds).
    dilation_radius : int
        Structuring element radius for dilating the nuclear mask to
        sample the surrounding ring of signal.

    Returns
    -------
    filled : np.ndarray
        Copy of *intensity* with nuclear regions replaced by the
        per-label median of the surrounding shell.
    """
    filled = intensity.copy()
    bboxes = ndimage.find_objects(nuclei)
    pad = dilation_radius + 1
    shape = intensity.shape

    # Global fallback for labels with no shell signal
    nuclear_mask = nuclei > 0
    global_fallback = np.median(intensity[~nuclear_mask]) if (~nuclear_mask).any() else 0

    for lid_minus1, slices in enumerate(bboxes):
        if slices is None:
            continue
        lid = lid_minus1 + 1

        # Expand bbox by pad for the dilation shell
        exp = tuple(
            slice(max(0, s.start - pad), min(shape[d], s.stop + pad))
            for d, s in enumerate(slices)
        )

        crop_nuc = nuclei[exp]
        crop_int = intensity[exp]
        mask = crop_nuc == lid
        dilated = ndimage.binary_dilation(
            mask, iterations=dilation_radius)
        shell = dilated & (crop_nuc != lid)

        vals = crop_int[shell]
        fill_val = np.median(vals) if vals.size > 0 else global_fallback

        # Write back only the nuclear voxels within the original bbox
        orig = nuclei[slices]
        filled[slices][orig == lid] = fill_val

    return filled


def _find_ilastik_executable() -> str:
    """
    Locate the ilastik executable.

    Checks PATH first, then common Windows install locations.

    Returns
    -------
    path : str
        Absolute path to the ilastik executable.

    Raises
    ------
    FileNotFoundError
        If ilastik cannot be found.
    """
    # Check PATH
    exe = shutil.which("ilastik") or shutil.which("run_ilastik.bat")
    if exe:
        return exe

    # Common Windows install locations
    candidates = []
    for base in [
        os.environ.get("PROGRAMFILES", r"C:\Program Files"),
        os.environ.get("LOCALAPPDATA", ""),
        r"C:\Program Files",
        r"C:\Program Files (x86)",
    ]:
        if not base:
            continue
        for entry in sorted(os.listdir(base), reverse=True) if os.path.isdir(base) else []:
            if entry.lower().startswith("ilastik"):
                for name in ("run_ilastik.bat", "ilastik.exe"):
                    p = os.path.join(base, entry, name)
                    if os.path.isfile(p):
                        candidates.append(p)
    if candidates:
        return candidates[0]

    raise FileNotFoundError(
        "ilastik executable not found. "
        "Install ilastik and ensure it is on PATH, or place it in "
        "a standard location (e.g. C:\\Program Files\\ilastik-...)."
    )


def run_ilastik_classification(
    image: np.ndarray,
    project_path: str,
    probability_threshold: float = 0.5,
    foreground_class: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run ilastik pixel classification headlessly and return a binary mask.

    Parameters
    ----------
    image : np.ndarray
        Input image (2D or 3D).
    project_path : str
        Path to an ilastik ``.ilp`` pixel classification project.
    probability_threshold : float
        Threshold on class-1 probability to produce the binary mask.
    foreground_class : int
        Index of the foreground class in ilastik's probability output.

    Returns
    -------
    mask : np.ndarray
        Binary foreground mask (bool, same spatial shape as *image*).
    probabilities : np.ndarray
        Foreground probability map (float32, same spatial shape as *image*).
    """
    import tifffile

    ilastik_exe = _find_ilastik_executable()
    print(f"  ilastik executable: {ilastik_exe}")

    if not os.path.isfile(project_path):
        raise FileNotFoundError(f"ilastik project not found: {project_path}")

    tmp_dir = tempfile.mkdtemp(prefix="ilastik_")
    tmp_input = os.path.join(tmp_dir, "input.tif")
    tmp_output = os.path.join(tmp_dir, "input_Probabilities.tif")

    try:
        # Copy project to temp dir to avoid HDF5 file-lock conflicts
        # (ilastik GUI may hold an exclusive lock on the .ilp file)
        tmp_project = os.path.join(tmp_dir, os.path.basename(project_path))
        shutil.copy2(project_path, tmp_project)

        # Write input image in its original dtype so ilastik sees the same
        # intensity range / histogram it was trained on.
        tifffile.imwrite(tmp_input, image)

        # Build command — use forward slashes for ilastik on Windows
        output_fmt = os.path.join(
            tmp_dir, "{nickname}_{result_type}.tif"
        ).replace("\\", "/")
        cmd = [
            ilastik_exe,
            "--headless",
            f"--project={tmp_project}",
            "--export_source=Probabilities",
            "--output_format=tif",
            f"--output_filename_format={output_fmt}",
            tmp_input,
        ]
        print(f"  Running ilastik pixel classification...")

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,
        )

        if result.stdout:
            print(f"  ilastik stdout: {result.stdout[-500:]}")
        if result.stderr:
            print(f"  ilastik stderr: {result.stderr[-500:]}")

        if result.returncode != 0:
            raise RuntimeError(
                f"ilastik failed (exit code {result.returncode}):\n"
                f"{result.stderr[-2000:] if result.stderr else '(no stderr)'}"
            )

        # Read probability output
        if not os.path.isfile(tmp_output):
            # Try alternative naming patterns
            import glob
            tif_files = glob.glob(os.path.join(tmp_dir, "*Probabilities*.tif"))
            if tif_files:
                tmp_output = tif_files[0]
            else:
                raise FileNotFoundError(
                    f"ilastik output not found. "
                    f"Files in temp dir: {os.listdir(tmp_dir)}"
                )

        prob_data = tifffile.imread(tmp_output)
        print(f"  Probability output: shape={prob_data.shape}, "
              f"dtype={prob_data.dtype}")

        # Extract foreground probability channel
        if prob_data.ndim == image.ndim + 1:
            # Class axis is last: (..., C)
            fg_prob = prob_data[..., foreground_class].astype(np.float32)
        elif prob_data.ndim == image.ndim:
            fg_prob = prob_data.astype(np.float32)
        else:
            # Class axis is first: (C, ...)
            fg_prob = prob_data[foreground_class].astype(np.float32)

        mask = fg_prob > probability_threshold
        fg_pct = 100.0 * mask.sum() / mask.size
        print(f"  ilastik mask: {fg_pct:.1f}% foreground "
              f"(threshold={probability_threshold})")

        return mask, fg_prob

    finally:
        # Clean up temp files
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _clean_ilastik_mask(mask: np.ndarray) -> np.ndarray:
    """
    Post-process an ilastik binary mask: fill holes, remove small
    connected components, and smooth boundaries via morphological closing.

    Operates per-slice for 3D inputs to keep memory usage low.

    Parameters
    ----------
    mask : np.ndarray
        Binary mask (bool), 2D or 3D.

    Returns
    -------
    cleaned : np.ndarray
        Cleaned binary mask (bool, same shape).
    """
    def _clean_2d(m: np.ndarray) -> np.ndarray:
        # Fill holes
        m = ndimage.binary_fill_holes(m)
        # Remove small objects (< 64 px)
        m = morphology.remove_small_objects(m, min_size=64)
        # Remove small background holes (< 64 px)
        m = ~morphology.remove_small_objects(~m, min_size=64)
        # Smooth boundaries with morphological close then open
        disk = morphology.disk(3)
        m = morphology.binary_closing(m, disk)
        m = morphology.binary_opening(m, disk)
        return m

    if mask.ndim == 2:
        return _clean_2d(mask)

    # 3D: process each Z-slice independently
    cleaned = np.empty_like(mask)
    for z in range(mask.shape[0]):
        cleaned[z] = _clean_2d(mask[z])
    return cleaned


def _broadcast_to_3d(
    labels: np.ndarray, target_shape: Tuple[int, ...],
) -> np.ndarray:
    """Broadcast 2D label array to 3D by repeating along Z axis."""
    if labels.ndim == 2 and len(target_shape) == 3:
        return np.broadcast_to(labels[np.newaxis], target_shape).copy()
    return labels


def segment_cells_with_seeds(
    cell_image: np.ndarray,
    nuclei_centroids: np.ndarray,
    method: str = 'watershed',
    gradient_sigma: float = 1.0,
    compactness: float = 0.0,
    intensity_threshold: Optional[float] = None,
    mask_threshold_method: str = 'otsu',
    mask: Optional[np.ndarray] = None,
    nuclei_labels: Optional[np.ndarray] = None,
    use_gpu: bool = True,
    cellpose_model: str = 'cyto3',
    cellpose_cellprob_threshold: float = -2.0,
    gradient_weight: float = 0.5,
    channel_type: str = 'cytoplasm',
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Segment cells using nuclei centroids as seeds.

    Parameters
    ----------
    cell_image : np.ndarray
        Cell channel image (Y, X) or (Z, Y, X).
    nuclei_centroids : np.ndarray
        (N, 2) or (N, 3) nuclear centroid coordinates.
    method : str
        'watershed' -- inverted intensity landscape.
        'watershed_distance' -- distance transform of binary mask.
        'watershed_gradient' -- gradient magnitude landscape.
        'watershed_combined' -- distance transform + gradient (weight-blended).
        'cellpose' -- Cellpose flow field, watershed on -cellprob.
    gradient_sigma : float
        Sigma for gradient computation (watershed_gradient / watershed_combined).
    compactness : float
        Compactness for watershed (0 = classic).
    intensity_threshold : float, optional
        Manual threshold for the cell boundary mask.
    mask_threshold_method : str
        Auto-threshold method: 'otsu', 'li', 'triangle', 'yen'.
    mask : np.ndarray, optional
        Pre-computed binary mask. Overrides threshold computation.
    nuclei_labels : np.ndarray, optional
        Nuclear label image. When provided, used directly as watershed
        markers instead of centroid points.
    use_gpu : bool
        Use GPU for Cellpose inference (cellpose method only).
    cellpose_model : str
        Cellpose model name (default 'cyto3').
    gradient_weight : float
        Blending weight for cell-channel gradient in watershed_combined.
        0.0 = pure distance transform, 1.0 = pure gradient. Default 0.5.
    channel_type : str
        'cytoplasm' -- bright cell interior, dark borders (default).
        'membrane' -- bright borders, dark interior.
        Controls the watershed landscape polarity.

    Returns
    -------
    cell_masks : np.ndarray
        Cell instance segmentation (int32).
    info : dict
        Segmentation metadata.
    """
    n_seeds = int(nuclei_labels.max()) if nuclei_labels is not None else len(nuclei_centroids)
    marker_source = "nuclear masks" if nuclei_labels is not None else "centroid points"
    print(f"Segmenting cells using {n_seeds} nuclei seeds ({marker_source})...")
    print(f"  Method: {method}")

    is_2d = cell_image.ndim == 2
    mask_bool = mask.astype(bool) if mask is not None else None

    # --- Filter centroids against pre-computed mask before building markers ---
    if mask_bool is not None and nuclei_labels is None:
        keep = []
        for centroid in nuclei_centroids:
            coords = tuple(int(round(c)) for c in centroid)
            if all(0 <= c < s for c, s in zip(coords, cell_image.shape)):
                if mask_bool[coords]:
                    keep.append(centroid)
        n_dropped = len(nuclei_centroids) - len(keep)
        if n_dropped:
            print(f"  Dropped {n_dropped} centroids outside mask "
                  f"({len(keep)} remaining)")
        nuclei_centroids = np.array(keep) if keep else np.empty((0, cell_image.ndim))

    # --- Build marker image ---
    if nuclei_labels is not None:
        markers = _broadcast_to_3d(
            nuclei_labels.astype(np.int32), cell_image.shape,
        )
        # Zero out label voxels outside the mask
        if mask_bool is not None:
            outside_ids = set(np.unique(markers[~mask_bool])) - {0}
            # A label is "outside" only if its centroid is outside the mask;
            # partial overlap (label touches mask edge) should be kept.
            from scipy.ndimage import center_of_mass
            drop_ids = set()
            for lid in outside_ids:
                com = center_of_mass(markers == lid)
                coords = tuple(int(round(c)) for c in com)
                if all(0 <= c < s for c, s in zip(coords, cell_image.shape)):
                    if not mask_bool[coords]:
                        drop_ids.add(lid)
            if drop_ids:
                markers[np.isin(markers, list(drop_ids))] = 0
                print(f"  Dropped {len(drop_ids)} nuclear labels "
                      f"with centroid outside mask")
    else:
        markers = np.zeros(cell_image.shape, dtype=np.int32)
        for i, centroid in enumerate(nuclei_centroids):
            coords = tuple(int(round(c)) for c in centroid)
            if all(0 <= c < s for c, s in zip(coords, cell_image.shape)):
                markers[coords] = i + 1
        # Dilate point markers so watershed can flood from them.
        # Use distance-limited watershed instead of maximum_filter to
        # avoid label collisions where adjacent seeds overwrite each other.
        footprint = morphology.disk(2) if is_2d else morphology.ball(2)
        seed_mask = ndimage.binary_dilation(
            markers > 0, structure=footprint, iterations=1,
        )
        markers = segmentation.watershed(
            ndimage.distance_transform_edt(markers == 0),
            markers=markers,
            mask=seed_mask,
            watershed_line=False,
        )

    n_markers = len(np.unique(markers)) - 1
    print(f"  Markers: {n_markers} labels")

    # Cellpose method uses its own mask (cellprob), skip threshold
    threshold_value = None
    if method != 'cellpose':
        if mask is not None:
            mask = mask_bool
            foreground_pct = 100 * np.count_nonzero(mask) / mask.size
            print(f"  Using pre-computed mask: {foreground_pct:.2f}% foreground")
        else:
            # Create mask from cell channel to define cell boundaries
            if intensity_threshold is not None:
                threshold_value = intensity_threshold
                print(f"  Using manual threshold: {threshold_value:.4f}")
            else:
                if mask_threshold_method == 'otsu':
                    threshold_value = filters.threshold_otsu(cell_image)
                elif mask_threshold_method == 'li':
                    threshold_value = filters.threshold_li(cell_image)
                elif mask_threshold_method == 'triangle':
                    threshold_value = filters.threshold_triangle(cell_image)
                elif mask_threshold_method == 'yen':
                    threshold_value = filters.threshold_yen(cell_image)
                else:
                    raise ValueError(f"Unknown threshold method: {mask_threshold_method}")
                print(f"  Using {mask_threshold_method} threshold: {threshold_value:.4f}")

            mask = cell_image > threshold_value
            # Ensure every marker is inside the mask so no seeds are lost
            mask[markers > 0] = True
            foreground_pct = 100 * np.count_nonzero(mask) / mask.size
            print(f"  Cell boundary mask: {foreground_pct:.2f}% foreground")

    # Perform segmentation
    is_membrane = channel_type == 'membrane'
    if method == 'watershed':
        # Watershed landscape: low values = basins (seed locations).
        # cytoplasm (bright interior): invert so interior becomes basin.
        # membrane (bright borders): use directly, interior is already dark.
        landscape = cell_image if is_membrane else -cell_image
        print(f"  Landscape: {'membrane (direct)' if is_membrane else 'cytoplasm (inverted)'}")
        cell_masks = segmentation.watershed(
            landscape,
            markers=markers,
            mask=mask,
            compactness=compactness,
            watershed_line=False,
        )

    elif method == 'watershed_distance':
        # Voronoi partitioning within the mask: each voxel goes to
        # the nearest seed. Landscape = distance from seeds, so all
        # seeds start at depth 0 and expand equally.
        dist_from_seeds = ndimage.distance_transform_edt(markers == 0)
        cell_masks = segmentation.watershed(
            dist_from_seeds,
            markers=markers,
            mask=mask,
            compactness=compactness,
            watershed_line=False,
        )

    elif method == 'watershed_gradient':
        # Watershed on gradient magnitude
        print(f"  Computing gradient (sigma={gradient_sigma})...")
        if is_2d:
            gradient = filters.sobel(
                filters.gaussian(cell_image, sigma=gradient_sigma)
            )
        else:
            gradient = np.zeros_like(cell_image, dtype=float)
            for z in range(cell_image.shape[0]):
                gradient[z] = filters.sobel(
                    filters.gaussian(cell_image[z], sigma=gradient_sigma)
                )

        cell_masks = segmentation.watershed(
            gradient,
            markers=markers,
            mask=mask,
            compactness=compactness,
            watershed_line=False,
        )

    elif method == 'watershed_combined':
        # Blend distance-from-seeds (Voronoi) with cell-channel intensity.
        # Distance component gives fair partitioning; intensity component
        # pulls boundaries toward bright borders (membrane) or away from
        # bright interiors (cytoplasm).
        if mask is None:
            raise ValueError("watershed_combined requires a binary mask "
                             "(e.g. from ilastik).")
        gw = np.clip(gradient_weight, 0.0, 1.0)
        print(f"  Computing distance from seeds...")
        dist_from_seeds = ndimage.distance_transform_edt(markers == 0)
        # Normalize to [0, 1]
        dist_max = dist_from_seeds.max()
        if dist_max > 0:
            dist_norm = dist_from_seeds / dist_max
        else:
            dist_norm = dist_from_seeds

        # Intensity component: smooth then normalize to [0, 1].
        # For membrane stains (bright borders): use directly -- high at
        # borders = high landscape = watershed ridges.
        # For cytoplasm stains (bright interior): invert -- high at
        # interior becomes low landscape = basin at seed.
        print(f"  Preparing intensity landscape (sigma={gradient_sigma}, "
              f"type={channel_type})...")
        if is_2d:
            smoothed = filters.gaussian(cell_image, sigma=gradient_sigma)
        else:
            smoothed = np.zeros_like(cell_image, dtype=float)
            for z in range(cell_image.shape[0]):
                smoothed[z] = filters.gaussian(cell_image[z], sigma=gradient_sigma)

        if is_membrane:
            # Bright borders -> high values = ridges (use directly)
            intensity = smoothed.astype(float)
        else:
            # Bright interior -> invert so interior = low = basin
            intensity = -smoothed.astype(float)

        # Normalize to [0, 1]
        i_min, i_max = intensity.min(), intensity.max()
        if i_max > i_min:
            intensity_norm = (intensity - i_min) / (i_max - i_min)
        else:
            intensity_norm = np.zeros_like(intensity)

        # Power-scale each component so the weight controls which
        # signal's topology dominates, not just a flat linear mix.
        eps = 1e-7
        d_exp = 0.3 + 1.4 * gw         # gw=1 → 1.7 (flatten dist)
        i_exp = 0.3 + 1.4 * (1.0 - gw) # gw=0 → 1.7 (flatten intensity)
        landscape = ((1.0 - gw) * np.power(dist_norm + eps, d_exp)
                     + gw * np.power(intensity_norm + eps, i_exp))
        print(f"  Intensity weight: {gw:.2f} "
              f"(distance: {1.0 - gw:.0%}, "
              f"{'membrane' if is_membrane else 'cytoplasm'}: {gw:.0%})")

        cell_masks = segmentation.watershed(
            landscape,
            markers=markers,
            mask=mask,
            compactness=compactness,
            watershed_line=False,
        )

    elif method == 'cellpose':
        # Run Cellpose on cell channel to get cellprob, then watershed
        # on -cellprob with nuclear centroid markers.
        from cellpose import models as cp_models

        print(f"  Running Cellpose (cpsam) for flow field...")
        model = cp_models.CellposeModel(gpu=use_gpu)
        result = model.eval(
            cell_image,
            z_axis=0 if not is_2d else None,
            diameter=None,
            do_3D=not is_2d,
            normalize=True,
            compute_masks=False,
        )
        # Cellpose 4 returns 3 or 4 values depending on version
        if len(result) == 4:
            _masks, flows, _styles, _diams = result
        else:
            _masks, flows, _styles = result
        cellprob = flows[2]
        print(f"  cellprob: shape={cellprob.shape}, "
              f"range=[{cellprob.min():.1f}, {cellprob.max():.1f}]")

        # Use cellprob as both landscape and mask
        # cellprob > 0 is the default "cell" boundary; lower values are
        # more permissive and let the watershed fill out dim cell regions.
        cp_mask = cellprob > cellpose_cellprob_threshold
        cp_mask[markers > 0] = True
        cp_fg = 100 * cp_mask.sum() / cp_mask.size
        print(f"  Cellpose mask (cellprob > {cellpose_cellprob_threshold}): "
              f"{cp_fg:.1f}% foreground")

        cell_masks = segmentation.watershed(
            -cellprob,
            markers=markers,
            mask=cp_mask,
            compactness=compactness,
            watershed_line=False,
        )

    else:
        raise ValueError(f"Unknown segmentation method: {method}")

    n_cells = cell_masks.max()
    print(f"  Segmentation complete: {n_cells} cells detected")

    info = {
        'n_cells': n_cells,
        'n_seeds': n_seeds,
        'marker_source': marker_source,
        'method': method,
        'threshold_value': threshold_value,
        'threshold_method': 'manual' if intensity_threshold is not None else mask_threshold_method,
    }

    return cell_masks, info


def build_cellpose_watershed_landscape(
    cellprob: np.ndarray,
    dP: np.ndarray,
    mask: np.ndarray,
    landscape_mode: str = 'combined',
    gradient_weight: float = 0.5,
    gradient_sigma: float = 1.0,
) -> np.ndarray:
    """
    Build watershed landscape from Cellpose flow fields and cell probability.

    The flow-field gradient magnitude is high inside cells (converging
    flows) and low at borders (flows cancel).  This function inverts it
    so borders become high-energy ridges.  Inverted cell probability
    has the same ridge-at-border property naturally.
    Combined with nuclear seeds as markers and the external binary mask
    as the watershed domain, this produces cell instance labels that
    respect Cellpose-learned cell boundaries.

    Parameters
    ----------
    cellprob : np.ndarray
        Cell probability map from Cellpose, shape (H, W) or (Z, H, W).
    dP : np.ndarray
        Flow field from Cellpose ``flows[1]``.
        Shape (2, H, W) for 2D or (C, Z, H, W) for 3D.
    mask : np.ndarray
        Binary foreground mask (from ilastik / preprocessing).
        The watershed will not expand beyond this mask.
    landscape_mode : str
        ``'gradient'`` -- flow gradient magnitude.
        ``'cellprob'`` -- inverted cell probability.
        ``'combined'`` -- weighted blend of both.
    gradient_weight : float
        Blend weight for gradient in combined mode (0 = pure cellprob,
        1 = pure gradient).
    gradient_sigma : float
        Gaussian sigma for smoothing the gradient magnitude.

    Returns
    -------
    landscape : np.ndarray
        Watershed energy surface (float32), same shape as cellprob.
    """
    from scipy.ndimage import gaussian_filter

    # Gradient magnitude from flow field
    if dP.ndim == 3:
        # 2D: dP shape (2, H, W)
        grad_mag = np.sqrt(dP[0] ** 2 + dP[1] ** 2)
    else:
        # 3D or 2D-per-slice: dP shape (C, Z, H, W)
        dP_yx = dP[-2:]
        grad_mag = np.sqrt(dP_yx[0] ** 2 + dP_yx[1] ** 2)

    grad_mag = gaussian_filter(grad_mag.astype(np.float32), sigma=gradient_sigma)

    # Invert gradient: high flow magnitude = cell interior (low energy),
    # low flow magnitude = cell border (high energy).
    # Clamp background to max barrier first, then invert.
    confident = cellprob > 0.0
    barrier = float(grad_mag[confident].max()) if confident.any() else float(grad_mag.max())
    grad_mag[~confident] = 0.0  # background gets zero before inversion
    grad_inv = barrier - grad_mag  # now: high at borders, low at cell centers
    grad_inv[~confident] = barrier  # background = high barrier

    # Inverted cellprob: low at cell centers, high at background
    cp_inv = -cellprob.astype(np.float32)

    # Build landscape
    if landscape_mode == 'gradient':
        landscape = grad_inv
    elif landscape_mode == 'cellprob':
        landscape = cp_inv
    elif landscape_mode == 'combined':
        w = np.clip(gradient_weight, 0.0, 1.0)
        # Normalize both to [0, 1]
        g_min, g_max = float(grad_inv.min()), float(grad_inv.max())
        c_min, c_max = float(cp_inv.min()), float(cp_inv.max())
        g_norm = (grad_inv - g_min) / (g_max - g_min) if g_max > g_min else np.zeros_like(grad_inv)
        c_norm = (cp_inv - c_min) / (c_max - c_min) if c_max > c_min else np.zeros_like(cp_inv)
        # Contrast-enhance each channel before blending so the weight
        # controls which signal's topology dominates.  The dominant
        # channel gets sharpened (power < 1 → expands high values),
        # the suppressed channel gets compressed (power > 1 → squashes).
        eps = 1e-7
        g_exp = 0.3 + 1.4 * (1.0 - w)  # w=1 → exp=0.3 (sharp), w=0 → exp=1.7 (flat)
        c_exp = 0.3 + 1.4 * w           # w=0 → exp=0.3 (sharp), w=1 → exp=1.7 (flat)
        g_scaled = np.power(g_norm + eps, g_exp)
        c_scaled = np.power(c_norm + eps, c_exp)
        landscape = w * g_scaled + (1.0 - w) * c_scaled
    else:
        raise ValueError(f"Unknown landscape_mode: {landscape_mode}")

    return landscape.astype(np.float32)


def _masked_percentiles(
    volume: np.ndarray,
    mask: np.ndarray,
    q: Sequence[float],
    max_samples: int = 10_000_000,
) -> np.ndarray:
    """Percentiles of *volume* inside *mask*, from a strided sample when large."""
    step = max(1, int(np.ceil((mask.size / max_samples) ** (1.0 / mask.ndim))))
    view = (slice(None, None, step),) * mask.ndim
    values = volume[view][mask[view]]
    if values.size == 0:
        values = volume[mask]
    return np.percentile(values, q)


def _gradient_magnitude(volume: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
    """Gradient magnitude per um of a float32 volume (central differences)."""
    magnitude = np.zeros_like(volume)
    for axis, step in enumerate(spacing):
        if volume.shape[axis] < 2:
            continue
        derivative = np.gradient(volume, step, axis=axis)
        np.multiply(derivative, derivative, out=derivative)
        magnitude += derivative
    np.sqrt(magnitude, out=magnitude)
    return magnitude


def multichannel_edge_map(
    channels: Iterable[np.ndarray],
    mask: np.ndarray,
    voxel_spacing: Sequence[float],
    nuclei: Optional[np.ndarray] = None,
    sigma_um: float = 1.0,
    slab_z: int = 8,
    workers: int = 8,
) -> np.ndarray:
    """
    Strongest intensity edge across separate channels, for the seeded watershed.

    A composite of marker channels hides the border between touching cells
    that carry different markers: their summed brightness is similar, while
    each single channel steps sharply at the border.  Each channel is
    normalised inside *mask*, smoothed and differentiated in physical units;
    the per-voxel maximum over channels keeps a border that shows in any one
    of them.

    Parameters
    ----------
    channels : iterable of np.ndarray
        (Z, Y, X) intensity volumes, consumed one at a time -- pass a
        generator to hold a single channel in memory.
    mask : np.ndarray
        (Z, Y, X) boolean cell mask.  Percentiles are taken inside it and the
        map is zero outside.
    voxel_spacing : sequence of float
        (Z, Y, X) voxel size in um.
    nuclei : np.ndarray, optional
        (Z, Y, X) nucleus labels.  Their dark holes are filled first
        (:func:`fill_nuclear_holes`) so the seeds are not ringed by edges.
    sigma_um : float
        Gaussian smoothing before differentiation, in um (0 = none).
    slab_z : int
        Z planes per processing slab.  Slabs carry a halo, so the result does
        not depend on it.
    workers : int
        Slabs processed in parallel (scipy and numpy release the GIL;
        8 workers ran 2.7x faster than one on a 64 x 2048 x 2048 volume).

    Returns
    -------
    edge_map : np.ndarray
        (Z, Y, X) float32 in [0, 1]: 1 at the strongest edges (99.5th
        percentile inside *mask*), 0 in flat regions and outside *mask*.
    """
    spacing = np.asarray(voxel_spacing, dtype=np.float64)
    sigma_vox = sigma_um / spacing
    # Interior planes of a slab must see the whole Gaussian support
    # (scipy truncates at 4 sigma) plus one plane for the central difference.
    halo = int(4.0 * sigma_vox[0] + 0.5) + 1
    n_z = mask.shape[0]
    edge_map = np.zeros(mask.shape, dtype=np.float32)

    def _slab_edges(channel, lo, scale, z0):
        # Workers write disjoint Z ranges of edge_map.
        z1 = min(n_z, z0 + slab_z)
        a, b = max(0, z0 - halo), min(n_z, z1 + halo)
        slab = (channel[a:b].astype(np.float32) - np.float32(lo)) * scale
        np.clip(slab, 0.0, 1.0, out=slab)
        if sigma_um > 0:
            slab = ndimage.gaussian_filter(slab, sigma_vox)
        magnitude = _gradient_magnitude(slab, spacing)
        np.maximum(edge_map[z0:z1], magnitude[z0 - a:z1 - a], out=edge_map[z0:z1])

    n_channels = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for channel in channels:
            n_channels += 1
            if nuclei is not None:
                channel = fill_nuclear_holes(channel, nuclei)
            lo, hi = _masked_percentiles(channel, mask, (1.0, 99.5))
            scale = np.float32(1.0 / max(hi - lo, 1e-6))
            list(pool.map(lambda z0: _slab_edges(channel, lo, scale, z0),
                          range(0, n_z, slab_z)))
    if n_channels == 0:
        raise ValueError("multichannel_edge_map needs at least one channel")

    edge_map[~mask] = 0.0
    top = float(_masked_percentiles(edge_map, mask, (99.5,))[0]) if mask.any() else 0.0
    if top > 0:
        edge_map /= np.float32(top)
    np.clip(edge_map, 0.0, 1.0, out=edge_map)
    return edge_map


def ims_edge_map(
    ims_path,
    channels: Sequence[int],
    mask: np.ndarray,
    voxel_spacing: Sequence[float],
    nuclei: Optional[np.ndarray] = None,
    sigma_um: float = 1.0,
    origin: Sequence[int] = (0, 0, 0),
) -> np.ndarray:
    """
    :func:`multichannel_edge_map` of IMS channels over one box.

    Parameters
    ----------
    ims_path : str or Path
        Source ``.ims`` file.
    channels : sequence of int
        Channel indices to combine; read one at a time at full resolution.
    mask : np.ndarray
        (Z, Y, X) cell mask of the box; its shape sets the box size.
    voxel_spacing : sequence of float
        (Z, Y, X) voxel size in um.
    nuclei : np.ndarray, optional
        Nucleus labels of the box (holes are filled before edges).
    sigma_um : float
        Gaussian smoothing in um.
    origin : sequence of int
        (z, y, x) start of the box in the volume (zeros = whole volume).

    Returns
    -------
    edge_map : np.ndarray
        (Z, Y, X) float32 in [0, 1], see :func:`multichannel_edge_map`.
    """
    from restoration_pipeline import ImsSource

    source = ImsSource(ims_path)
    box = [(int(o), int(o) + n) for o, n in zip(origin, mask.shape)]
    volumes = (source.read(0, int(c), *box) for c in channels)
    try:
        return multichannel_edge_map(volumes, mask, voxel_spacing,
                                     nuclei=nuclei, sigma_um=sigma_um)
    finally:
        source.release()


def merge_fragmented_cells(
    cell_labels: np.ndarray,
    voxel_spacing: Tuple[float, ...] = (1.0, 1.0, 1.0),
    size_ratio_threshold: float = 0.25,
    adjacency_dominance: float = 0.7,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Merge small label fragments into their dominant neighbor.

    Binucleated cells produce two watershed labels from two nuclear seeds.
    The smaller fragment is typically irregular and nearly enclosed by the
    larger one. This function detects such fragments by volume and boundary
    contact, then reassigns them to the dominant neighbor.

    Parameters
    ----------
    cell_labels : np.ndarray
        Integer label image (2D or 3D).
    voxel_spacing : tuple of float
        Voxel dimensions (Z, Y, X) or (Y, X). Used only for reporting.
    size_ratio_threshold : float
        Labels with volume < this fraction of the median volume are
        candidates for merging.
    adjacency_dominance : float
        A candidate merges into neighbor N if N accounts for more than
        this fraction of the candidate's total boundary contact.

    Returns
    -------
    merged_labels : np.ndarray
        Label image with fragments reassigned.
    merge_info : dict
        ``{"merges": [(source_id, target_id), ...], "n_merged": int}``
    """
    merged = cell_labels.copy()
    is_3d = merged.ndim == 3

    # Measure volume per label
    props = measure.regionprops(merged)
    if len(props) < 2:
        return merged, {"merges": [], "n_merged": 0}

    volumes = {p.label: p.area for p in props}
    median_vol = np.median(list(volumes.values()))
    vol_cutoff = size_ratio_threshold * median_vol

    # Candidates sorted smallest-first (handles nested fragments)
    candidates = sorted(
        [lid for lid, vol in volumes.items() if vol < vol_cutoff],
        key=lambda lid: volumes[lid],
    )

    if not candidates:
        return merged, {"merges": [], "n_merged": 0}

    # Structuring element for 1-pixel dilation
    selem = morphology.ball(1) if is_3d else morphology.disk(1)

    merges: List[Tuple[int, int]] = []

    for cand in candidates:
        cand_mask = merged == cand
        if not cand_mask.any():
            continue  # already consumed by a prior merge

        dilated = ndimage.binary_dilation(cand_mask, structure=selem)
        ring = dilated & ~cand_mask
        neighbor_ids = merged[ring]
        neighbor_ids = neighbor_ids[neighbor_ids != 0]

        if neighbor_ids.size == 0:
            continue

        labels_unique, counts = np.unique(neighbor_ids, return_counts=True)
        total_contact = counts.sum()
        best_idx = counts.argmax()
        best_label = labels_unique[best_idx]
        best_frac = counts[best_idx] / total_contact

        # Merge only if dominant neighbor is larger than the candidate
        if best_frac >= adjacency_dominance and volumes.get(best_label, 0) > volumes[cand]:
            merged[cand_mask] = best_label
            # Update volume tracking for chained merges
            volumes[best_label] = volumes.get(best_label, 0) + volumes[cand]
            volumes.pop(cand, None)
            merges.append((cand, int(best_label)))

    if merges:
        print(f"Fragment merging: {len(merges)} fragments merged")
        for src, tgt in merges:
            print(f"  Cell {src} -> Cell {tgt}")
    else:
        print("Fragment merging: no fragments detected")

    return merged, {"merges": merges, "n_merged": len(merges)}


def merge_selected_labels(
    cell_labels: np.ndarray,
    selected_ids: List[int],
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """
    Merge each selected label into its largest-border neighbor.

    Parameters
    ----------
    cell_labels : np.ndarray
        Integer label image (2D or 3D).
    selected_ids : list of int
        Label IDs to merge.

    Returns
    -------
    merged : np.ndarray
        Updated label image.
    merges : list of (source, target) tuples
    """
    merged = cell_labels.copy()
    is_3d = merged.ndim == 3
    selem = morphology.ball(1) if is_3d else morphology.disk(1)
    merges: List[Tuple[int, int]] = []

    for lid in selected_ids:
        mask = merged == lid
        if not mask.any():
            continue
        dilated = ndimage.binary_dilation(mask, structure=selem)
        ring = dilated & ~mask
        neighbor_ids = merged[ring]
        neighbor_ids = neighbor_ids[(neighbor_ids != 0) & (neighbor_ids != lid)]
        if neighbor_ids.size == 0:
            continue
        labels_unique, counts = np.unique(neighbor_ids, return_counts=True)
        target = labels_unique[counts.argmax()]
        merged[mask] = target
        merges.append((lid, int(target)))

    return merged, merges


def polygon_to_3d_nucleus(
    polygon_yx: np.ndarray,
    z_center: int,
    volume_shape: Tuple[int, int, int],
    voxel_spacing: Tuple[float, float, float],
    label_id: int,
    shrink_rate: float = 0.15,
    min_radius_px: int = 2,
) -> Tuple[np.ndarray, Tuple[slice, slice, slice]]:
    """Create a 3D nuclear mask from a 2D polygon drawn on one Z-slice.

    The polygon defines the nucleus cross-section at ``z_center``.
    The mask is propagated through Z by concentrically shrinking
    the shape using a distance-transform threshold, producing a
    smooth ellipsoidal volume that respects the drawn outline.

    Parameters
    ----------
    polygon_yx : np.ndarray
        (N, 2) polygon vertices in (Y, X) voxel coordinates.
    z_center : int
        Z-slice where the polygon was drawn.
    volume_shape : tuple
        (Z, Y, X) shape of the full label volume.
    voxel_spacing : tuple
        (Z, Y, X) physical voxel size in microns.
    label_id : int
        Label value to assign to the new nucleus.
    shrink_rate : float
        Microns of boundary erosion per micron of Z-distance from center.
    min_radius_px : int
        Stop propagating when the inscribed radius drops below this (pixels).

    Returns
    -------
    crop : np.ndarray
        3D int32 array (local bounding box) with ``label_id`` at nucleus voxels.
    bbox : tuple of slices
        (z_slice, y_slice, x_slice) into the full volume.
    """
    from skimage.draw import polygon as draw_polygon

    # Rasterize polygon on the center slice
    rr, cc = draw_polygon(polygon_yx[:, 0], polygon_yx[:, 1],
                          shape=(volume_shape[1], volume_shape[2]))
    mask_2d = np.zeros((volume_shape[1], volume_shape[2]), dtype=bool)
    mask_2d[rr, cc] = True

    # Bounding box of the 2D mask (with margin)
    ys, xs = np.where(mask_2d)
    if len(ys) == 0:
        raise ValueError("Polygon produced an empty mask")
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    pad_yx = max(2, min_radius_px)
    y0 = max(0, y0 - pad_yx)
    y1 = min(volume_shape[1], y1 + pad_yx)
    x0 = max(0, x0 - pad_yx)
    x1 = min(volume_shape[2], x1 + pad_yx)

    mask_crop = mask_2d[y0:y1, x0:x1]
    dt_2d = ndimage.distance_transform_edt(mask_crop,
                                           sampling=(voxel_spacing[1], voxel_spacing[2]))
    max_radius = float(dt_2d.max())
    if max_radius < 1e-6:
        raise ValueError("Polygon too small to create a nucleus")

    min_radius_um = min_radius_px * min(voxel_spacing[1], voxel_spacing[2])

    # Determine Z extent
    z_range_um = (max_radius - min_radius_um) / max(shrink_rate, 1e-6)
    z_range_px = int(np.ceil(z_range_um / voxel_spacing[0]))
    z0 = max(0, z_center - z_range_px)
    z1 = min(volume_shape[0], z_center + z_range_px + 1)

    # Build 3D crop
    crop = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=np.int32)

    for z in range(z0, z1):
        dz_um = abs(z - z_center) * voxel_spacing[0]
        erosion_um = shrink_rate * dz_um
        if erosion_um >= max_radius - min_radius_um:
            continue
        # dt_2d > 0 inside polygon; erode by requiring dt > erosion
        slice_mask = dt_2d > erosion_um
        crop[z - z0][slice_mask] = label_id

    bbox = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
    return crop, bbox


def local_watershed_resegment(
    cell_labels: np.ndarray,
    nuclei_labels: np.ndarray,
    cell_label_id: int,
    bbox: Tuple[slice, ...],
    voxel_spacing: Tuple[float, float, float],
    pad: int = 2,
) -> List[int]:
    """Re-segment a single cell via watershed using all nuclei inside it;
    no piece closes a loop (:func:`topology_flood.watershed`).

    Parameters
    ----------
    cell_labels : np.ndarray
        Full cell label volume (modified in-place).
    nuclei_labels : np.ndarray
        Full nuclei label volume (read-only).
    cell_label_id : int
        The cell label to re-segment.
    bbox : tuple of slices
        Bounding box of the cell (from ``ndimage.find_objects``).
    voxel_spacing : tuple
        (Z, Y, X) physical voxel size.
    pad : int
        Padding around the bounding box.

    Returns
    -------
    result_ids : list of int
        Label IDs present in the re-segmented region.
    """
    exp = tuple(
        slice(max(0, s.start - pad), min(cell_labels.shape[d], s.stop + pad))
        for d, s in enumerate(bbox)
    )
    cell_mask = (cell_labels[exp] == cell_label_id)
    nuc_crop = nuclei_labels[exp].copy()
    nuc_crop[~cell_mask] = 0

    import topology_flood

    spacing = np.array(voxel_spacing, dtype=np.float64)
    dt = ndimage.distance_transform_edt(cell_mask, sampling=spacing)
    local_result = topology_flood.watershed(-dt, nuc_crop, cell_mask)

    # Write back
    region = cell_labels[exp]
    region[cell_mask] = 0
    result_ids = []
    for rid in np.unique(local_result):
        if rid == 0:
            continue
        region[local_result == rid] = rid
        result_ids.append(int(rid))

    return result_ids


def label_tiff_dtype(labels: np.ndarray) -> np.dtype:
    """Smallest unsigned dtype (uint16 or uint32) that holds every label id.

    Parameters
    ----------
    labels : np.ndarray
        Integer label volume; 0 is background.

    Returns
    -------
    np.dtype
        ``uint16`` while the largest id fits, ``uint32`` otherwise, so the
        cast for a TIFF export never wraps ids.
    """
    top = int(labels.max(initial=0))
    return np.dtype(np.uint16 if top <= np.iinfo(np.uint16).max else np.uint32)


def extract_cell_features(
    cell_labels: np.ndarray,
    nuclei_labels: np.ndarray,
    voxel_spacing: Tuple[float, float, float],
):
    """Per-cell size, position and nuclear fraction.

    Each cell grew from its nucleus seed and shares its label id, so nuclear
    measurements are joined by id.

    Parameters
    ----------
    cell_labels : np.ndarray
        (Z, Y, X) cell label volume; 0 is background.
    nuclei_labels : np.ndarray
        (Z, Y, X) nucleus label volume with the same ids.
    voxel_spacing : tuple of float
        (Z, Y, X) voxel size in um.

    Returns
    -------
    pd.DataFrame
        One row per cell: ``label``, ``centroid_z/y/x`` (centre of mass, in
        voxels), ``cell_voxels``, ``cell_volume_um3``, ``cell_bbox_z/y/x``,
        ``cell_extent``, ``nuclear_voxels``, ``nuclear_volume_um3``,
        ``nuclear_extent`` and ``nc_ratio`` (nuclear / cell volume). Nuclear
        columns are NaN for cells without a nucleus.
    """
    import pandas as pd

    voxel_um3 = float(np.prod(voxel_spacing))

    props = measure.regionprops_table(
        cell_labels, properties=('label', 'area', 'centroid', 'bbox', 'extent'))
    cells = pd.DataFrame({'label': props['label'].astype(np.int64)})
    for i, axis in enumerate('zyx'):
        cells[f'centroid_{axis}'] = props[f'centroid-{i}']
    cells['cell_voxels'] = props['area'].astype(np.int64)
    cells['cell_volume_um3'] = cells['cell_voxels'] * voxel_um3
    for i, axis in enumerate('zyx'):
        cells[f'cell_bbox_{axis}'] = props[f'bbox-{i + 3}'] - props[f'bbox-{i}']
    cells['cell_extent'] = props['extent']

    props = measure.regionprops_table(
        nuclei_labels, properties=('label', 'area', 'extent'))
    nuclei = pd.DataFrame({
        'label': props['label'].astype(np.int64),
        'nuclear_voxels': props['area'].astype(np.int64),
    })
    nuclei['nuclear_volume_um3'] = nuclei['nuclear_voxels'] * voxel_um3
    nuclei['nuclear_extent'] = props['extent']

    table = cells.merge(nuclei, on='label', how='left')
    table['nc_ratio'] = table['nuclear_voxels'] / table['cell_voxels']
    return table


def compute_sphericity(
    vol_voxels: int,
    bbox_slices: list,
    labels: np.ndarray,
    label_id: int,
    spacing: np.ndarray,
) -> float:
    """Compute Wadell sphericity for a single label from its bounding box.

    Sphericity = (pi^(1/3) * (6V)^(2/3)) / A
    where V is physical volume and A is surface area estimated
    by counting boundary voxels.

    Parameters
    ----------
    vol_voxels : int
        Number of voxels in the label.
    bbox_slices : list
        Output of ``ndimage.find_objects(labels)``.
    labels : np.ndarray
        Full label volume.
    label_id : int
        The label to measure.
    spacing : np.ndarray
        (Z, Y, X) voxel dimensions.

    Returns
    -------
    sphericity : float
        1.0 = perfect sphere, lower = more irregular/fragmented.
    """
    slices = bbox_slices[label_id - 1]
    if slices is None or vol_voxels < 2:
        return 0.0

    pad = 1
    exp = tuple(
        slice(max(0, s.start - pad),
              min(labels.shape[d], s.stop + pad))
        for d, s in enumerate(slices)
    )
    crop = labels[exp]
    mask = crop == label_id

    interior = ndimage.binary_erosion(mask)
    surface_mask = mask & ~interior
    n_surface = int(surface_mask.sum())

    if n_surface == 0:
        return 1.0

    voxel_vol = float(np.prod(spacing))
    V = vol_voxels * voxel_vol
    face_areas = [spacing[1] * spacing[2],
                  spacing[0] * spacing[2],
                  spacing[0] * spacing[1]]
    mean_face = float(np.mean(face_areas))
    A = n_surface * mean_face

    if A < 1e-10:
        return 1.0

    sph = (np.pi ** (1.0 / 3.0) * (6.0 * V) ** (2.0 / 3.0)) / A
    return float(min(sph, 1.0))


class SmallLabelReviewer:
    """
    Napari dock widget for reviewing small labels that touch larger neighbors.

    Finds candidate fragments (below a size percentile), ranks them smallest
    first, and lets the user merge each into its largest neighbor or keep it.
    """

    def __init__(
        self,
        viewer,
        labels_layer_name: str = 'cell_labels',
        nuclei_layer_name: str = 'labels',
        classifier=None,
        voxel_spacing: Tuple[float, ...] = (1.2, 0.461, 0.461),
        translate: Optional[Tuple[float, ...]] = None,
        size_percentile: float = 10.0,
        zoom: float = 3.0,
    ):
        """
        Parameters
        ----------
        viewer : napari.Viewer
        labels_layer_name : str
            Name of the cell labels layer to review.
        nuclei_layer_name : str
            Name of the nuclei instance labels layer (used as watershed
            seeds during re-split).
        classifier : InteractiveCellClassifier, optional
            If provided, merged nuclei are reclassified as negative.
        voxel_spacing : tuple
            (Z, Y, X) voxel dimensions for navigation scaling.
        translate : tuple, optional
            (Z, Y, X) translation offset for overlay layers.  Required
            when reviewing a crop that was added with a translate.
        size_percentile : float
            Labels below this volume percentile are candidates.
        zoom : float
            Camera zoom when navigating to a candidate.
        """
        from qtpy.QtWidgets import (
            QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
            QLabel, QDoubleSpinBox,
        )

        self.viewer = viewer
        self.labels_layer_name = labels_layer_name
        self._original_layer_name = labels_layer_name
        self.nuclei_layer_name = nuclei_layer_name
        self.classifier = classifier
        self.voxel_spacing = voxel_spacing
        self._translate = translate
        self.zoom = zoom
        review_highlight.remove_old_layers(viewer)   # boxes, crosshairs of before

        self._candidates = []  # list of dicts
        self._current_idx = 0
        self._merge_log: List[Tuple[int, int]] = []
        self._undo_stack: list = []  # list of snapshot dicts

        # Committed labels: reviewed and decided, skip on refresh.
        # Persisted in layer metadata so re-running the cell preserves them.
        layer = viewer.layers[labels_layer_name]
        self._committed: set = set(
            layer.metadata.get('_committed_labels', [])
        )

        # -- Build widget --
        self.widget = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)

        title = QLabel("Small Label Review")
        title.setStyleSheet("font-weight: bold; font-size: 14px;")
        layout.addWidget(title)

        self._status_label = QLabel("")
        self._status_label.setWordWrap(True)
        layout.addWidget(self._status_label)

        self._info_label = QLabel("")
        self._info_label.setStyleSheet("font-size: 12px;")
        self._info_label.setWordWrap(True)
        layout.addWidget(self._info_label)

        # Navigation
        nav_layout = QHBoxLayout()
        self._prev_btn = QPushButton("<< Prev")
        self._prev_btn.clicked.connect(self._go_prev)
        nav_layout.addWidget(self._prev_btn)
        self._next_btn = QPushButton("Next >>")
        self._next_btn.clicked.connect(self._go_next)
        nav_layout.addWidget(self._next_btn)
        layout.addLayout(nav_layout)

        # Action buttons
        action_layout = QHBoxLayout()
        self._merge_btn = QPushButton("Merge")
        self._merge_btn.setStyleSheet(
            "background-color: #FF9800; color: white; font-weight: bold;"
        )
        self._merge_btn.clicked.connect(self._merge_current)
        action_layout.addWidget(self._merge_btn)

        self._skip_btn = QPushButton("Keep")
        self._skip_btn.setStyleSheet(
            "background-color: #4CAF50; color: white; font-weight: bold;"
        )
        self._skip_btn.clicked.connect(self._skip_current)
        action_layout.addWidget(self._skip_btn)

        self._keep_btn = QPushButton("Re-split")
        self._keep_btn.setStyleSheet(
            "background-color: #2196F3; color: white; font-weight: bold;"
        )
        self._keep_btn.clicked.connect(self._keep_current)
        action_layout.addWidget(self._keep_btn)
        layout.addLayout(action_layout)

        # Undo button
        self._undo_btn = QPushButton("Undo")
        self._undo_btn.setStyleSheet(
            "background-color: #9E9E9E; color: white; font-weight: bold;"
        )
        self._undo_btn.setEnabled(False)
        self._undo_btn.clicked.connect(self._undo_last)
        layout.addWidget(self._undo_btn)

        # --- Filter controls ---
        from qtpy.QtWidgets import QGroupBox, QSpinBox

        # Size percentile filter
        pctl_layout = QHBoxLayout()
        pctl_layout.addWidget(QLabel("Size percentile:"))
        self._pctl_spin = QDoubleSpinBox()
        self._pctl_spin.setRange(1.0, 50.0)
        self._pctl_spin.setSingleStep(2.0)
        self._pctl_spin.setDecimals(0)
        self._pctl_spin.setValue(size_percentile)
        pctl_layout.addWidget(self._pctl_spin)
        layout.addLayout(pctl_layout)

        # Refresh + release buttons
        btn_layout = QHBoxLayout()
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.find_candidates)
        btn_layout.addWidget(refresh_btn)

        release_btn = QPushButton("Release committed")
        release_btn.setToolTip(
            "Clear the committed set so all small labels\n"
            "are considered as candidates again."
        )
        release_btn.clicked.connect(self._release_committed)
        btn_layout.addWidget(release_btn)
        layout.addLayout(btn_layout)

        layout.addStretch()
        self.widget.setLayout(layout)

        # Separation points layer for guiding re-segmentation cuts
        sep_name = '_separation'
        if sep_name in [l.name for l in self.viewer.layers]:
            self._separation_layer = self.viewer.layers[sep_name]
        else:
            _sep_kwargs = dict(
                name=sep_name, face_color='cyan', border_color='white',
                size=4, symbol='x', opacity=0.9,
                scale=self.voxel_spacing,
            )
            if self._translate is not None:
                _sep_kwargs['translate'] = self._translate
            self._separation_layer = self.viewer.add_points(
                np.empty((0, 3)), **_sep_kwargs,
            )

        # Bbox cache for highlight
        self._bbox_cache: Optional[list] = None

        # Initial scan
        self.find_candidates()

    @property
    def _labels(self) -> np.ndarray:
        return self.viewer.layers[self.labels_layer_name].data

    @_labels.setter
    def _labels(self, data: np.ndarray):
        layer = self.viewer.layers[self.labels_layer_name]
        scale = tuple(layer.scale)
        translate = tuple(layer.translate)
        opacity = layer.opacity
        self.viewer.layers.remove(self.labels_layer_name)
        new_layer = self.viewer.add_labels(
            data, name=self.labels_layer_name,
            scale=scale, translate=translate, opacity=opacity,
        )
        new_layer._update_thumbnail = lambda: None

    def find_candidates(self):
        """Scan for small labels that touch at least one neighbor.

        Uses find_objects bounding boxes so each candidate is checked
        on a small local crop instead of the full volume.
        """
        labels = self._labels
        pctl = self._pctl_spin.value()

        # Single-pass: volumes + centroids via label_ids/counts
        label_ids, counts = np.unique(labels, return_counts=True)
        # Drop background
        if label_ids[0] == 0:
            label_ids = label_ids[1:]
            counts = counts[1:]

        if len(label_ids) < 2:
            self._candidates = []
            self._status_label.setText("Too few labels to review.")
            self._update_buttons()
            return

        volumes = dict(zip(label_ids.tolist(), counts.tolist()))

        vol_cutoff = np.percentile(counts, pctl)

        # Bounding boxes via find_objects (single pass over array)
        bbox_slices = ndimage.find_objects(labels)

        # Centroids via center_of_mass for candidates only
        # Filter out committed labels
        small_ids = [
            int(lid) for lid, vol in volumes.items()
            if vol <= vol_cutoff and int(lid) not in self._committed
        ]
        if not small_ids:
            self._candidates = []
            self._current_idx = 0
            committed_str = (
                f"  ({len(self._committed)} committed)"
                if self._committed else ""
            )
            self._status_label.setText(
                f"0 candidates (volume < {int(vol_cutoff)} vox)"
                + committed_str
            )
            self._update_display()
            return

        # Batch centroid computation for small labels
        com_list = ndimage.center_of_mass(
            np.ones(1, dtype=np.uint8),  # dummy input
            labels, small_ids
        )
        # center_of_mass with dummy input doesn't work; use direct
        com_list = ndimage.center_of_mass(labels > 0, labels, small_ids)
        centroids = {
            lid: np.array(com) for lid, com in zip(small_ids, com_list)
        }

        is_3d = labels.ndim == 3
        pad = 1  # 1-voxel dilation radius

        candidates = []
        for lid in small_ids:
            slices = bbox_slices[lid - 1]  # find_objects is 0-indexed
            if slices is None:
                continue

            # Expand bounding box by pad in each dimension
            exp_slices = tuple(
                slice(max(0, s.start - pad), min(labels.shape[d], s.stop + pad))
                for d, s in enumerate(slices)
            )
            crop = labels[exp_slices]

            # Local mask + neighbor detection
            local_mask = crop == lid
            # Find neighbors: voxels adjacent to local_mask that have different labels
            if is_3d:
                dilated = ndimage.binary_dilation(
                    local_mask, structure=morphology.ball(1)
                )
            else:
                dilated = ndimage.binary_dilation(
                    local_mask, structure=morphology.disk(1)
                )
            ring = dilated & ~local_mask
            neighbor_ids = crop[ring]
            neighbor_ids = neighbor_ids[(neighbor_ids != 0) & (neighbor_ids != lid)]

            if neighbor_ids.size == 0:
                continue

            unique, ncounts = np.unique(neighbor_ids, return_counts=True)
            best_idx = ncounts.argmax()
            best_neighbor = int(unique[best_idx])
            contact_frac = ncounts[best_idx] / ncounts.sum()

            candidates.append({
                'label_id': lid,
                'volume': volumes[lid],
                'centroid': centroids[lid],
                'best_neighbor': best_neighbor,
                'neighbor_volume': volumes.get(best_neighbor, 0),
                'contact_fraction': contact_frac,
                'n_neighbors': len(unique),
            })

        # Sort smallest first
        candidates.sort(key=lambda c: c['volume'])

        self._candidates = candidates
        self._current_idx = 0

        committed_str = (
            f"  |  {len(self._committed)} committed"
            if self._committed else ""
        )
        self._status_label.setText(
            f"{len(candidates)} candidates  "
            f"(volume < p{int(pctl)} = {int(vol_cutoff)} vox)"
            + committed_str
        )
        self._update_display()

    def _update_display(self):
        self._update_buttons()
        if not self._candidates:
            self._info_label.setText("No candidates remaining.")
            review_highlight.hide(self.viewer)
            return

        c = self._candidates[self._current_idx]
        size_ratio = c['volume'] / max(c['neighbor_volume'], 1)
        self._info_label.setText(
            f"[{self._current_idx + 1}/{len(self._candidates)}]  "
            f"Label {c['label_id']}(yellow)  ({c['volume']} vox)\n"
            f"Neighbor: {c['best_neighbor']}(magenta)  ({c['neighbor_volume']} vox)\n"
            f"Contact: {c['contact_fraction']:.0%}  |  "
            f"Size ratio: {size_ratio:.2f}  |  "
            f"Neighbors: {c['n_neighbors']}\n"
            f"Place point in '_separation' to guide the cut"
        )
        self._goto_cell(c['centroid'])
        self._highlight_pair(c['label_id'], c['best_neighbor'])

    def _goto_cell(self, centroid: np.ndarray):
        z, y, x = centroid
        scale = self.voxel_spacing
        t = self._translate or (0, 0, 0)
        self.viewer.dims.set_point(0, z * scale[0] + t[0])
        self.viewer.camera.center = (0, y * scale[1] + t[1],
                                     x * scale[2] + t[2])
        self.viewer.camera.zoom = self.zoom

    def _highlight_pair(self, la: int, lb: int):
        """Outline the small label (yellow) and its neighbour (magenta)."""
        if self._bbox_cache is None:
            self._bbox_cache = ndimage.find_objects(self._labels)
        review_highlight.show_labels(self.viewer, self._labels, [la, lb], self._bbox_cache,
                                     self.voxel_spacing, translate=self._translate)

    def _push_undo(self, action: str):
        """Snapshot current state onto the undo stack."""
        layer = self.viewer.layers[self.labels_layer_name]
        self._undo_stack.append({
            'action': action,
            'data': layer.data.copy(),
            'layer_name': self.labels_layer_name,
            'candidates': [c.copy() for c in self._candidates],
            'current_idx': self._current_idx,
            'merge_log': list(self._merge_log),
            'committed': set(self._committed),
        })
        self._undo_btn.setEnabled(True)
        self._undo_btn.setText(f"Undo '{action}'")

    def _undo_last(self):
        """Restore the most recent snapshot."""
        if not self._undo_stack:
            return

        snap = self._undo_stack.pop()

        # Restore label data
        target_name = snap['layer_name']
        if target_name in [l.name for l in self.viewer.layers]:
            self.viewer.layers[target_name].data = snap['data']
        else:
            # Layer was renamed (e.g. _edited); recreate it
            cur_layer = self.viewer.layers[self.labels_layer_name]
            scale = tuple(cur_layer.scale)
            translate = tuple(cur_layer.translate)
            self.viewer.layers.remove(self.labels_layer_name)
            self.viewer.add_labels(
                snap['data'], name=target_name,
                scale=scale, translate=translate, opacity=0.7,
            )

        # Remove _edited layer if undo reverts to original
        edit_name = target_name + '_edited'
        if edit_name in [l.name for l in self.viewer.layers]:
            self.viewer.layers.remove(edit_name)

        # Restore state
        self.labels_layer_name = target_name
        layer = self.viewer.layers[target_name]
        layer.visible = True

        self._candidates = snap['candidates']
        self._current_idx = snap['current_idx']
        self._merge_log = snap['merge_log']
        self._committed = snap['committed']
        self._bbox_cache = None
        # Persist restored committed set
        layer.metadata['_committed_labels'] = list(self._committed)

        n_remaining = len(self._undo_stack)
        self._undo_btn.setEnabled(n_remaining > 0)
        if n_remaining:
            prev = self._undo_stack[-1]['action']
            self._undo_btn.setText(f"Undo '{prev}'")
        else:
            self._undo_btn.setText("Undo")

        self._status_label.setText(
            f"Undid '{snap['action']}'  |  "
            f"{len(self._candidates)} candidates"
        )
        self._update_display()

    def _commit_label(self, label_id: int):
        """Mark a label as committed (reviewed). Persists in layer metadata."""
        self._committed.add(label_id)
        layer = self.viewer.layers[self.labels_layer_name]
        layer.metadata['_committed_labels'] = list(self._committed)

    def _release_committed(self):
        """Clear committed set and refresh candidates."""
        self._committed.clear()
        layer = self.viewer.layers[self.labels_layer_name]
        layer.metadata['_committed_labels'] = []
        self._status_label.setText("Committed labels released.")
        self.find_candidates()

    def _apply_merges(self, merge_pairs: List[Tuple[int, int]]):
        """Apply merges via LUT remapping (single pass over volume)."""
        if not merge_pairs:
            return
        data = self._labels
        max_label = int(data.max())
        lut = np.arange(max_label + 1, dtype=data.dtype)
        for src, tgt in merge_pairs:
            if src <= max_label:
                lut[src] = tgt
        # Resolve chains (e.g. A->B, B->C => A->C)
        for _ in range(3):
            changed = False
            for i in range(len(lut)):
                if lut[lut[i]] != lut[i]:
                    lut[i] = lut[lut[i]]
                    changed = True
            if not changed:
                break
        self._labels = lut[data]
        self._merge_log.extend(merge_pairs)

    def _reclassify_merged(self, label_id: int):
        """Set a merged nucleus label to negative in the classifier."""
        if self.classifier is None:
            return
        self.classifier.assign_class([label_id], positive=False)

    def _merge_current(self):
        if not self._candidates:
            return

        c = self._candidates[self._current_idx]
        lid = c['label_id']
        target = c['best_neighbor']

        self._push_undo(f"merge {lid}->{target}")
        self._apply_merges([(lid, target)])
        self._reclassify_merged(lid)
        self._commit_label(lid)
        self._bbox_cache = None  # invalidate after merge

        # Remove this candidate and any that referenced the merged label
        self._candidates = [
            cc for cc in self._candidates
            if cc['label_id'] != lid and cc['best_neighbor'] != lid
        ]

        if self._current_idx >= len(self._candidates):
            self._current_idx = max(0, len(self._candidates) - 1)

        self._status_label.setText(
            f"Merged {lid} -> {target}  |  "
            f"{len(self._candidates)} remaining  |  "
            f"{len(self._committed)} committed"
        )
        self._update_display()
        """Auto-merge candidates above contact threshold, then rescan."""
        contact_thresh = self._contact_spin.value()

        pairs = [
            (c['label_id'], c['best_neighbor'])
            for c in self._candidates
            if c['contact_fraction'] >= contact_thresh
        ]

        # Reclassify merged nuclei as negative
        for src, _tgt in pairs:
            self._reclassify_merged(src)
        self._apply_merges(pairs)
        n_merged = len(pairs)
        print(f"Auto-merged {n_merged} fragments (contact >= {contact_thresh:.0%})")

        # Rescan with current filters
        self.find_candidates()

        self._status_label.setText(
            self._status_label.text()
            + f"\n(auto-merged {n_merged} in last pass)"
        )

    def _resegment_pair(self, la: int, lb: int) -> bool:
        """Re-segment boundary between two labels.

        Creates a physical cut at user-placed guide points, then
        re-floods from original nuclei seeds via EDT watershed.

        Parameters
        ----------
        la, lb : int
            Label IDs to re-segment.

        Returns
        -------
        bool
            True if re-segmentation was performed.
        """
        from skimage import segmentation as sk_seg

        labels = self._labels
        spacing = np.array(self.voxel_spacing, dtype=np.float64)

        if self._bbox_cache is None:
            self._bbox_cache = ndimage.find_objects(labels)
        bbox_slices = self._bbox_cache

        sa = bbox_slices[la - 1] if la - 1 < len(bbox_slices) else None
        sb = bbox_slices[lb - 1] if lb - 1 < len(bbox_slices) else None
        if sa is None or sb is None:
            return False

        pad = 3
        crop_slices = tuple(
            slice(max(0, min(s1.start, s2.start) - pad),
                  min(labels.shape[d], max(s1.stop, s2.stop) + pad))
            for d, (s1, s2) in enumerate(zip(sa, sb))
        )
        crop = labels[crop_slices].copy()
        offset = np.array([s.start for s in crop_slices])

        mask_a = crop == la
        mask_b = crop == lb
        combined_mask = mask_a | mask_b

        if combined_mask.sum() == 0:
            return False

        # Seeds: original nuclei labels (full masks, not single points)
        nuclei_data = self.viewer.layers[self.nuclei_layer_name].data
        nuclei_crop = nuclei_data[crop_slices]
        seeds = np.where(
            (nuclei_crop == la) | (nuclei_crop == lb),
            nuclei_crop, 0,
        ).astype(np.int32)

        n_seeds_a = int((seeds == la).sum())
        n_seeds_b = int((seeds == lb).sum())
        print(f"[resplit] crop shape: {crop.shape}, "
              f"cell {la}: {int(mask_a.sum())} vox, "
              f"cell {lb}: {int(mask_b.sum())} vox")
        print(f"[resplit] nuclei seeds: {la}={n_seeds_a}, {lb}={n_seeds_b}")

        if seeds.max() == 0:
            print("[resplit] NO SEEDS FOUND -- aborting")
            return False

        # Cut wall: connect guide points into a continuous barrier
        ws_mask = combined_mask.copy()
        sep_pts = self._separation_layer.data
        n_used = 0
        valid_pts = []
        if len(sep_pts) > 0:
            for pt in sep_pts:
                local = pt - offset.astype(float)
                li = tuple(int(round(c)) for c in local)
                inside = all(0 <= li[d] < crop.shape[d] for d in range(3))
                if inside and combined_mask[li]:
                    valid_pts.append(np.array(local))
                    n_used += 1

        if len(valid_pts) == 1:
            # --- Z-plane cut: slice the cell at the dot's Z level ---
            pt = valid_pts[0]
            z_cut = int(round(pt[0]))
            cut_mask = np.zeros(crop.shape, dtype=bool)
            if 0 <= z_cut < crop.shape[0]:
                cut_mask[z_cut, :, :] = True
            ws_mask[cut_mask & combined_mask] = False

            print(f"[resplit] Z-plane cut at local z={z_cut}")

        elif len(valid_pts) >= 2:
            from scipy.ndimage import binary_dilation

            # Order points by nearest-neighbor chain (YX distance)
            ordered = [valid_pts.pop(0)]
            while valid_pts:
                last = ordered[-1]
                dists = [np.linalg.norm(p[1:] - last[1:])
                         for p in valid_pts]
                idx = int(np.argmin(dists))
                ordered.append(valid_pts.pop(idx))

            # Compute line direction from endpoints (YX only)
            p_first = ordered[0]
            p_last = ordered[-1]
            direction = np.array([
                p_last[1] - p_first[1],
                p_last[2] - p_first[2],
            ], dtype=np.float64)
            length = np.linalg.norm(direction)
            if length < 1e-6:
                # Points are collocated: pick perpendicular to the
                # line connecting the two cell centroids
                cy_a = np.mean(np.where(mask_a)[1])
                cx_a = np.mean(np.where(mask_a)[2])
                cy_b = np.mean(np.where(mask_b)[1])
                cx_b = np.mean(np.where(mask_b)[2])
                cell_dir = np.array([cy_b - cy_a, cx_b - cx_a])
                cl = np.linalg.norm(cell_dir)
                if cl > 1e-6:
                    direction = np.array([-cell_dir[1], cell_dir[0]])
                else:
                    direction = np.array([1.0, 0.0])
            direction = direction / np.linalg.norm(direction)

            # Extend line beyond endpoints to reach crop edges
            diag = np.sqrt(crop.shape[1]**2 + crop.shape[2]**2)
            ext_start = np.array([
                p_first[1] - direction[0] * diag,
                p_first[2] - direction[1] * diag,
            ])
            ext_end = np.array([
                p_last[1] + direction[0] * diag,
                p_last[2] + direction[1] * diag,
            ])

            # Build full point list: extension + guide points + extension
            all_pts_yx = (
                [ext_start]
                + [[p[1], p[2]] for p in ordered]
                + [ext_end]
            )

            # Draw cut line in 2D (YX plane)
            cut_2d = np.zeros(crop.shape[1:], dtype=bool)
            for i in range(len(all_pts_yx) - 1):
                y0, x0 = all_pts_yx[i]
                y1, x1 = all_pts_yx[i + 1]
                dy, dx = y1 - y0, x1 - x0
                n_steps = int(np.ceil(
                    np.sqrt(dy**2 + dx**2) * 2)) + 1
                for t in np.linspace(0, 1, n_steps):
                    y = int(round(y0 + t * dy))
                    x = int(round(x0 + t * dx))
                    if (0 <= y < crop.shape[1]
                            and 0 <= x < crop.shape[2]):
                        cut_2d[y, x] = True

            # Dilate to ~3 px wide
            struct_2d = ndimage.generate_binary_structure(2, 1)
            cut_2d = binary_dilation(
                cut_2d, structure=struct_2d, iterations=1)

            # Extrude through all Z as vertical curtain
            cut_mask = np.broadcast_to(
                cut_2d[np.newaxis, :, :], crop.shape,
            ).copy()
            ws_mask[cut_mask & combined_mask] = False

            print(f"[resplit] vertical curtain (extended), "
                  f"{len(ordered)} guide pts")

        self._n_sep_used = n_used

        n_wall_vox = int((combined_mask & ~ws_mask).sum())
        print(f"[resplit] wall voxels in mask: {n_wall_vox}, "
              f"guide pts used: {n_used}")

        # EDT surface for watershed energy landscape
        dist = ndimage.distance_transform_edt(ws_mask, sampling=spacing)
        dist_max = dist.max()
        if dist_max == 0:
            return False
        surface = -(dist / dist_max)

        # Pass 1: watershed excluding the cut wall -- wall is impenetrable.
        # Neither pass lets a cell close a loop (topology_flood)
        import topology_flood

        ws_pass1 = topology_flood.watershed(surface.astype(np.float32), seeds, ws_mask)

        # Pass 2: fill wall gap by flooding from pass-1 result
        new_labels = topology_flood.watershed(surface.astype(np.float32), ws_pass1,
                                              combined_mask)

        # Diagnostics
        old_a = int(mask_a.sum())
        old_b = int(mask_b.sum())
        new_a = int((new_labels == la).sum())
        new_b = int((new_labels == lb).sum())
        print(f"[resplit] BEFORE: {la}={old_a}, {lb}={old_b}")
        print(f"[resplit] AFTER:  {la}={new_a}, {lb}={new_b}")
        print(f"[resplit] delta:  {la}: {new_a - old_a:+d}, "
              f"{lb}: {new_b - old_b:+d}")

        # Build edited volume
        layer = self.viewer.layers[self.labels_layer_name]
        data = layer.data.copy()
        region = data[crop_slices]
        update_mask = (region == la) | (region == lb)
        old_vals = region[update_mask].copy()
        new_vals = new_labels[update_mask]
        n_changed = int(np.sum(old_vals != new_vals))
        region[update_mask] = new_vals
        self._n_changed = n_changed

        # Count wall voxels for diagnostics
        n_wall = int((combined_mask & ~ws_mask).sum()) if n_used > 0 else 0
        self._n_wall = n_wall

        # Add edited result as a NEW layer (keep original for comparison)
        scale = tuple(layer.scale)
        translate = tuple(layer.translate)
        edit_name = self._original_layer_name + '_edited'

        # Remove previous edited layer if it exists
        if edit_name in [l.name for l in self.viewer.layers]:
            self.viewer.layers.remove(edit_name)

        # Also remove stale intermediate layers from previous runs
        cur = self.labels_layer_name
        if cur != self._original_layer_name and cur != edit_name:
            if cur in [l.name for l in self.viewer.layers]:
                self.viewer.layers.remove(cur)

        edit_layer = self.viewer.add_labels(
            data, name=edit_name,
            scale=scale, translate=translate, opacity=0.7,
        )
        edit_layer._update_thumbnail = lambda: None

        # Hide original so the edited one is visible
        if self._original_layer_name in [l.name for l in self.viewer.layers]:
            self.viewer.layers[self._original_layer_name].visible = False

        # Point future operations at the edited layer
        self.labels_layer_name = edit_name

        # Clear used separation points
        if len(sep_pts) > 0:
            self._separation_layer.data = np.empty((0, 3))

        # Invalidate bbox cache
        self._bbox_cache = None

        return True

    def _keep_current(self):
        """Re-segment boundary between candidate and neighbor.

        Does not advance -- lets the user inspect the result first.
        Use Keep/Merge/Next to move on.
        """
        if not self._candidates:
            return

        c = self._candidates[self._current_idx]
        lid = c['label_id']
        neighbor = c['best_neighbor']
        n_sep = len(self._separation_layer.data)

        self._push_undo(f"re-split {lid}/{neighbor}")

        self._status_label.setText(
            f"Re-splitting {lid} / {neighbor} ({n_sep} guide points)..."
        )

        try:
            self._n_changed = 0
            self._n_sep_used = 0
            self._n_wall = 0
            reseg = self._resegment_pair(lid, neighbor)
            if reseg:
                self._status_label.setText(
                    f"Re-split {lid} / {neighbor}: "
                    f"{self._n_changed} voxels changed, "
                    f"{self._n_wall} wall voxels, "
                    f"{self._n_sep_used} guide pts -- "
                    f"toggle '{self.labels_layer_name}' vs original"
                )
            else:
                self._status_label.setText(
                    f"Re-split failed: labels {lid}/{neighbor} not found"
                )
        except Exception as e:
            self._status_label.setText(f"Re-split error: {e}")

    def _skip_current(self):
        """Keep as-is (no changes), commit, and advance."""
        if not self._candidates:
            return
        c = self._candidates.pop(self._current_idx)
        self._commit_label(c['label_id'])
        if self._current_idx >= len(self._candidates):
            self._current_idx = max(0, len(self._candidates) - 1)
        self._status_label.setText(
            f"Kept {c['label_id']} unchanged  |  "
            f"{len(self._candidates)} remaining  |  "
            f"{len(self._committed)} committed"
        )
        self._update_display()

    def _go_prev(self):
        if self._current_idx > 0:
            self._current_idx -= 1
            self._update_display()

    def _go_next(self):
        if self._current_idx < len(self._candidates) - 1:
            self._current_idx += 1
            self._update_display()

    def _update_buttons(self):
        has = len(self._candidates) > 0
        self._prev_btn.setEnabled(has and self._current_idx > 0)
        self._next_btn.setEnabled(
            has and self._current_idx < len(self._candidates) - 1
        )
        self._merge_btn.setEnabled(has)
        self._skip_btn.setEnabled(has)
        self._keep_btn.setEnabled(has)

    def add_to_viewer(self, area: str = 'right'):
        self.viewer.window.add_dock_widget(
            self.widget, name='Small Label Review', area=area
        )
        self._bind_keys()
        return self.widget

    def _bind_keys(self):
        """Bind Q/W for Z-slice navigation."""
        @self.viewer.bind_key('q', overwrite=True)
        def _z_up(viewer):
            current = list(viewer.dims.current_step)
            if current[0] > 0:
                current[0] -= 1
                viewer.dims.current_step = tuple(current)

        @self.viewer.bind_key('w', overwrite=True)
        def _z_down(viewer):
            current = list(viewer.dims.current_step)
            max_z = viewer.dims.range[0][1] - 1
            if current[0] < max_z:
                current[0] += 1
                viewer.dims.current_step = tuple(current)

    def get_merge_log(self) -> List[Tuple[int, int]]:
        """Return list of (source, target) merges performed."""
        return list(self._merge_log)


class TouchingLabelReviewer:
    """Napari dock widget for reviewing pairs of labels that physically touch.

    Detects all touching label pairs via fast axis-shifted adjacency,
    navigates through them, and lets the user merge or keep separate
    with classification assignment.
    Designed for use with ``InteractiveCellClassifier``.
    """

    def __init__(
        self,
        viewer,
        classifier,
        labels_layer_name: str = 'nuclei',
        voxel_spacing: Tuple[float, ...] = (1.2, 0.461, 0.461),
        zoom: float = 3.0,
    ):
        """
        Parameters
        ----------
        viewer : napari.Viewer
        classifier : InteractiveCellClassifier
            Used for ``assign_class`` and label bookkeeping.
        labels_layer_name : str
            Name of the labels layer to review.
        voxel_spacing : tuple
            (Z, Y, X) voxel dimensions for navigation scaling.
        zoom : float
            Camera zoom when navigating to a pair.
        """
        from qtpy.QtWidgets import (
            QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
            QLabel, QGroupBox,
        )

        self.viewer = viewer
        self.classifier = classifier
        self.labels_layer_name = labels_layer_name
        self.voxel_spacing = voxel_spacing
        self.zoom = zoom
        review_highlight.remove_old_layers(viewer)   # boxes, crosshairs of before

        self._pairs: List[Dict[str, Any]] = []
        self._current_idx = 0
        self._action_log: List[Dict[str, Any]] = []

        # -- Build widget --
        self.widget = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)

        title = QLabel("Touching Label Review")
        title.setStyleSheet("font-weight: bold; font-size: 14px;")
        layout.addWidget(title)

        self._status_label = QLabel("")
        self._status_label.setWordWrap(True)
        layout.addWidget(self._status_label)

        self._info_label = QLabel("")
        self._info_label.setStyleSheet("font-size: 12px;")
        self._info_label.setWordWrap(True)
        layout.addWidget(self._info_label)

        # Navigation
        nav_layout = QHBoxLayout()
        self._prev_btn = QPushButton("<< Prev")
        self._prev_btn.clicked.connect(self._go_prev)
        nav_layout.addWidget(self._prev_btn)
        self._next_btn = QPushButton("Next >>")
        self._next_btn.clicked.connect(self._go_next)
        nav_layout.addWidget(self._next_btn)
        layout.addLayout(nav_layout)

        # Skip button
        self._skip_btn = QPushButton("Keep as is")
        self._skip_btn.setStyleSheet(
            "background-color: #607D8B; color: white;"
        )
        self._skip_btn.clicked.connect(self._skip_current)
        layout.addWidget(self._skip_btn)

        # --- Merge group ---
        merge_box = QGroupBox("Merge into one label")
        merge_layout = QVBoxLayout()
        merge_btn_layout = QHBoxLayout()
        self._merge_pos_btn = QPushButton("Merge -> Positive")
        self._merge_pos_btn.setStyleSheet(class_colors.POSITIVE_BUTTON)
        self._merge_pos_btn.clicked.connect(
            lambda: self._do_merge(positive=True))
        merge_btn_layout.addWidget(self._merge_pos_btn)

        self._merge_neg_btn = QPushButton("Merge -> Negative")
        self._merge_neg_btn.setStyleSheet(class_colors.NEGATIVE_BUTTON)
        self._merge_neg_btn.clicked.connect(
            lambda: self._do_merge(positive=False))
        merge_btn_layout.addWidget(self._merge_neg_btn)
        merge_layout.addLayout(merge_btn_layout)
        merge_box.setLayout(merge_layout)
        layout.addWidget(merge_box)

        # --- Keep separate group ---
        sep_box = QGroupBox("Keep separate -- assign classes")
        sep_layout = QVBoxLayout()

        self._sep_label_info = QLabel("")
        self._sep_label_info.setStyleSheet("font-size: 11px; color: #888;")
        sep_layout.addWidget(self._sep_label_info)

        row1 = QHBoxLayout()
        self._sep_pp_btn = QPushButton("Both Positive")
        self._sep_pp_btn.setStyleSheet(class_colors.POSITIVE_BUTTON)
        self._sep_pp_btn.clicked.connect(
            lambda: self._do_keep(True, True))
        row1.addWidget(self._sep_pp_btn)

        self._sep_nn_btn = QPushButton("Both Negative")
        self._sep_nn_btn.setStyleSheet(class_colors.NEGATIVE_BUTTON)
        self._sep_nn_btn.clicked.connect(
            lambda: self._do_keep(False, False))
        row1.addWidget(self._sep_nn_btn)
        sep_layout.addLayout(row1)

        row2 = QHBoxLayout()
        self._sep_pn_btn = QPushButton("A Pos / B Neg")
        self._sep_pn_btn.setStyleSheet(
            "background-color: #FF9800; color: white;")
        self._sep_pn_btn.clicked.connect(
            lambda: self._do_keep(True, False))
        row2.addWidget(self._sep_pn_btn)

        self._sep_np_btn = QPushButton("A Neg / B Pos")
        self._sep_np_btn.setStyleSheet(
            "background-color: #FF9800; color: white;")
        self._sep_np_btn.clicked.connect(
            lambda: self._do_keep(False, True))
        row2.addWidget(self._sep_np_btn)
        sep_layout.addLayout(row2)

        sep_box.setLayout(sep_layout)
        layout.addWidget(sep_box)

        # --- Delete group ---
        del_box = QGroupBox("Delete")
        del_layout = QHBoxLayout()
        self._del_a_btn = QPushButton("Delete A")
        self._del_a_btn.setStyleSheet(
            "background-color: #880E4F; color: white;")
        self._del_a_btn.clicked.connect(lambda: self._do_delete('a'))
        del_layout.addWidget(self._del_a_btn)

        self._del_b_btn = QPushButton("Delete B")
        self._del_b_btn.setStyleSheet(
            "background-color: #880E4F; color: white;")
        self._del_b_btn.clicked.connect(lambda: self._do_delete('b'))
        del_layout.addWidget(self._del_b_btn)

        self._del_both_btn = QPushButton("Delete Both")
        self._del_both_btn.setStyleSheet(
            "background-color: #880E4F; color: white; font-weight: bold;")
        self._del_both_btn.clicked.connect(lambda: self._do_delete('both'))
        del_layout.addWidget(self._del_both_btn)

        del_box.setLayout(del_layout)
        layout.addWidget(del_box)

        # --- Filter controls ---
        from qtpy.QtWidgets import QDoubleSpinBox, QComboBox, QFormLayout

        filter_box = QGroupBox("Filter")
        filter_form = QFormLayout()

        self._sph_spin = QDoubleSpinBox()
        self._sph_spin.setRange(0.0, 1.0)
        self._sph_spin.setSingleStep(0.05)
        self._sph_spin.setDecimals(2)
        self._sph_spin.setValue(0.80)
        self._sph_spin.setToolTip(
            "Only show pairs where at least one label has\n"
            "sphericity below this value (likely fragments).\n"
            "1.0 = show all touching pairs."
        )
        filter_form.addRow("Max sphericity:", self._sph_spin)

        self._class_combo = QComboBox()
        self._class_combo.addItems([
            "All",
            "only positive",
            "w/positive",
            "w/negative",
        ])
        self._class_combo.setToolTip(
            "All: show all touching pairs\n"
            "only positive: both labels are positive\n"
            "w/positive: at least one label is positive\n"
            "w/negative: at least one label is negative"
        )
        filter_form.addRow("Class:", self._class_combo)

        filter_box.setLayout(filter_form)
        layout.addWidget(filter_box)

        # Connect filter changes to fast re-filter (no rescan)
        self._sph_spin.valueChanged.connect(
            lambda _: self._apply_filter()
            if hasattr(self, '_all_pairs') else None)
        self._class_combo.currentIndexChanged.connect(
            lambda _: self._apply_filter()
            if hasattr(self, '_all_pairs') else None)

        # Refresh = full rescan
        refresh_btn = QPushButton("Refresh Pairs")
        refresh_btn.clicked.connect(self.find_pairs)
        layout.addWidget(refresh_btn)

        # Release = un-commit all reviewed pairs
        release_btn = QPushButton("Release committed")
        release_btn.setToolTip(
            "Un-commit all previously reviewed pairs\n"
            "so they appear again after Refresh."
        )
        release_btn.clicked.connect(self._release_committed)
        layout.addWidget(release_btn)

        self._committed_label = QLabel("")
        self._committed_label.setStyleSheet("font-size: 11px; color: #888;")
        layout.addWidget(self._committed_label)

        layout.addStretch()
        self.widget.setLayout(layout)

        # Cache init
        self._all_pairs: List[Dict[str, Any]] = []
        self._bbox_cache: Optional[list] = None

        # Separation points layer for guiding re-segmentation cuts
        sep_name = '_separation'
        if sep_name in [l.name for l in self.viewer.layers]:
            self._separation_layer = self.viewer.layers[sep_name]
        else:
            self._separation_layer = self.viewer.add_points(
                np.empty((0, 3)), name=sep_name,
                face_color='cyan', border_color='white',
                size=3, symbol='x', opacity=0.9,
                scale=self.voxel_spacing,
            )

        # Committed pairs persist on classifier across re-runs
        if not hasattr(self.classifier, '_committed_touch_pairs'):
            self.classifier._committed_touch_pairs = set()

        # Initial scan
        self.find_pairs()

    @property
    def _labels(self) -> np.ndarray:
        return self.viewer.layers[self.labels_layer_name].data

    @_labels.setter
    def _labels(self, data: np.ndarray):
        layer = self.viewer.layers[self.labels_layer_name]
        scale = tuple(layer.scale)
        opacity = layer.opacity
        self.viewer.layers.remove(self.labels_layer_name)
        new_layer = self.viewer.add_labels(
            data, name=self.labels_layer_name,
            scale=scale, opacity=opacity,
        )
        new_layer._update_thumbnail = lambda: None

    def find_pairs(self):
        """Detect touching label pairs via axis-shifted adjacency.

        Computes sphericity for all involved labels once, caches
        everything in ``_all_pairs``.  The sphericity slider re-filters
        from the cache without recomputing.
        """
        import time
        t0 = time.perf_counter()

        labels = self._labels
        spacing = np.array(self.voxel_spacing, dtype=np.float64)

        # --- Step 1: axis-shift adjacency (vectorised) ---
        seen_pairs = set()
        for axis in range(labels.ndim):
            slc_lo = [slice(None)] * labels.ndim
            slc_hi = [slice(None)] * labels.ndim
            slc_lo[axis] = slice(0, -1)
            slc_hi[axis] = slice(1, None)
            a = labels[tuple(slc_lo)]
            b = labels[tuple(slc_hi)]
            mask = (a != b) & (a > 0) & (b > 0)
            pa, pb = a[mask], b[mask]
            # Vectorised canonical pair construction
            lo = np.minimum(pa, pb)
            hi = np.maximum(pa, pb)
            for i in range(lo.size):
                seen_pairs.add((int(lo[i]), int(hi[i])))

        if not seen_pairs:
            self._all_pairs = []
            self._pairs = []
            self._current_idx = 0
            self._status_label.setText("0 touching pairs found")
            self._update_display()
            return

        # --- Step 2: volumes ---
        label_ids_arr, counts_arr = np.unique(labels, return_counts=True)
        if label_ids_arr[0] == 0:
            label_ids_arr = label_ids_arr[1:]
            counts_arr = counts_arr[1:]
        volumes = dict(zip(label_ids_arr.tolist(), counts_arr.tolist()))

        # --- Step 3: sphericity + centroids for involved labels ---
        involved = set()
        for a, b in seen_pairs:
            involved.add(a)
            involved.add(b)
        involved_list = sorted(involved)

        bbox_slices = ndimage.find_objects(labels)
        self._bbox_cache = bbox_slices
        sphericities: Dict[int, float] = {}
        for lid in involved_list:
            sphericities[lid] = compute_sphericity(
                volumes.get(lid, 0), bbox_slices, labels, lid, spacing)

        com_list = ndimage.center_of_mass(
            labels > 0, labels, involved_list)
        centroids = {
            lid: np.array(com)
            for lid, com in zip(involved_list, com_list)
        }

        # --- Step 4: contact centers (bbox crop, only for pairs) ---
        selem = (morphology.ball(1) if labels.ndim == 3
                 else morphology.disk(1))
        all_pairs = []
        for la, lb in seen_pairs:
            ref = la if volumes.get(la, 0) <= volumes.get(lb, 0) else lb
            slices = bbox_slices[ref - 1]
            if slices is None:
                continue

            exp = tuple(
                slice(max(0, s.start - 1),
                      min(labels.shape[d], s.stop + 1))
                for d, s in enumerate(slices)
            )
            crop = labels[exp]
            other = lb if ref == la else la
            dilated = ndimage.binary_dilation(crop == ref, structure=selem)
            contact = dilated & (crop == other)
            n_contact = int(contact.sum())

            if n_contact == 0:
                cc = (centroids.get(la, np.zeros(3))
                      + centroids.get(lb, np.zeros(3))) / 2.0
            else:
                offset = np.array([s.start for s in exp])
                cc = np.argwhere(contact).mean(axis=0) + offset

            min_sph = min(sphericities.get(la, 1.0),
                          sphericities.get(lb, 1.0))

            all_pairs.append({
                'label_a': la,
                'label_b': lb,
                'vol_a': volumes.get(la, 0),
                'vol_b': volumes.get(lb, 0),
                'sph_a': sphericities.get(la, 0.0),
                'sph_b': sphericities.get(lb, 0.0),
                'min_sph': min_sph,
                'centroid_a': centroids.get(la),
                'centroid_b': centroids.get(lb),
                'contact_center': cc,
                'contact_voxels': n_contact,
            })

        all_pairs.sort(key=lambda p: p['min_sph'])
        self._all_pairs = all_pairs
        self._sphericities = sphericities

        elapsed = time.perf_counter() - t0
        self._scan_time = elapsed

        # Apply current sphericity filter
        self._apply_filter()

    def _label_is_positive(self, label_id: int) -> bool:
        """Check if a label is classified as positive."""
        clf = self.classifier
        if label_id in clf._annotations:
            return clf._annotations[label_id] == 1
        if label_id in clf._predictions:
            return clf._predictions[label_id] >= 0.5
        return False

    def _label_is_negative(self, label_id: int) -> bool:
        """Check if a label is classified as negative."""
        clf = self.classifier
        if label_id in clf._annotations:
            return clf._annotations[label_id] == 2
        if label_id in clf._predictions:
            return clf._predictions[label_id] < 0.5
        return False

    @staticmethod
    def _pair_key(la: int, lb: int) -> Tuple[int, int]:
        """Canonical (min, max) pair key."""
        return (min(la, lb), max(la, lb))

    def _commit_pair(self, la: int, lb: int):
        """Mark a pair as reviewed so it won't reappear."""
        self.classifier._committed_touch_pairs.add(self._pair_key(la, lb))
        n = len(self.classifier._committed_touch_pairs)
        self._committed_label.setText(f"{n} pairs committed")

    def _release_committed(self):
        """Clear all committed pairs so they reappear on next filter."""
        self.classifier._committed_touch_pairs.clear()
        self._committed_label.setText("0 pairs committed")
        self._apply_filter()

    def _apply_filter(self):
        """Re-filter cached pairs by sphericity, class, and committed."""
        sph_threshold = self._sph_spin.value()
        cls_filter = self._class_combo.currentText()
        committed = self.classifier._committed_touch_pairs
        filtered = []
        for p in self._all_pairs:
            key = self._pair_key(p['label_a'], p['label_b'])
            if key in committed:
                continue
            if p['min_sph'] > sph_threshold:
                continue
            if cls_filter == "only positive":
                if not (self._label_is_positive(p['label_a'])
                        and self._label_is_positive(p['label_b'])):
                    continue
            elif cls_filter == "w/positive":
                if not (self._label_is_positive(p['label_a'])
                        or self._label_is_positive(p['label_b'])):
                    continue
            elif cls_filter == "w/negative":
                if not (self._label_is_negative(p['label_a'])
                        or self._label_is_negative(p['label_b'])):
                    continue
            filtered.append(p)
        self._pairs = filtered
        self._current_idx = 0
        t = f"{self._scan_time:.1f}s" if hasattr(self, '_scan_time') else ""
        cls_tag = f", {cls_filter}" if cls_filter != "All" else ""
        n_committed = len(committed)
        self._status_label.setText(
            f"{len(self._pairs)} pairs (sph <= {sph_threshold:.2f}"
            f"{cls_tag})  / {len(self._all_pairs)} total  "
            f"({n_committed} committed)  {t}")
        self._committed_label.setText(f"{n_committed} pairs committed")
        self._update_display()

    def _update_display(self):
        self._update_buttons()
        if not self._pairs:
            self._info_label.setText("No touching pairs remaining.")
            self._sep_label_info.setText("")
            review_highlight.hide(self.viewer)
            return

        p = self._pairs[self._current_idx]
        la, lb = p['label_a'], p['label_b']

        cls_a = self._get_class_str(la)
        cls_b = self._get_class_str(lb)

        self._info_label.setText(
            f"[{self._current_idx + 1}/{len(self._pairs)}]  "
            f"A(yellow)={la} ({p['vol_a']} vox, sph={p['sph_a']:.2f}, {cls_a})\n"
            f"B(magenta)={lb} ({p['vol_b']} vox, sph={p['sph_b']:.2f}, {cls_b})\n"
            f"Contact: {p['contact_voxels']} voxels"
        )
        self._sep_label_info.setText(
            f"A(yellow) = {la}   B(magenta) = {lb}\n"
            f"Place a point in '_separation' layer to guide the cut"
        )

        # Navigate to contact zone
        cc = p['contact_center']
        scale = self.voxel_spacing
        self.viewer.dims.set_point(0, cc[0] * scale[0])
        self.viewer.camera.center = (0, cc[1] * scale[1], cc[2] * scale[2])
        self.viewer.camera.zoom = self.zoom

        self._highlight_pair(la, lb)

    def _get_class_str(self, label_id: int) -> str:
        """Get current classification string for a label."""
        clf = self.classifier
        if label_id in clf._annotations:
            cls = clf._annotations[label_id]
            return "pos" if cls == 1 else "neg"
        if label_id in clf._predictions:
            prob = clf._predictions[label_id]
            return f"{'pos' if prob >= 0.5 else 'neg'} ({prob:.2f})"
        return "?"

    def _highlight_pair(self, la: int, lb: int):
        """Outline A (yellow) and B (magenta)."""
        labels = self._labels
        boxes = (self._bbox_cache if self._bbox_cache is not None
                 else ndimage.find_objects(labels))
        review_highlight.show_labels(self.viewer, labels, [la, lb], boxes,
                                     self.voxel_spacing)

    @staticmethod
    def _force_refresh(layer):
        """Force napari to re-upload the GPU texture for a labels layer.

        ``layer.refresh()`` alone can leave a stale texture cache,
        causing the layer to appear black.  Re-assigning ``.data``
        invalidates the cache reliably.
        """
        layer.data = layer.data

    def _modify_labels(self, lut: np.ndarray):
        """Apply a LUT remap in-place to napari layer and classifier."""
        layer = self.viewer.layers[self.labels_layer_name]
        data = layer.data
        # In-place remap, then force full re-upload
        np.take(lut, data, out=data)
        self._force_refresh(layer)
        if hasattr(self.classifier, 'labels'):
            self.classifier.labels = data

    def _do_merge(self, positive: bool):
        """Merge both labels into one and assign classification."""
        if not self._pairs:
            return

        p = self._pairs[self._current_idx]
        la, lb = p['label_a'], p['label_b']
        self._commit_pair(la, lb)

        keep = la if p['vol_a'] >= p['vol_b'] else lb
        remove = lb if keep == la else la

        # LUT remap (single vectorised pass, no copy)
        max_label = int(self._labels.max())
        lut = np.arange(max_label + 1, dtype=self._labels.dtype)
        lut[remove] = keep
        self._modify_labels(lut)

        # Update bbox cache: kept label grows to union, removed is gone
        if self._bbox_cache is not None:
            ki, ri = keep - 1, remove - 1
            if ki < len(self._bbox_cache) and ri < len(self._bbox_cache):
                s_k = self._bbox_cache[ki]
                s_r = self._bbox_cache[ri]
                if s_k is not None and s_r is not None:
                    self._bbox_cache[ki] = tuple(
                        slice(min(sk.start, sr.start),
                              max(sk.stop, sr.stop))
                        for sk, sr in zip(s_k, s_r)
                    )
                self._bbox_cache[ri] = None

        # Classifier bookkeeping
        self.classifier._annotations[keep] = (
            1 if positive else 2)  # CLASS_POSITIVE / CLASS_NEGATIVE
        self.classifier._predictions.pop(keep, None)
        self.classifier.forget_label(remove)

        self._action_log.append({
            'action': 'merge',
            'label_a': la, 'label_b': lb,
            'kept': keep, 'removed': remove,
            'class': 'positive' if positive else 'negative',
        })

        # Purge removed label from cached pair lists
        self._all_pairs = [
            pp for pp in self._all_pairs
            if pp['label_a'] != remove and pp['label_b'] != remove
        ]
        self._pairs = [
            pp for pp in self._pairs
            if pp['label_a'] != remove and pp['label_b'] != remove
        ]
        if self._current_idx >= len(self._pairs):
            self._current_idx = max(0, len(self._pairs) - 1)

        self._status_label.setText(
            f"Merged {remove} -> {keep} "
            f"({'pos' if positive else 'neg'})  |  "
            f"{len(self._pairs)} remaining"
        )
        self._update_display()

    def _do_delete(self, which: str):
        """Delete one or both labels from the pair.

        Parameters
        ----------
        which : str
            'a', 'b', or 'both'.
        """
        if not self._pairs:
            return

        p = self._pairs[self._current_idx]
        la, lb = p['label_a'], p['label_b']
        self._commit_pair(la, lb)

        to_delete = []
        if which in ('a', 'both'):
            to_delete.append(la)
        if which in ('b', 'both'):
            to_delete.append(lb)

        # LUT remap to zero (single pass)
        max_label = int(self._labels.max())
        lut = np.arange(max_label + 1, dtype=self._labels.dtype)
        for lid in to_delete:
            lut[lid] = 0
        self._modify_labels(lut)

        # Update bbox cache: deleted labels are gone
        if self._bbox_cache is not None:
            for lid in to_delete:
                idx = lid - 1
                if idx < len(self._bbox_cache):
                    self._bbox_cache[idx] = None

        for lid in to_delete:
            self.classifier.forget_label(lid)

        deleted_str = ', '.join(str(lid) for lid in to_delete)
        self._action_log.append({
            'action': 'delete',
            'deleted': to_delete,
        })

        # Purge from cached pair lists
        del_set = set(to_delete)
        self._all_pairs = [
            pp for pp in self._all_pairs
            if pp['label_a'] not in del_set and pp['label_b'] not in del_set
        ]
        self._pairs = [
            pp for pp in self._pairs
            if pp['label_a'] not in del_set and pp['label_b'] not in del_set
        ]
        if self._current_idx >= len(self._pairs):
            self._current_idx = max(0, len(self._pairs) - 1)

        self._status_label.setText(
            f"Deleted {deleted_str}  |  {len(self._pairs)} remaining"
        )
        self._update_display()

    def _resegment_pair(self, la: int, lb: int):
        """Re-segment the boundary between two touching labels.

        Creates a physical cut at user-placed guide points, then
        re-floods from spherical EDT-peak seeds via watershed.

        Parameters
        ----------
        la, lb : int
            The two label IDs to re-segment.

        Returns
        -------
        bool
            True if re-segmentation was performed.
        """
        from skimage import segmentation as sk_seg
        from scipy.ndimage import distance_transform_edt

        labels = self._labels
        spacing = np.array(self.voxel_spacing, dtype=np.float64)

        # Combined bounding box with padding
        bbox_slices = (self._bbox_cache
                       if self._bbox_cache is not None
                       else ndimage.find_objects(labels))
        sa = bbox_slices[la - 1] if la - 1 < len(bbox_slices) else None
        sb = bbox_slices[lb - 1] if lb - 1 < len(bbox_slices) else None
        if sa is None or sb is None:
            return False

        pad = 3
        crop_slices = tuple(
            slice(max(0, min(s1.start, s2.start) - pad),
                  min(labels.shape[d], max(s1.stop, s2.stop) + pad))
            for d, (s1, s2) in enumerate(zip(sa, sb))
        )
        crop = labels[crop_slices].copy()
        offset = np.array([s.start for s in crop_slices])

        mask_a = crop == la
        mask_b = crop == lb
        combined_mask = mask_a | mask_b

        if combined_mask.sum() == 0:
            return False

        # Seeds: spherical regions (radius=5) at EDT peaks
        markers = np.zeros(crop.shape, dtype=np.int32)
        seed_radius = 5
        for mask, lid in [(mask_a, la), (mask_b, lb)]:
            dist_label = distance_transform_edt(mask)
            peak = np.unravel_index(dist_label.argmax(), dist_label.shape)
            zz, yy, xx = np.ogrid[
                0:crop.shape[0], 0:crop.shape[1], 0:crop.shape[2]]
            d2 = ((zz - peak[0])**2 + (yy - peak[1])**2
                  + (xx - peak[2])**2)
            seed_region = (d2 <= seed_radius**2) & mask
            markers[seed_region] = lid

        # Cut wall: connect guide points into a continuous barrier
        ws_mask = combined_mask.copy()
        sep_pts = self._separation_layer.data
        n_used = 0
        valid_pts = []
        if len(sep_pts) > 0:
            for pt in sep_pts:
                local = pt - offset.astype(float)
                li = tuple(int(round(c)) for c in local)
                inside = all(0 <= li[d] < crop.shape[d]
                             for d in range(3))
                if inside and combined_mask[li]:
                    valid_pts.append(np.array(local))
                    n_used += 1

        if len(valid_pts) >= 2:
            ordered = [valid_pts.pop(0)]
            while valid_pts:
                last = ordered[-1]
                dists = [np.linalg.norm(p - last) for p in valid_pts]
                idx = int(np.argmin(dists))
                ordered.append(valid_pts.pop(idx))

            cut_mask = np.zeros(crop.shape, dtype=bool)
            for p0, p1 in zip(ordered[:-1], ordered[1:]):
                n_steps = int(np.ceil(np.linalg.norm(p1 - p0) * 2)) + 1
                for t in np.linspace(0, 1, n_steps):
                    vox = np.round(p0 + t * (p1 - p0)).astype(int)
                    if all(0 <= vox[d] < crop.shape[d] for d in range(3)):
                        cut_mask[tuple(vox)] = True

            from scipy.ndimage import binary_dilation
            struct = ndimage.generate_binary_structure(3, 1)
            cut_dilated = binary_dilation(cut_mask, structure=struct,
                                         iterations=1)
            ws_mask[cut_dilated & combined_mask] = False

        elif len(valid_pts) == 1:
            pt = valid_pts[0]
            zz, yy, xx = np.ogrid[
                0:crop.shape[0], 0:crop.shape[1], 0:crop.shape[2]]
            d2 = ((zz - pt[0])**2 + (yy - pt[1])**2 + (xx - pt[2])**2)
            ws_mask[(d2 <= 9) & combined_mask] = False

        # EDT surface for watershed
        dist = distance_transform_edt(ws_mask, sampling=spacing)
        dist_max = dist.max()
        if dist_max == 0:
            return False
        surface = -(dist / dist_max)

        # Pass 1: wall is impenetrable
        ws_pass1 = sk_seg.watershed(
            surface.astype(np.float32),
            markers=markers, mask=ws_mask, connectivity=1,
        )
        # Pass 2: fill wall gap from pass-1 result
        new_labels = sk_seg.watershed(
            surface.astype(np.float32),
            markers=ws_pass1, mask=combined_mask, connectivity=1,
        )

        # Write back into a copy, then replace the napari layer
        layer = self.viewer.layers[self.labels_layer_name]
        data = layer.data.copy()
        region = data[crop_slices]
        update_mask = (region == la) | (region == lb)
        region[update_mask] = new_labels[update_mask]

        scale = tuple(layer.scale)
        opacity = layer.opacity
        self.viewer.layers.remove(self.labels_layer_name)
        new_layer = self.viewer.add_labels(
            data, name=self.labels_layer_name,
            scale=scale, opacity=opacity,
        )
        new_layer._update_thumbnail = lambda: None

        # Clear used separation points
        if len(sep_pts) > 0:
            self._separation_layer.data = np.empty((0, 3))

        return True

    def _do_keep(self, a_positive: bool, b_positive: bool):
        """Keep labels separate: re-segment boundary, then assign classes."""
        if not self._pairs:
            return

        p = self._pairs[self._current_idx]
        la, lb = p['label_a'], p['label_b']
        self._commit_pair(la, lb)

        # Re-segment the boundary between the two labels
        reseg = self._resegment_pair(la, lb)
        reseg_msg = " (re-segmented)" if reseg else ""

        self.classifier.assign_class([la], positive=a_positive)
        self.classifier.assign_class([lb], positive=b_positive)

        cls_a = 'pos' if a_positive else 'neg'
        cls_b = 'pos' if b_positive else 'neg'

        self._action_log.append({
            'action': 'keep',
            'label_a': la, 'label_b': lb,
            'class_a': cls_a, 'class_b': cls_b,
            'resegmented': reseg,
        })

        # Remove this pair, advance
        self._pairs.pop(self._current_idx)
        if self._current_idx >= len(self._pairs):
            self._current_idx = max(0, len(self._pairs) - 1)

        self._status_label.setText(
            f"Kept {la} ({cls_a}) / {lb} ({cls_b}){reseg_msg}  |  "
            f"{len(self._pairs)} remaining"
        )
        self._update_display()

    def _skip_current(self):
        """Mark pair as committed, advance to next."""
        if not self._pairs:
            return
        p = self._pairs[self._current_idx]
        self._commit_pair(p['label_a'], p['label_b'])
        # Remove from active list and advance
        self._pairs.pop(self._current_idx)
        if self._current_idx >= len(self._pairs):
            self._current_idx = max(0, len(self._pairs) - 1)
        self._update_display()

    def _go_prev(self):
        if self._current_idx > 0:
            self._current_idx -= 1
            self._update_display()

    def _go_next(self):
        if self._current_idx < len(self._pairs) - 1:
            self._current_idx += 1
            self._update_display()

    def _update_buttons(self):
        has = len(self._pairs) > 0
        self._prev_btn.setEnabled(has and self._current_idx > 0)
        self._next_btn.setEnabled(
            has and self._current_idx < len(self._pairs) - 1
        )
        for btn in (self._skip_btn, self._merge_pos_btn, self._merge_neg_btn,
                     self._sep_pp_btn, self._sep_nn_btn,
                     self._sep_pn_btn, self._sep_np_btn,
                     self._del_a_btn, self._del_b_btn, self._del_both_btn):
            btn.setEnabled(has)

    def add_to_viewer(self, area: str = 'right'):
        self.viewer.window.add_dock_widget(
            self.widget, name='Touching Label Review', area=area
        )
        self._bind_keys()
        return self.widget

    def _bind_keys(self):
        """Bind Q/W for Z-slice navigation."""
        @self.viewer.bind_key('q', overwrite=True)
        def _z_up(viewer):
            current = list(viewer.dims.current_step)
            if current[0] > 0:
                current[0] -= 1
                viewer.dims.current_step = tuple(current)

        @self.viewer.bind_key('w', overwrite=True)
        def _z_down(viewer):
            current = list(viewer.dims.current_step)
            max_z = viewer.dims.range[0][1] - 1
            if current[0] < max_z:
                current[0] += 1
                viewer.dims.current_step = tuple(current)

    def get_action_log(self) -> List[Dict[str, Any]]:
        """Return list of actions performed (merge/keep)."""
        return list(self._action_log)


class ShapeReviewer:
    """Napari dock widget for reviewing oddly shaped nuclei labels.

    Flags labels below a sphericity threshold, navigates through them,
    and lets the user keep, delete, or split each one.
    Split uses erosion-seeded watershed to break fused nuclei apart.
    """

    def __init__(
        self,
        viewer,
        classifier,
        labels_layer_name: str = 'nuclei',
        voxel_spacing: Tuple[float, ...] = (1.2, 0.461, 0.461),
        zoom: float = 3.0,
        image_data: Optional[np.ndarray] = None,
    ):
        from qtpy.QtWidgets import (
            QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
            QLabel, QGroupBox, QDoubleSpinBox, QComboBox, QFormLayout,
        )

        self.viewer = viewer
        self.classifier = classifier
        self.labels_layer_name = labels_layer_name
        self.voxel_spacing = voxel_spacing
        self.zoom = zoom
        review_highlight.remove_old_layers(viewer)   # boxes, crosshairs of before
        self.image_data = image_data

        self._items: List[Dict[str, Any]] = []
        self._all_items: List[Dict[str, Any]] = []
        self._current_idx = 0
        self._action_log: List[Dict[str, Any]] = []
        self._bbox_cache: Optional[list] = None

        # Committed set persists on classifier across cell re-runs
        if not hasattr(self.classifier, '_committed_shape_labels'):
            self.classifier._committed_shape_labels = set()

        # -- Build widget --
        self.widget = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)

        title = QLabel("Shape Review")
        title.setStyleSheet("font-weight: bold; font-size: 14px;")
        layout.addWidget(title)

        self._status_label = QLabel("")
        self._status_label.setWordWrap(True)
        layout.addWidget(self._status_label)

        self._info_label = QLabel("")
        self._info_label.setStyleSheet("font-size: 12px;")
        self._info_label.setWordWrap(True)
        layout.addWidget(self._info_label)

        # Navigation
        nav_layout = QHBoxLayout()
        self._prev_btn = QPushButton("<< Prev")
        self._prev_btn.clicked.connect(self._go_prev)
        nav_layout.addWidget(self._prev_btn)
        self._next_btn = QPushButton("Next >>")
        self._next_btn.clicked.connect(self._go_next)
        nav_layout.addWidget(self._next_btn)
        layout.addLayout(nav_layout)

        # --- Manual label selection ---
        from qtpy.QtWidgets import QSpinBox
        pick_box = QGroupBox("Manual selection")
        pick_layout = QHBoxLayout()
        self._label_spin = QSpinBox()
        self._label_spin.setRange(1, 999999)
        self._label_spin.setPrefix("Label: ")
        pick_layout.addWidget(self._label_spin)

        self._pick_btn = QPushButton("Select")
        self._pick_btn.clicked.connect(lambda _: self._select_manual())
        pick_layout.addWidget(self._pick_btn)

        self._pick_napari_btn = QPushButton("Pick from viewer")
        self._pick_napari_btn.setToolTip(
            "Use the currently selected label in napari.\n"
            "Click on a label in the viewer first.")
        self._pick_napari_btn.clicked.connect(
            lambda _: self._pick_from_viewer())
        pick_layout.addWidget(self._pick_napari_btn)

        pick_box.setLayout(pick_layout)
        layout.addWidget(pick_box)

        # --- Classify group ---
        classify_box = QGroupBox("Classify")
        classify_layout = QHBoxLayout()

        self._cls_pos_btn = QPushButton("Positive")
        self._cls_pos_btn.setStyleSheet(class_colors.POSITIVE_BUTTON)
        self._cls_pos_btn.clicked.connect(
            lambda _: self._classify_current(positive=True))
        classify_layout.addWidget(self._cls_pos_btn)

        self._cls_neg_btn = QPushButton("Negative")
        self._cls_neg_btn.setStyleSheet(class_colors.NEGATIVE_BUTTON)
        self._cls_neg_btn.clicked.connect(
            lambda _: self._classify_current(positive=False))
        classify_layout.addWidget(self._cls_neg_btn)

        classify_box.setLayout(classify_layout)
        layout.addWidget(classify_box)

        # Keep button
        self._keep_btn = QPushButton("Keep")
        self._keep_btn.setStyleSheet(
            "background-color: #607D8B; color: white;")
        self._keep_btn.clicked.connect(self._do_keep)
        layout.addWidget(self._keep_btn)

        # Delete button
        self._del_btn = QPushButton("Delete")
        self._del_btn.setStyleSheet(
            "background-color: #880E4F; color: white; font-weight: bold;")
        self._del_btn.clicked.connect(self._do_delete)
        layout.addWidget(self._del_btn)

        # Morphology row: Erode + Close
        morph_layout = QHBoxLayout()

        self._erode_btn = QPushButton("Erode")
        self._erode_btn.setStyleSheet(
            "background-color: #795548; color: white;")
        self._erode_btn.setToolTip(
            "Erode the current label by one iteration.\n"
            "Removes the outermost voxel layer.")
        self._erode_btn.clicked.connect(lambda _: self._do_erode())
        morph_layout.addWidget(self._erode_btn)

        self._close_btn = QPushButton("Close")
        self._close_btn.setStyleSheet(
            "background-color: #795548; color: white;")
        self._close_btn.setToolTip(
            "Morphological closing (dilate then erode).\n"
            "Fills small holes and smooths the boundary.")
        self._close_btn.clicked.connect(lambda _: self._do_close())
        morph_layout.addWidget(self._close_btn)

        self._undo_btn = QPushButton("Undo")
        self._undo_btn.setStyleSheet(
            "background-color: #455A64; color: white;")
        self._undo_btn.setToolTip("Undo the last morphological edit.")
        self._undo_btn.clicked.connect(lambda _: self._do_undo())
        self._undo_btn.setEnabled(False)
        morph_layout.addWidget(self._undo_btn)

        layout.addLayout(morph_layout)

        # Repair widget launcher
        self._repair_btn = QPushButton("Open Repair Tools")
        self._repair_btn.setStyleSheet(
            "background-color: #9C27B0; color: white; font-weight: bold;")
        self._repair_btn.setToolTip(
            "Launch the full label repair widget\n"
            "(split, merge, reslice, paint, segment, delete)")
        self._repair_btn.clicked.connect(lambda _: self._launch_repair())
        layout.addWidget(self._repair_btn)
        self._repair_widget = None

        # --- Split group ---
        split_box = QGroupBox("Split")
        split_layout = QVBoxLayout()

        split_row = QHBoxLayout()
        self._seed_btn = QPushButton("Place seeds")
        self._seed_btn.setStyleSheet(
            "background-color: #2196F3; color: white;")
        self._seed_btn.setToolTip(
            "Add a points layer for manual seed placement.\n"
            "Place one point per desired part, then click 'Split'.\n"
            "Without seeds, splits at geometric middle.")
        self._seed_btn.clicked.connect(lambda _: self._place_seeds())
        split_row.addWidget(self._seed_btn)

        self._split_btn = QPushButton("Split")
        self._split_btn.setStyleSheet(
            "background-color: #FF9800; color: white; font-weight: bold;")
        self._split_btn.setToolTip(
            "With seeds: watershed between placed points.\n"
            "Without seeds: bisect along longest axis.")
        self._split_btn.clicked.connect(lambda _: self._do_split())
        split_row.addWidget(self._split_btn)
        split_layout.addLayout(split_row)

        # Assignment sub-panel (hidden until split produces parts)
        self._assign_info = QLabel("")
        self._assign_info.setStyleSheet("font-size: 12px;")
        self._assign_info.setWordWrap(True)
        self._assign_info.hide()
        split_layout.addWidget(self._assign_info)

        assign_row = QHBoxLayout()
        self._assign_pos_btn = QPushButton("Positive")
        self._assign_pos_btn.setStyleSheet(class_colors.POSITIVE_BUTTON)
        self._assign_pos_btn.clicked.connect(
            lambda: self._assign_split_part(positive=True))
        assign_row.addWidget(self._assign_pos_btn)

        self._assign_neg_btn = QPushButton("Negative")
        self._assign_neg_btn.setStyleSheet(class_colors.NEGATIVE_BUTTON)
        self._assign_neg_btn.clicked.connect(
            lambda: self._assign_split_part(positive=False))
        assign_row.addWidget(self._assign_neg_btn)
        split_layout.addLayout(assign_row)
        self._assign_pos_btn.hide()
        self._assign_neg_btn.hide()

        self._split_status = QLabel("")
        self._split_status.setStyleSheet("font-size: 11px; color: #888;")
        split_layout.addWidget(self._split_status)

        split_box.setLayout(split_layout)
        layout.addWidget(split_box)

        # Split assignment state
        self._split_queue: List[int] = []
        self._split_original: Optional[int] = None
        self._in_split_assign = False

        # Undo stack: list of (label_id, expanded_bbox, region_snapshot)
        self._undo_stack: List[Tuple[int, tuple, np.ndarray]] = []

        # --- Filter controls ---
        filter_box = QGroupBox("Filter")
        filter_form = QFormLayout()

        self._sph_spin = QDoubleSpinBox()
        self._sph_spin.setRange(0.0, 1.0)
        self._sph_spin.setSingleStep(0.05)
        self._sph_spin.setDecimals(2)
        self._sph_spin.setValue(0.60)
        self._sph_spin.setToolTip(
            "Show labels with sphericity below this value.\n"
            "Lower = more irregular shapes only."
        )
        filter_form.addRow("Max sphericity:", self._sph_spin)

        self._class_combo = QComboBox()
        self._class_combo.addItems(["Both", "Positive", "Negative"])
        filter_form.addRow("Class:", self._class_combo)

        filter_box.setLayout(filter_form)
        layout.addWidget(filter_box)

        self._sph_spin.valueChanged.connect(
            lambda _: self._apply_filter()
            if self._all_items else None)
        self._class_combo.currentIndexChanged.connect(
            lambda _: self._apply_filter()
            if self._all_items else None)

        # Refresh / Release
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.scan_labels)
        layout.addWidget(refresh_btn)

        release_btn = QPushButton("Release committed")
        release_btn.setToolTip(
            "Un-commit all previously reviewed labels\n"
            "so they appear again after Refresh."
        )
        release_btn.clicked.connect(self._release_committed)
        layout.addWidget(release_btn)

        self._committed_label = QLabel("")
        self._committed_label.setStyleSheet("font-size: 11px; color: #888;")
        layout.addWidget(self._committed_label)

        layout.addStretch()
        self.widget.setLayout(layout)

        # Initial scan
        self.scan_labels()

    @property
    def _active_layer_name(self) -> str:
        """Return the active labels layer, preferring 'Repaired Segmentation'."""
        if 'Repaired Segmentation' in self.viewer.layers:
            return 'Repaired Segmentation'
        return self.labels_layer_name

    @property
    def _labels(self) -> np.ndarray:
        return self.viewer.layers[self._active_layer_name].data

    def _modify_labels(self, lut: np.ndarray):
        """Apply a LUT remap in-place to napari layer and classifier."""
        layer = self.viewer.layers[self._active_layer_name]
        data = layer.data
        np.take(lut, data, out=data)
        layer.data = layer.data  # force GPU texture re-upload
        if hasattr(self.classifier, 'labels'):
            self.classifier.labels = data

    def _sync_repaired_to_primary(self):
        """Copy 'Repaired Segmentation' data back to the primary labels layer.

        Ensures downstream notebook cells and other reviewers see the
        latest state.  Called automatically before scan and on refresh.
        Also reconciles classifier state (prunes dead labels, registers new).
        """
        if 'Repaired Segmentation' not in self.viewer.layers:
            return
        repaired = self.viewer.layers['Repaired Segmentation'].data
        primary = self.viewer.layers[self.labels_layer_name]
        primary.data = repaired.copy()  # assignment forces GPU texture re-upload
        if hasattr(self.classifier, 'reconcile_with_labels'):
            self.classifier.reconcile_with_labels(primary.data)
        elif hasattr(self.classifier, 'labels'):
            self.classifier.labels = primary.data

    def _get_class_str(self, label_id: int) -> str:
        clf = self.classifier
        if label_id in clf._annotations:
            cls = clf._annotations[label_id]
            return "pos" if cls == 1 else "neg"
        if label_id in clf._predictions:
            prob = clf._predictions[label_id]
            return f"{'pos' if prob >= 0.5 else 'neg'} ({prob:.2f})"
        return "?"

    def _label_matches_class(self, label_id: int, cls_filter: str) -> bool:
        if cls_filter == "Both":
            return True
        clf = self.classifier
        target = 1 if cls_filter == "Positive" else 2
        if label_id in clf._annotations:
            return clf._annotations[label_id] == target
        if label_id in clf._predictions:
            pred_pos = clf._predictions[label_id] >= 0.5
            return pred_pos if cls_filter == "Positive" else not pred_pos
        return False

    def _commit_label(self, label_id: int):
        self.classifier._committed_shape_labels.add(label_id)
        n = len(self.classifier._committed_shape_labels)
        self._committed_label.setText(f"{n} labels committed")

    def _release_committed(self):
        self.classifier._committed_shape_labels.clear()
        self._committed_label.setText("0 labels committed")
        self._apply_filter()

    # ------------------------------------------------------------------
    # Scanning
    # ------------------------------------------------------------------

    def scan_labels(self):
        """Compute sphericity for all labels, cache results."""
        import time
        t0 = time.perf_counter()

        # Sync repaired layer back to primary before scanning
        self._sync_repaired_to_primary()

        labels = self._labels
        spacing = np.array(self.voxel_spacing, dtype=np.float64)

        # bincount is O(N) with no sort -- faster than np.unique for large arrays
        bin_counts = np.bincount(labels.ravel())
        label_ids = np.where(bin_counts > 0)[0]
        label_ids = label_ids[label_ids > 0]
        volumes = {int(lid): int(bin_counts[lid]) for lid in label_ids}

        bbox_slices = ndimage.find_objects(labels)
        self._bbox_cache = bbox_slices

        sphericities: Dict[int, float] = {}
        for lid in label_ids:
            sphericities[lid] = compute_sphericity(
                volumes.get(lid, 0), bbox_slices, labels, lid, spacing)

        lid_list = label_ids.tolist()
        com_list = ndimage.center_of_mass(labels > 0, labels, lid_list)
        centroids = {
            int(lid): np.array(com)
            for lid, com in zip(lid_list, com_list)
        }

        all_items = []
        for lid in label_ids:
            lid = int(lid)
            all_items.append({
                'label_id': lid,
                'volume': volumes.get(lid, 0),
                'sphericity': sphericities.get(lid, 1.0),
                'centroid': centroids.get(lid, np.zeros(3)),
            })

        all_items.sort(key=lambda x: x['sphericity'])
        self._all_items = all_items

        elapsed = time.perf_counter() - t0
        self._scan_time = elapsed
        self._apply_filter()

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def _apply_filter(self):
        sph_threshold = self._sph_spin.value()
        cls_filter = self._class_combo.currentText()
        committed = self.classifier._committed_shape_labels
        filtered = []
        for item in self._all_items:
            lid = item['label_id']
            if lid in committed:
                continue
            if item['sphericity'] > sph_threshold:
                continue
            if cls_filter != "Both":
                if not self._label_matches_class(lid, cls_filter):
                    continue
            filtered.append(item)
        self._items = filtered
        self._current_idx = 0
        t = f"{self._scan_time:.1f}s" if hasattr(self, '_scan_time') else ""
        cls_tag = f", {cls_filter.lower()}" if cls_filter != "Both" else ""
        n_committed = len(committed)
        self._status_label.setText(
            f"{len(self._items)} labels (sph <= {sph_threshold:.2f}"
            f"{cls_tag})  / {len(self._all_items)} total  "
            f"({n_committed} committed)  {t}")
        self._committed_label.setText(f"{n_committed} labels committed")
        self._update_display()

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def _update_display(self):
        self._update_buttons()
        if not self._items:
            self._info_label.setText("No labels remaining.")
            self._split_status.setText("")
            review_highlight.hide(self.viewer)
            return

        item = self._items[self._current_idx]
        lid = item['label_id']
        cls_str = self._get_class_str(lid)

        self._info_label.setText(
            f"[{self._current_idx + 1}/{len(self._items)}]  "
            f"Label {lid}  ({item['volume']} vox, "
            f"sph={item['sphericity']:.2f}, {cls_str})"
        )
        self._split_status.setText("")

        # Navigate
        cc = item['centroid']
        scale = self.voxel_spacing
        self.viewer.dims.set_point(0, cc[0] * scale[0])
        self.viewer.camera.center = (0, cc[1] * scale[1], cc[2] * scale[2])
        self.viewer.camera.zoom = self.zoom

        self._highlight_label(lid)

    def _highlight_label(self, label_id: int):
        """Outline the label (yellow)."""
        boxes = (self._bbox_cache if self._bbox_cache is not None
                 else ndimage.find_objects(self._labels))
        review_highlight.show_labels(self.viewer, self._labels, [label_id], boxes,
                                     self.voxel_spacing)

    def _update_buttons(self):
        has = len(self._items) > 0
        self._prev_btn.setEnabled(has and self._current_idx > 0)
        self._next_btn.setEnabled(
            has and self._current_idx < len(self._items) - 1)
        in_assign = self._in_split_assign
        for btn in (self._keep_btn, self._del_btn, self._split_btn,
                     self._erode_btn, self._close_btn, self._seed_btn,
                     self._cls_pos_btn, self._cls_neg_btn):
            btn.setEnabled(has and not in_assign)
        self._undo_btn.setEnabled(
            len(self._undo_stack) > 0 and not in_assign)
        self._prev_btn.setEnabled(
            self._prev_btn.isEnabled() and not in_assign)
        self._next_btn.setEnabled(
            self._next_btn.isEnabled() and not in_assign)

    def _select_manual(self):
        """Select the label ID from the spin box."""
        lid = self._label_spin.value()
        self._select_label(lid)

    def _pick_from_viewer(self):
        """Select whatever label is currently active in the napari layer."""
        layer = self.viewer.layers[self._active_layer_name]
        lid = int(layer.selected_label)
        if lid <= 0:
            self._split_status.setText("No label selected in viewer")
            return
        self._label_spin.setValue(lid)
        self._select_label(lid)

    def _select_label(self, lid: int):
        """Jump to a specific label by ID, inserting it as current item."""
        labels = self._labels
        bbox_slices = (self._bbox_cache
                       if self._bbox_cache is not None
                       else ndimage.find_objects(labels))
        bbox = (bbox_slices[lid - 1]
                if lid - 1 < len(bbox_slices) else None)
        if bbox is None or lid <= 0:
            self._info_label.setText(f"Label {lid} not found")
            return

        # Compute volume and centroid within bbox only
        region = labels[bbox]
        local_mask = (region == lid)
        vol = int(local_mask.sum())
        if vol == 0:
            self._info_label.setText(f"Label {lid} has 0 voxels")
            return

        local_coords = np.argwhere(local_mask)
        offset = np.array([s.start for s in bbox])
        centroid = local_coords.mean(axis=0) + offset

        spacing = np.array(self.voxel_spacing, dtype=np.float64)
        sph = compute_sphericity(vol, bbox_slices, labels, lid, spacing)

        item = {
            'label_id': lid,
            'volume': vol,
            'sphericity': sph,
            'centroid': centroid,
        }

        # Check if already in items list
        for i, existing in enumerate(self._items):
            if existing['label_id'] == lid:
                self._current_idx = i
                self._update_display()
                return

        # Insert at current position so actions work on it
        self._items.insert(self._current_idx, item)
        self._update_display()

    def _go_prev(self):
        if self._current_idx > 0:
            self._current_idx -= 1
            self._update_display()

    def _go_next(self):
        if self._current_idx < len(self._items) - 1:
            self._current_idx += 1
            self._update_display()

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _classify_current(self, positive: bool):
        """Classify the current label and advance to the next item."""
        if not self._items:
            return
        item = self._items[self._current_idx]
        lid = item['label_id']
        cls_val = 1 if positive else 2
        self.classifier._annotations[lid] = cls_val
        self.classifier._predictions.pop(lid, None)

        # Register in classifier if not already tracked
        if lid not in self.classifier._all_labels:
            self.classifier._all_labels.append(lid)
            centroid = item.get('centroid')
            if centroid is not None:
                self.classifier._centroids[lid] = np.asarray(centroid)
            else:
                bbox = (self._bbox_cache[lid - 1]
                        if self._bbox_cache and lid - 1 < len(self._bbox_cache)
                        else None)
                if bbox is not None:
                    region = self._labels[bbox]
                    local = np.argwhere(region == lid)
                    if local.size > 0:
                        off = np.array([s.start for s in bbox])
                        self.classifier._centroids[lid] = (
                            local.mean(axis=0) + off
                        )

        tag = "positive" if positive else "negative"
        self._action_log.append({
            'action': 'classify', 'label_id': lid, 'class': tag})

        # Commit and remove from queue, then advance (same as Keep)
        self._commit_label(lid)
        self._items.pop(self._current_idx)
        if self._current_idx >= len(self._items):
            self._current_idx = max(0, len(self._items) - 1)

        self._status_label.setText(
            f"{lid} -> {tag}  |  {len(self._items)} remaining")
        self._update_display()

    def _do_keep(self):
        if not self._items:
            return
        item = self._items[self._current_idx]
        self._commit_label(item['label_id'])
        self._action_log.append({
            'action': 'keep', 'label_id': item['label_id']})
        self._items.pop(self._current_idx)
        if self._current_idx >= len(self._items):
            self._current_idx = max(0, len(self._items) - 1)
        self._status_label.setText(
            f"Kept {item['label_id']}  |  "
            f"{len(self._items)} remaining")
        self._update_display()

    def _do_delete(self):
        if not self._items:
            return
        item = self._items[self._current_idx]
        lid = item['label_id']

        # Find bbox for snapshot before deleting
        bbox = self._bbox_cache[lid - 1] if self._bbox_cache else None
        if bbox is None:
            bbox_list = ndimage.find_objects(self._labels, max_label=lid)
            bbox = bbox_list[lid - 1] if lid - 1 < len(bbox_list) else None

        # Snapshot for undo
        clf = self.classifier
        if bbox is not None:
            pad = 2
            exp = tuple(
                slice(max(0, s.start - pad),
                      min(self._labels.shape[d], s.stop + pad))
                for d, s in enumerate(bbox)
            )
            self._undo_stack.append({
                'action': 'delete',
                'label_id': lid,
                'bbox': exp,
                'snapshot': self._labels[exp].copy(),
                'item': item,
                'item_idx': self._current_idx,
                'annotation': clf._annotations.get(lid),
                'prediction': clf._predictions.get(lid),
                'centroid': clf._centroids.get(lid),
            })
            self._undo_btn.setEnabled(True)

        self._commit_label(lid)

        max_label = int(self._labels.max())
        lut = np.arange(max_label + 1, dtype=self._labels.dtype)
        lut[lid] = 0
        self._modify_labels(lut)

        if self._bbox_cache is not None and lid - 1 < len(self._bbox_cache):
            self._bbox_cache[lid - 1] = None

        self.classifier.forget_label(lid)

        self._action_log.append({'action': 'delete', 'label_id': lid})

        self._all_items = [
            x for x in self._all_items if x['label_id'] != lid]
        self._items.pop(self._current_idx)
        if self._current_idx >= len(self._items):
            self._current_idx = max(0, len(self._items) - 1)
        self._status_label.setText(
            f"Deleted {lid}  |  {len(self._items)} remaining")
        self._update_display()

    def _aniso_selem(self) -> np.ndarray:
        """Build an anisotropy-aware binary ball structuring element."""
        spacing = np.array(self.voxel_spacing, dtype=np.float64)
        min_sp = spacing.min()
        radii = np.maximum(np.round(min_sp / spacing), 1).astype(int)
        zz, yy, xx = np.ogrid[
            -radii[0]:radii[0] + 1,
            -radii[1]:radii[1] + 1,
            -radii[2]:radii[2] + 1,
        ]
        return (
            (zz / max(radii[0], 1)) ** 2
            + (yy / max(radii[1], 1)) ** 2
            + (xx / max(radii[2], 1)) ** 2
        ) <= 1.0

    def _get_expanded_bbox(self, lid: int, pad: int = 2):
        """Return expanded bbox slices for a label, or None."""
        labels = self._labels
        bbox = (self._bbox_cache[lid - 1]
                if self._bbox_cache and lid - 1 < len(self._bbox_cache)
                else None)
        if bbox is None:
            found = ndimage.find_objects(labels, max_label=lid)
            bbox = found[lid - 1] if lid - 1 < len(found) else None
        if bbox is None:
            return None
        return tuple(
            slice(max(0, s.start - pad),
                  min(labels.shape[d], s.stop + pad))
            for d, s in enumerate(bbox)
        )

    def _save_undo(self, lid: int, exp: tuple):
        """Snapshot the label region before a morphological edit."""
        region = self._labels[exp]
        self._undo_stack.append({
            'action': 'morph',
            'label_id': lid,
            'bbox': exp,
            'snapshot': region.copy(),
        })
        self._undo_btn.setEnabled(True)

    def _save_split_undo(self, lid: int, exp: tuple, snapshot: np.ndarray,
                         new_ids: list, item: dict, item_idx: int):
        """Snapshot everything needed to reverse a split."""
        clf = self.classifier
        self._undo_stack.append({
            'action': 'split',
            'label_id': lid,
            'bbox': exp,
            'snapshot': snapshot,
            'new_ids': new_ids,
            'item': item,
            'item_idx': item_idx,
            'annotation': clf._annotations.get(lid),
            'prediction': clf._predictions.get(lid),
            'centroid': clf._centroids.get(lid),
        })
        self._undo_btn.setEnabled(True)

    def _do_undo(self):
        """Undo the last edit (morph or split)."""
        if not self._undo_stack:
            return
        entry = self._undo_stack.pop()

        # Legacy tuple format (lid, exp, snapshot)
        if isinstance(entry, tuple):
            entry = {
                'action': 'morph',
                'label_id': entry[0],
                'bbox': entry[1],
                'snapshot': entry[2],
            }

        labels = self._labels
        layer = self.viewer.layers[self._active_layer_name]

        if entry['action'] == 'morph':
            lid = entry['label_id']
            exp = entry['bbox']
            labels[exp] = entry['snapshot']
            layer.data = layer.data  # force GPU texture re-upload
            if hasattr(self.classifier, 'labels'):
                self.classifier.labels = labels
            self._bbox_cache = None

            if self._items:
                item = self._items[self._current_idx]
                if item['label_id'] == lid:
                    item['volume'] = int((labels[exp] == lid).sum())

            self._split_status.setText(f"Undid edit on label {lid}")
            self._highlight_label(lid)

        elif entry['action'] == 'split':
            lid = entry['label_id']
            exp = entry['bbox']
            new_ids = entry['new_ids']

            # Cancel split-assignment mode if still active
            if self._in_split_assign:
                self._in_split_assign = False
                self._assign_pos_btn.hide()
                self._assign_neg_btn.hide()
                self._assign_info.hide()
                self._split_queue = []
                self._split_assignments = {}
                self._split_original = None

            # Restore label region
            labels[exp] = entry['snapshot']
            layer.data = layer.data  # force GPU texture re-upload
            if hasattr(self.classifier, 'labels'):
                self.classifier.labels = labels
            self._bbox_cache = None

            # Remove new labels from classifier
            for nid in new_ids:
                self.classifier.forget_label(nid)

            # Restore original label in classifier
            if lid not in self.classifier._all_labels:
                self.classifier._all_labels.append(lid)
            if entry['annotation'] is not None:
                self.classifier._annotations[lid] = entry['annotation']
            if entry['prediction'] is not None:
                self.classifier._predictions[lid] = entry['prediction']
            if entry['centroid'] is not None:
                self.classifier._centroids[lid] = entry['centroid']

            # Un-commit and re-insert item into the queue
            self.classifier._committed_shape_labels.discard(lid)
            item = entry['item']
            idx = min(entry['item_idx'], len(self._items))
            self._items.insert(idx, item)
            # Also restore to _all_items if missing
            if not any(x['label_id'] == lid for x in self._all_items):
                self._all_items.append(item)
            self._current_idx = idx

            self._split_status.setText(
                f"Undid split of label {lid} "
                f"(removed {', '.join(str(x) for x in new_ids)})")
            self._highlight_label(lid)

        elif entry['action'] == 'delete':
            lid = entry['label_id']
            exp = entry['bbox']

            # Restore label region
            labels[exp] = entry['snapshot']
            layer.data = layer.data  # force GPU texture re-upload
            if hasattr(self.classifier, 'labels'):
                self.classifier.labels = labels
            self._bbox_cache = None

            # Restore classifier state
            if lid not in self.classifier._all_labels:
                self.classifier._all_labels.append(lid)
            if entry['annotation'] is not None:
                self.classifier._annotations[lid] = entry['annotation']
            if entry['prediction'] is not None:
                self.classifier._predictions[lid] = entry['prediction']
            if entry['centroid'] is not None:
                self.classifier._centroids[lid] = entry['centroid']

            # Un-commit and re-insert item into the queue
            self.classifier._committed_shape_labels.discard(lid)
            item = entry['item']
            idx = min(entry['item_idx'], len(self._items))
            self._items.insert(idx, item)
            if not any(x['label_id'] == lid for x in self._all_items):
                self._all_items.append(item)
            self._current_idx = idx

            self._split_status.setText(f"Undid delete of label {lid}")
            self._highlight_label(lid)

        self._undo_btn.setEnabled(len(self._undo_stack) > 0)
        self._update_display()

    def _do_erode(self):
        """Erode the current label by one iteration in-place."""
        if not self._items or self._in_split_assign:
            return
        item = self._items[self._current_idx]
        lid = item['label_id']
        labels = self._labels
        selem = self._aniso_selem()

        exp = self._get_expanded_bbox(lid)
        if exp is None:
            return

        region = labels[exp]
        mask = (region == lid)
        eroded = ndimage.binary_erosion(mask, structure=selem)

        if eroded.sum() == 0:
            self._split_status.setText(
                f"Label {lid}: fully eroded (nothing left)")
            return

        self._save_undo(lid, exp)
        region[mask & ~eroded] = 0

        layer = self.viewer.layers[self._active_layer_name]
        layer.data = layer.data  # force GPU texture re-upload
        if hasattr(self.classifier, 'labels'):
            self.classifier.labels = labels
        self._bbox_cache = None

        new_vol = int(eroded.sum())
        item['volume'] = new_vol
        self._split_status.setText(
            f"Eroded {lid}: {new_vol} voxels remaining")
        self._highlight_label(lid)

    def _do_close(self):
        """Morphological closing on the current label (dilate then erode).

        Fills small holes and smooths the boundary without expanding
        the label beyond its original extent.
        """
        if not self._items or self._in_split_assign:
            return
        item = self._items[self._current_idx]
        lid = item['label_id']
        labels = self._labels
        selem = self._aniso_selem()

        # Larger pad for closing since dilation expands temporarily
        exp = self._get_expanded_bbox(lid, pad=4)
        if exp is None:
            return

        region = labels[exp]
        mask = (region == lid)

        closed = ndimage.binary_closing(mask, structure=selem)

        # Only fill where there is no OTHER label (preserve neighbours)
        other = (region != lid) & (region > 0)
        closed[other] = False

        if np.array_equal(mask, closed):
            self._split_status.setText(
                f"Label {lid}: closing had no effect")
            return

        self._save_undo(lid, exp)

        # Write: add new voxels, keep existing
        region[closed & ~mask] = lid

        layer = self.viewer.layers[self._active_layer_name]
        layer.data = layer.data  # force GPU texture re-upload
        if hasattr(self.classifier, 'labels'):
            self.classifier.labels = labels
        self._bbox_cache = None

        new_vol = int(closed.sum())
        item['volume'] = new_vol
        self._split_status.setText(
            f"Closed {lid}: {new_vol} voxels")
        self._highlight_label(lid)

    def _launch_repair(self):
        """Launch the full RepairWidget alongside this reviewer."""
        if self._repair_widget is not None:
            self._split_status.setText("Repair widget already open")
            return

        if self.image_data is None:
            self._split_status.setText(
                "No image_data provided -- pass intensity "
                "image to ShapeReviewer constructor")
            return

        from repair_widget import create_repair_widget
        scale = tuple(float(x) for x in self.voxel_spacing)
        self._repair_widget = create_repair_widget(
            viewer=self.viewer,
            image_data=self.image_data,
            scale=scale,
            labels_layer_name=self.labels_layer_name,
        )
        self._split_status.setText("Repair widget opened")

    def _place_seeds(self):
        """Add or reset a points layer for manual seed placement."""
        if not self._items:
            return
        seed_name = '_split_seeds'
        scale = tuple(float(x) for x in self.voxel_spacing)
        if seed_name in self.viewer.layers:
            self.viewer.layers[seed_name].data = np.empty((0, 3))
        else:
            self.viewer.add_points(
                np.empty((0, 3)), name=seed_name, scale=scale,
                size=3, face_color='cyan', edge_color='white',
                symbol='cross',
            )
        self.viewer.layers.selection.active = self.viewer.layers[seed_name]
        self._split_status.setText(
            "Place seed points (one per desired part), "
            "then click 'Split at seeds'")

    def _do_split(self):
        """Split current label via watershed.

        With seed points placed: watershed between the seeds.
        Without seed points: bisect along the longest principal axis.
        After splitting, enters assignment mode where the user
        classifies each new part individually.
        """
        if not self._items or self._in_split_assign:
            return
        item = self._items[self._current_idx]
        lid = item['label_id']
        labels = self._labels
        spacing = np.array(self.voxel_spacing, dtype=np.float64)

        # Extract bounding box with padding
        bbox = self._bbox_cache[lid - 1] if self._bbox_cache else None
        if bbox is None:
            bbox = ndimage.find_objects(labels, max_label=lid)
            bbox = bbox[lid - 1] if lid - 1 < len(bbox) else None
        if bbox is None:
            self._split_status.setText(f"Label {lid}: bbox not found")
            return

        pad = 2
        exp = tuple(
            slice(max(0, s.start - pad),
                  min(labels.shape[d], s.stop + pad))
            for d, s in enumerate(bbox)
        )
        crop = labels[exp]
        mask = (crop == lid)
        offset = np.array([s.start for s in exp])

        # Check for manually placed seed points
        seed_name = '_split_seeds'
        has_seeds = (seed_name in self.viewer.layers
                     and len(self.viewer.layers[seed_name].data) >= 2)

        if has_seeds:
            pts = self.viewer.layers[seed_name].data
            seed_scale = np.array(
                self.viewer.layers[seed_name].scale, dtype=np.float64)
            label_scale = np.array(
                self.viewer.layers[self._active_layer_name].scale,
                dtype=np.float64,
            )
            pts_vox = pts * seed_scale / label_scale
            pts_local = pts_vox - offset

            markers = np.zeros(mask.shape, dtype=np.int32)
            n_placed = 0
            for i, pt in enumerate(pts_local, start=1):
                iz = int(round(pt[0]))
                iy = int(round(pt[1]))
                ix = int(round(pt[2]))
                if (0 <= iz < mask.shape[0]
                        and 0 <= iy < mask.shape[1]
                        and 0 <= ix < mask.shape[2]
                        and mask[iz, iy, ix]):
                    markers[iz, iy, ix] = i
                    n_placed += 1

            if n_placed < 2:
                self._split_status.setText(
                    f"Only {n_placed} seeds inside label {lid}")
                return
            markers = ndimage.grey_dilation(markers, size=(3, 3, 3))
            markers[~mask] = 0
            self.viewer.layers[seed_name].data = np.empty((0, 3))
        else:
            # No seeds -- split at geometric middle along longest axis
            coords = np.argwhere(mask)
            centroid = coords.mean(axis=0)
            centered = (coords - centroid) * spacing
            cov = np.cov(centered, rowvar=False)
            _, vecs = np.linalg.eigh(cov)
            axis = vecs[:, -1]

            proj = centered @ axis
            side = (proj >= np.median(proj)).astype(np.int32) + 1
            markers = np.zeros(mask.shape, dtype=np.int32)
            markers[mask] = side
            for label_val in (1, 2):
                region = (markers == label_val)
                eroded = ndimage.binary_erosion(region, iterations=2)
                if eroded.sum() > 0:
                    markers[region & ~eroded] = 0

        n_parts = int(markers.max())
        dt = ndimage.distance_transform_edt(mask, sampling=spacing)
        split_result = segmentation.watershed(-dt, markers, mask=mask)

        # Assign new label IDs
        max_existing = int(labels.max())
        new_ids = list(range(max_existing + 1, max_existing + n_parts + 1))

        # Snapshot for undo BEFORE modifying labels
        split_snapshot = labels[exp].copy()

        # Modify labels in-place within the bbox region
        region = labels[exp]
        region[region == lid] = 0
        for part_idx, new_id in enumerate(new_ids, start=1):
            region[split_result == part_idx] = new_id

        # Refresh napari
        layer = self.viewer.layers[self._active_layer_name]
        layer.data = layer.data  # force GPU texture re-upload
        if hasattr(self.classifier, 'labels'):
            self.classifier.labels = labels

        # Invalidate bbox cache (new labels not in old cache)
        self._bbox_cache = None

        # Save undo BEFORE classifier bookkeeping destroys old state
        self._save_split_undo(
            lid, exp, split_snapshot, new_ids,
            item, self._current_idx)

        # Classifier bookkeeping: remove old, register new
        self.classifier.forget_label(lid)
        self.classifier._all_labels.extend(new_ids)

        # Compute centroids for new parts within the bbox region
        for new_id in new_ids:
            local_coords = np.argwhere(region == new_id)
            if local_coords.size > 0:
                self.classifier._centroids[new_id] = (
                    local_coords.mean(axis=0) + offset
                )

        self._commit_label(lid)

        # Purge old label from item lists
        self._all_items = [
            x for x in self._all_items if x['label_id'] != lid]
        self._items.pop(self._current_idx)
        if self._current_idx >= len(self._items):
            self._current_idx = max(0, len(self._items) - 1)

        self._split_status.setText(
            f"Split {lid} -> {n_parts} parts: "
            + ', '.join(str(x) for x in new_ids))

        # Enter assignment mode
        self._split_original = lid
        self._split_queue = list(new_ids)
        self._split_assignments: Dict[int, str] = {}
        self._in_split_assign = True
        self._assign_pos_btn.show()
        self._assign_neg_btn.show()
        self._assign_info.show()
        self._show_next_split_part()

    def _show_next_split_part(self):
        """Navigate to the next unassigned split part."""
        if not self._split_queue:
            self._finish_split_assign()
            return

        nid = self._split_queue[0]
        total = len(self._split_queue) + len(self._split_assignments)
        done = len(self._split_assignments)

        self._assign_info.setText(
            f"Assign part [{done + 1}/{total}]:  label {nid}")

        # Navigate to centroid of the new part
        labels = self._labels
        coords = np.argwhere(labels == nid)  # small -- only within bbox
        if coords.size > 0:
            centroid = coords.mean(axis=0)
            scale = self.voxel_spacing
            self.viewer.dims.set_point(0, centroid[0] * scale[0])
            self.viewer.camera.center = (
                0, centroid[1] * scale[1], centroid[2] * scale[2])
            self.viewer.camera.zoom = self.zoom

            # Outline this part (yellow)
            box = tuple(slice(int(c.min()), int(c.max()) + 1) for c in coords.T)
            review_highlight.show_mask(self.viewer, box, labels[box] == nid,
                                       self.voxel_spacing, centre=centroid)

        self._update_buttons()

    def _assign_split_part(self, positive: bool):
        """Assign classification to the current split part, advance."""
        if not self._split_queue:
            return

        nid = self._split_queue.pop(0)
        cls_val = 1 if positive else 2
        self.classifier._annotations[nid] = cls_val
        self._split_assignments[nid] = 'pos' if positive else 'neg'

        self._show_next_split_part()

    def _finish_split_assign(self):
        """All split parts assigned -- log and resume normal flow."""
        self._in_split_assign = False
        self._assign_pos_btn.hide()
        self._assign_neg_btn.hide()
        self._assign_info.hide()

        self._action_log.append({
            'action': 'split',
            'original': self._split_original,
            'assignments': dict(self._split_assignments),
        })

        self._status_label.setText(
            f"Split {self._split_original} done  |  "
            f"{len(self._items)} remaining")
        self._split_original = None
        self._split_assignments = {}
        self._update_display()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_to_viewer(self, area: str = 'right'):
        self.viewer.window.add_dock_widget(
            self.widget, name='Shape Review', area=area
        )
        return self.widget

    def get_action_log(self) -> List[Dict[str, Any]]:
        return list(self._action_log)


def validate_nucleus_cell_correspondence(
    nuclei_masks: np.ndarray,
    cell_masks: np.ndarray
) -> Dict[str, Any]:
    """
    Validate 1:1 correspondence between nuclei and cells.

    Parameters
    ----------
    nuclei_masks : np.ndarray
        Nuclei segmentation masks
    cell_masks : np.ndarray
        Cell segmentation masks

    Returns
    -------
    validation : dict
        Validation results including:
        - perfect_match: bool, whether counts match
        - n_nuclei: int, number of nuclei
        - n_cells: int, number of cells
        - cells_without_nuclei: list, cell labels without nuclei
        - nuclei_without_cells: list, nucleus labels without cells
        - multi_nuclei_cells: list, cells with multiple nuclei
    """
    # Reconcile 2D nuclei with 3D cells (or vice versa)
    if nuclei_masks.shape != cell_masks.shape:
        nuclei_masks = _broadcast_to_3d(nuclei_masks, cell_masks.shape)
        cell_masks = _broadcast_to_3d(cell_masks, nuclei_masks.shape)

    n_nuclei = nuclei_masks.max()
    n_cells = cell_masks.max()

    print(f"Validating nucleus-cell correspondence...")
    print(f"  Nuclei: {n_nuclei}, Cells: {n_cells}")

    # Vectorized approach: create overlap matrix (much faster)
    # For each cell-nucleus pair, count overlapping pixels
    cell_nucleus_overlap = np.zeros((n_cells + 1, n_nuclei + 1), dtype=np.int32)

    # Flatten masks for vectorized indexing
    cell_flat = cell_masks.ravel()
    nuclei_flat = nuclei_masks.ravel()

    # Count overlaps using advanced indexing
    valid_idx = (cell_flat > 0) & (nuclei_flat > 0)
    if valid_idx.any():
        np.add.at(cell_nucleus_overlap, (cell_flat[valid_idx], nuclei_flat[valid_idx]), 1)

    # Find cells without nuclei (row sum == 0)
    cells_with_nuclei = cell_nucleus_overlap[1:, 1:].sum(axis=1) > 0
    cells_without_nuclei = np.where(~cells_with_nuclei)[0] + 1
    cells_without_nuclei = cells_without_nuclei.tolist()

    # Find nuclei without cells (column sum == 0)
    nuclei_with_cells = cell_nucleus_overlap[1:, 1:].sum(axis=0) > 0
    nuclei_without_cells = np.where(~nuclei_with_cells)[0] + 1
    nuclei_without_cells = nuclei_without_cells.tolist()

    # Find cells with multiple nuclei (row has >1 nonzero entry)
    nuclei_per_cell = (cell_nucleus_overlap[1:, 1:] > 0).sum(axis=1)
    multi_nuclei_cells = np.where(nuclei_per_cell > 1)[0] + 1
    multi_nuclei_cells = multi_nuclei_cells.tolist()

    perfect_match = (
        n_nuclei == n_cells and
        len(cells_without_nuclei) == 0 and
        len(nuclei_without_cells) == 0 and
        len(multi_nuclei_cells) == 0
    )

    validation = {
        'perfect_match': perfect_match,
        'n_nuclei': n_nuclei,
        'n_cells': n_cells,
        'cells_without_nuclei': cells_without_nuclei,
        'nuclei_without_cells': nuclei_without_cells,
        'multi_nuclei_cells': multi_nuclei_cells
    }

    if perfect_match:
        print("  PASS: Perfect 1:1 nucleus-cell correspondence")
    else:
        print("  WARNINGS:")
        if len(cells_without_nuclei) > 0:
            print(f"    {len(cells_without_nuclei)} cells without nuclei")
        if len(nuclei_without_cells) > 0:
            print(f"    {len(nuclei_without_cells)} nuclei without cells")
        if len(multi_nuclei_cells) > 0:
            print(f"    {len(multi_nuclei_cells)} cells with multiple nuclei")

    return validation


def synchronize_nuclei_cells(
    nuclei_masks: np.ndarray,
    cell_masks: np.ndarray,
    nuclei_centroids: np.ndarray
) -> np.ndarray:
    """
    Synchronize nuclei and cell masks to maintain 1:1 correspondence.

    When cells are removed during post-processing (e.g., size filtering),
    this removes the corresponding nuclei to maintain perfect correspondence.

    Parameters
    ----------
    nuclei_masks : np.ndarray
        Nuclei segmentation masks
    cell_masks : np.ndarray
        Cell segmentation masks (possibly after cleaning/filtering)
    nuclei_centroids : np.ndarray
        Nuclei centroid coordinates (N, 3) in [Z, Y, X] format

    Returns
    -------
    nuclei_masks_synced : np.ndarray
        Synchronized nuclei masks with only nuclei whose cells still exist
    """
    nuclei_synced = np.zeros_like(nuclei_masks)

    # For each nucleus, check if its centroid falls in a cell
    # If yes, keep that nucleus; if no (cell was deleted), remove it
    kept_nuclei = []
    removed_nuclei = []

    for i, centroid in enumerate(nuclei_centroids):
        ic = tuple(int(round(v)) for v in centroid)
        nucleus_id = i + 1

        if all(0 <= v < s for v, s in zip(ic, cell_masks.shape)):
            cell_id = cell_masks[ic]

            if cell_id > 0:
                # Cell exists - keep this nucleus
                nucleus_mask = nuclei_masks == nucleus_id
                nuclei_synced[nucleus_mask] = nucleus_id
                kept_nuclei.append(nucleus_id)
            else:
                # Cell was deleted - remove this nucleus
                removed_nuclei.append(nucleus_id)

    print(f"Synchronized nuclei to match cells:")
    print(f"  Kept {len(kept_nuclei)} nuclei (cells exist)")
    print(f"  Removed {len(removed_nuclei)} nuclei (cells deleted)")

    return nuclei_synced


def match_nuclei_cells_by_overlap(
    nuclei_labels: np.ndarray,
    cell_labels: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Match independently-segmented nuclei and cell labels by centroid overlap.

    For each nucleus, the cell label at its centroid determines the pairing.
    When multiple nuclei map to the same cell, only the largest nucleus is
    kept. Cells with no nucleus are zeroed out. Both arrays are relabeled
    with sequential matched IDs.

    Parameters
    ----------
    nuclei_labels : np.ndarray
        Nuclei instance segmentation (2D or 3D).
    cell_labels : np.ndarray
        Cell instance segmentation (same spatial shape).

    Returns
    -------
    nuclei_matched : np.ndarray
        Nuclei labels with matched sequential IDs.
    cells_matched : np.ndarray
        Cell labels with matched sequential IDs.
    info : dict
        Keys: n_matched, n_orphan_nuclei, n_empty_cells, n_multi_nuclei_resolved.
    """
    # Reconcile shapes
    if nuclei_labels.shape != cell_labels.shape:
        nuclei_labels = _broadcast_to_3d(nuclei_labels, cell_labels.shape)
        cell_labels = _broadcast_to_3d(cell_labels, nuclei_labels.shape)

    nuc_props = measure.regionprops(nuclei_labels)
    if not nuc_props:
        return (
            np.zeros_like(nuclei_labels),
            np.zeros_like(cell_labels),
            {"n_matched": 0, "n_orphan_nuclei": 0,
             "n_empty_cells": 0, "n_multi_nuclei_resolved": 0},
        )

    # Step 1: map each nucleus to the cell label at its centroid
    nuc_to_cell: Dict[int, int] = {}
    orphans: List[int] = []

    for prop in nuc_props:
        centroid = tuple(int(round(c)) for c in prop.centroid)
        # Clamp to image bounds
        centroid = tuple(
            min(max(c, 0), s - 1)
            for c, s in zip(centroid, cell_labels.shape)
        )
        cid = int(cell_labels[centroid])
        if cid == 0:
            orphans.append(prop.label)
        else:
            nuc_to_cell[prop.label] = cid

    # Step 2: resolve multi-nucleus cells (keep largest nucleus)
    from collections import defaultdict
    cell_to_nucs: Dict[int, List[int]] = defaultdict(list)
    for nid, cid in nuc_to_cell.items():
        cell_to_nucs[cid].append(nid)

    nuc_volumes = {p.label: p.area for p in nuc_props}
    multi_resolved = 0
    final_nuc_to_cell: Dict[int, int] = {}

    for cid, nuc_ids in cell_to_nucs.items():
        if len(nuc_ids) == 1:
            final_nuc_to_cell[nuc_ids[0]] = cid
        else:
            # Keep the largest nucleus, orphan the rest
            nuc_ids_sorted = sorted(nuc_ids, key=lambda n: nuc_volumes.get(n, 0),
                                    reverse=True)
            final_nuc_to_cell[nuc_ids_sorted[0]] = cid
            orphans.extend(nuc_ids_sorted[1:])
            multi_resolved += 1

    # Step 3: zero out cells with no nucleus
    matched_cells = set(final_nuc_to_cell.values())
    all_cell_ids = set(int(x) for x in np.unique(cell_labels) if x != 0)
    empty_cells = all_cell_ids - matched_cells

    # Step 4: relabel both arrays with sequential matched IDs
    nuclei_matched = np.zeros_like(nuclei_labels)
    cells_matched = np.zeros_like(cell_labels)

    for new_id, (nid, cid) in enumerate(
        sorted(final_nuc_to_cell.items()), start=1
    ):
        nuclei_matched[nuclei_labels == nid] = new_id
        cells_matched[cell_labels == cid] = new_id

    n_matched = len(final_nuc_to_cell)
    print(f"Nucleus-cell matching by centroid overlap:")
    print(f"  Matched pairs: {n_matched}")
    if orphans:
        print(f"  Orphan nuclei (no cell at centroid): {len(orphans)}")
    if empty_cells:
        print(f"  Cells without nucleus (zeroed): {len(empty_cells)}")
    if multi_resolved:
        print(f"  Multi-nucleus cells resolved (kept largest): {multi_resolved}")

    info = {
        "n_matched": n_matched,
        "n_orphan_nuclei": len(orphans),
        "n_empty_cells": len(empty_cells),
        "n_multi_nuclei_resolved": multi_resolved,
    }
    return nuclei_matched, cells_matched, info


def split_multi_nuclei_cells(
    cell_masks: np.ndarray,
    nuclei_masks: np.ndarray,
    nuclei_centroids: np.ndarray,
    validation: dict,
    cell_image: np.ndarray,
    method: str = 'watershed',
    compactness: float = 0.0
) -> np.ndarray:
    """
    Re-segment cells that contain multiple nuclei by splitting them.

    Parameters
    ----------
    cell_masks : np.ndarray
        Current cell segmentation masks
    nuclei_masks : np.ndarray
        Nuclei segmentation masks
    nuclei_centroids : np.ndarray
        Nuclei centroid coordinates (N, 3) in [Z, Y, X]
    validation : dict
        Validation results containing multi_nuclei_cells list
    cell_image : np.ndarray
        Original cell channel image for re-segmentation
    method : str
        Segmentation method ('watershed' or 'watershed_gradient')
    compactness : float
        Watershed compactness parameter

    Returns
    -------
    cell_masks_fixed : np.ndarray
        Cell masks with multi-nuclei cells split
    """
    if len(validation['multi_nuclei_cells']) == 0:
        return cell_masks

    from scipy import ndimage

    is_2d = cell_masks.ndim == 2

    # Reconcile shapes (only needed for 3D)
    if not is_2d:
        nuclei_masks = _broadcast_to_3d(nuclei_masks, cell_masks.shape)

    print(f"\nRe-segmenting {len(validation['multi_nuclei_cells'])} cells with multiple nuclei...")

    cell_masks_fixed = cell_masks.copy()
    max_label = cell_masks.max()

    for cell_id in validation['multi_nuclei_cells']:
        # Get this cell's region
        cell_region = cell_masks == cell_id

        # Find which nuclei are in this cell
        nuclei_in_cell = []
        for i, centroid in enumerate(nuclei_centroids):
            ic = tuple(int(round(v)) for v in centroid)
            if all(0 <= v < s for v, s in zip(ic, cell_masks.shape)):
                if cell_region[ic]:
                    nuclei_in_cell.append((i + 1, centroid))

        if len(nuclei_in_cell) < 2:
            continue  # Skip if less than 2 nuclei found

        # Create markers for these nuclei
        markers_local = np.zeros(cell_masks.shape, dtype=np.int32)
        for idx, (nuc_id, centroid) in enumerate(nuclei_in_cell):
            ic = tuple(int(round(v)) for v in centroid)
            markers_local[ic] = idx + 1

        # Dilate markers slightly (dimension-agnostic)
        markers_local = ndimage.maximum_filter(markers_local, size=5)

        # Run watershed only within this cell's region
        if method == 'watershed_gradient':
            gradient = filters.sobel(filters.gaussian(cell_image, sigma=1.0))
            watershed_input = gradient
        else:
            watershed_input = -cell_image

        # Segment within the cell region
        local_labels = segmentation.watershed(
            watershed_input,
            markers=markers_local,
            mask=cell_region,
            compactness=compactness,
            watershed_line=False
        )

        # Clear the old cell
        cell_masks_fixed[cell_region] = 0

        # Add the new split cells with new IDs
        for new_label in range(1, local_labels.max() + 1):
            max_label += 1
            new_cell_mask = (local_labels == new_label) & cell_region
            cell_masks_fixed[new_cell_mask] = max_label

        print(f"  Cell {cell_id}: split into {len(nuclei_in_cell)} cells")

    n_original = cell_masks.max()
    n_final = cell_masks_fixed.max()
    print(f"  Original: {n_original} cells")
    print(f"  After splitting: {n_final} cells")

    return cell_masks_fixed


def segment_cells_cellpose(
    cell_image: np.ndarray,
    model_type: str = 'cpsam',
    diameter: Optional[float] = None,
    flow_threshold: float = 0.4,
    cellprob_threshold: float = 0.0,
    anisotropy: float = 2.6,
    batch_size: int = 8,
    min_size: int = 15,
    use_gpu: bool = True,
    do_3d: bool = True
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Segment cells using Cellpose 4 directly (alternative to watershed).

    Parameters
    ----------
    cell_image : np.ndarray
        3D cell channel image (Z, Y, X)
    model_type : str
        Cellpose model type ('cpsam' for Cellpose-SAM)
    diameter : float, optional
        Cell diameter (None for auto-detection)
    flow_threshold : float
        Flow error threshold
    cellprob_threshold : float
        Cell probability threshold
    anisotropy : float
        Z/XY voxel size ratio
    batch_size : int
        Batch size for processing
    min_size : int
        Minimum object size in pixels
    use_gpu : bool
        Whether to use GPU
    do_3d : bool
        Whether to use 3D segmentation

    Returns
    -------
    masks : np.ndarray
        Cell segmentation masks
    info : dict
        Additional information
    """
    try:
        from cellpose import models
    except ImportError:
        raise ImportError("Cellpose is required. Install with: pip install cellpose")

    print(f"Segmenting cells using Cellpose 4 ({model_type})...")

    model = models.CellposeModel(
        gpu=use_gpu,
        pretrained_model=model_type,
        use_bfloat16=True
    )

    z_axis = 0 if cell_image.ndim == 3 else None
    result = model.eval(
        cell_image,
        z_axis=z_axis,
        diameter=diameter,
        flow_threshold=flow_threshold,
        cellprob_threshold=cellprob_threshold,
        do_3D=do_3d,
        anisotropy=anisotropy,
        batch_size=batch_size,
        min_size=min_size
    )

    if len(result) == 4:
        masks, flows, styles, diams = result
    elif len(result) == 3:
        masks, flows, styles = result
        diams = None
    else:
        raise ValueError(f"Unexpected Cellpose output: {len(result)} values")

    n_cells = masks.max()
    print(f"  Segmentation complete: {n_cells} cells detected")

    info = {
        'flows': flows,
        'styles': styles,
        'diameters': diams,
        'n_cells': n_cells
    }

    return masks, info


def identify_flagged_cells(validation: Dict[str, Any]) -> Tuple[list, Dict[int, str]]:
    """
    Identify and categorize problematic cells from validation results.

    Parameters
    ----------
    validation : dict
        Validation results from validate_nucleus_cell_correspondence

    Returns
    -------
    flagged_cells : list
        List of cell IDs that are flagged
    flagged_reasons : dict
        Dictionary mapping cell ID to reason string
    """
    flagged_cells = []
    flagged_reasons = {}

    if validation['multi_nuclei_cells']:
        for cell_id in validation['multi_nuclei_cells']:
            flagged_cells.append(cell_id)
            flagged_reasons[cell_id] = 'multiple_nuclei'

    if validation['cells_without_nuclei']:
        for cell_id in validation['cells_without_nuclei']:
            if cell_id not in flagged_cells:
                flagged_cells.append(cell_id)
            flagged_reasons[cell_id] = 'no_nucleus'

    if flagged_cells:
        print(f"\nFLAGGED CELLS: {len(flagged_cells)} total")
        for cell_id in sorted(flagged_cells):
            print(f"  Cell {cell_id}: {flagged_reasons[cell_id]}")
    else:
        print(f"\nNo cells flagged - all pass validation")

    return flagged_cells, flagged_reasons


def create_flagged_cells_mask(cell_labels: np.ndarray,
                              flagged_cells: list) -> np.ndarray:
    """
    Create a mask highlighting only flagged cells.

    Parameters
    ----------
    cell_labels : np.ndarray
        Cell segmentation labels
    flagged_cells : list
        List of cell IDs to highlight

    Returns
    -------
    flagged_mask : np.ndarray
        Binary mask showing only flagged cells
    """
    # Vectorized approach - much faster for large volumes
    flagged_mask = np.zeros_like(cell_labels)

    if len(flagged_cells) > 0:
        # Create boolean mask for all flagged cells at once
        flagged_set = set(flagged_cells)
        is_flagged = np.isin(cell_labels, list(flagged_set))
        flagged_mask[is_flagged] = cell_labels[is_flagged]

    return flagged_mask


def identify_flagged_cells_extended(
    labels: np.ndarray,
    validation: Optional[Dict[str, Any]] = None,
    anisotropy: Tuple[float, float, float] = (2.6, 1.0, 1.0),
    min_solidity: float = 0.7,
    size_zscore_threshold: float = 2.5
) -> Tuple[List[int], Dict[int, Dict[str, Any]]]:
    """
    Extended flagging with shape-based detection.

    Combines validation-based flagging (multiple nuclei, no nucleus) with
    shape-based flagging (under-segmented based on low solidity).

    Parameters
    ----------
    labels : np.ndarray
        3D label image (Z, Y, X).
    validation : dict, optional
        Validation results from validate_nucleus_cell_correspondence.
        If provided, includes nucleus-based flags.
    anisotropy : tuple
        Voxel size ratios (Z, Y, X) for solidity computation.
    min_solidity : float
        Objects with solidity below this are flagged as UNDER_SEGMENTED.
    size_zscore_threshold : float
        Objects with size > mean + threshold*std are flagged.

    Returns
    -------
    flagged_cells : list
        List of flagged label IDs.
    flagged_info : dict
        Mapping from label_id to dict with:
        - 'categories': list of FlagCategory
        - 'solidity': float
        - 'volume': int
        - 'adjacent_labels': list of int
    """
    from .boundary_refinement import (
        compute_shape_metrics, compute_adjacency_graph, FlagCategory
    )

    flagged_cells = []
    flagged_info = {}

    # Compute shape metrics for all objects
    print("Computing shape metrics for extended flagging...")
    shape_metrics = compute_shape_metrics(labels, anisotropy)

    # Compute adjacency
    adjacency = compute_adjacency_graph(labels, anisotropy, shape_metrics)

    # Build adjacency lookup
    adjacent_labels = {}
    for (a, b) in adjacency.keys():
        if a not in adjacent_labels:
            adjacent_labels[a] = []
        if b not in adjacent_labels:
            adjacent_labels[b] = []
        adjacent_labels[a].append(b)
        adjacent_labels[b].append(a)

    # Compute size statistics for outlier detection
    volumes = np.array([m.volume for m in shape_metrics.values()])
    if len(volumes) > 0:
        mean_vol = volumes.mean()
        std_vol = volumes.std()
        size_threshold = mean_vol + size_zscore_threshold * std_vol
    else:
        size_threshold = float('inf')

    # Check each object for shape-based flags
    for label_id, metrics in shape_metrics.items():
        categories = []

        # Check solidity
        if metrics.solidity < min_solidity:
            categories.append(FlagCategory.UNDER_SEGMENTED)

        # Check size outliers
        if metrics.volume > size_threshold:
            if FlagCategory.UNDER_SEGMENTED not in categories:
                categories.append(FlagCategory.UNDER_SEGMENTED)

        if categories:
            flagged_cells.append(label_id)
            flagged_info[label_id] = {
                'categories': categories,
                'solidity': metrics.solidity,
                'volume': metrics.volume,
                'centroid': metrics.centroid,
                'adjacent_labels': adjacent_labels.get(label_id, [])
            }

    # Add validation-based flags if provided
    if validation is not None:
        for cell_id in validation.get('multi_nuclei_cells', []):
            if cell_id not in flagged_info:
                flagged_info[cell_id] = {
                    'categories': [],
                    'solidity': shape_metrics[cell_id].solidity if cell_id in shape_metrics else 1.0,
                    'volume': shape_metrics[cell_id].volume if cell_id in shape_metrics else 0,
                    'centroid': shape_metrics[cell_id].centroid if cell_id in shape_metrics else (0, 0, 0),
                    'adjacent_labels': adjacent_labels.get(cell_id, [])
                }
                flagged_cells.append(cell_id)
            flagged_info[cell_id]['categories'].append(FlagCategory.MULTIPLE_NUCLEI)

        for cell_id in validation.get('cells_without_nuclei', []):
            if cell_id not in flagged_info:
                flagged_info[cell_id] = {
                    'categories': [],
                    'solidity': shape_metrics[cell_id].solidity if cell_id in shape_metrics else 1.0,
                    'volume': shape_metrics[cell_id].volume if cell_id in shape_metrics else 0,
                    'centroid': shape_metrics[cell_id].centroid if cell_id in shape_metrics else (0, 0, 0),
                    'adjacent_labels': adjacent_labels.get(cell_id, [])
                }
                flagged_cells.append(cell_id)
            flagged_info[cell_id]['categories'].append(FlagCategory.NO_NUCLEUS)

    # Summary
    n_under = sum(1 for info in flagged_info.values()
                  if FlagCategory.UNDER_SEGMENTED in info['categories'])
    n_multi = sum(1 for info in flagged_info.values()
                  if FlagCategory.MULTIPLE_NUCLEI in info['categories'])
    n_no_nuc = sum(1 for info in flagged_info.values()
                   if FlagCategory.NO_NUCLEUS in info['categories'])

    print(f"\nExtended flagging results:")
    print(f"  Under-segmented (low solidity): {n_under}")
    print(f"  Multiple nuclei: {n_multi}")
    print(f"  No nucleus: {n_no_nuc}")
    print(f"  Total flagged: {len(flagged_cells)}")

    return flagged_cells, flagged_info
