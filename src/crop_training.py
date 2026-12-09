"""Focused crop extraction and correction workflow for boundary training.

Key improvements over naive approach:
1. Small crops (128x128) to minimize label pollution
2. Center on BOUNDARY between cells, not cell centroid
3. User must correct ALL cells in each crop
"""

import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Set
import tifffile
from scipy.ndimage import map_coordinates, gaussian_filter


def elastic_transform(
    image: np.ndarray,
    labels: np.ndarray,
    alpha: float = 30,
    sigma: float = 4
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply elastic deformation to image and labels.

    Simulates biological shape variation by applying smooth random warping.
    The same deformation field is applied to both image and labels to maintain
    correspondence.

    Parameters
    ----------
    image : np.ndarray
        2D grayscale image
    labels : np.ndarray
        2D label image (same shape as image)
    alpha : float
        Deformation intensity. Recommended: 20-40 for light, 50-80 for medium.
        Higher values = more distortion.
    sigma : float
        Smoothness of deformation field. Recommended: 3-5.
        Higher values = smoother/larger-scale warping.

    Returns
    -------
    image_deformed : np.ndarray
        Deformed image (same dtype as input)
    labels_deformed : np.ndarray
        Deformed labels (same dtype as input, nearest-neighbor interpolation)
    """
    shape = image.shape

    # Random displacement fields
    dx = gaussian_filter(np.random.randn(*shape), sigma) * alpha
    dy = gaussian_filter(np.random.randn(*shape), sigma) * alpha

    # Create coordinate grid
    y, x = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing='ij')

    # Apply displacement with boundary clipping
    indices_y = np.clip(y + dy, 0, shape[0] - 1)
    indices_x = np.clip(x + dx, 0, shape[1] - 1)

    # Interpolate image (bilinear)
    image_deformed = map_coordinates(
        image.astype(np.float32),
        [indices_y, indices_x],
        order=1,
        mode='reflect'
    ).astype(image.dtype)

    # Interpolate labels (nearest neighbor to preserve label values)
    labels_deformed = map_coordinates(
        labels,
        [indices_y, indices_x],
        order=0,
        mode='constant',
        cval=0
    ).astype(labels.dtype)

    return image_deformed, labels_deformed


def find_adjacent_cell_pairs(labels: np.ndarray, cell_ids: List[int]) -> List[Tuple[int, int]]:
    """
    Find pairs of adjacent cells from a list of marked cells.

    Parameters
    ----------
    labels : np.ndarray
        3D label image
    cell_ids : list of int
        Cell IDs marked by user

    Returns
    -------
    pairs : list of tuple
        Pairs of (cell_id_1, cell_id_2) that are adjacent
    """
    from scipy import ndimage

    pairs = set()

    for cell_id in cell_ids:
        # Get mask for this cell
        mask = labels == cell_id

        # Dilate to find neighbors
        dilated = ndimage.binary_dilation(mask, iterations=2)

        # Find labels in dilated region
        neighbor_labels = np.unique(labels[dilated])

        # Check which neighbors are in our marked list
        for neighbor in neighbor_labels:
            if neighbor > 0 and neighbor != cell_id and neighbor in cell_ids:
                # Store as sorted tuple to avoid duplicates
                pair = tuple(sorted([cell_id, neighbor]))
                pairs.add(pair)

    return list(pairs)


def get_boundary_center(labels: np.ndarray, cell_id_1: int, cell_id_2: int) -> Tuple[int, int, int]:
    """
    Find the center point of the boundary between two cells.

    Parameters
    ----------
    labels : np.ndarray
        3D label image
    cell_id_1, cell_id_2 : int
        The two adjacent cell IDs

    Returns
    -------
    center : tuple
        (z, y, x) coordinates of boundary center
    """
    from scipy import ndimage

    # Get masks
    mask1 = labels == cell_id_1
    mask2 = labels == cell_id_2

    # Dilate each mask by 1 pixel
    dilated1 = ndimage.binary_dilation(mask1, iterations=1)
    dilated2 = ndimage.binary_dilation(mask2, iterations=1)

    # Boundary region is where dilations overlap (excluding the cells themselves)
    boundary = dilated1 & dilated2 & ~mask1 & ~mask2

    # If no boundary found, use midpoint of centroids
    if not boundary.any():
        from skimage.measure import regionprops
        props = {p.label: p.centroid for p in regionprops(labels)
                 if p.label in [cell_id_1, cell_id_2]}
        if cell_id_1 in props and cell_id_2 in props:
            c1 = np.array(props[cell_id_1])
            c2 = np.array(props[cell_id_2])
            center = ((c1 + c2) / 2).astype(int)
            return tuple(center)
        else:
            # Fallback: use centroid of first cell
            if cell_id_1 in props:
                return tuple(int(c) for c in props[cell_id_1])
            return (labels.shape[0] // 2, labels.shape[1] // 2, labels.shape[2] // 2)

    # Find centroid of boundary region
    coords = np.array(np.where(boundary))
    center = coords.mean(axis=1).astype(int)

    return tuple(center)


def extract_boundary_crops(
    image: np.ndarray,
    labels: np.ndarray,
    cell_ids: List[int],
    crop_size: int = 128,
    z_margin: int = 5,
    output_dir: Optional[Path] = None,
    prefix: str = "boundary"
) -> List[Dict]:
    """
    Extract small crops centered on boundaries between marked cells.

    This is the recommended approach for focused boundary training:
    - Small crops (128x128) contain fewer cells = less label pollution
    - Centering on boundary ensures the problem area is never at crop edge
    - User must verify ALL cells in each small crop

    Parameters
    ----------
    image : np.ndarray
        3D image (Z, Y, X)
    labels : np.ndarray
        3D label image (Z, Y, X)
    cell_ids : list of int
        Label IDs of problem cells (cells with boundary errors)
    crop_size : int
        XY size of crop (default 128, recommended minimum for Cellpose)
    z_margin : int
        Number of z-slices above/below boundary center (default 5, gives 11 slices)
    output_dir : Path, optional
        Directory to save crops
    prefix : str
        Prefix for saved files

    Returns
    -------
    crops : list of dict
        Each dict contains crop info including the two cells involved
    """
    crops = []
    half = crop_size // 2
    z_max, y_max, x_max = image.shape

    # Clear old crops with same prefix (avoid mixing with previous extractions)
    if output_dir:
        output_dir = Path(output_dir)
        for old_file in output_dir.glob(f"{prefix}_*"):
            old_file.unlink()

    # Find pairs of adjacent cells from marked list
    pairs = find_adjacent_cell_pairs(labels, cell_ids)

    if not pairs:
        print("  No adjacent cell pairs found among marked cells.")
        print("  Tip: Mark cells that share a problematic boundary.")
        # Fall back to cell-centered crops
        return extract_crops_around_cells(image, labels, cell_ids, crop_size, output_dir, prefix)

    print(f"  Found {len(pairs)} boundary pairs to extract")

    processed_regions = []  # Track to avoid overlapping crops

    for cell_id_1, cell_id_2 in pairs:
        # Get boundary center
        cz, cy, cx = get_boundary_center(labels, cell_id_1, cell_id_2)

        # Check if this region overlaps with already processed
        skip = False
        for prev_y, prev_x in processed_regions:
            if abs(cy - prev_y) < crop_size // 2 and abs(cx - prev_x) < crop_size // 2:
                skip = True
                break
        if skip:
            continue

        processed_regions.append((cy, cx))

        # Calculate crop bounds with boundary checking
        y0 = max(0, cy - half)
        y1 = min(y_max, cy + half)
        x0 = max(0, cx - half)
        x1 = min(x_max, cx + half)

        # Adjust if crop is smaller than requested (near edges)
        if y1 - y0 < crop_size and y0 == 0:
            y1 = min(y_max, crop_size)
        if y1 - y0 < crop_size and y1 == y_max:
            y0 = max(0, y_max - crop_size)
        if x1 - x0 < crop_size and x0 == 0:
            x1 = min(x_max, crop_size)
        if x1 - x0 < crop_size and x1 == x_max:
            x0 = max(0, x_max - crop_size)

        # Extract Z-focused crop around boundary center
        z0 = max(0, cz - z_margin)
        z1 = min(z_max, cz + z_margin + 1)

        crop_img = image[z0:z1, y0:y1, x0:x1].copy()
        crop_lbl = labels[z0:z1, y0:y1, x0:x1].copy()

        # Count cells in this crop
        cells_in_crop = len(np.unique(crop_lbl)) - 1  # -1 for background

        crop_info = {
            'cell_pair': (cell_id_1, cell_id_2),
            'image': crop_img,
            'labels': crop_lbl,
            'center': (cz, cy, cx),
            'bounds': (y0, y1, x0, x1),
            'shape': crop_img.shape,
            'n_cells': cells_in_crop
        }

        # Save if output_dir specified
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            crop_name = f"{prefix}_{cell_id_1}_{cell_id_2}"
            img_path = output_dir / f"{crop_name}_img.tif"
            lbl_path = output_dir / f"{crop_name}_labels.tif"

            tifffile.imwrite(img_path, crop_img)
            tifffile.imwrite(lbl_path, crop_lbl.astype(np.uint16))

            crop_info['img_path'] = img_path
            crop_info['lbl_path'] = lbl_path

            print(f"  Crop {cell_id_1}<->{cell_id_2}: {crop_img.shape}, {cells_in_crop} cells, y={y0}:{y1}, x={x0}:{x1}")

        crops.append(crop_info)

    return crops


def extract_crops_around_cells(
    image: np.ndarray,
    labels: np.ndarray,
    cell_ids: List[int],
    crop_size: int = 128,
    output_dir: Optional[Path] = None,
    prefix: str = "cell"
) -> List[Dict]:
    """
    Extract crops centered on cell centroids (fallback method).

    Note: extract_boundary_crops() is preferred for boundary training.
    This function centers on cell centroids, which may place the
    problematic boundary at the edge of the crop.

    Parameters
    ----------
    image : np.ndarray
        3D image (Z, Y, X)
    labels : np.ndarray
        3D label image (Z, Y, X)
    cell_ids : list of int
        Label IDs of cells to extract
    crop_size : int
        XY size of crop (default 128)
    output_dir : Path, optional
        Directory to save crops
    prefix : str
        Prefix for saved files

    Returns
    -------
    crops : list of dict
    """
    from skimage.measure import regionprops

    crops = []
    half = crop_size // 2

    props = {p.label: p for p in regionprops(labels)}
    z_max, y_max, x_max = image.shape

    for cell_id in cell_ids:
        if cell_id not in props:
            print(f"  Warning: Cell {cell_id} not found in labels")
            continue

        prop = props[cell_id]
        cz, cy, cx = [int(c) for c in prop.centroid]

        # Calculate crop bounds
        y0 = max(0, cy - half)
        y1 = min(y_max, cy + half)
        x0 = max(0, cx - half)
        x1 = min(x_max, cx + half)

        # Adjust for edge cases
        if y1 - y0 < crop_size and y0 == 0:
            y1 = min(y_max, crop_size)
        if y1 - y0 < crop_size and y1 == y_max:
            y0 = max(0, y_max - crop_size)
        if x1 - x0 < crop_size and x0 == 0:
            x1 = min(x_max, crop_size)
        if x1 - x0 < crop_size and x1 == x_max:
            x0 = max(0, x_max - crop_size)

        crop_img = image[:, y0:y1, x0:x1].copy()
        crop_lbl = labels[:, y0:y1, x0:x1].copy()

        cells_in_crop = len(np.unique(crop_lbl)) - 1

        crop_info = {
            'cell_id': cell_id,
            'image': crop_img,
            'labels': crop_lbl,
            'center': (cz, cy, cx),
            'bounds': (y0, y1, x0, x1),
            'shape': crop_img.shape,
            'n_cells': cells_in_crop
        }

        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            img_path = output_dir / f"{prefix}_cell{cell_id}_img.tif"
            lbl_path = output_dir / f"{prefix}_cell{cell_id}_labels.tif"

            tifffile.imwrite(img_path, crop_img)
            tifffile.imwrite(lbl_path, crop_lbl.astype(np.uint16))

            crop_info['img_path'] = img_path
            crop_info['lbl_path'] = lbl_path

            print(f"  Crop cell {cell_id}: {crop_img.shape}, {cells_in_crop} cells")

        crops.append(crop_info)

    return crops


def get_selected_labels_from_points(points: np.ndarray, labels: np.ndarray) -> List[int]:
    """
    Get label IDs at point locations.

    Parameters
    ----------
    points : np.ndarray
        Point coordinates (N, 3) as (Z, Y, X)
    labels : np.ndarray
        3D label image

    Returns
    -------
    cell_ids : list of int
        Unique non-zero label IDs at point locations
    """
    cell_ids = set()

    for point in points:
        z, y, x = [int(c) for c in point]

        if 0 <= z < labels.shape[0] and 0 <= y < labels.shape[1] and 0 <= x < labels.shape[2]:
            label = labels[z, y, x]
            if label > 0:
                cell_ids.add(int(label))

    return sorted(cell_ids)


class CropCycler:
    """
    Widget helper for cycling through crops in napari.

    IMPORTANT: You must correct ALL cells in each crop, not just the
    marked ones. Any uncorrected errors will pollute the training data.
    """

    def __init__(self, crops_dir: Path, viewer=None):
        """
        Initialize crop cycler.

        Parameters
        ----------
        crops_dir : Path
            Directory containing crop files (*_img.tif, *_labels.tif)
        viewer : napari.Viewer, optional
            Napari viewer instance
        """
        self.crops_dir = Path(crops_dir)
        self.viewer = viewer
        self.current_index = 0

        self.crop_files = self._find_crops()
        self.corrected_dir = self.crops_dir / "corrected"
        self.corrected_dir.mkdir(exist_ok=True)

        print(f"CropCycler initialized: {len(self.crop_files)} crops found")
        print("=" * 50)
        print("IMPORTANT: Correct ALL cells in each crop!")
        print("Any uncorrected errors will pollute training.")
        print("=" * 50)

    def _find_crops(self) -> List[Tuple[Path, Path]]:
        """Find matching image/label pairs."""
        img_files = sorted(self.crops_dir.glob("*_img.tif"))
        pairs = []

        for img_path in img_files:
            lbl_path = self.crops_dir / img_path.name.replace("_img.tif", "_labels.tif")
            if lbl_path.exists():
                pairs.append((img_path, lbl_path))

        return pairs

    def load_current(self, scale: tuple = (1, 1, 1)) -> bool:
        """Load current crop into napari."""
        if not self.viewer:
            print("No viewer attached")
            return False

        if self.current_index >= len(self.crop_files):
            print("All crops processed!")
            return False

        img_path, lbl_path = self.crop_files[self.current_index]

        # Clear old layers
        layers_to_remove = [l for l in self.viewer.layers
                          if l.name in ['Crop Image', 'Crop Labels']]
        for layer in layers_to_remove:
            self.viewer.layers.remove(layer)

        # Load new crop
        img = tifffile.imread(img_path)
        lbl = tifffile.imread(lbl_path)

        n_cells = len(np.unique(lbl)) - 1

        self.viewer.add_image(img, name='Crop Image', colormap='magenta', scale=scale)
        self.viewer.add_labels(lbl, name='Crop Labels', scale=scale)

        # Reset view to show full crop
        self.viewer.reset_view()

        print(f"\n{'=' * 50}")
        print(f"Crop {self.current_index + 1}/{len(self.crop_files)}: {img_path.stem}")
        print(f"  Shape: {img.shape}")
        print(f"  Cells: {n_cells} (correct ALL of them!)")
        print(f"{'=' * 50}")
        print("Fix ALL boundaries, then: cycler.save_and_next()")

        return True

    def save_and_next(self, scale: tuple = (1, 1, 1)) -> bool:
        """Save current corrections and load next crop."""
        if not self.viewer:
            return False

        try:
            lbl_layer = self.viewer.layers['Crop Labels']
            corrected = lbl_layer.data
        except KeyError:
            print("No 'Crop Labels' layer found")
            return False

        # Save corrected labels
        img_path, lbl_path = self.crop_files[self.current_index]
        corrected_path = self.corrected_dir / lbl_path.name.replace("_labels.tif", "_corrected.tif")

        tifffile.imwrite(corrected_path, corrected.astype(np.uint16))
        print(f"  Saved: {corrected_path.name}")

        # Copy image to corrected folder
        img_corrected_path = self.corrected_dir / img_path.name
        if not img_corrected_path.exists():
            import shutil
            shutil.copy(img_path, img_corrected_path)

        self.current_index += 1

        if self.current_index < len(self.crop_files):
            return self.load_current(scale)
        else:
            print("\n" + "=" * 50)
            print("All crops corrected!")
            print(f"Corrected files in: {self.corrected_dir}")
            print("Run training cell to fine-tune.")
            print("=" * 50)
            return False

    def skip(self, scale: tuple = (1, 1, 1)) -> bool:
        """Skip current crop without saving."""
        print("  Skipped (no corrections saved)")
        self.current_index += 1
        if self.current_index < len(self.crop_files):
            return self.load_current(scale)
        return False

    def status(self):
        """Print current status."""
        n_corrected = len(list(self.corrected_dir.glob('*_corrected.tif')))
        print(f"Progress: {self.current_index}/{len(self.crop_files)} crops")
        print(f"Corrected: {n_corrected}")
        print(f"Remaining: {len(self.crop_files) - self.current_index}")


def prepare_focused_training_data(
    corrected_dir: Path,
    output_dir: Path,
    min_masks_per_slice: int = 2,
    anisotropy: float = 1.0,
    z_spacing: int = 3,
    include_orthogonal: bool = True
) -> Tuple[Path, int]:
    """
    Prepare training data from corrected crops following Cellpose recommendations.

    Cellpose recommends well-spaced slices with orthogonal views (YZ, XZ) for
    training diversity. Adjacent slices are highly correlated and provide
    minimal additional training signal.

    Parameters
    ----------
    corrected_dir : Path
        Directory with corrected crops (*_img.tif, *_corrected.tif pairs)
    output_dir : Path
        Output directory for training slices
    min_masks_per_slice : int
        Minimum masks per slice to include (default 2 for small crops)
    anisotropy : float
        Z anisotropy ratio. Orthogonal views disabled if > 1.5 (cells stretched)
    z_spacing : int
        Spacing between selected z-slices (default 4). Center slice always included.
    include_orthogonal : bool
        Include YZ and XZ slices for training diversity (default True)

    Returns
    -------
    output_dir : Path
    n_slices : int
        Number of training slices created
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Clear any existing training data
    for f in output_dir.glob("*.tif"):
        f.unlink()

    corrected_files = sorted(Path(corrected_dir).glob("*_corrected.tif"))

    if not corrected_files:
        print("No corrected crops found!")
        return output_dir, 0

    # Disable orthogonal for highly anisotropic data
    if anisotropy > 1.5:
        include_orthogonal = False
        print(f"  Anisotropy {anisotropy:.1f}x - skipping orthogonal views")

    n_xy = 0
    n_ortho = 0

    for corr_path in corrected_files:
        # Find matching image
        img_name = corr_path.name.replace("_corrected.tif", "_img.tif")
        img_path = corrected_dir / img_name

        if not img_path.exists():
            print(f"  Warning: No image for {corr_path.name}")
            continue

        img = tifffile.imread(img_path)
        labels = tifffile.imread(corr_path)

        crop_name = corr_path.stem.replace("_corrected", "")
        nz, ny, nx = img.shape

        # Select well-spaced z-slices, always including center
        center_z = nz // 2
        selected_z = {center_z}  # Always include center (where boundary is)

        # Add slices above and below with spacing
        for offset in range(z_spacing, nz, z_spacing):
            if center_z - offset >= 0:
                selected_z.add(center_z - offset)
            if center_z + offset < nz:
                selected_z.add(center_z + offset)

        selected_z = sorted(selected_z)

        # Extract XY slices (well-spaced)
        for z in selected_z:
            n_xy += _save_training_slice(
                img[z], labels[z],
                f"{crop_name}_xy_z{z:03d}",
                output_dir, min_masks_per_slice
            )

        # Extract orthogonal views for diversity
        if include_orthogonal:
            # YZ slices (through X center and offsets)
            center_x = nx // 2
            for x_offset in [0, nx // 4, -nx // 4]:
                x = center_x + x_offset
                if 0 <= x < nx:
                    n_ortho += _save_training_slice(
                        img[:, :, x], labels[:, :, x],
                        f"{crop_name}_yz_x{x:03d}",
                        output_dir, min_masks_per_slice
                    )

            # XZ slices (through Y center and offsets)
            center_y = ny // 2
            for y_offset in [0, ny // 4, -ny // 4]:
                y = center_y + y_offset
                if 0 <= y < ny:
                    n_ortho += _save_training_slice(
                        img[:, y, :], labels[:, y, :],
                        f"{crop_name}_xz_y{y:03d}",
                        output_dir, min_masks_per_slice
                    )

    n_total = n_xy + n_ortho
    print(f"Prepared {n_total} training slices from {len(corrected_files)} crops")
    print(f"  XY slices: {n_xy} (spaced by {z_spacing})")
    if include_orthogonal:
        print(f"  Orthogonal (YZ+XZ): {n_ortho}")

    return output_dir, n_total


def _save_training_slice(
    img_slice: np.ndarray,
    label_slice: np.ndarray,
    slice_name: str,
    output_dir: Path,
    min_masks: int,
    min_label_pixels: int = 16,
) -> int:
    """Save a single training slice if it has enough valid masks.

    Filters out labels with too few pixels (causes Cellpose flow errors).
    Slices are saved at their native size; Cellpose crops/resizes each to the
    cpsam tile size (256 px) with augmentation during training.
    Returns 1 if saved, 0 otherwise.
    """
    # Get unique labels (excluding background)
    unique_labels = np.unique(label_slice)
    unique_labels = unique_labels[unique_labels > 0]

    # Filter labels that are too small (Cellpose flow computation fails on tiny labels)
    valid_labels = []
    for label_id in unique_labels:
        n_pixels = np.sum(label_slice == label_id)
        if n_pixels >= min_label_pixels:
            valid_labels.append(label_id)

    # Check minimum mask count after filtering
    if len(valid_labels) < min_masks:
        return 0

    # Create clean mask with only valid labels, relabeled sequentially
    relabeled = np.zeros_like(label_slice)
    for new_id, old_id in enumerate(valid_labels, start=1):
        relabeled[label_slice == old_id] = new_id

    # Raw intensities, one format: float32 whatever the source dtype, so the
    # training set is uniform (Cellpose normalizes each image itself)
    tifffile.imwrite(output_dir / f"{slice_name}.tif",
                     np.asarray(img_slice, dtype=np.float32))
    tifffile.imwrite(output_dir / f"{slice_name}_masks.tif", relabeled.astype(np.uint16))

    return 1


EXCLUDED_CROPS_FILE = 'excluded_crops.json'
MIN_LABEL_PIXELS = 16      # smaller labels break Cellpose flow computation


def load_excluded_crops(repair_crops_dir: Path) -> Dict[str, str]:
    """Crops kept out of training: ``{crop name: reason}`` (persisted next to
    the crops, so the choice survives a kernel restart)."""
    import json

    path = Path(repair_crops_dir) / EXCLUDED_CROPS_FILE
    try:
        return dict(json.loads(path.read_text()))
    except (OSError, ValueError):
        return {}


def save_excluded_crops(repair_crops_dir: Path, excluded: Dict[str, str]) -> None:
    import json

    path = Path(repair_crops_dir) / EXCLUDED_CROPS_FILE
    path.write_text(json.dumps(dict(sorted(excluded.items())), indent=2))


def valid_mask_counts(masks: np.ndarray,
                      min_label_pixels: int = MIN_LABEL_PIXELS) -> np.ndarray:
    """Per Z plane, the number of labels large enough to train on."""
    counts = np.zeros(masks.shape[0], int)
    for z in range(masks.shape[0]):
        sizes = np.bincount(masks[z].ravel())[1:]
        counts[z] = int((sizes >= min_label_pixels).sum())
    return counts


def plan_crop_slices(valid_counts: np.ndarray, z_spacing: int,
                     min_masks: int, augment: bool = False) -> List[str]:
    """What slice preparation does with each Z plane of a crop.

    Planes are taken centre-out every *z_spacing*; a taken plane is used
    when it holds at least *min_masks* trainable labels.  With *augment*,
    the planes in between -- too similar to their neighbours to train on
    as they are -- are used elastically deformed instead, under the same
    *min_masks* rule.

    Returns
    -------
    list of str
        Per plane: ``'use'``, ``'elastic'`` (between the taken planes, used
        deformed), ``'few masks'`` (taken, too few labels) or ``'spacing'``
        (between the taken planes, not used).
    """
    nz = len(valid_counts)
    centre = nz // 2
    taken = {centre}
    for offset in range(z_spacing, nz, z_spacing):
        taken.update(z for z in (centre - offset, centre + offset) if 0 <= z < nz)
    enough = [count >= min_masks for count in valid_counts]
    return [('use' if enough[z] else 'few masks') if z in taken
            else ('elastic' if augment and enough[z] else 'spacing')
            for z in range(nz)]


SLICE_STATUS_COLORS = {'use': '#2ca02c', 'elastic': '#1f77b4',
                       'few masks': '#d62728', 'spacing': '#999999'}


def show_crop_slices(img: np.ndarray, masks: np.ndarray, plan: List[str],
                     title: str = '', max_cols: int = 6,
                     lowhigh: Optional[Tuple[float, float]] = None):
    """Every Z plane of a crop as Cellpose will see it with the mask outlines,
    framed by what slice preparation does with it (green = used, blue = used
    elastically deformed, red = too few masks, grey = skipped by the Z spacing).

    *lowhigh* is the crop's per-source range (shown clipped to 0..1); without
    it each plane gets Cellpose's per-slice [1, 99] percentile normalization.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries

    nz = img.shape[0]
    cols = min(nz, max_cols)
    rows = -(-nz // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.1 * cols, 2.3 * rows + 0.4),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis('off')
    for z in range(nz):
        ax = axes.ravel()[z]
        sl = img[z].astype(np.float32)
        lo, hi = lowhigh if lowhigh is not None else np.percentile(sl, [1, 99])
        norm = np.clip((sl - lo) / max(hi - lo, 1e-6), 0, 1)
        rgb = np.repeat(norm[..., None], 3, axis=2)
        edge = find_boundaries(masks[z], mode='inner')
        rgb[edge] = (1.0, 0.8, 0.0)
        ax.imshow(rgb, interpolation='nearest')
        color = SLICE_STATUS_COLORS[plan[z]]
        n = len(np.unique(masks[z])) - 1
        ax.set_title(f'z{z:02d}  {plan[z]}  ({n})', fontsize=8, color=color)
        ax.axis('on')
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(color)
            spine.set_linewidth(3 if plan[z] in ('use', 'elastic') else 1)
    n_use, n_elastic = plan.count('use'), plan.count('elastic')
    used = f'{n_use} of {nz} planes used' + (f' + {n_elastic} elastic' if n_elastic else '')
    fig.suptitle(f'{title}   {used}  (number = masks in plane)', fontsize=10)
    fig.tight_layout()
    return fig


def crop_source(name: str, meta_source: Optional[str], dtype) -> str:
    """Label of the source a repair crop came from, e.g. ``'vol.ims (uint8)'``.

    The ``source`` of the crop's ``_meta.json`` sidecar, else its commit date
    (the best proxy for older crops), followed by the dtype -- unless the
    sidecar already names it, as the repair widget's does.
    """
    base = meta_source or name.split('_')[1]
    if dtype is None:
        return base
    suffix = f"({np.dtype(dtype)})"
    return base if base.endswith(suffix) else f"{base} {suffix}"


def survey_repair_crops(repair_crops_dir: Path) -> List[Dict]:
    """Intensity profile of every repair crop, grouped by the source it came from.

    The source is the ``source`` entry of the crop's ``_meta.json`` sidecar
    (written by the repair widget since it records provenance); older crops
    without one are grouped by commit date and dtype, the best available proxy.

    Returns
    -------
    list of dict
        Per crop: ``name``, ``source``, ``dtype``, ``background`` / ``nuclei``
        (median intensity outside / inside the masks) and ``mask_on_signal``
        (fraction of mask voxels brighter than the crop's 60th percentile --
        low values mean the masks sit on dark voxels), ``valid_per_z``
        (trainable labels per Z plane, see :func:`valid_mask_counts`) and
        ``volume_lowhigh`` (the tissue range of the crop's source volume, when
        the repair widget recorded it; else ``None``).
    """
    import json

    rows = []
    for img_path in sorted(Path(repair_crops_dir).glob('*_img.tif')):
        mask_path = img_path.with_name(img_path.name.replace('_img.tif', '_masks.tif'))
        if not mask_path.exists():
            continue
        img = tifffile.imread(img_path)
        masks = tifffile.imread(mask_path)
        if img.shape != masks.shape or not masks.any():
            continue
        name = img_path.stem.replace('_img', '')
        meta_path = img_path.with_name(f"{name}_meta.json")
        meta = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text())
            except (OSError, ValueError):
                meta = {}
        volume_lowhigh = meta.get('volume_lowhigh')
        source = crop_source(name, meta.get('source'), img.dtype)
        vals = img.astype(np.float32)
        inside = masks > 0
        rows.append({
            'name': name, 'source': source, 'dtype': str(img.dtype),
            'background': float(np.median(vals[~inside])) if (~inside).any() else 0.0,
            'nuclei': float(np.median(vals[inside])),
            'mask_on_signal': float((vals[inside] > np.percentile(vals, 60)).mean()),
            'valid_per_z': valid_mask_counts(masks),
            'volume_lowhigh': (tuple(float(v) for v in volume_lowhigh)
                               if volume_lowhigh else None),
        })
    return rows


def crop_norm_ranges(rows: List[Dict], repair_crops_dir: Path) -> Dict[str, Dict]:
    """Normalization range of every crop: the tissue range of its source.

    Inference normalizes a volume by its tissue range
    (:func:`normalization.tissue_range`: 1st-99th percentile of the voxels
    above the tissue threshold).  A crop is normalized with the range of the
    volume it came from, so a nucleus looks the same in training as in the
    volume being segmented:

    - ``'volume'``: the range recorded by the repair widget when the crop was
      committed -- exact.
    - ``'pooled crops'``: crops without a record are pooled per source (commit
      date and dtype) and the tissue range is estimated from them, with the
      inference threshold (:func:`normalization.tissue_cutoff`: fixed for
      integer data, relative to the bright end for float data).  An estimate:
      crops are denser in nuclei than a whole volume, so the upper end tends
      to be higher (1.5-2x on the sources where both are known).

    Returns
    -------
    dict
        ``{crop name: {'lowhigh': (low, high), 'how': str, 'source': str}}``
    """
    from normalization import TISSUE_PERCENTILES, tissue_cutoff

    out: Dict[str, Dict] = {}
    pending: Dict[str, List[Dict]] = {}
    for r in rows:
        if r.get('volume_lowhigh'):
            out[r['name']] = {'lowhigh': r['volume_lowhigh'], 'how': 'volume',
                              'source': r['source']}
        else:
            pending.setdefault(r['source'], []).append(r)
    for source, group in pending.items():
        imgs = [tifffile.imread(Path(repair_crops_dir) / f"{r['name']}_img.tif")
                for r in group]
        threshold = tissue_cutoff(np.concatenate([img.ravel() for img in imgs]))
        fg = []
        for img in imgs:
            vals = img[img > threshold].astype(np.float32)
            fg.append(vals[:: max(1, vals.size // 200_000)])
        fg = np.concatenate(fg) if fg else np.empty(0, np.float32)
        low, high = ((float(v) for v in np.percentile(fg, TISSUE_PERCENTILES))
                     if fg.size else (0.0, 1.0))
        if high <= low:
            high = low + 1.0
        for r in group:
            out[r['name']] = {'lowhigh': (low, high), 'how': 'pooled crops',
                              'source': source}
    return out


def report_norm_ranges(ranges: Dict[str, Dict]) -> None:
    """Print one line per source: its range and where it comes from."""
    by_source: Dict[str, List[Dict]] = {}
    for info in ranges.values():
        by_source.setdefault(info['source'], []).append(info)
    print("  Per-source normalization (tissue range -> 0..1):")
    for source, infos in sorted(by_source.items()):
        hows = sorted({i['how'] for i in infos})
        lows = [i['lowhigh'][0] for i in infos]
        highs = [i['lowhigh'][1] for i in infos]
        rng = (f"[{lows[0]:.3g}, {highs[0]:.3g}]" if len(set(zip(lows, highs))) == 1
               else f"[{min(lows):.3g}..{max(lows):.3g}, {min(highs):.3g}..{max(highs):.3g}]")
        print(f"    {source:<32s} {len(infos):4d} crops   {rng:<24s} from {', '.join(hows)}")


def normalize_to_range(img: np.ndarray, lowhigh: Tuple[float, float]) -> np.ndarray:
    """``(img - low) / (high - low)`` as float32 (not clipped, like Cellpose)."""
    low, high = lowhigh
    return ((np.asarray(img, np.float32) - low) / max(high - low, 1e-6)).astype(np.float32)


def report_crop_survey(rows: List[Dict], scale_ratio_warn: float = 3.0) -> bool:
    """Print the per-source intensity table; returns True when the sources are
    on different intensity scales (a fixed global normalization range would
    then show some crops dim or black and others saturated)."""
    if not rows:
        return False
    groups: Dict[str, List[Dict]] = {}
    for r in rows:
        groups.setdefault(r['source'], []).append(r)
    print("  Crop sources (median intensity):")
    levels = []
    for source, rs in sorted(groups.items()):
        bg = float(np.median([r['background'] for r in rs]))
        nuc = float(np.median([r['nuclei'] for r in rs]))
        levels.append(nuc)
        print(f"    {source:<32s} {len(rs):4d} crops   background {bg:8.2f}   nuclei {nuc:8.2f}")
    positive = [v for v in levels if v > 0]
    mixed = len(positive) > 1 and max(positive) / min(positive) > scale_ratio_warn
    if mixed:
        print(f"  NOTE: nuclei brightness differs {max(positive) / min(positive):.0f}x between "
              "sources -- use per-source (or per-slice) normalization, not one fixed range")
    for r in rows:
        if r['mask_on_signal'] < 0.5:
            print(f"  CHECK {r['name']}: only {r['mask_on_signal']:.0%} of its mask voxels "
                  "are above background -- masks may be offset or too large")
    return mixed


def prepare_repair_crops_for_training(
    repair_crops_dir: Path,
    output_dir: Path,
    min_masks_per_slice: int = 2,
    min_z_spacing: int = 2,
    test_fraction: float = 0.2,
    anisotropy: float = 2.6,
    elastic_augment: bool = False,
    elastic_alpha: float = 30,
    elastic_sigma: float = 4,
    exclude: Optional[Set[str]] = None,
    per_source_norm: bool = False,
) -> Tuple[Path, Path, int, int]:
    """
    Prepare training data from repair widget crops with train/test split.

    The repair widget saves 3D crops with corrected labels. This function
    extracts well-spaced 2D slices in Cellpose-compatible format.

    IMPORTANT: Split is done at CROP level (not slice level) to prevent data
    leakage, and crops showing the same tissue -- the same nucleus or a shared
    field of view -- are kept together.  The split persists in
    ``crop_split.json`` (:mod:`crop_split`): a crop keeps its side from run to
    run, so test scores of different runs are comparable.

    Strategy:
    - Keep saved sides; hold out new crop groups per source up to test_fraction
    - From each crop, extract well-spaced Z slices (center + spaced)
    - With elastic augmentation, add the training crops' planes in between,
      each elastically deformed (:func:`plan_crop_slices`)
    - Save raw intensities (Cellpose normalizes internally)

    Parameters
    ----------
    repair_crops_dir : Path
        Directory containing repair crops (*_img.tif and *_masks.tif pairs)
    output_dir : Path
        Base output directory (creates train/ and test/ subdirs)
    min_masks_per_slice : int
        Minimum masks per slice to include (default 2)
    min_z_spacing : int
        Minimum spacing between Z slices (default 2)
    test_fraction : float
        Target held-out share of each source's crops (default 0.2), applied
        to crops without a saved side; saved sides do not change.
    anisotropy : float
        Z/XY anisotropy ratio (default 2.6)
    elastic_augment : bool
        Add the planes the Z spacing skips, elastically deformed, to the
        training slices (default False).  The well-spaced planes stay as
        they are, test crops are not augmented, and a Z spacing of 1 skips
        no plane, so adds nothing.
    elastic_alpha : float
        Elastic deformation intensity (default 30, range 20-50 recommended)
    elastic_sigma : float
        Elastic deformation smoothness (default 4, range 3-5 recommended)
    exclude : set of str, optional
        Crop names to leave out; ``None`` reads the persisted exclusion list
        (:func:`load_excluded_crops`).
    per_source_norm : bool
        Write every slice normalized with its source's tissue range
        (:func:`crop_norm_ranges`) instead of raw; train with Cellpose's own
        normalization off.

    Returns
    -------
    train_dir : Path
        Directory with training data
    test_dir : Path
        Directory with test data
    n_train : int
        Number of training slices
    n_test : int
        Number of test slices
    """
    repair_crops_dir = Path(repair_crops_dir)
    output_dir = Path(output_dir)

    train_dir = output_dir / 'train'
    test_dir = output_dir / 'test'
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    # Clear any existing training data to avoid mixing old/new
    for f in train_dir.glob("*.tif"):
        f.unlink()
    for f in test_dir.glob("*.tif"):
        f.unlink()

    # Find repair crop pairs, minus the ones excluded as bad data
    img_files = sorted(repair_crops_dir.glob('*_img.tif'))
    if exclude is None:
        exclude = set(load_excluded_crops(repair_crops_dir))
    n_all = len(img_files)
    img_files = [f for f in img_files if f.stem.replace('_img', '') not in exclude]
    if len(img_files) < n_all:
        print(f"Excluded {n_all - len(img_files)} crops marked as bad data")

    if not img_files:
        print(f"No repair crops found in {repair_crops_dir}")
        return train_dir, test_dir, 0, 0

    print(f"Preparing training data from {len(img_files)} repair crops...")
    survey = [r for r in survey_repair_crops(repair_crops_dir)
              if r['name'] not in exclude]
    report_crop_survey(survey)
    norm_ranges = crop_norm_ranges(survey, repair_crops_dir) if per_source_norm else {}
    if per_source_norm:
        report_norm_ranges(norm_ranges)

    # Split at crop level, persisted and grouped: crops showing the same tissue
    # stay on one side, and a crop keeps its side from run to run (crop_split.py)
    from crop_split import SPLIT_FILE, assign_crop_split
    split, split_notes = assign_crop_split(
        [r['name'] for r in survey], {r['name']: r['source'] for r in survey},
        repair_crops_dir, test_fraction)
    test_crop_files = [f for f in img_files
                       if split.get(f.stem.replace('_img', '')) == 'test']
    train_crop_files = [f for f in img_files if f not in test_crop_files]

    print(f"  Crop-level split ({SPLIT_FILE}): {len(train_crop_files)} train / "
          f"{len(test_crop_files)} test crops")
    for note in split_notes:
        print(f"    {note}")
    print(f"  Train crops: {[f.stem.replace('_img', '') for f in train_crop_files]}")
    print(f"  Test crops:  {[f.stem.replace('_img', '') for f in test_crop_files]}")

    def extract_slices_from_crop(img_path: Path, output_dir: Path,
                                  augment: bool = False) -> Tuple[int, int]:
        """Extract valid Z-slices from a single crop. Returns (n_saved, n_augmented)."""
        mask_path = repair_crops_dir / img_path.name.replace('_img.tif', '_masks.tif')
        if not mask_path.exists():
            print(f"  Warning: No mask for {img_path.name}")
            return 0, 0

        img = tifffile.imread(img_path)
        masks = tifffile.imread(mask_path)

        if img.shape != masks.shape:
            print(f"  Warning: Shape mismatch for {img_path.name}")
            return 0, 0

        crop_name = img_path.stem.replace('_img', '')
        if per_source_norm:
            if crop_name not in norm_ranges:
                return 0, 0              # no usable masks: not in the survey
            img = normalize_to_range(img, norm_ranges[crop_name]['lowhigh'])

        # Well-spaced planes, centre-out, as they are; with augment, the planes
        # in between elastically deformed (the same plan the slice preview shows)
        plan = plan_crop_slices(valid_mask_counts(masks), min_z_spacing,
                                min_masks_per_slice, augment=augment)

        n_saved = 0
        n_aug = 0

        for z, status in enumerate(plan):
            slice_name = f"{crop_name}_z{z:02d}"
            if status == 'use':
                n_saved += _save_training_slice(
                    img[z], masks[z], slice_name, output_dir, min_masks=1
                )
            elif status == 'elastic':
                img_aug, mask_aug = elastic_transform(
                    img[z], masks[z], alpha=elastic_alpha, sigma=elastic_sigma
                )
                n_aug += _save_training_slice(
                    img_aug, mask_aug, f"{slice_name}_elastic", output_dir, min_masks=1
                )

        return n_saved, n_aug

    # Process training crops (with optional augmentation)
    n_train_saved = 0
    n_augmented = 0
    for img_path in train_crop_files:
        saved, aug = extract_slices_from_crop(img_path, train_dir, augment=elastic_augment)
        n_train_saved += saved
        n_augmented += aug

    # Process test crops (NO augmentation for fair evaluation)
    n_test_saved = 0
    for img_path in test_crop_files:
        saved, _ = extract_slices_from_crop(img_path, test_dir, augment=False)
        n_test_saved += saved

    n_train_total = n_train_saved + n_augmented
    print(f"Prepared {n_train_total + n_test_saved} slices from {len(img_files)} crops")
    print(f"  Training: {n_train_total} slices -> {train_dir}")
    if elastic_augment:
        print(f"    (spaced planes: {n_train_saved}, elastic planes in between: "
              f"{n_augmented})")
        if min_z_spacing < 2:
            print("    Z spacing 1 skips no plane: nothing left for elastic augmentation")
    print(f"  Test:     {n_test_saved} slices -> {test_dir}")

    return train_dir, test_dir, n_train_total, n_test_saved
