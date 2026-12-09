"""Nuclei segmentation and seed extraction for dual-channel pipeline."""

import sys
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List, Union
import logging
from scipy.ndimage import binary_opening, binary_closing, find_objects
from skimage.morphology import disk, ball
from skimage.measure import label as relabel, regionprops

try:
    from cellpose import models, core
    from cellpose.io import logger_setup

    # cellpose 4.x logger_setup() unlinks ~/.cellpose/run.log on every call.
    # On Windows the FileHandler of another kernel (or of a prior import in this
    # one) keeps that file open, so the call raises PermissionError [WinError 32]
    # -- and Cellpose's progress (it logs at INFO) then goes nowhere. Run it at
    # most once per process; cellpose_output(), called before every network
    # run, puts the progress into the running cell's output either way.
    if not getattr(logging, "_cellpose_logger_ready", False):
        try:
            logger_setup()
        except (PermissionError, OSError):
            pass                                # cellpose_output() below
        logging._cellpose_logger_ready = True

    CELLPOSE_AVAILABLE = True
except ImportError:
    CELLPOSE_AVAILABLE = False
    print("WARNING: Cellpose not available. Install with: pip install cellpose")


logger = logging.getLogger(__name__)

_CELLPOSE_FORMAT = "%(asctime)s [%(module)s %(levelname)s] %(message)s"


def cellpose_output() -> None:
    """Cellpose's log -- its progress, at INFO -- in the output of the running
    cell: a handler on the current ``sys.stdout``, added unless one writes
    there already. Called before every network run, so the progress shows
    whatever happened at import (Cellpose's own setup fails silently while
    another kernel holds ~/.cellpose/run.log). A level set on purpose (a
    quiet grid search) is kept; only an unset one becomes INFO."""
    log = logging.getLogger('cellpose')
    out = sys.stdout
    if not any(type(h) is logging.StreamHandler and h.stream is out for h in log.handlers):
        for h in list(log.handlers):            # stdout handlers of a stream gone
            if type(h) is logging.StreamHandler or isinstance(h, logging.NullHandler):
                log.removeHandler(h)
        handler = logging.StreamHandler(out)
        handler.setFormatter(logging.Formatter(_CELLPOSE_FORMAT))
        handler.setLevel(logging.INFO)
        log.addHandler(handler)
        log.propagate = False
    if log.level == logging.NOTSET:
        log.setLevel(logging.INFO)


# Pretrained Cellpose-SAM models available in cellpose 4.2.x. 'cpsam_v2' is the
# current default; 'cpdino'/'cpdino-vitb' use a DINO backbone. See MODEL_NAMES
# in cellpose.models. 'custom' (handled separately) loads a user .pt file.
PRETRAINED_MODELS = ('cpsam', 'cpsam_v2', 'cpdino', 'cpdino-vitb')


def _smooth_slice(args):
    """Smooth all labels in a single Z slice.

    Runs the morphological open/close on each label's bounding-box crop rather
    than the full slice. One find_objects pass yields every bbox, so a slice
    with N labels does N morphology ops over small crops instead of over the
    whole YX plane -- the dominant speedup when there are many small labels.
    """
    z, label_slice, struct = args

    if label_slice.max() == 0:
        return z, label_slice

    result_slice = np.zeros_like(label_slice)
    ny, nx = label_slice.shape
    # Pad the crop by the structuring element size so open+close near the label
    # boundary see the same context as on the full slice (>= 2*radius reach).
    pad = struct.shape[0]

    # find_objects returns a bbox (tuple of slices) per label id, indexed by
    # (label_id - 1); absent ids are None. Ascending id order matches the old
    # np.unique loop, so the first-come overwrite priority is unchanged.
    for lid, bbox in enumerate(find_objects(label_slice), start=1):
        if bbox is None:
            continue
        y0 = max(bbox[0].start - pad, 0)
        y1 = min(bbox[0].stop + pad, ny)
        x0 = max(bbox[1].start - pad, 0)
        x1 = min(bbox[1].stop + pad, nx)

        sub = label_slice[y0:y1, x0:x1] == lid
        temp = binary_opening(sub, structure=struct)
        smoothed = binary_closing(temp, structure=struct)

        res_sub = result_slice[y0:y1, x0:x1]
        res_sub[smoothed & (res_sub == 0)] = lid

    return z, result_slice


def smooth_labels_3d(labels: np.ndarray, radius: int = 2, n_jobs: int = -1) -> np.ndarray:
    """
    Smooth label boundaries using morphological opening and closing.

    Optimized for large numbers of labels by processing Z-slices in parallel.
    Each slice processes only the labels present in that slice.

    Parameters
    ----------
    labels : np.ndarray
        3D label image.
    radius : int
        Radius of the disk structuring element.
    n_jobs : int
        Number of parallel jobs (-1 = all cores).

    Returns
    -------
    np.ndarray
        Smoothed label image.
    """
    from joblib import Parallel, delayed

    if labels.max() == 0:
        return labels

    struct = disk(radius)
    nz = labels.shape[0]

    # Process Z-slices in parallel (much faster than iterating over labels)
    results = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_smooth_slice)((z, labels[z], struct)) for z in range(nz)
    )

    # Combine results
    result = np.zeros_like(labels)
    for z, smoothed_slice in results:
        result[z] = smoothed_slice

    return result


def _stitch_tiles_centroid_3d(
    tile_masks_list: List[Tuple[np.ndarray, int, int]],
    shape: Tuple[int, int, int],
    inner_margin: int,
    tile_size: int
) -> np.ndarray:
    """
    Stitch 3D tile masks using centroid-based assignment (XY only).

    Each nucleus is assigned to the tile containing its XY centroid.
    Uses vectorized LUT relabeling for speed.

    Parameters
    ----------
    tile_masks_list : list
        List of (masks_3d, y0, x0) tuples for each tile.
    shape : tuple
        Output shape (nz, ny, nx)
    inner_margin : int
        Margin to exclude from tile edges in XY
    tile_size : int
        Size of tiles in XY

    Returns
    -------
    np.ndarray
        Stitched 3D label image (nz, ny, nx)
    """
    nz, ny, nx = shape
    global_masks = np.zeros((nz, ny, nx), dtype=np.uint32)
    global_label = 1

    for masks_tile, y0, x0 in tile_masks_list:
        if masks_tile.max() == 0:
            continue

        tile_nz, tile_ny, tile_nx = masks_tile.shape
        y1 = y0 + tile_ny
        x1 = x0 + tile_nx

        # Determine inner XY region (exclude margins near tile edges)
        inner_y0 = inner_margin if y0 > 0 else 0
        inner_y1 = tile_size - inner_margin if y1 < ny else tile_ny
        inner_x0 = inner_margin if x0 > 0 else 0
        inner_x1 = tile_size - inner_margin if x1 < nx else tile_nx

        # Get region properties - only need centroid
        props = regionprops(masks_tile)

        # Build LUT: local_label -> global_label (0 = discard)
        max_local = int(masks_tile.max()) + 1
        lut = np.zeros(max_local, dtype=np.uint32)

        for prop in props:
            # Centroid is (z, y, x) for 3D
            _, cy, cx = prop.centroid
            # Keep if XY centroid is in inner region
            if inner_y0 <= cy < inner_y1 and inner_x0 <= cx < inner_x1:
                lut[prop.label] = global_label
                global_label += 1

        # Vectorized relabeling using LUT
        relabeled = lut[masks_tile]

        # Paste into global volume (only where target is empty)
        target = global_masks[:tile_nz, y0:y1, x0:x1]
        write_mask = (relabeled > 0) & (target == 0)
        target[write_mask] = relabeled[write_mask]

    return global_masks


def _stitch_tiles_graph_3d(
    tile_masks_list: List[Tuple[np.ndarray, int, int]],
    shape: Tuple[int, int, int],
    min_overlap_voxels: int = 1
) -> np.ndarray:
    """
    Stitch 3D tile masks using graph-based connected components (XY only).

    Optimized version: only compares neighboring tiles, uses integer encoding
    for label pairs, and processes slices in parallel.

    Parameters
    ----------
    tile_masks_list : list
        List of (masks_3d, y0, x0) tuples for each tile.
        masks_3d has shape (Z, tile_height, tile_width).
    shape : tuple
        Output shape (nz, ny, nx)
    min_overlap_voxels : int
        Minimum shared voxels to consider labels as same object (default 1)

    Returns
    -------
    np.ndarray
        Stitched 3D label image (nz, ny, nx)
    """
    nz, ny, nx = shape
    n_tiles = len(tile_masks_list)

    if n_tiles == 0:
        return np.zeros((nz, ny, nx), dtype=np.uint32)

    # Convert to format with coordinates and build neighbor structure
    tiles_with_coords = []
    for masks_tile, y0, x0 in tile_masks_list:
        tile_ny, tile_nx = masks_tile.shape[1], masks_tile.shape[2]
        y1 = y0 + tile_ny
        x1 = x0 + tile_nx
        tiles_with_coords.append((masks_tile, (y0, y1, x0, x1)))

    # Build graph: nodes are (tile_idx, local_label), edges connect overlapping labels
    node_to_id = {}  # (tile_idx, label) -> integer id
    next_id = 0

    # Register all nodes (use set for faster lookup)
    max_label = 0
    for t_idx, (masks, _) in enumerate(tiles_with_coords):
        labels = np.unique(masks)
        labels = labels[labels > 0]
        for lab in labels:
            node_to_id[(t_idx, int(lab))] = next_id
            next_id += 1
            max_label = max(max_label, int(lab))

    if next_id == 0:
        return np.zeros((nz, ny, nx), dtype=np.uint32)

    # Union-find structure with path compression
    parent = list(range(next_id))

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        # Path compression
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[py] = px

    # Only compare tiles that actually overlap (neighbors)
    # Build list of neighbor pairs first
    neighbor_pairs = []
    for i in range(n_tiles):
        _, (yi0, yi1, xi0, xi1) = tiles_with_coords[i]
        for j in range(i + 1, n_tiles):
            _, (yj0, yj1, xj0, xj1) = tiles_with_coords[j]
            # Check for XY overlap
            if max(yi0, yj0) < min(yi1, yj1) and max(xi0, xj0) < min(xi1, xj1):
                neighbor_pairs.append((i, j))

    # Integer encoding constant for label pairs
    K = max_label + 1

    # Process neighbor pairs - use IoU-based matching in overlap region
    for i, j in neighbor_pairs:
        masks_i, (yi0, yi1, xi0, xi1) = tiles_with_coords[i]
        masks_j, (yj0, yj1, xj0, xj1) = tiles_with_coords[j]

        # Compute XY overlap region in global coordinates
        oy0 = max(yi0, yj0)
        oy1 = min(yi1, yj1)
        ox0 = max(xi0, xj0)
        ox1 = min(xi1, xj1)

        # Local coordinates in each tile
        li_y0, li_y1 = oy0 - yi0, oy1 - yi0
        li_x0, li_x1 = ox0 - xi0, ox1 - xi0
        lj_y0, lj_y1 = oy0 - yj0, oy1 - yj0
        lj_x0, lj_x1 = ox0 - xj0, ox1 - xj0

        # Extract 3D overlap volumes
        m_i = masks_i[:, li_y0:li_y1, li_x0:li_x1]
        m_j = masks_j[:, lj_y0:lj_y1, lj_x0:lj_x1]

        # Get unique labels present in overlap region (excluding background)
        labels_i = np.unique(m_i)
        labels_i = labels_i[labels_i > 0]
        labels_j = np.unique(m_j)
        labels_j = labels_j[labels_j > 0]

        if len(labels_i) == 0 or len(labels_j) == 0:
            continue

        # Compute IoU for all pairs of labels in the overlap region
        # Only merge if IoU is high enough (same nucleus detected in both tiles)
        # Low IoU means different nuclei that just touch - don't merge
        min_iou_threshold = 0.5  # Require 50% overlap to consider same nucleus

        for lab_i in labels_i:
            mask_i = (m_i == lab_i)
            area_i = np.count_nonzero(mask_i)
            if area_i == 0:
                continue

            for lab_j in labels_j:
                mask_j = (m_j == lab_j)
                area_j = np.count_nonzero(mask_j)
                if area_j == 0:
                    continue

                # Compute intersection and IoU
                intersection = np.count_nonzero(mask_i & mask_j)
                if intersection == 0:
                    continue

                union_area = area_i + area_j - intersection
                iou = intersection / union_area

                # Only merge if IoU indicates same nucleus (>50% overlap)
                if iou >= min_iou_threshold:
                    node_i = node_to_id.get((i, int(lab_i)))
                    node_j = node_to_id.get((j, int(lab_j)))
                    if node_i is not None and node_j is not None:
                        union(node_i, node_j)

    # Assign global labels based on connected components
    root_to_global = {}
    global_label = 1
    for node, node_id in node_to_id.items():
        root = find(node_id)
        if root not in root_to_global:
            root_to_global[root] = global_label
            global_label += 1

    # Build mapping: (tile_idx, local_label) -> global_label
    # Create per-tile lookup tables for fast vectorized relabeling
    tile_luts = []
    for t_idx, (masks, _) in enumerate(tiles_with_coords):
        local_max = int(masks.max()) + 1
        lut = np.zeros(local_max, dtype=np.uint32)
        for lab in range(1, local_max):
            gid = root_to_global.get(find(node_to_id.get((t_idx, lab), -1)), 0)
            lut[lab] = gid
        tile_luts.append(lut)

    # Paste labels into global canvas using vectorized relabeling
    global_masks = np.zeros((nz, ny, nx), dtype=np.uint32)
    for t_idx, (masks, (y0, y1, x0, x1)) in enumerate(tiles_with_coords):
        lut = tile_luts[t_idx]
        # Vectorized relabeling
        relabeled = lut[masks]
        # Paste: only write non-zero values where global is 0 or same label
        target = global_masks[:, y0:y1, x0:x1]
        write_mask = (relabeled > 0) & ((target == 0) | (target == relabeled))
        target[write_mask] = relabeled[write_mask]

    return global_masks


def _stitch_tiles_centroid(
    tile_masks_list: List[Tuple[np.ndarray, int, int]],
    shape: Tuple[int, int],
    inner_margin: int,
    tile_size: int
) -> np.ndarray:
    """
    Stitch tile masks using centroid-based assignment.

    Each nucleus is assigned to the tile containing its centroid.
    Fast but may miss large nuclei spanning multiple tiles.

    Parameters
    ----------
    tile_masks_list : list
        List of (masks, y0, x0) tuples for each tile
    shape : tuple
        Output shape (ny, nx)
    inner_margin : int
        Margin to exclude from tile edges
    tile_size : int
        Size of tiles

    Returns
    -------
    np.ndarray
        Stitched label image
    """
    ny, nx = shape
    slice_mask = np.zeros((ny, nx), dtype=np.uint32)
    label_offset = 0

    for masks_tile, y0, x0 in tile_masks_list:
        if masks_tile.max() == 0:
            continue

        y1 = y0 + masks_tile.shape[0]
        x1 = x0 + masks_tile.shape[1]

        # Determine inner region (exclude margins near tile edges)
        inner_y0 = inner_margin if y0 > 0 else 0
        inner_y1 = tile_size - inner_margin if y1 < ny else masks_tile.shape[0]
        inner_x0 = inner_margin if x0 > 0 else 0
        inner_x1 = tile_size - inner_margin if x1 < nx else masks_tile.shape[1]

        # Only keep labels that have their centroid in inner region
        props = regionprops(masks_tile)

        for prop in props:
            cy, cx = prop.centroid
            if inner_y0 <= cy < inner_y1 and inner_x0 <= cx < inner_x1:
                label_mask = masks_tile == prop.label
                # Map to global coordinates
                target_region = slice_mask[y0:y1, x0:x1]
                new_label = label_offset + prop.label
                target_region[label_mask & (target_region == 0)] = new_label

        label_offset = max(label_offset, slice_mask.max())

    return slice_mask


def _stitch_tiles_graph(
    tile_masks_list: List[Tuple[np.ndarray, int, int]],
    shape: Tuple[int, int],
    min_overlap_pixels: int = 1
) -> np.ndarray:
    """
    Stitch tile masks using graph-based connected components.

    For each pair of neighboring tiles, labels that share pixels in the
    overlap region are connected in a graph. Connected components define
    global object identity.

    This is more principled than IoU-based merging as it:
    - Only compares neighboring tiles (efficient)
    - Merges any labels that touch in overlap (no threshold tuning)
    - Handles transitive merges via connected components

    Parameters
    ----------
    tile_masks_list : list
        List of (masks, y0, x0) tuples for each tile
    shape : tuple
        Output shape (ny, nx)
    min_overlap_pixels : int
        Minimum shared pixels to consider labels as same object (default 1)

    Returns
    -------
    np.ndarray
        Stitched label image
    """
    ny, nx = shape

    # Convert to format with coordinates
    tiles_with_coords = []
    for masks_tile, y0, x0 in tile_masks_list:
        y1 = y0 + masks_tile.shape[0]
        x1 = x0 + masks_tile.shape[1]
        tiles_with_coords.append((masks_tile, (y0, y1, x0, x1)))

    # Build graph: nodes are (tile_idx, local_label), edges connect overlapping labels
    # Using union-find for efficiency instead of networkx
    node_to_id = {}  # (tile_idx, label) -> integer id
    next_id = 0

    # Register all nodes
    for t_idx, (masks, _) in enumerate(tiles_with_coords):
        for lab in np.unique(masks):
            if lab > 0:
                node_to_id[(t_idx, int(lab))] = next_id
                next_id += 1

    if next_id == 0:
        return np.zeros((ny, nx), dtype=np.uint32)

    # Union-find structure
    parent = list(range(next_id))

    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[py] = px

    # Compare neighboring tiles in overlap regions
    n_tiles = len(tiles_with_coords)
    for i in range(n_tiles):
        masks_i, (yi0, yi1, xi0, xi1) = tiles_with_coords[i]
        for j in range(i + 1, n_tiles):
            masks_j, (yj0, yj1, xj0, xj1) = tiles_with_coords[j]

            # Compute overlap region in global coordinates
            oy0 = max(yi0, yj0)
            oy1 = min(yi1, yj1)
            ox0 = max(xi0, xj0)
            ox1 = min(xi1, xj1)

            if oy1 <= oy0 or ox1 <= ox0:
                continue  # No overlap

            # Local coordinates in each tile
            li_y0, li_y1 = oy0 - yi0, oy1 - yi0
            li_x0, li_x1 = ox0 - xi0, ox1 - xi0
            lj_y0, lj_y1 = oy0 - yj0, oy1 - yj0
            lj_x0, lj_x1 = ox0 - xj0, ox1 - xj0

            m_i = masks_i[li_y0:li_y1, li_x0:li_x1]
            m_j = masks_j[lj_y0:lj_y1, lj_x0:lj_x1]

            # Find label pairs that share pixels
            overlap_mask = (m_i > 0) & (m_j > 0)
            if not np.any(overlap_mask):
                continue

            # Get unique pairs of overlapping labels
            pairs = np.stack([m_i[overlap_mask], m_j[overlap_mask]], axis=1)
            unique_pairs, counts = np.unique(pairs, axis=0, return_counts=True)

            for (lab_i, lab_j), count in zip(unique_pairs, counts):
                if count >= min_overlap_pixels:
                    node_i = node_to_id.get((i, int(lab_i)))
                    node_j = node_to_id.get((j, int(lab_j)))
                    if node_i is not None and node_j is not None:
                        union(node_i, node_j)

    # Assign global labels based on connected components
    root_to_global = {}
    global_label = 1
    for node, node_id in node_to_id.items():
        root = find(node_id)
        if root not in root_to_global:
            root_to_global[root] = global_label
            global_label += 1

    # Build mapping: (tile_idx, local_label) -> global_label
    mapping = {}
    for node, node_id in node_to_id.items():
        root = find(node_id)
        mapping[node] = root_to_global[root]

    # Paste labels into global canvas
    global_masks = np.zeros((ny, nx), dtype=np.uint32)
    for t_idx, (masks, (y0, y1, x0, x1)) in enumerate(tiles_with_coords):
        for lab in np.unique(masks):
            if lab == 0:
                continue
            gid = mapping.get((t_idx, int(lab)), 0)
            if gid > 0:
                mask_region = masks == lab
                target = global_masks[y0:y1, x0:x1]
                # Write where target is 0 OR where target already has this label
                # (allows merging across tiles)
                target[(mask_region) & ((target == 0) | (target == gid))] = gid

    return global_masks


def segment_nuclei_tiled(
    image: np.ndarray,
    model_source: str = 'cpsam',
    custom_model_path: Optional[str] = None,
    tile_size: int = 512,
    overlap: int = 64,
    inner_margin: int = 32,
    stitch_mode: str = 'centroid',
    min_overlap_pixels: int = 1,
    diameter: Optional[float] = 30.0,
    flow_threshold: float = 0.4,
    cellprob_threshold: float = 0.0,
    anisotropy: float = 2.6,
    min_size: int = 15,
    use_gpu: bool = True,
    do_3d: bool = True,
    channels: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Segment nuclei using explicit tiling with Cellpose handling per-tile normalization.

    This function tiles large images and passes each tile to Cellpose with
    normalize=True, letting Cellpose handle per-tile normalization internally.
    This achieves independent normalization per tile without fighting Cellpose
    internals.

    Parameters
    ----------
    image : np.ndarray
        3D nuclei channel image (Z, Y, X)
    model_source : str
        Model source: 'cpsam' for Cellpose-SAM pretrained, or 'custom' for user model
    custom_model_path : str, optional
        Path to custom .pt model file (required if model_source='custom')
    tile_size : int
        Size of tiles for processing (default 512). Should be >= diameter * 8.
    overlap : int
        Overlap between adjacent tiles (default 64 pixels)
    inner_margin : int
        Margin from tile edge for centroid stitching (default 32).
    stitch_mode : str
        Tile stitching strategy: 'centroid' (fast) or 'graph' (robust).
        - 'centroid': Keep nucleus from tile containing its centroid
        - 'graph': Merge labels sharing pixels in overlap via connected components
    min_overlap_pixels : int
        Minimum shared pixels to merge labels (only used if stitch_mode='graph')
    diameter : float, optional
        Nucleus diameter (default 30.0)
    flow_threshold : float
        Flow error threshold for masks
    cellprob_threshold : float
        Cell probability threshold
    anisotropy : float
        Z/XY voxel size ratio (default 2.6)
    min_size : int
        Minimum object size in pixels
    use_gpu : bool
        Whether to use GPU acceleration
    do_3d : bool
        Whether to use 3D segmentation (links labels across Z)

    Returns
    -------
    masks : np.ndarray
        Nuclei segmentation masks
    info : dict
        Additional information including n_nuclei, tile_stats
    """
    if not CELLPOSE_AVAILABLE:
        raise ImportError("Cellpose is required. Install with: pip install cellpose")

    # Validate tile size - minimum 128 for reasonable context
    min_tile_size = 128
    if tile_size < min_tile_size:
        logger.warning(f"Tile size {tile_size} is too small, using {min_tile_size}")
        tile_size = min_tile_size

    # Determine model to load
    if model_source == 'custom':
        if not custom_model_path:
            raise ValueError("custom_model_path is required when model_source='custom'")
        model_path = Path(custom_model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Custom model not found (Model Path: a model file, "
                                    f"not a folder): {custom_model_path}")
        pretrained_model = str(model_path)
        model_name = model_path.name
    else:
        if model_source not in PRETRAINED_MODELS:
            raise ValueError(
                f"Unknown model_source '{model_source}'. "
                f"Use one of {PRETRAINED_MODELS} or 'custom'."
            )
        pretrained_model = model_source
        model_name = model_source

    # Handle multi-channel input: (Z,Y,X) or (Z,C,Y,X)
    if image.ndim == 3:
        nz, ny, nx = image.shape
        has_channels = False
        n_channels = 1
        if channels is None:
            cp_channels = [0, 0]
        else:
            cp_channels = list(channels)
    elif image.ndim == 4:
        nz, n_channels, ny, nx = image.shape
        has_channels = True
        if channels is None:
            cp_channels = [0, 1] if n_channels >= 2 else [0, 0]
        else:
            cp_channels = list(channels)
    else:
        raise ValueError(f"Expected image shape (Z,Y,X) or (Z,C,Y,X), got {image.shape}")

    # Handle diameter for tiled inference
    if diameter is None or diameter == 0:
        diameter = None  # auto-diameter
        diameter_str = "auto"
    else:
        diameter_str = str(diameter)

    channel_info = f"{n_channels}-ch [{cp_channels[0]},{cp_channels[1]}]" if has_channels else "single-ch"
    print(f"Tiled segmentation using {model_name}")
    print(f"  Image shape: {image.shape} ({channel_info})")
    print(f"  Tile size: {tile_size}x{tile_size}, overlap: {overlap}, diameter: {diameter_str}")
    print(f"  Stitch mode: {stitch_mode}" + (f" (min {min_overlap_pixels}px overlap)" if stitch_mode == 'graph' else ''))

    # Suppress Cellpose verbose logging during tiled inference
    import logging
    cellpose_logger = logging.getLogger('cellpose')
    original_level = cellpose_logger.level
    cellpose_logger.setLevel(logging.ERROR)

    try:
        # Initialize model
        model = models.CellposeModel(
            gpu=use_gpu,
            pretrained_model=pretrained_model
        )

        # Calculate tile positions
        step = tile_size - overlap
        y_starts = list(range(0, ny - overlap, step))
        x_starts = list(range(0, nx - overlap, step))

        # Ensure last tiles cover the edge
        if y_starts[-1] + tile_size < ny:
            y_starts.append(ny - tile_size)
        if x_starts[-1] + tile_size < nx:
            x_starts.append(nx - tile_size)

        n_tiles = len(y_starts) * len(x_starts)
        print(f"  Tiles: {len(y_starts)} x {len(x_starts)} = {n_tiles} per slice")

        # Process each Z-slice with tiling
        all_masks_2d = []

        for z in range(nz):
            # Extract slice: (Y, X) or (C, Y, X)
            if has_channels:
                slice_img = image[z]  # (C, Y, X)
            else:
                slice_img = image[z]  # (Y, X)

            # Collect all tile results for this slice
            tile_masks_list = []

            for y0 in y_starts:
                y1 = min(y0 + tile_size, ny)
                for x0 in x_starts:
                    x1 = min(x0 + tile_size, nx)

                    # Extract tile (raw, not pre-normalized)
                    if has_channels:
                        tile = slice_img[:, y0:y1, x0:x1]  # (C, H, W)
                        actual_c, actual_h, actual_w = tile.shape
                    else:
                        tile = slice_img[y0:y1, x0:x1]  # (H, W)
                        actual_h, actual_w = tile.shape

                    # Pad edge tiles to full tile_size for consistent processing
                    if actual_h < tile_size or actual_w < tile_size:
                        if has_channels:
                            padded_tile = np.zeros((actual_c, tile_size, tile_size), dtype=tile.dtype)
                            padded_tile[:, :actual_h, :actual_w] = tile
                        else:
                            padded_tile = np.zeros((tile_size, tile_size), dtype=tile.dtype)
                            padded_tile[:actual_h, :actual_w] = tile
                        tile = padded_tile

                    # Run Cellpose on tile
                    # normalize=True lets Cellpose handle per-tile normalization internally
                    result = model.eval(
                        tile,
                        batch_size=8,
                        channels=cp_channels,
                        diameter=diameter,
                        flow_threshold=flow_threshold,
                        cellprob_threshold=cellprob_threshold,
                        normalize=True,
                        do_3D=False,
                        z_axis=None,
                        min_size=min_size
                    )
                    masks_tile = result[0]

                    # Crop back to actual size if we padded
                    if actual_h < tile_size or actual_w < tile_size:
                        masks_tile = masks_tile[:actual_h, :actual_w]

                    tile_masks_list.append((masks_tile, y0, x0))

            # Stitch tiles using selected method
            if stitch_mode == 'graph':
                slice_mask = _stitch_tiles_graph(
                    tile_masks_list, (ny, nx), min_overlap_pixels=min_overlap_pixels
                )
            else:  # centroid (default)
                slice_mask = _stitch_tiles_centroid(
                    tile_masks_list, (ny, nx), inner_margin=inner_margin, tile_size=tile_size
                )

            all_masks_2d.append(slice_mask)
            n_labels = len(np.unique(slice_mask)) - 1
            print(f"  Z={z + 1}/{nz}: {n_labels} labels", flush=True)

        # Stack into 3D
        masks_3d = np.stack(all_masks_2d, axis=0)

        # Link labels across Z if 3D mode
        if do_3d and nz > 1:
            print("  Linking labels across Z...")
            masks_3d = _link_labels_across_z(masks_3d, min_overlap_fraction=0.3)

        n_nuclei = len(np.unique(masks_3d)) - 1  # Exclude background
        print(f"  Tiled segmentation complete: {n_nuclei} nuclei detected")

    finally:
        # Always restore Cellpose logging level
        cellpose_logger.setLevel(original_level)

    info = {
        'n_nuclei': n_nuclei,
        'model_source': model_source,
        'model_name': model_name,
        'tile_size': tile_size,
        'n_tiles_per_slice': n_tiles,
        'overlap': overlap,
        'stitch_mode': stitch_mode
    }

    return masks_3d, info


def _compute_1d_crops(n: int, crop_size: int, min_overlap: int) -> List[Tuple[int, int]]:
    """
    Compute intervals [(s0,e0), (s1,e1), ...] that cover [0,n) with given crop_size.

    Tiles are distributed evenly to ensure consistent overlap between all adjacent pairs,
    rather than having some pairs with minimal overlap and others with maximal overlap.

    Parameters
    ----------
    n : int
        Total length to cover
    crop_size : int
        Size of each crop
    min_overlap : int
        Minimum required overlap between adjacent crops

    Returns
    -------
    list of (start, end) tuples
    """
    if crop_size >= n:
        return [(0, n)]

    # Calculate minimum number of tiles needed
    # With n_tiles crops, we have (n_tiles - 1) gaps
    # Total coverage = n_tiles * crop_size - (n_tiles - 1) * overlap >= n
    # Solving: overlap <= (n_tiles * crop_size - n) / (n_tiles - 1)
    # We need overlap >= min_overlap
    # So: (n_tiles * crop_size - n) / (n_tiles - 1) >= min_overlap
    # n_tiles * crop_size - n >= min_overlap * (n_tiles - 1)
    # n_tiles * (crop_size - min_overlap) >= n - min_overlap
    # n_tiles >= (n - min_overlap) / (crop_size - min_overlap)

    n_tiles = max(2, int(np.ceil((n - min_overlap) / (crop_size - min_overlap))))

    # Check if we can do it with fewer tiles
    # Try n_tiles - 1 and see if overlap is still >= min_overlap
    if n_tiles > 2:
        test_n = n_tiles - 1
        test_overlap = (test_n * crop_size - n) / (test_n - 1)
        if test_overlap >= min_overlap:
            n_tiles = test_n

    if n_tiles == 1:
        return [(0, n)]

    # Calculate actual overlap to distribute evenly
    # total_coverage = n_tiles * crop_size - (n_tiles - 1) * overlap = n
    # overlap = (n_tiles * crop_size - n) / (n_tiles - 1)
    actual_overlap = (n_tiles * crop_size - n) / (n_tiles - 1)
    step = crop_size - actual_overlap

    # Generate evenly spaced starts
    starts = [int(round(i * step)) for i in range(n_tiles)]

    # Ensure last tile ends exactly at n
    starts[-1] = n - crop_size

    return [(s, min(s + crop_size, n)) for s in starts]


def segment_nuclei_tiled_cpsam_3d(
    image: np.ndarray,
    model_source: str = 'cpsam',
    custom_model_path: Optional[str] = None,
    tile_size: int = 1024,
    overlap: int = 10,
    inner_margin: int = 5,
    stitch_mode: str = 'centroid',
    min_overlap_voxels: int = 1,
    diameter: Optional[float] = None,
    flow_threshold: float = 0.4,
    cellprob_threshold: float = 0.0,
    anisotropy: float = 2.6,
    min_size: int = 15,
    flow3d_smooth: int = 2,
    batch_size: int = 32,
    use_gpu: bool = True,
    channels: Optional[Tuple[int, int]] = None,
    normalize: Union[bool, Dict[str, Any]] = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Run CPSAM 3D on independent XY crops (full Z) and merge labels into a global 3D volume.

    This treats each crop as its own standalone 3D volume (like loading a single file),
    then uses 3D stitchers to merge all crop results.

    Parameters
    ----------
    image : np.ndarray
        3D nuclei channel image (Z, Y, X)
    model_source : str
        Model source: 'cpsam' for Cellpose-SAM pretrained, or 'custom' for user model
    custom_model_path : str, optional
        Path to custom .pt model file (required if model_source='custom')
    tile_size : int
        Crop size in Y and X (default 1024)
    overlap : int
        Overlap between crops in Y and X (default 128 pixels)
    inner_margin : int
        Margin to exclude from tile edges for centroid stitching
    stitch_mode : str
        Stitching mode: 'centroid' or 'graph'
    min_overlap_voxels : int
        Minimum shared voxels for graph stitching
    diameter : float, optional
        Nucleus diameter. None for auto-detection (recommended).
    flow_threshold : float
        Flow error threshold for masks
    cellprob_threshold : float
        Cell probability threshold
    anisotropy : float
        Z/XY voxel size ratio (default 2.6)
    min_size : int
        Minimum object size in voxels
    flow3d_smooth : int
        Smoothing for 3D flow field (default 2)
    use_gpu : bool
        Whether to use GPU acceleration
    normalize : bool or dict, optional
        Normalization settings for Cellpose. Options:
        - True (default): per-image percentile normalization (1st-99th)
        - False: no normalization
        - {'lowhigh': [low, high]}: fixed intensity range (recommended for
          images with debris or empty space). Compute low/high from training
          crops using analyze_training_normalization()
        - {'tile_norm_blocksize': N}: per-tile normalization with block size N

    Returns
    -------
    masks : np.ndarray
        3D nuclei segmentation masks
    info : dict
        Additional information including n_nuclei
    """
    if not CELLPOSE_AVAILABLE:
        raise ImportError("Cellpose is required. Install with: pip install cellpose")

    # Handle multi-channel input: (Z,Y,X) or (Z,C,Y,X)
    if image.ndim == 3:
        nz, ny, nx = image.shape
        has_channels = False
        n_channels = 1
        if channels is None:
            cp_channels = [0, 0]
        else:
            cp_channels = list(channels)
    elif image.ndim == 4:
        nz, n_channels, ny, nx = image.shape
        has_channels = True
        if channels is None:
            cp_channels = [0, 1] if n_channels >= 2 else [0, 0]
        else:
            cp_channels = list(channels)
    else:
        raise ValueError(f"Expected image shape (Z,Y,X) or (Z,C,Y,X), got {image.shape}")

    # Model selection
    if model_source == 'custom':
        if not custom_model_path:
            raise ValueError("custom_model_path is required when model_source='custom'")
        model_path = Path(custom_model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Custom model not found (Model Path: a model file, "
                                    f"not a folder): {custom_model_path}")
        pretrained_model = str(model_path)
        model_name = model_path.name
    else:
        if model_source not in PRETRAINED_MODELS:
            raise ValueError(
                f"Unknown model_source '{model_source}'. "
                f"Use one of {PRETRAINED_MODELS} or 'custom'."
            )
        pretrained_model = model_source
        model_name = model_source

    # Diameter handling
    if diameter is None or diameter <= 0:
        diameter_for_eval = None
        diameter_str = "auto"
    else:
        diameter_for_eval = diameter
        diameter_str = str(diameter)

    channel_info = f"{n_channels}-ch [{cp_channels[0]},{cp_channels[1]}]" if has_channels else "single-ch"
    print("3D CPSAM segmentation with independent XY crops")
    print(f"  Volume shape: {image.shape} ({channel_info})")
    print(f"  Crop size (Y,X): {tile_size} x {tile_size}, overlap: {overlap}")
    print(f"  Params: do_3D=True, anisotropy={anisotropy}, flow3D_smooth={flow3d_smooth}, batch_size={batch_size}")
    print(f"  Diameter: {diameter_str}, stitch_mode: {stitch_mode}, GPU: {use_gpu}")
    if isinstance(normalize, dict):
        print(f"  Normalize: {normalize}")
    else:
        print(f"  Normalize: {normalize}")

    # Enable Cellpose INFO logging to show 3D progress (XY, XZ, ZY planes)
    cellpose_logger = logging.getLogger('cellpose')
    original_level = cellpose_logger.level
    cellpose_logger.setLevel(logging.INFO)

    try:
        model = models.CellposeModel(
            gpu=use_gpu,
            pretrained_model=pretrained_model,
        )

        # Compute crop grids
        y_crops = _compute_1d_crops(ny, tile_size, overlap)
        x_crops = _compute_1d_crops(nx, tile_size, overlap)
        print(f"  Y-crops: {len(y_crops)} -> {y_crops}")
        print(f"  X-crops: {len(x_crops)} -> {x_crops}")
        n_crops_total = len(y_crops) * len(x_crops)
        print(f"  Total crops: {n_crops_total}")

        # Store per-crop label volumes + offsets for 3D stitching
        tile_masks_list: List[Tuple[np.ndarray, int, int]] = []

        crop_idx = 0
        for yi, (y0, y1) in enumerate(y_crops):
            for xi, (x0, x1) in enumerate(x_crops):
                crop_idx += 1
                print(
                    f"  Crop {crop_idx}/{n_crops_total} "
                    f"(y={yi+1}/{len(y_crops)}, x={xi+1}/{len(x_crops)}): "
                    f"Y={y0}:{y1}, X={x0}:{x1}...",
                    end=' ', flush=True
                )

                # Extract crop: (Z, Yc, Xc) or (Z, C, Yc, Xc)
                if has_channels:
                    crop = np.ascontiguousarray(image[:, :, y0:y1, x0:x1])  # (Z, C, Yc, Xc)
                    Zc, Cc, Yc, Xc = crop.shape
                else:
                    crop = np.ascontiguousarray(image[:, y0:y1, x0:x1])  # (Z, Yc, Xc)
                    Zc, Yc, Xc = crop.shape
                z_scaled = int(Zc * anisotropy)
                print(f"\n    shape={crop.shape}, dtype={crop.dtype}")
                print(f"    3D mode: XY({Zc} planes of {Yc}x{Xc}), "
                      f"XZ({Yc} planes of {Xc}x{z_scaled}), "
                      f"ZY({Xc} planes of {z_scaled}x{Yc})", flush=True)

                # Run CPSAM 3D on this crop - treat it as standalone volume
                # Use large batch_size to utilize more VRAM (default is 8)
                result = model.eval(
                    crop,
                    z_axis=0,
                    channel_axis=1 if has_channels else None,
                    do_3D=True,
                    anisotropy=anisotropy,
                    diameter=diameter_for_eval,
                    flow_threshold=flow_threshold,
                    cellprob_threshold=cellprob_threshold,
                    normalize=normalize,
                    min_size=min_size,
                    flow3D_smooth=flow3d_smooth,
                    batch_size=batch_size,
                    channels=cp_channels,
                )
                # Handle different Cellpose versions (3 or 4 return values)
                masks_crop = result[0]

                n_in_crop = int(masks_crop.max())
                print(f"    -> {n_in_crop} nuclei detected", flush=True)

                tile_masks_list.append((masks_crop.astype(np.uint32), y0, x0))

        # Store tile masks for later re-stitching without re-segmentation
        # Can be accessed via info['tile_masks_list']

        # Stitch all 3D crops into global masks using 3D stitcher
        print(f"  Stitching {len(tile_masks_list)} crops with mode '{stitch_mode}'...")
        if stitch_mode == 'graph':
            global_masks = _stitch_tiles_graph_3d(
                tile_masks_list,
                (nz, ny, nx),
                min_overlap_voxels=min_overlap_voxels,
            )
        else:
            global_masks = _stitch_tiles_centroid_3d(
                tile_masks_list,
                (nz, ny, nx),
                inner_margin=inner_margin,
                tile_size=tile_size,
            )

        n_nuclei = int(global_masks.max())
        print(f"  3D CPSAM crop-based segmentation complete: {n_nuclei} nuclei")

        info = {
            'n_nuclei': n_nuclei,
            'model_source': model_source,
            'model_name': model_name,
            'crop_size': tile_size,
            'overlap': overlap,
            'anisotropy': anisotropy,
            'diameter': diameter_for_eval,
            'flow3d_smooth': flow3d_smooth,
            'n_crops_y': len(y_crops),
            'n_crops_x': len(x_crops),
            'stitch_mode': stitch_mode,
            'mode': '3d_xy_tiled',
            'normalize': normalize,
            'tile_masks_list': tile_masks_list,  # For re-stitching without re-segmentation
            'volume_shape': (nz, ny, nx),
        }
        return global_masks, info

    finally:
        cellpose_logger.setLevel(original_level)


def restitch_tiles_3d(
    tile_masks_list: List[Tuple[np.ndarray, int, int]],
    volume_shape: Tuple[int, int, int],
    stitch_mode: str = 'centroid',
    inner_margin: int = 32,
    tile_size: int = 1024,
    min_overlap_voxels: int = 1,
) -> Tuple[np.ndarray, int]:
    """
    Re-stitch tile masks without re-running segmentation.

    Use this to experiment with different stitching parameters.

    Parameters
    ----------
    tile_masks_list : list
        List of (masks_3d, y0, x0) from nuclei_info['tile_masks_list']
    volume_shape : tuple
        (nz, ny, nx) from nuclei_info['volume_shape']
    stitch_mode : str
        'centroid' or 'graph'
    inner_margin : int
        Margin for centroid stitching
    tile_size : int
        Tile size for centroid stitching
    min_overlap_voxels : int
        Min shared voxels for graph stitching

    Returns
    -------
    global_masks : np.ndarray
        Stitched 3D label image
    n_nuclei : int
        Number of nuclei after stitching
    """
    nz, ny, nx = volume_shape
    print(f"Re-stitching {len(tile_masks_list)} tiles with mode '{stitch_mode}'...")

    if stitch_mode == 'graph':
        global_masks = _stitch_tiles_graph_3d(
            tile_masks_list,
            (nz, ny, nx),
            min_overlap_voxels=min_overlap_voxels,
        )
    else:
        global_masks = _stitch_tiles_centroid_3d(
            tile_masks_list,
            (nz, ny, nx),
            inner_margin=inner_margin,
            tile_size=tile_size,
        )

    n_nuclei = int(global_masks.max())
    print(f"  Re-stitching complete: {n_nuclei} nuclei")
    return global_masks, n_nuclei


def visualize_tile_overlap_napari(
    viewer,
    tile_masks_list: List[Tuple[np.ndarray, int, int]],
    volume_shape: Tuple[int, int, int],
    merged_masks: np.ndarray = None,
    scale: Tuple[float, float, float] = None,
):
    """
    Visualize individual tiles in napari for stitching evaluation.

    Each tile is shown with its original instance labels and a bounding box.

    Parameters
    ----------
    viewer : napari.Viewer
        Napari viewer instance
    tile_masks_list : list
        List of (masks_3d, y0, x0) from nuclei_info['tile_masks_list']
    volume_shape : tuple
        (nz, ny, nx) from nuclei_info['volume_shape']
    merged_masks : np.ndarray, optional
        Final merged result to show
    scale : tuple, optional
        Scale for napari layers (z, y, x)
    """
    nz, ny, nx = volume_shape

    # Colors for tile bounding boxes
    box_colors = ['green', 'magenta', 'cyan', 'yellow']

    # Add each tile as a labels layer using translate for positioning
    for idx, (masks_tile, y0, x0) in enumerate(tile_masks_list):
        tile_nz, tile_ny, tile_nx = masks_tile.shape
        box_color = box_colors[idx % len(box_colors)]

        # Make a copy to draw box on
        tile_with_box = masks_tile.copy()

        # Draw bounding box on all Z slices as 3-pixel border
        box_label = int(masks_tile.max()) + 1 + idx  # Unique label for box
        bw = 3  # box width

        # Top/bottom/left/right edges
        tile_with_box[:, :bw, :] = box_label
        tile_with_box[:, -bw:, :] = box_label
        tile_with_box[:, :, :bw] = box_label
        tile_with_box[:, :, -bw:] = box_label

        # Calculate translate in world coordinates (accounting for scale)
        sz, sy, sx = scale if scale else (1, 1, 1)
        translate = (0, y0 * sy, x0 * sx)

        # Add labels layer with translate
        viewer.add_labels(
            tile_with_box,
            name=f'tile_{idx}_x{x0}_{box_color}',
            opacity=0.7,
            scale=scale,
            translate=translate,
            visible=True,
        )

        print(f"  Tile {idx}: y={y0}, x={x0}, shape={masks_tile.shape}, labels={masks_tile.max()}")

    print(f"Added {len(tile_masks_list)} tile layers with bounding boxes")
    print("Toggle visibility to compare tiles")


def _link_labels_across_z(masks: np.ndarray, min_overlap_fraction: float = 0.3) -> np.ndarray:
    """
    Link 2D labels across Z-slices based on overlap.

    For each label in slice z+1, find the best matching label in slice z
    based on IoU and relabel to create consistent 3D objects.

    Parameters
    ----------
    masks : np.ndarray
        3D label image with independent 2D labels per slice
    min_overlap_fraction : float
        Minimum overlap fraction to consider labels as same object

    Returns
    -------
    np.ndarray
        3D label image with linked labels
    """
    nz = masks.shape[0]
    result = masks.copy()

    # Build mapping from old labels to new labels
    next_label = 1
    label_map = {}  # {(z, old_label): new_label}

    # First pass: assign new labels to first slice
    for old_label in np.unique(result[0]):
        if old_label > 0:
            label_map[(0, old_label)] = next_label
            next_label += 1

    # Link subsequent slices
    for z in range(1, nz):
        prev_slice = result[z - 1]
        curr_slice = result[z]

        curr_labels = np.unique(curr_slice)
        curr_labels = curr_labels[curr_labels > 0]

        for curr_label in curr_labels:
            curr_mask = curr_slice == curr_label
            curr_area = curr_mask.sum()

            # Find overlapping labels in previous slice
            overlap_labels = np.unique(prev_slice[curr_mask])
            overlap_labels = overlap_labels[overlap_labels > 0]

            best_match = None
            best_overlap = 0

            for prev_label in overlap_labels:
                prev_mask = prev_slice == prev_label
                overlap_area = (curr_mask & prev_mask).sum()
                overlap_fraction = overlap_area / min(curr_area, prev_mask.sum())

                if overlap_fraction > best_overlap and overlap_fraction >= min_overlap_fraction:
                    best_overlap = overlap_fraction
                    best_match = prev_label

            if best_match is not None and (z - 1, best_match) in label_map:
                # Link to existing object
                label_map[(z, curr_label)] = label_map[(z - 1, best_match)]
            else:
                # New object
                label_map[(z, curr_label)] = next_label
                next_label += 1

    # Apply mapping
    linked = np.zeros_like(result)
    for z in range(nz):
        for old_label in np.unique(result[z]):
            if old_label > 0 and (z, old_label) in label_map:
                linked[z][result[z] == old_label] = label_map[(z, old_label)]

    return linked


# ----------------------------------------------------------------------------
# Network output reuse (hyperparameter grid, flow checkpoint)
# ----------------------------------------------------------------------------
#
# flow_threshold, cellprob_threshold and flow3d_smooth all act after the
# network: on the predicted flows (dP) and cell probability.  One inference
# with flow3d_smooth=0 therefore serves every combination -- each smoothing
# value is applied to the stored flows exactly as Cellpose does it, and masks
# are rebuilt from them.  The stored flows carry a signature of everything
# that shaped them (file, channel, model, normalization, diameter,
# anisotropy, ...) and are only reused when it matches.  The same holds for
# the flow checkpoint of the main run.

GRID_FLOWS_SUFFIX = '_grid_flows.npz'

# what shapes the network output of the main run; mask computation (niter,
# thresholds, min_size) works on the stored flows and is free to change
INFERENCE_KEYS = ('method', 'model_source', 'custom_model_path', 'diameter',
                  'anisotropy', 'do_3d', 'flow3d_smooth')
TILED_KEYS = ('use_cellpose_3d', 'tile_size', 'tile_overlap', 'tile_stitch_mode',
              'tile_inner_margin', 'tile_min_overlap')


def _file_stamp(path: Any) -> Optional[List[int]]:
    """Size and modification time: tells a file rewritten under its name."""
    try:
        st = Path(path).stat()
    except (OSError, TypeError, ValueError):
        return None
    return [int(st.st_size), int(st.st_mtime)]


def flow_signature(**settings) -> Dict[str, Any]:
    """JSON-comparable description of the inference that produced flows.

    The input file and a fine-tuned model are also identified by size and
    modification time, so a model retrained (or an image rewritten) under
    the same name does not reuse old flows.  A custom model path is ignored
    unless that model is in use.
    """
    import json

    if 'custom_model_path' in settings and settings.get('model_source') != 'custom':
        settings['custom_model_path'] = None
    for key in ('file', 'custom_model_path'):
        if settings.get(key):
            settings[f'{key}_stamp'] = _file_stamp(settings[key])
    return json.loads(json.dumps(settings, default=str, sort_keys=True))


def inference_signature(params: Dict[str, Any], normalize: Any, file: Union[str, Path],
                        channel: int, shape: Tuple[int, ...]) -> Dict[str, Any]:
    """Signature of the main run's network inference.

    Parameters
    ----------
    params : dict
        Nuclei parameters of the widget controller (``get_nuclei_params()``).
    normalize : bool or dict
        Normalization passed to Cellpose.
    file, channel, shape
        Input image.
    """
    settings = {k: params.get(k) for k in INFERENCE_KEYS}
    if params.get('use_tiled_inference', False):
        settings.update({k: params.get(k) for k in TILED_KEYS}, use_tiled_inference=True)
    return flow_signature(file=str(file), channel=channel, shape=list(shape),
                          normalize=normalize, **settings)


def save_flows(path: Union[str, Path], dP: np.ndarray, cellprob: np.ndarray,
               signature: Dict[str, Any], compress: bool = False) -> Path:
    """Network output plus its signature (``.npz``)."""
    import json

    path = Path(path)
    save = np.savez_compressed if compress else np.savez
    save(str(path), dP=dP, cellprob=cellprob, signature=json.dumps(signature))
    return path


def stored_signature(path: Union[str, Path]) -> Optional[Dict[str, Any]]:
    """Signature stored with flows (read without the arrays); ``None`` when
    the file is missing, unreadable or has none (written before signatures)."""
    import json

    try:
        with np.load(str(path), allow_pickle=False) as z:
            return json.loads(str(z['signature']))
    except (OSError, ValueError, KeyError):
        return None


def load_flows(path: Union[str, Path], signature: Dict[str, Any]
               ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Stored flows when their signature equals *signature*, else ``None``."""
    path = Path(path)
    if not path.is_file() or stored_signature(path) != signature:
        return None
    try:
        with np.load(str(path), allow_pickle=False) as z:
            return z['dP'], z['cellprob']
    except (OSError, ValueError, KeyError):
        return None


_STAMPED = {'file': 'image file', 'custom_model_path': 'model file'}


def _short(value: Any, width: int = 48) -> str:
    s = str(value)
    return s if len(s) <= width else '...' + s[-(width - 3):]


def signature_changes(stored: Dict[str, Any], current: Dict[str, Any]) -> List[str]:
    """What differs between two signatures, one line per setting."""
    changes = []
    for key in sorted(set(stored) | set(current)):
        before, now = stored.get(key), current.get(key)
        if before == now:
            continue
        if key.endswith('_stamp'):
            if stored.get(key[:-6]) == current.get(key[:-6]):
                changes.append(f"{_STAMPED[key[:-6]]} rewritten since")
        else:
            changes.append(f'{key}: {_short(before)} -> {_short(now)}')
    return changes


def checkpoint_status(path: Union[str, Path], signature: Dict[str, Any]) -> Tuple[bool, str]:
    """Whether the flow checkpoint at *path* can stand in for the network run
    described by *signature*, and why (one line for the notebook).

    Returns
    -------
    usable : bool
    note : str
    """
    path = Path(path)
    if not path.is_file():
        return False, 'No checkpoint -- this run saves the network output for resuming'
    size = f'{path.stat().st_size / 1e6:.0f} MB'
    stored = stored_signature(path)
    if stored is None:
        return False, (f'Checkpoint ({size}) has no record of its model and settings '
                       '(older version) -- not used; inference runs and replaces it')
    changes = signature_changes(stored, signature)
    if changes:
        return False, (f'Checkpoint ({size}) was made with other settings -- not used; '
                       f'inference runs and replaces it. ' + '; '.join(changes))
    return True, f'Checkpoint matches model and settings ({size}) -- network inference can be skipped'


def smooth_flows(dP: np.ndarray, sigma: float) -> np.ndarray:
    """Cellpose's ``flow3D_smooth``: a Gaussian of *sigma* voxels over Z, Y
    and X of every flow component (not across components)."""
    from scipy.ndimage import gaussian_filter

    if not sigma:
        return dP
    return gaussian_filter(dP, [0, sigma, sigma, sigma]).astype(dP.dtype, copy=False)


def masks_from_flows(dP: np.ndarray, cellprob: np.ndarray, flow_threshold: float,
                     cellprob_threshold: float, niter: int = 200, min_size: int = 15,
                     do_3d: bool = True, use_gpu: bool = True,
                     gpu_headroom_gb: float = 14.0) -> np.ndarray:
    """Masks from network output -- the mask step of the segmentation cell
    (GPU for flow following when the flows fit with headroom)."""
    import torch
    from cellpose import dynamics

    dP_gb = dP.nbytes / 1e9
    device = (torch.device('cuda:0')
              if use_gpu and torch.cuda.is_available() and dP_gb < gpu_headroom_gb
              else torch.device('cpu'))
    labels = dynamics.compute_masks(dP, cellprob, niter=niter,
                                    cellprob_threshold=cellprob_threshold,
                                    flow_threshold=flow_threshold, do_3D=do_3d,
                                    min_size=min_size, device=device)
    return labels.squeeze() if labels.ndim > 3 else labels


def segment_nuclei(
    image: np.ndarray,
    method: str = 'cpsam',
    model_source: str = 'cpsam',
    custom_model_path: Optional[str] = None,
    diameter: Optional[float] = 30.0,
    flow_threshold: float = 0.4,
    cellprob_threshold: float = 0.0,
    anisotropy: float = 2.6,
    batch_size: int = 32,
    min_size: int = 15,
    niter: int = 1000,
    flow3d_smooth: int = 0,
    bsize: int = 224,
    label_smooth: bool = False,
    label_smooth_radius: int = 2,
    use_gpu: bool = True,
    do_3d: bool = True,
    # Multi-channel support
    channels: Optional[Tuple[int, int]] = None,
    # Tiled inference parameters
    use_tiled_inference: bool = False,
    use_cellpose_3d: bool = False,
    tile_size: int = 512,
    tile_overlap: int = 64,
    tile_stitch_mode: str = 'centroid',
    tile_inner_margin: int = 32,
    tile_min_overlap: int = 1,
    normalize: Union[bool, Dict[str, Any]] = True,
    # Pipeline control
    compute_masks: bool = True,
    # Watershed parameters
    threshold_method: str = 'otsu',
    manual_threshold: Optional[float] = None,
    min_distance: int = 10,
    opening_footprint_size: int = 2,
    use_gradient: bool = False,
    gradient_sigma: float = 1.0,
    # Spot detection parameters
    spot_diameter: float = 20.0,
    spot_quality_threshold: float = None,
    spot_background_subtract: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Segment nuclei channel using Cellpose, watershed, or spot detection.

    Parameters
    ----------
    image : np.ndarray
        Either (Y, X), (Z, Y, X) single-channel nuclei image, or
        (Z, C, Y, X) with multiple channels.
    method : str
        Segmentation method: 'cpsam', 'watershed', or 'spots'
    model_source : str
        Model source: 'cpsam' for Cellpose-SAM pretrained, or 'custom' for user model
    custom_model_path : str, optional
        Path to custom .pt model file (required if model_source='custom')
    diameter : float, optional
        Nucleus diameter (default 30.0, CP4 is robust to size)
    flow_threshold : float
        Flow error threshold for masks (cellpose)
    cellprob_threshold : float
        Cell probability threshold (cellpose)
    anisotropy : float
        Z/XY voxel size ratio (default 2.6 for this dataset)
    batch_size : int
        Batch size for processing (cellpose)
    min_size : int
        Minimum object size in pixels
    niter : int
        Maximum iterations for flow-based segmentation (cellpose)
    bsize : int
        Tile size for processing large images (cellpose, default 224).
        Larger values use more VRAM but may be faster.
    use_gpu : bool
        Whether to use GPU acceleration (cellpose)
    do_3d : bool
        Whether to use 3D segmentation
    channels : tuple of int, optional
        Cellpose channel indices [nuclear, cytoplasm].
        For single-channel (Z,Y,X), use None or [0, 0].
        For multi-channel (Z,C,Y,X), e.g. [0, 1] means channel 0 is nuclei,
        channel 1 is cytoplasm context. The cytoplasm helps boundary detection.
    use_tiled_inference : bool
        Use custom tiled inference with per-tile normalization (default False).
        Recommended for fine-tuned models trained on small crops.
    use_cellpose_3d : bool
        When True with use_tiled_inference, uses true 3D Cellpose on XY-tiled
        volumes (tiles in XY, full Z per tile). Provides better 3D coherence
        than 2D-per-slice with Z-linking. Default False.
    tile_size : int
        Tile size for tiled inference (default 512)
    tile_overlap : int
        Overlap between tiles (default 64)
    tile_stitch_mode : str
        'centroid' (fast) or 'graph' (robust merge via connected components)
    tile_inner_margin : int
        Inner margin for centroid stitching (default 32)
    tile_min_overlap : int
        Min shared pixels to merge in graph mode (default 1)
    threshold_method : str
        Thresholding method for watershed: 'otsu', 'li', 'triangle', or 'manual'
    manual_threshold : float, optional
        Manual threshold value (watershed, required if threshold_method='manual')
    min_distance : int
        Minimum distance between nuclei peaks (watershed)
    opening_footprint_size : int
        Size for morphological opening (watershed)
    use_gradient : bool
        Whether to use gradient magnitude (watershed)
    gradient_sigma : float
        Sigma for gradient computation (watershed)

    Returns
    -------
    masks : np.ndarray
        Nuclei segmentation masks
    info : dict
        Additional information (method-dependent)
    """
    cellpose_output()

    # Route to appropriate method
    if method == 'watershed':
        return segment_nuclei_watershed(
            image,
            threshold_method=threshold_method,
            manual_threshold=manual_threshold,
            min_distance=min_distance,
            min_size=min_size,
            opening_footprint_size=opening_footprint_size,
            use_gradient=use_gradient,
            gradient_sigma=gradient_sigma,
            anisotropy=anisotropy,
            do_3d=do_3d
        )
    elif method == 'spots':
        return segment_nuclei_spots(
            image,
            spot_diameter=spot_diameter,
            quality_threshold=spot_quality_threshold,
            background_subtract=spot_background_subtract,
            min_size=min_size,
            anisotropy=anisotropy,
            do_3d=do_3d,
        )
    elif method != 'cpsam':
        raise ValueError(
            f"Unknown method: '{method}'. Use 'cpsam', 'watershed', or 'spots'."
        )

    # Dispatch to tiled inference if enabled
    if use_tiled_inference and use_cellpose_3d:
        # True 3D tiled: XY tiles with full Z, Cellpose 3D per tile
        masks, info = segment_nuclei_tiled_cpsam_3d(
            image,
            model_source=model_source,
            custom_model_path=custom_model_path,
            tile_size=tile_size,
            overlap=tile_overlap,
            inner_margin=tile_inner_margin,
            stitch_mode=tile_stitch_mode,
            min_overlap_voxels=tile_min_overlap,
            diameter=diameter,
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold,
            anisotropy=anisotropy,
            min_size=min_size,
            flow3d_smooth=flow3d_smooth,
            batch_size=batch_size,
            use_gpu=use_gpu,
            channels=channels,
            normalize=normalize,
        )
        # Apply label smoothing if requested (using fast slice-parallel method)
        if label_smooth and label_smooth_radius > 0:
            print(f"  Applying label smoothing (radius={label_smooth_radius})...")
            masks = smooth_labels_3d(masks, radius=label_smooth_radius)
            info['label_smooth'] = True
            info['label_smooth_radius'] = label_smooth_radius
        return masks, info
    elif use_tiled_inference:
        # 2D tiled with Z-linking: 2D per slice, then link across Z
        masks, info = segment_nuclei_tiled(
            image,
            model_source=model_source,
            custom_model_path=custom_model_path,
            tile_size=tile_size,
            overlap=tile_overlap,
            inner_margin=tile_inner_margin,
            stitch_mode=tile_stitch_mode,
            min_overlap_pixels=tile_min_overlap,
            diameter=diameter,
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold,
            anisotropy=anisotropy,
            min_size=min_size,
            use_gpu=use_gpu,
            do_3d=do_3d,
            channels=channels,
        )
        # Apply label smoothing if requested (using fast slice-parallel method)
        if label_smooth and label_smooth_radius > 0:
            print(f"  Applying label smoothing (radius={label_smooth_radius})...")
            masks = smooth_labels_3d(masks, radius=label_smooth_radius)
            info['label_smooth'] = True
            info['label_smooth_radius'] = label_smooth_radius
        return masks, info

    # Cellpose method continues below (standard inference)
    if not CELLPOSE_AVAILABLE:
        raise ImportError("Cellpose is required. Install with: pip install cellpose")

    # Determine model to load
    if model_source == 'custom':
        if not custom_model_path:
            raise ValueError("custom_model_path is required when model_source='custom'")
        model_path = Path(custom_model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Custom model not found (Model Path: a model file, "
                                    f"not a folder): {custom_model_path}")
        pretrained_model = str(model_path)
        model_name = model_path.name
    else:
        if model_source not in PRETRAINED_MODELS:
            raise ValueError(
                f"Unknown model_source '{model_source}'. "
                f"Use one of {PRETRAINED_MODELS} or 'custom'."
            )
        pretrained_model = model_source
        model_name = model_source

    # Handle input: (Y,X), (Z,Y,X), or (Z,C,Y,X)
    if image.ndim == 2:
        # 2D single-channel (Y, X)
        img_for_cp = image
        cp_channels = [0, 0] if channels is None else list(channels)
        do_3d = False
        channel_info = "2D single-channel"
    elif image.ndim == 3:
        # Single channel (Z, Y, X)
        img_for_cp = image
        cp_channels = [0, 0] if channels is None else list(channels)
        channel_info = "single-channel"
    elif image.ndim == 4:
        # Multi-channel (Z, C, Y, X)
        img_for_cp = image
        n_channels = image.shape[1]
        if channels is None:
            cp_channels = [0, 1] if n_channels >= 2 else [0, 0]
        else:
            cp_channels = list(channels)
        channel_info = f"{n_channels}-channel, [{cp_channels[0]}=nuclei, {cp_channels[1]}=cyto]"
    else:
        raise ValueError(f"Expected image shape (Y,X), (Z,Y,X), or (Z,C,Y,X), got {image.shape}")

    print(f"Segmenting nuclei using Cellpose 4 ({model_name})...")
    print(f"  Image shape: {img_for_cp.shape} ({channel_info})")
    print(f"  Params: flow_thresh={flow_threshold}, cellprob_thresh={cellprob_threshold}, flow3d_smooth={flow3d_smooth}")
    print(f"  Anisotropy: {anisotropy}, 3D: {do_3d}, GPU: {use_gpu}")
    if model_source == 'custom':
        print(f"  Custom model: {custom_model_path}")

    # Initialize model
    model = models.CellposeModel(
        gpu=use_gpu,
        pretrained_model=pretrained_model
    )

    # Run segmentation
    # For 2D mode, z_axis must be None; for 3D mode, z_axis=0
    # channel_axis: 1 for (Z,C,Y,X), None otherwise
    print(f"  Normalize: {normalize}")

    # Cellpose normalizes float input IN PLACE: without a copy, the caller's
    # volume (nuclei_img) is rescaled to 0..1 by the first call and every
    # later call -- e.g. each combination of the hyperparameter grid --
    # normalizes already-normalized data.  Integer input is copied to float
    # by Cellpose anyway.
    if np.issubdtype(img_for_cp.dtype, np.floating):
        img_for_cp = np.array(img_for_cp, copy=True)

    result = model.eval(
        img_for_cp,
        z_axis=0 if do_3d else None,
        channel_axis=1 if img_for_cp.ndim == 4 else None,
        diameter=diameter if diameter and diameter > 0 else None,
        flow_threshold=flow_threshold,
        cellprob_threshold=cellprob_threshold,
        do_3D=do_3d,
        anisotropy=anisotropy if do_3d else None,
        normalize=normalize,
        batch_size=batch_size,
        min_size=min_size,
        niter=niter,
        flow3D_smooth=flow3d_smooth,
        channels=cp_channels,
        compute_masks=compute_masks,
    )

    # Cellpose 4 returns: (masks, flows, styles, diams)
    # flows is a list: [flow_RGB, flow_vectors, cellprob, pixel_locations]
    # styles is zeros for CPSAM (not computed)
    if len(result) == 4:
        masks, flows, styles, diams = result
    elif len(result) == 3:
        # Fallback for older versions
        masks, flows, styles = result
        diams = None
    else:
        raise ValueError(f"Unexpected Cellpose output: {len(result)} values")

    if not compute_masks:
        # Inference-only mode: return empty masks with valid flows
        print("  Network inference complete (compute_masks=False)")
        spatial_shape = image.shape[:3] if image.ndim == 4 else image.shape
        info = {
            'flows': flows,
            'styles': styles,
            'diameters': diams,
            'n_nuclei': 0,
            'model_source': model_source,
            'model_name': model_name,
        }
        return np.zeros(spatial_shape, dtype=np.uint16), info

    n_nuclei = masks.max()
    print(f"  Segmentation complete: {n_nuclei} nuclei detected")

    # Apply label smoothing if requested
    if label_smooth and label_smooth_radius > 0:
        print(f"  Applying label smoothing (radius={label_smooth_radius})...")
        masks = smooth_labels_3d(masks, radius=label_smooth_radius)
        n_nuclei_after = masks.max()
        print(f"  After smoothing: {n_nuclei_after} nuclei")
        n_nuclei = n_nuclei_after

    info = {
        'flows': flows,
        'styles': styles,
        'diameters': diams,
        'n_nuclei': n_nuclei,
        'model_source': model_source,
        'model_name': model_name
    }

    return masks, info


def segment_nuclei_watershed(
    image: np.ndarray,
    threshold_method: str = 'otsu',
    manual_threshold: Optional[float] = None,
    min_distance: int = 10,
    min_size: int = 15,
    opening_footprint_size: int = 2,
    use_gradient: bool = False,
    gradient_sigma: float = 1.0,
    anisotropy: float = 2.6,
    do_3d: bool = True
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Segment nuclei using watershed algorithm.

    This method is suitable for sparse data where cellpose may struggle.
    Uses intensity thresholding, distance transform, and marker-based watershed.

    Parameters
    ----------
    image : np.ndarray
        3D nuclei channel image (Z, Y, X)
    threshold_method : str
        Thresholding method: 'otsu', 'li', 'triangle', or 'manual'
    manual_threshold : float, optional
        Manual threshold value (required if threshold_method='manual')
    min_distance : int
        Minimum distance between nuclei peaks in pixels
    min_size : int
        Minimum object size in pixels
    opening_footprint_size : int
        Size of morphological opening footprint for noise removal
    use_gradient : bool
        Whether to use gradient magnitude for watershed
    gradient_sigma : float
        Sigma for gradient computation if use_gradient=True
    anisotropy : float
        Z/XY voxel size ratio for distance transform
    do_3d : bool
        Whether to use 3D watershed (True) or 2D slice-by-slice (False)

    Returns
    -------
    masks : np.ndarray
        Nuclei segmentation masks
    info : dict
        Additional information (threshold_value, n_markers, n_nuclei)
    """
    from skimage import filters, morphology, measure, segmentation, feature
    from scipy import ndimage

    print(f"Segmenting nuclei using watershed method...")
    print(f"  Image shape: {image.shape}")
    print(f"  Threshold method: {threshold_method}")
    print(f"  3D mode: {do_3d}")

    # Step 1: Thresholding
    if threshold_method == 'manual':
        if manual_threshold is None:
            raise ValueError("manual_threshold must be provided when threshold_method='manual'")
        threshold_value = manual_threshold
    elif threshold_method == 'otsu':
        threshold_value = filters.threshold_otsu(image)
    elif threshold_method == 'li':
        threshold_value = filters.threshold_li(image)
    elif threshold_method == 'triangle':
        threshold_value = filters.threshold_triangle(image)
    else:
        raise ValueError(f"Unknown threshold_method: {threshold_method}")

    binary = image > threshold_value
    print(f"  Threshold value: {threshold_value:.4f}")
    print(f"  Foreground pixels: {np.count_nonzero(binary) / binary.size * 100:.2f}%")

    # Step 2: Morphological opening to remove noise
    if opening_footprint_size > 0:
        if do_3d:
            footprint = morphology.ball(opening_footprint_size)
            binary_opened = morphology.binary_opening(binary, footprint)
        else:
            # Process slice-by-slice for 2D mode
            footprint = morphology.disk(opening_footprint_size)
            binary_opened = np.zeros_like(binary)
            for z in range(binary.shape[0]):
                binary_opened[z] = morphology.binary_opening(binary[z], footprint)
        print(f"  After opening: {np.count_nonzero(binary_opened) / binary_opened.size * 100:.2f}% foreground")
    else:
        binary_opened = binary

    # Step 3: Distance transform
    if do_3d:
        spacing = (anisotropy, 1.0, 1.0)
        distance = ndimage.distance_transform_edt(binary_opened, sampling=spacing)
    else:
        # Process slice by slice for 2D mode
        distance = np.zeros_like(binary_opened, dtype=float)
        for z in range(binary_opened.shape[0]):
            distance[z] = ndimage.distance_transform_edt(binary_opened[z])

    print(f"  Distance transform range: {distance.min():.2f} - {distance.max():.2f}")

    # Step 4: Find local maxima as markers
    coordinates = feature.peak_local_max(
        distance,
        min_distance=min_distance,
        threshold_abs=0.1
    )
    print(f"  Detected {len(coordinates)} nuclei markers")

    if len(coordinates) == 0:
        print("  No markers found - returning empty segmentation")
        masks = np.zeros_like(image, dtype=np.uint16)
        info = {
            'threshold_value': threshold_value,
            'n_markers': 0,
            'n_nuclei': 0
        }
        return masks, info

    # Create markers image
    markers = np.zeros_like(image, dtype=np.uint32)
    for idx, coord in enumerate(coordinates):
        markers[tuple(coord)] = idx + 1

    # Dilate markers slightly to ensure they're in the foreground
    if do_3d:
        markers = morphology.dilation(markers, morphology.ball(1))
    else:
        # Process slice-by-slice for 2D mode
        for z in range(markers.shape[0]):
            if markers[z].max() > 0:
                markers[z] = morphology.dilation(markers[z], morphology.disk(1))

    # Step 5: Watershed segmentation
    if use_gradient:
        # Use gradient magnitude as elevation map
        gradient = filters.gaussian(image, sigma=gradient_sigma)
        gradient = filters.sobel(gradient)
        masks = segmentation.watershed(gradient, markers, mask=binary_opened)
    else:
        # Use inverted distance as elevation map (standard approach)
        masks = segmentation.watershed(-distance, markers, mask=binary_opened)

    print(f"  Initial segmentation: {masks.max()} objects")

    # Step 6: Filter by size
    if min_size > 0:
        masks = morphology.remove_small_objects(masks, min_size=min_size)
        # Relabel to ensure consecutive labels
        masks = measure.label(masks > 0)

    n_nuclei = masks.max()
    print(f"  Final segmentation: {n_nuclei} nuclei after size filtering")

    info = {
        'threshold_value': threshold_value,
        'n_markers': len(coordinates),
        'n_nuclei': n_nuclei
    }

    return masks, info


def segment_nuclei_spots(
    image: np.ndarray,
    spot_diameter: float = 20.0,
    quality_threshold: Optional[float] = None,
    background_subtract: bool = True,
    min_size: int = 15,
    anisotropy: float = 2.6,
    do_3d: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Spot detection: smooth, find local maxima, threshold.

    Algorithm:
    1. Gaussian smooth with sigma = diameter / 2  (match spot scale)
    2. Find local maxima with min_distance = diameter / 2
    3. Filter by quality (intensity at peak in smoothed image)
       -- auto (Otsu on peak intensities) or manual threshold
    4. Watershed from accepted peaks into foreground mask

    Parameters
    ----------
    image : np.ndarray
        Nuclei channel (Y, X) or (Z, Y, X).
    spot_diameter : float
        Estimated nucleus diameter in pixels.
    quality_threshold : float, optional
        Minimum intensity at a peak to accept it. ``None`` = auto
        (Otsu on the peak intensity distribution).
    background_subtract : bool
        Subtract a local background (morphological opening at the spot
        scale) before detection.
    min_size : int
        Minimum label area in pixels after watershed.
    anisotropy : float
        Z-to-XY voxel ratio for 3D spacing.
    do_3d : bool
        3D detection when True; 2D max-projection otherwise.

    Returns
    -------
    masks : np.ndarray
        Label image (same shape as *image*).
    info : dict
        Keys: n_spots, n_nuclei, quality_threshold, centroids, qualities.
    """
    from skimage import feature, filters, morphology, measure, segmentation
    from scipy import ndimage

    is_2d = image.ndim == 2
    if not is_2d and not do_3d:
        image_det = image.max(axis=0)
    else:
        image_det = image

    radius = spot_diameter / 2.0
    sigma = radius / 2.0  # Gaussian sigma ~ half the radius
    min_dist = max(int(round(radius)), 2)

    print("Spot detection...")
    print(f"  Estimated diameter: {spot_diameter:.0f} px")
    print(f"  Smooth sigma: {sigma:.1f}, min distance: {min_dist}")

    img_f = image_det.astype(np.float64)

    # 1. Background subtraction (large-scale opening)
    if background_subtract:
        bg_radius = max(int(round(spot_diameter)), 5)
        if is_2d or (not is_2d and not do_3d):
            bg = ndimage.uniform_filter(img_f, size=bg_radius * 2)
        else:
            bg = ndimage.uniform_filter(
                img_f,
                size=(max(bg_radius // int(anisotropy), 1), bg_radius * 2, bg_radius * 2),
            )
        img_f = np.clip(img_f - bg, 0, None)
        print(f"  Background subtracted (radius={bg_radius})")

    # 2. Gaussian smoothing at spot scale
    if is_2d or (not is_2d and not do_3d):
        smoothed = filters.gaussian(img_f, sigma=sigma)
    else:
        smoothed = filters.gaussian(
            img_f,
            sigma=(sigma / anisotropy, sigma, sigma),
        )

    # 3. Local maxima
    coords = feature.peak_local_max(
        smoothed,
        min_distance=min_dist,
        threshold_abs=0,
        exclude_border=False,
    )
    if len(coords) == 0:
        print("  No spots detected.")
        masks = np.zeros_like(image, dtype=np.int32)
        return masks, {
            "n_spots": 0, "n_nuclei": 0,
            "quality_threshold": 0,
            "centroids": np.zeros((0, image_det.ndim)),
            "qualities": np.array([]),
        }

    # Quality = intensity at peak in smoothed image
    qualities = np.array([smoothed[tuple(c)] for c in coords])
    print(f"  Candidates: {len(coords)} peaks "
          f"(quality: {qualities.min():.2f} - {qualities.max():.2f})")

    # 4. Quality filter
    if quality_threshold is None:
        try:
            quality_threshold = float(filters.threshold_otsu(qualities))
        except ValueError:
            quality_threshold = 0.0
        print(f"  Auto quality threshold (Otsu): {quality_threshold:.2f}")
    else:
        print(f"  Manual quality threshold: {quality_threshold:.2f}")

    accepted = qualities >= quality_threshold
    coords = coords[accepted]
    qualities = qualities[accepted]
    print(f"  Accepted: {len(coords)} spots")

    if len(coords) == 0:
        masks = np.zeros_like(image, dtype=np.int32)
        return masks, {
            "n_spots": 0, "n_nuclei": 0,
            "quality_threshold": quality_threshold,
            "centroids": np.zeros((0, image_det.ndim)),
            "qualities": np.array([]),
        }

    # Work in the detection space (2D projection or native)
    # coords are always in image_det coordinates at this point.
    need_broadcast = not is_2d and not do_3d  # 3D input, 2D detection

    # 5. Build markers in detection space
    det_shape = image_det.shape
    markers = np.zeros(det_shape, dtype=np.int32)
    for i, c in enumerate(coords):
        ic = tuple(int(round(v)) for v in c)
        if all(0 <= v < s for v, s in zip(ic, det_shape)):
            markers[ic] = i + 1

    # Dilate point markers so they reach foreground
    markers = ndimage.maximum_filter(markers, size=5)

    # 6. Foreground mask -- use the processed image (after bg subtraction)
    #    so the mask is consistent with the detection stage.
    try:
        fg_thr = filters.threshold_otsu(img_f)
    except ValueError:
        fg_thr = 0
    mask = img_f > fg_thr

    # Ensure every accepted marker is inside the mask (close small gaps)
    for c in coords:
        ic = tuple(int(round(v)) for v in c)
        if all(0 <= v < s for v, s in zip(ic, det_shape)):
            mask[ic] = True
    # Gentle dilation to bridge narrow gaps around seeds
    mask = ndimage.binary_dilation(mask, iterations=2)
    print(f"  Foreground (Otsu={fg_thr:.2f}): "
          f"{mask.sum() / mask.size * 100:.1f}%")

    # 7. Watershed (in detection space -- 2D or 3D)
    masks = segmentation.watershed(
        -img_f,
        markers=markers,
        mask=mask,
        watershed_line=False,
    )

    if min_size > 0:
        masks = morphology.remove_small_objects(masks, min_size=min_size)
        masks = measure.label(masks > 0)

    # Broadcast 2D labels back to 3D if needed
    if need_broadcast:
        masks = np.broadcast_to(
            masks[np.newaxis], image.shape
        ).copy()  # copy so it's writable

    n_nuclei = int(masks.max())
    print(f"  Result: {n_nuclei} nuclei")

    # Return centroids in the full image coordinate system
    if need_broadcast:
        z_mid = image.shape[0] // 2
        coords = np.column_stack([np.full(len(coords), z_mid), coords])

    info = {
        "n_spots": int(accepted.sum()),
        "n_nuclei": n_nuclei,
        "quality_threshold": quality_threshold,
        "centroids": coords,
        "qualities": qualities,
    }
    return masks, info


def extract_nuclei_centroids(nuclei_masks: np.ndarray) -> np.ndarray:
    """
    Extract 3D centroids from nuclei segmentation masks.

    Parameters
    ----------
    nuclei_masks : np.ndarray
        Nuclei segmentation masks (labeled image)

    Returns
    -------
    centroids : np.ndarray
        Array of centroid coordinates, shape (N, 3) with columns [Z, Y, X]
    """
    from skimage import measure

    props = measure.regionprops(nuclei_masks)

    if len(props) == 0:
        print("WARNING: No nuclei found for seed extraction")
        ndim = nuclei_masks.ndim
        return np.array([]).reshape(0, ndim)

    centroids = np.array([prop.centroid for prop in props])

    print(f"Extracted {len(centroids)} nuclei centroids as seeds")

    return centroids


def validate_nuclei_segmentation(
    nuclei_masks: np.ndarray,
    min_size: int = 100,
    max_size: Optional[int] = None
) -> Dict[str, Any]:
    """
    Validate nuclei segmentation and compute QC statistics.

    Parameters
    ----------
    nuclei_masks : np.ndarray
        Nuclei segmentation masks
    min_size : int
        Expected minimum nucleus size
    max_size : int, optional
        Expected maximum nucleus size

    Returns
    -------
    stats : dict
        Validation statistics including count, size distribution, warnings
    """
    from skimage import measure

    props = measure.regionprops(nuclei_masks)

    if len(props) == 0:
        return {
            'n_nuclei': 0,
            'valid': False,
            'warnings': ['No nuclei detected']
        }

    sizes = np.array([prop.area for prop in props])

    stats = {
        'n_nuclei': len(props),
        'size_min': sizes.min(),
        'size_max': sizes.max(),
        'size_mean': sizes.mean(),
        'size_std': sizes.std(),
        'warnings': []
    }

    # Check for undersized nuclei
    undersized = np.sum(sizes < min_size)
    if undersized > 0:
        stats['warnings'].append(f"{undersized} nuclei below minimum size ({min_size} pixels)")

    # Check for oversized nuclei
    if max_size is not None:
        oversized = np.sum(sizes > max_size)
        if oversized > 0:
            stats['warnings'].append(f"{oversized} nuclei above maximum size ({max_size} pixels)")

    stats['valid'] = len(stats['warnings']) == 0

    return stats


def analyze_training_normalization(
    training_dir: str,
    low_percentile: float = 1.0,
    high_percentile: float = 99.0,
    channel_index: Optional[int] = None,
    pattern: str = '*_img.tif'
) -> Dict[str, Any]:
    """
    Analyze training crops to extract intensity normalization range.

    Scans all training image crops and computes percentile-based intensity
    bounds. Use these values with normalize={'lowhigh': [low, high]} for
    consistent segmentation on images with empty space or debris.

    Parameters
    ----------
    training_dir : str
        Directory containing training crops (*_img.tif files)
    low_percentile : float
        Lower percentile for normalization (default 1.0)
    high_percentile : float
        Upper percentile for normalization (default 99.0)
    channel_index : int, optional
        For multi-channel images, which channel to analyze.
        None = use all channels / single channel
    pattern : str
        Glob pattern for image files (default '*_img.tif')

    Returns
    -------
    dict
        Analysis results including:
        - 'lowhigh': [low, high] values for normalize parameter
        - 'n_crops': number of crops analyzed
        - 'global_min', 'global_max': absolute min/max across all crops
        - 'percentiles': detailed percentile breakdown
        - 'per_crop_stats': list of per-crop intensity stats

    Example
    -------
    >>> stats = analyze_training_normalization('training_crops/')
    >>> print(f"Use normalize={{'lowhigh': {stats['lowhigh']}}}")
    >>> # Then in segmentation:
    >>> masks, info = segment_nuclei_tiled_cpsam_3d(
    ...     image,
    ...     normalize={'lowhigh': stats['lowhigh']}
    ... )
    """
    import tifffile
    from pathlib import Path

    training_path = Path(training_dir)
    if not training_path.exists():
        raise FileNotFoundError(f"Training directory not found: {training_dir}")

    # Find all training image files
    image_files = sorted(training_path.glob(pattern))
    if len(image_files) == 0:
        raise ValueError(f"No training images found matching '{pattern}' in {training_dir}")

    print(f"Analyzing {len(image_files)} training crops from {training_dir}")

    # Collect all pixel values (subsample for memory efficiency)
    all_values = []
    per_crop_stats = []
    global_min = float('inf')
    global_max = float('-inf')

    for img_path in image_files:
        img = tifffile.imread(img_path)

        # Handle multi-channel
        if channel_index is not None and img.ndim >= 3:
            # Assume channel is second axis for ZCYX or first for CYX
            if img.ndim == 4:  # ZCYX
                img = img[:, channel_index, :, :]
            elif img.ndim == 3:
                # Could be ZYX or CYX - use channel_index if specified
                if img.shape[0] <= 4:  # Likely CYX
                    img = img[channel_index, :, :]

        # Get non-zero values (tissue, not background)
        # For crops, most values should be tissue
        values = img.ravel()
        nonzero_values = values[values > 0]

        if len(nonzero_values) == 0:
            print(f"  WARNING: {img_path.name} has no non-zero values, skipping")
            continue

        crop_stats = {
            'name': img_path.name,
            'shape': img.shape,
            'min': float(nonzero_values.min()),
            'max': float(nonzero_values.max()),
            'mean': float(nonzero_values.mean()),
            'p1': float(np.percentile(nonzero_values, 1)),
            'p99': float(np.percentile(nonzero_values, 99)),
        }
        per_crop_stats.append(crop_stats)

        global_min = min(global_min, crop_stats['min'])
        global_max = max(global_max, crop_stats['max'])

        # Subsample for memory (keep every Nth value if too many)
        if len(nonzero_values) > 100000:
            step = len(nonzero_values) // 100000
            nonzero_values = nonzero_values[::step]
        all_values.extend(nonzero_values.tolist())

        print(f"  {img_path.name}: {img.shape}, range [{crop_stats['min']:.1f}, {crop_stats['max']:.1f}], "
              f"p1={crop_stats['p1']:.1f}, p99={crop_stats['p99']:.1f}")

    if len(all_values) == 0:
        raise ValueError("No valid pixel values found in training crops")

    all_values = np.array(all_values)

    # Compute global percentiles
    low_value = float(np.percentile(all_values, low_percentile))
    high_value = float(np.percentile(all_values, high_percentile))

    # Also compute other useful percentiles
    percentiles = {
        'p0.5': float(np.percentile(all_values, 0.5)),
        'p1': float(np.percentile(all_values, 1)),
        'p5': float(np.percentile(all_values, 5)),
        'p50': float(np.percentile(all_values, 50)),
        'p95': float(np.percentile(all_values, 95)),
        'p99': float(np.percentile(all_values, 99)),
        'p99.5': float(np.percentile(all_values, 99.5)),
    }

    results = {
        'lowhigh': [low_value, high_value],
        'n_crops': len(per_crop_stats),
        'n_pixels_sampled': len(all_values),
        'global_min': global_min,
        'global_max': global_max,
        'low_percentile': low_percentile,
        'high_percentile': high_percentile,
        'percentiles': percentiles,
        'per_crop_stats': per_crop_stats,
    }

    print(f"\nNormalization range (p{low_percentile}-p{high_percentile}):")
    print(f"  lowhigh = [{low_value:.1f}, {high_value:.1f}]")
    print(f"\nUsage:")
    print(f"  normalize={{'lowhigh': [{low_value:.1f}, {high_value:.1f}]}}")

    return results


def apply_seed_cap(max_seeds: int = 500_000) -> bool:
    """
    Patch cellpose.dynamics.get_masks_torch with seed cap + CPU offload.

    For large 3D volumes, the convergence histogram h1 can consume most of
    the GPU VRAM (e.g. 19 GB on a 24 GB card), leaving no room for the
    seed-mask tensors. This patch:

    1. Caps seeds to max_seeds (keeping strongest by convergence count)
    2. Moves h1 to CPU before the slicing loop (frees GPU VRAM)
    3. Runs h_slc/seed_masks computation on CPU (sequential loop anyway)
    4. Builds the final mask on CPU (256 GB system RAM available)

    The expensive flow-following step still runs on GPU. Only the mask
    construction (which is O(n_seeds) sequential) moves to CPU.

    Parameters
    ----------
    max_seeds : int
        Maximum number of seeds to retain. 500k is safe for RTX 4090.

    Returns
    -------
    bool
        True if patch applied successfully.
    """
    import torch
    import fastremap
    from cellpose import dynamics

    # Save original once
    if not hasattr(dynamics, '_original_get_masks_torch'):
        dynamics._original_get_masks_torch = dynamics.get_masks_torch

    _max_seeds = max_seeds

    def _get_masks_torch_patched(pt, inds, shape0, rpad=20,
                                 max_size_fraction=0.4):
        """get_masks_torch with seed cap and CPU offload (MORPHISTO patch)."""
        ndim = len(shape0)
        device = pt.device

        rpad = 20
        pt += rpad
        pt = torch.clamp(pt, min=0)
        for i in range(len(pt)):
            pt[i] = torch.clamp(pt[i], max=shape0[i] + rpad - 1)

        shape = tuple(np.array(shape0) + 2 * rpad)

        # Build convergence histogram on GPU
        coo = torch.sparse_coo_tensor(
            pt,
            torch.ones(pt.shape[1], device=pt.device, dtype=torch.int),
            shape,
        )
        h1 = coo.to_dense()
        del coo

        hmax1 = dynamics.max_pool_nd(h1.unsqueeze(0), kernel_size=5)
        hmax1 = hmax1.squeeze()
        seeds1 = torch.nonzero((h1 - hmax1 > -1e-6) * (h1 > 10))
        del hmax1

        if len(seeds1) == 0:
            dynamics.dynamics_logger.warning(
                "no seeds found in get_masks_torch - no masks found."
            )
            return np.zeros(shape0, dtype="uint16")

        # Sort by convergence count (strongest last)
        npts = h1[tuple(seeds1.T)]
        isort1 = npts.argsort()
        seeds1 = seeds1[isort1]

        # --- FILTER BOUNDARY SEEDS ---
        # Seeds within 5 voxels of h1 edges can't form a full 11^ndim
        # neighborhood. These are typically artifacts from pt clamping
        # (many pixels pile up at position 0). Filter them out.
        valid = torch.ones(len(seeds1), dtype=torch.bool,
                           device=seeds1.device)
        for j in range(ndim):
            valid &= (seeds1[:, j] >= 5) & (seeds1[:, j] < shape[j] - 5)
        n_boundary = int((~valid).sum())
        if n_boundary > 0:
            seeds1 = seeds1[valid]
            dynamics.dynamics_logger.info(
                "Removed %d boundary seeds (%d remain)",
                n_boundary, len(seeds1),
            )

        # --- SEED CAP ---
        if len(seeds1) > _max_seeds:
            dynamics.dynamics_logger.warning(
                "Capping seeds: %d -> %d (keeping strongest)",
                len(seeds1), _max_seeds,
            )
            seeds1 = seeds1[-_max_seeds:]

        n_seeds = len(seeds1)

        # --- CPU OFFLOAD ---
        # Move h1 to CPU to free GPU VRAM for downstream operations.
        # The slicing loop is sequential, so CPU is fine.
        h1_cpu = h1.cpu()
        del h1
        torch.cuda.empty_cache()
        seeds_cpu = seeds1.cpu()

        h_slc = torch.zeros((n_seeds, *[11] * ndim))  # CPU
        for k in range(n_seeds):
            slc = tuple(
                slice(seeds_cpu[k][j].item() - 5, seeds_cpu[k][j].item() + 6)
                for j in range(ndim)
            )
            h_slc[k] = h1_cpu[slc]
        del h1_cpu

        seed_masks = torch.zeros((n_seeds, *[11] * ndim))  # CPU
        if ndim == 2:
            seed_masks[:, 5, 5] = 1
        else:
            seed_masks[:, 5, 5, 5] = 1

        for _ in range(5):
            seed_masks = dynamics.max_pool_nd(seed_masks, kernel_size=3)
            seed_masks *= h_slc > 2
        del h_slc

        seeds_new = [
            tuple((torch.nonzero(seed_masks[k]) + seeds_cpu[k] - 5).T)
            for k in range(n_seeds)
        ]
        del seed_masks

        # Build mask on CPU (avoids large GPU allocation)
        dtype_t = torch.int32 if n_seeds < 2**16 else torch.int64
        M1 = torch.zeros(shape, dtype=dtype_t)  # CPU
        for k in range(n_seeds):
            M1[seeds_new[k]] = 1 + k

        # Index with pixel positions (move pt to CPU for this step)
        pt_cpu = pt.cpu()
        M1 = M1[tuple(pt_cpu)]
        del pt_cpu
        M1 = M1.numpy()

        dtype_np = "uint16" if n_seeds < 2**16 else "uint32"
        M0 = np.zeros(shape0, dtype=dtype_np)
        M0[inds] = M1

        # Remove big masks
        uniq, counts = fastremap.unique(M0, return_counts=True)
        big = np.prod(shape0) * max_size_fraction
        bigc = uniq[counts > big]
        if len(bigc) > 0 and (len(bigc) > 1 or bigc[0] != 0):
            M0 = fastremap.mask(M0, bigc)
        fastremap.renumber(M0, in_place=True)
        M0 = M0.reshape(tuple(shape0))

        return M0

    dynamics.get_masks_torch = _get_masks_torch_patched
    logger.info("Seed cap installed: max %d seeds (with CPU offload)", max_seeds)
    return True


def remove_seed_cap() -> None:
    """Restore original cellpose get_masks_torch (remove seed cap)."""
    from cellpose import dynamics

    if hasattr(dynamics, '_original_get_masks_torch'):
        dynamics.get_masks_torch = dynamics._original_get_masks_torch
        del dynamics._original_get_masks_torch
        logger.info("Seed cap removed")


def cellprob_diagnostic(
    flows: List,
    cellprob_threshold: float,
    volume_shape: Optional[tuple] = None,
) -> Optional[Dict[str, Any]]:
    """
    Analyze cellprob from Cellpose flows to diagnose seed explosion risk.

    Call after successful segmentation to understand whether the volume
    is close to OOM territory. High cellprob fractions (>30%) indicate
    many voxels pass the threshold, leading to dense convergence histograms
    and potentially billions of seeds.

    Parameters
    ----------
    flows : list
        Cellpose flows output (from segment_nuclei info['flows']).
        flows[2] is the cellprob array.
    cellprob_threshold : float
        The cellprob_threshold used during segmentation.
    volume_shape : tuple, optional
        Original volume shape for context reporting.

    Returns
    -------
    dict or None
        Diagnostic results, or None if cellprob not available.
    """
    if flows is None or len(flows) < 3 or flows[2] is None:
        print("  Cellprob not available (flows not stored)")
        return None

    cellprob = flows[2]
    total_voxels = cellprob.size
    above = np.sum(cellprob > cellprob_threshold)
    fraction = above / total_voxels

    print(f"\n  Cellprob diagnostic:")
    if volume_shape is not None:
        print(f"    Volume: {volume_shape}")
    print(f"    Total voxels: {total_voxels:,}")
    print(f"    Above threshold ({cellprob_threshold}): {above:,} ({fraction:.1%})")
    print(f"    Cellprob range: [{cellprob.min():.2f}, {cellprob.max():.2f}]")

    if fraction > 0.3:
        print(f"    WARNING: {fraction:.0%} of voxels above threshold.")
        print(f"    High seed count likely. Seed cap or higher threshold recommended.")
    elif fraction > 0.1:
        print(f"    Moderate cellprob coverage -- monitor for large volumes.")
    else:
        print(f"    Low cellprob coverage -- seed count should be manageable.")

    return {
        'fraction_above': float(fraction),
        'n_above': int(above),
        'total_voxels': int(total_voxels),
        'cellprob_range': (float(cellprob.min()), float(cellprob.max())),
    }


def _free_gpu() -> None:
    """Release GPU memory between model runs."""
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _resolve_model_spec(spec: Any) -> Tuple[str, str, Optional[str]]:
    """
    Resolve a model spec to (display_name, model_source, custom_model_path).

    A spec may be:
      - a pretrained name in PRETRAINED_MODELS -> ('cpsam', 'cpsam', None)
      - a path to a custom .pt file -> (stem, 'custom', path)
      - a (display_name, name_or_path) pair -> honours the given display name
      - a dict with keys {'name', 'source', 'path'}
    """
    if isinstance(spec, (tuple, list)) and len(spec) == 2:
        display_name, value = spec
        _, source, path = _resolve_model_spec(value)
        return str(display_name), source, path

    if isinstance(spec, dict):
        source = spec.get('source')
        path = spec.get('path') or spec.get('custom_model_path')
        name = spec.get('name')
        if source is None:
            _, source, path = _resolve_model_spec(path or name)
        if name is None:
            name = Path(path).stem if path else source
        return str(name), source, path

    text = str(spec)
    if text in PRETRAINED_MODELS:
        return text, text, None
    # Anything not a known pretrained name is treated as a custom model path.
    return Path(text).stem, 'custom', text


def compare_nuclei_models(
    image: np.ndarray,
    model_names: Optional[List[Any]] = None,
    normalize: Union[bool, Dict[str, Any]] = True,
    **seg_kwargs: Any,
) -> Dict[str, Dict[str, Any]]:
    """
    Segment the same crop with several models for comparison.

    Each model runs a full mask computation, so pass a small crop. Per-model
    failures (e.g. weight download error, missing custom file, GPU OOM) are
    caught and recorded rather than aborting the whole comparison.

    Parameters
    ----------
    image : np.ndarray
        Nuclei crop, (Z, Y, X) or (Y, X).
    model_names : list, optional
        Models to compare. Defaults to ['cpsam', 'cpsam_v2', 'cpdino']. Each
        entry may be a pretrained name in PRETRAINED_MODELS, a path to a custom
        .pt file, or a (display_name, name_or_path) pair. See _resolve_model_spec.
    normalize : bool or dict
        Normalization passed to segment_nuclei. Use the same setting as the
        main run for a fair comparison.
    **seg_kwargs
        Extra segment_nuclei parameters (diameter, flow_threshold,
        cellprob_threshold, anisotropy, min_size, use_gpu, do_3d, ...).
        model_source, custom_model_path, compute_masks, and label smoothing
        are managed internally and dropped if supplied.

    Returns
    -------
    dict
        Mapping display_name -> {'labels', 'n_objects', 'seconds', 'error',
        'source', 'path'}. On failure 'labels' is None and 'error' holds the
        message.
    """
    import time as _time

    if model_names is None:
        model_names = ['cpsam', 'cpsam_v2', 'cpdino']

    # These are set per-model or forced; ignore if a caller passes them through.
    for managed in ('model_source', 'custom_model_path', 'compute_masks',
                    'label_smooth', 'label_smooth_radius', 'method'):
        seg_kwargs.pop(managed, None)

    results: Dict[str, Dict[str, Any]] = {}
    for spec in model_names:
        name, source, custom_path = _resolve_model_spec(spec)

        # Ensure a unique display key even if two customs share a stem.
        key, dup = name, 2
        while key in results:
            key = f"{name}#{dup}"
            dup += 1

        label = f"{name} [custom]" if source == 'custom' else name
        print(f"\n=== {label} ===")
        t0 = _time.perf_counter()
        try:
            labels, _info = segment_nuclei(
                image,
                method='cpsam',
                model_source=source,
                custom_model_path=custom_path,
                normalize=normalize,
                compute_masks=True,
                label_smooth=False,
                label_smooth_radius=0,
                **seg_kwargs,
            )
            elapsed = _time.perf_counter() - t0
            n_objects = int(labels.max())
            results[key] = {
                'labels': labels, 'n_objects': n_objects, 'seconds': elapsed,
                'error': None, 'source': source, 'path': custom_path,
            }
            print(f"  {n_objects} objects in {elapsed:.1f}s")
        except Exception as exc:  # noqa: BLE001 - report, do not abort
            elapsed = _time.perf_counter() - t0
            results[key] = {
                'labels': None, 'n_objects': 0, 'seconds': elapsed,
                'error': str(exc), 'source': source, 'path': custom_path,
            }
            logger.warning("Model %s failed: %s", key, exc)
            print(f"  FAILED: {exc}")
        finally:
            _free_gpu()

    return results
