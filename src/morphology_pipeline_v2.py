"""Notebook H v2: cell morphology pipeline (a copy of morphology_pipeline.py).

Changes from the original: the shape embedding holds shape only -- form
(elongation, flatness, sphericity, solidity) replaces the orientation and
polarity groups, whose pose and tissue context stay out of it; curvature,
SPHARM and Zernike features are rotation- and size-invariant
(src/shape_descriptors.py) and measured on cells resampled by their shape
(no 2 um terraces); apico-basal polarity is read along the local
tissue normal and kept, like pose, out of the embedding; the autoencoder sees
every cell turned into its own principal axes, embeds it the same for the four
half turns those axes allow, reports a held-out loss and can be saved and
applied frozen to other datasets; per-cell features keep one row per cell,
NaN where they fail.
"""

import os
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import tifffile
from scipy import ndimage
from skimage import measure
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm

import shape_descriptors as sd

# Process pools (mesh features): one worker count for every step.  joblib
# reuses one loky executor; resizing it between steps (60 workers, then 8)
# can leave a shutdown sentinel in its queue that stops a worker while jobs
# wait -- "A worker stopped while some jobs were given to the executor".
POOL_WORKERS = min(32, os.cpu_count() or 1)
# Threads for per-cell numpy / scipy work, which releases the GIL (masks,
# grids): no worker start-up, nothing pickled
THREAD_WORKERS = min(16, os.cpu_count() or 1)

# The shape groups an embedding can hold: (flag of shape_groups, attribute, name)
SHAPE_GROUPS = (('use_spectral', 'spectral_features', 'Spectral'),
                ('use_autoencoder', 'autoencoder_embeddings', 'Autoencoder'),
                ('use_curvature', 'curvature_features', 'Curvature'),
                ('use_zernike', 'zernike_features', 'Zernike'),
                ('use_fractal', 'fractal_features', 'Fractal'),
                ('use_form', 'form_features', 'Form'),
                ('use_spharm', 'spharm_features', 'SPHARM'),
                ('use_process', 'process_features', 'Process'))


def report(name: str, text: str) -> None:
    """One result line, aligned with the workspace lines (``Masks      : ...``)."""
    print(f'{name:<10} : {text}')


def cells(n: int) -> str:
    """``1 cell``, ``3 cells``."""
    return f'{n} cell' + ('' if n == 1 else 's')


def progress(items, desc: str, total: Optional[int] = None):
    """A progress bar shown only for steps longer than a second, cleared
    when done."""
    return tqdm(items, desc=desc, total=total, leave=False, delay=1.0)


def pool_workers(n_jobs: int) -> int:
    """Workers of a process pool: 1 for ``n_jobs == 1``, else
    :data:`POOL_WORKERS` (never resized between steps)."""
    return 1 if n_jobs == 1 else POOL_WORKERS


def map_cells(fn: Callable, items: list, desc: str, n_jobs: int = -1) -> list:
    """``fn(item)`` for every item in order: on threads, or one by one for
    ``n_jobs == 1``.

    On threads BLAS runs single-threaded: OpenBLAS entered from several
    threads at once with threads of its own kills the interpreter (an access
    violation, e.g. in the matmul of canonical_grid at 96^3).
    """
    if n_jobs == 1:
        return [fn(item) for item in progress(items, desc)]
    with threadpool_limits(limits=1, user_api='blas'):
        with ThreadPoolExecutor(THREAD_WORKERS) as pool:
            return list(progress(pool.map(fn, items), desc, total=len(items)))


def isotropic_mask(mask: np.ndarray, spacing: Tuple[float, float, float],
                   target: float, smooth_sigma: float = 0.0) -> np.ndarray:
    """A cell mask resampled to cubic voxels, by its shape.

    :func:`shape_descriptors.isotropic_shape`: the signed distance is
    interpolated, so between the planes of a coarse Z step the outlines blend
    into each other instead of standing in terraces.

    Parameters
    ----------
    mask : ndarray
        Binary mask, (z, y, x).
    spacing : tuple of float
        Its voxel size (z, y, x) in um.
    target : float
        Edge of the cubic output voxels in um.
    smooth_sigma : float
        Gaussian smoothing of the distance in output voxels (0 = none).

    Returns
    -------
    ndarray
        uint8 mask on the cubic grid.
    """
    return sd.isotropic_shape(mask, spacing, target, smooth_sigma)


def fit_to_cube(mask: np.ndarray, spacing: Tuple[float, float, float],
                size: int) -> np.ndarray:
    """A cell scaled uniformly into a ``size``^3 grid, centred.

    The longest physical extent of the cell spans the grid less one voxel on
    either side; the other axes keep their proportion to it, so the grid
    holds the cell's shape in um whatever the voxel size of *mask*.

    Parameters
    ----------
    mask : ndarray
        Binary mask, (z, y, x).
    spacing : tuple of float
        Its voxel size (z, y, x) in um.
    size : int
        Edge of the output grid in voxels.

    Returns
    -------
    ndarray
        float32 grid with values in [0, 1] (all 0 for an empty mask).
    """
    grid = np.zeros((size, size, size), np.float32)
    hit = np.argwhere(mask)
    if len(hit) == 0:
        return grid
    lo, hi = hit.min(axis=0), hit.max(axis=0) + 1
    cell = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32)
    voxel = max(n * s for n, s in zip(cell.shape, spacing)) / (size - 2)
    scaled = ndimage.zoom(cell, [s / voxel for s in spacing], order=1,
                          mode='grid-constant', grid_mode=True)[:size, :size, :size]
    offset = [(size - n) // 2 for n in scaled.shape]
    grid[tuple(slice(o, o + n) for o, n in zip(offset, scaled.shape))] = \
        np.clip(scaled, 0, 1)
    return grid


def _encode_grids(model, grids: np.ndarray, use_gpu: bool = True,
                  batch_size: int = 32) -> np.ndarray:
    """Latents of *grids* by an autoencoder: the mean over the four half turns
    of every grid (the signs of a cell's principal axes are a guess)."""
    grids = np.asarray(grids, np.float32)
    expected = getattr(model, 'input_size', grids.shape[1])
    if grids.shape[1] != expected:
        raise ValueError(f'The autoencoder expects {expected}^3 grids, these are '
                         f'{grids.shape[1]}^3 -- prepare_masks_for_autoencoder('
                         f'target_size={expected})')
    device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
    model = model.to(device).eval()
    data = torch.from_numpy(grids).unsqueeze(1)
    out = []
    with torch.no_grad():
        for start in range(0, len(data), batch_size):
            batch = data[start:start + batch_size].to(device)
            latents = [model.encode(torch.flip(batch, dims) if dims else batch)
                       for dims in _HALF_TURNS]
            out.append(torch.stack(latents).mean(dim=0).cpu().numpy())
    return np.concatenate(out)


def _frozen_autoencoder(checkpoint: Dict) -> Tuple[nn.Module, Dict]:
    """The network of a saved autoencoder in eval mode, and its grid size,
    latent size, alignment and loss (BCE in files saved before the loss was
    recorded)."""
    config = {'latent_dim': int(checkpoint['latent_dim']),
              'input_size': int(checkpoint['input_size']),
              'aligned': bool(checkpoint['aligned']),
              'loss': str(checkpoint.get('loss', 'bce'))}
    model = Voxel3DAutoencoder(latent_dim=config['latent_dim'], input_size=config['input_size'])
    model.load_state_dict(checkpoint['state_dict'])
    return model.eval(), config


def _standardise_and_reduce(values: np.ndarray, transform: Dict) -> np.ndarray:
    """*values* standardised and projected onto the principal axes of a fitted
    transform (``mean``, ``scale`` of the standardisation, ``pca_mean``,
    ``components`` of the PCA) -- as fitted, nothing refitted."""
    return (((values - transform['mean']) / transform['scale'] - transform['pca_mean'])
            @ transform['components'].T)


def _first_sd(pca: PCA) -> float:
    """SD of the first component of a group's fitted PCA (its first singular
    value over sqrt(n - 1)), by which the group's block is divided; 1 for a
    group without spread (below the threshold at which StandardScaler takes a
    column for constant), which then stays as small as it is."""
    first = float(np.sqrt(max(float(pca.explained_variance_[0]), 0.0)))
    return first if first > 10 * np.finfo(float).eps else 1.0


def _tensors(value):
    """*value* with its arrays as tensors, recursively: what
    ``torch.load(weights_only=True)`` reads back without running code."""
    if isinstance(value, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(value))
    if isinstance(value, dict):
        return {key: _tensors(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_tensors(item) for item in value]
    return value.item() if isinstance(value, np.generic) else value


def _arrays(value):
    """The inverse of :func:`_tensors`: tensors back to arrays."""
    if isinstance(value, torch.Tensor):
        return value.numpy()
    if isinstance(value, dict):
        return {key: _arrays(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_arrays(item) for item in value]
    return value


class MorphologyPipeline:

    def __init__(self, config):
        self.config = config
        self.labels = None
        self.metadata = None
        self.intensity_img = None
        self.individual_masks = []
        self.mask_spacing = None  # um voxel of individual_masks (None: the image's)
        self.meshes = []
        self.voxel_grids = None  # For morphology (from voxelized meshes)
        self.autoencoder_masks = None  # For autoencoder (from original masks)
        self.spectral_features = None
        self.curvature_features = None
        self.zernike_features = None
        self.fractal_features = None
        self.orientation_features = None
        self.spharm_features = None
        self.polarity_features = None
        self.form_features = None      # shape: elongation, flatness, sphericity, solidity
        self.pose_features = None      # how the long axis lies -- never in the embedding
        self.spharm_residual = None    # misfit of the radial function (not star-shaped)
        self.process_features = None   # thickness spectrum and skeleton (processes)
        self.cell_polarity = None      # apico-basal build along the tissue normal
        self.cell_extent_um = None     # bottom and top along the normal, from the centroid
        self.cell_centroids_um = None  # (z, y, x) in the image, from the masks
        self.tissue_coordinates = None  # depth below the local surface, spacing, neighbours
        self.tissue_normals = None     # each cell's "up": the local normal of the cell layer
        self.autoencoder_embeddings = None
        self.combined_features = None
        self.pca_features = None
        self.umap_features = None
        self.cluster_labels = None
        self.scaler = None
        self.pca_model = None
        self.embedding_transforms = None  # per group: fill values, standardisation, PCA
        self.feature_settings = {}        # how the cells were measured (shape space)
        self.umap_model = None
        self.autoencoder_model = None
        self.autoencoder_config = None   # latent_dim, input_size, aligned
        self.autoencoder_losses = None   # {'train': [...], 'val': [...]} per epoch
        self.autoencoder_val_cells = None
        self.autoencoder_aligned = True
        self.spatial_graph = None
        self.classification_labels = None
        self.class_mapping = None
        self.label_train_indices = None
        self.label_val_indices = None
        self.label_test_indices = None
        self.conditional_autoencoder_model = None
        self.predicted_classes = None
        self.class_confidences = None
        self.anomaly_scores = None

    def _mask_voxel_size(self, raw: bool = False) -> Tuple[float, float, float]:
        """Voxel size (z, y, x) in um of the individual masks: the image's for
        the masks as extracted (*raw*), the cubic voxels of
        :meth:`preprocess_masks` once it ran."""
        if not raw and self.mask_spacing is not None:
            return tuple(self.mask_spacing)
        return tuple(float(v) for v in
                     getattr(self, 'original_voxel_spacing', (1.0, 1.0, 1.0)))

    def _new_masks(self) -> None:
        """Freshly extracted masks: at the image's voxel size, no snapshot of
        older ones."""
        self.mask_spacing = None
        self.__dict__.pop('original_masks_for_autoencoder', None)

    def get_label_ids(self) -> List[int]:
        """
        Extract label IDs from individual_masks, handling both formats.

        Returns
        -------
        List[int]
            List of label IDs in order
        """
        label_ids = []
        for item in self.individual_masks:
            if len(item) == 5:
                label_id, _, _, _, _ = item  # Multi-dataset format
            elif len(item) == 3:
                label_id, _, _ = item  # Single-dataset with bbox
            else:
                label_id, _ = item  # Single-dataset without bbox
            label_ids.append(label_id)
        return label_ids

    def cell_positions_um(self) -> np.ndarray:
        """Cell centroids (x, y, z) in um -- :meth:`_get_cell_positions` is in
        XY pixels (Z scaled to them)."""
        xy = float(getattr(self, 'original_voxel_spacing', (1.0, 1.0, 1.0))[2])
        return self._get_cell_positions() * xy

    def _cell_rows(self, fn: Callable, width: int, desc: str, n_jobs: int = -1,
                   surface: bool = False, min_voxels: int = 27,
                   raw: bool = False) -> np.ndarray:
        """One row of *width* features per cell, in the order of the cells.

        *fn* takes ``(mask, spacing)`` -- or ``(mask, spacing, vertices,
        faces)`` with *surface* -- on the current masks, or with *raw* on the
        masks as extracted (the image's voxel size, before preprocessing); a
        cell whose features fail (no surface, fewer than *min_voxels* voxels)
        gets NaN, never zeros that read as values.
        """
        masks = self.individual_masks
        if raw and hasattr(self, 'original_masks_for_autoencoder'):
            masks = self.original_masks_for_autoencoder
        spacing = self._mask_voxel_size(raw=raw)
        meshes = dict(self.meshes) if surface else {}

        def row(item):
            label_id, mask = item[0], item[1]
            try:
                if np.count_nonzero(mask) < min_voxels:
                    raise ValueError('too few voxels')
                if surface:
                    mesh = meshes.get(label_id)
                    if mesh is None:
                        raise ValueError('no surface')
                    values = fn(mask, spacing, mesh['vertices'], mesh['faces'])
                else:
                    values = fn(mask, spacing)
                values = np.asarray(values, float)
                return values if values.shape == (width,) else np.full(width, np.nan)
            except Exception:
                return np.full(width, np.nan)

        rows = map_cells(row, masks, desc, n_jobs)
        return np.vstack(rows) if rows else np.empty((0, width))

    def _per_cell(self, rows_by_mesh: np.ndarray) -> np.ndarray:
        """Rows computed per mesh (in ``self.meshes`` order), placed at their
        cells; cells without a mesh get NaN."""
        index = {label_id: i for i, (label_id, _mesh) in enumerate(self.meshes)}
        out = np.full((len(self.individual_masks), rows_by_mesh.shape[1]), np.nan)
        for i, item in enumerate(self.individual_masks):
            j = index.get(item[0])
            if j is not None:
                out[i] = rows_by_mesh[j]
        return out

    def _get_cell_positions(self) -> np.ndarray:
        """Compute cell centroid positions in physical coordinates.

        Z coordinates are scaled by ``original_anisotropy`` so that
        distances in the returned array are isotropic.

        Returns
        -------
        np.ndarray
            (N, 3) array of (x, y, z) positions in physical units.
        """
        aniso = getattr(self, 'original_anisotropy', 1.0)

        # Try metadata first (support multiple column naming conventions)
        if self.metadata is not None:
            cols = self.metadata.columns

            # Detect ID column
            id_col = None
            for candidate in ('label_id', 'cell_id'):
                if candidate in cols:
                    id_col = candidate
                    break

            # Detect position columns
            xcol = ycol = zcol = None
            for xc, yc, zc in [
                ('position_x', 'position_y', 'position_z'),
                ('centroid_x', 'centroid_y', 'centroid_z'),
                ('cell_centroid_x', 'cell_centroid_y', 'cell_centroid_z'),
            ]:
                if xc in cols:
                    xcol, ycol, zcol = xc, yc, zc
                    break

            if id_col is not None and xcol is not None:
                # One row per cell, in the order of the cells (the table's own
                # order and extra rows must not shift positions onto other cells)
                rows = self.metadata.drop_duplicates(id_col).set_index(id_col)
                positions = rows.reindex(self.get_label_ids())[[xcol, ycol, zcol]]
                if not positions.isna().any().any():
                    positions = positions.values.astype(float)
                    positions[:, 2] *= aniso
                    return positions

        # Fall back to bounding-box centroids
        if not self.individual_masks:
            raise ValueError("No individual masks available for position computation.")

        positions = []
        for item in self.individual_masks:
            if len(item) == 5:
                _, _, bbox, _, _ = item
            elif len(item) == 3:
                _, _, bbox = item
            else:
                raise ValueError(
                    "Cannot compute positions: masks have no bounding boxes.")
            z_min, z_max, y_min, y_max, x_min, x_max = bbox
            positions.append([
                (x_min + x_max) / 2.0,
                (y_min + y_max) / 2.0,
                (z_min + z_max) / 2.0 * aniso,
            ])
        return np.array(positions)

    def load_masks(self, path: str) -> np.ndarray:
        """Read the cell labels.

        The voxel size is the Z step of the file's ImageJ metadata (XY 1), or
        isotropic 1 -- notebook H sets the image's afterwards
        (``morphology_inputs.apply_voxel_spacing``).
        """
        with tifffile.TiffFile(path) as tif:
            self.labels = tif.asarray()
            imagej = getattr(tif, 'imagej_metadata', None) or {}
        try:
            voxel_size_z = float(imagej.get('spacing', 1.0))
        except (TypeError, ValueError):
            voxel_size_z = 1.0
        self.original_voxel_spacing = (voxel_size_z, 1.0, 1.0)
        self.original_anisotropy = voxel_size_z
        return self.labels

    def load_multi_dataset_masks(self, datasets: list, napari_viewer=None) -> dict:
        """
        Load multiple datasets and combine into single analysis.

        Parameters
        ----------
        datasets : list of dict
            Each dict contains 'mask_path', 'dataset_label', optional 'metadata_path',
            and 'load_in_napari' flag
        napari_viewer : napari.Viewer, optional
            Napari viewer instance to load labels into

        Returns
        -------
        dict
            Combined information with 'labels', 'metadata', 'dataset_info'
        """
        all_individual_masks = []
        all_metadata_dfs = []
        dataset_info = []

        for dataset_idx, dataset in enumerate(datasets):
            mask_path = dataset['mask_path']
            dataset_label = dataset['dataset_label']
            metadata_path = dataset.get('metadata_path')
            labels = tifffile.imread(mask_path)

            if dataset.get('load_in_napari', False) and napari_viewer is not None:
                layer = napari_viewer.add_labels(labels, name=f"{dataset_label}_labels",
                                                 opacity=0.5)
                layer._update_thumbnail = lambda: None     # napari 3D thumbnail bug

            # Cells of this dataset, ids prefixed with its name
            dataset_masks = [(f"{dataset_label}_cell{label_id}", mask, bbox,
                              dataset_idx, dataset_label)
                             for label_id, mask, bbox in self.extract_individual_masks(labels)]
            all_individual_masks.extend(dataset_masks)

            if metadata_path:
                meta_df = pd.read_csv(metadata_path)
                meta_df['dataset_id'] = dataset_idx
                meta_df['dataset_label'] = dataset_label
                id_col = next((c for c in ('cell_id', 'label_id', 'label')
                               if c in meta_df.columns), None)
                if id_col is not None:
                    meta_df['cell_id'] = meta_df[id_col].apply(
                        lambda x: f"{dataset_label}_cell{x}")
                all_metadata_dfs.append(meta_df)

            dataset_info.append({
                'index': dataset_idx,
                'label': dataset_label,
                'mask_path': mask_path,
                'metadata_path': metadata_path,
                'n_cells': len(dataset_masks),
                'shape': labels.shape
            })

        self.individual_masks = all_individual_masks
        self.dataset_shapes = {info['index']: info['shape'] for info in dataset_info}
        self._new_masks()
        if all_metadata_dfs:
            self.metadata = pd.concat(all_metadata_dfs, ignore_index=True)
        else:
            self.metadata = pd.DataFrame(
                [{'cell_id': cell_id, 'dataset_id': dataset_idx, 'dataset_label': label}
                 for cell_id, _, _, dataset_idx, label in all_individual_masks])

        return {
            'n_cells': len(all_individual_masks),
            'n_datasets': len(datasets),
            'dataset_info': dataset_info,
            'metadata': self.metadata
        }

    def load_metadata(self, path: Optional[str]) -> Optional[pd.DataFrame]:
        """Read the per-cell table (None for no path)."""
        if path is None or path == '':
            return None
        self.metadata = pd.read_csv(path)
        return self.metadata

    def load_intensity(self, path: Optional[str]) -> Optional[np.ndarray]:
        if path is None or path == '':
            print("No intensity image provided")
            return None

        print(f"Loading intensity image from: {path}")
        self.intensity_img = tifffile.imread(path)
        print(f"  Shape: {self.intensity_img.shape}")
        print(f"  Dtype: {self.intensity_img.dtype}")

        return self.intensity_img

    def extract_individual_masks(self, labels: Optional[np.ndarray] = None, n_jobs: int = -1,
                                 save_to_disk: bool = True, cache_dir: str = None
                                 ) -> List[Tuple[int, np.ndarray, tuple]]:
        """Every cell as ``(label_id, mask, bbox)``: its binary uint8 mask in
        its bounding box padded by 5 voxels, bbox ``(z0, z1, y0, y1, x0, x1)``.

        The boxes come from one pass over the labels (``find_objects``);
        *n_jobs*, *save_to_disk* and *cache_dir* are kept for older callers.
        """
        if labels is None:
            labels = self.labels
        self._new_masks()
        padding = 5
        masks = []
        for label_id, box in enumerate(ndimage.find_objects(labels), start=1):
            if box is None:
                continue
            lo = [max(0, s.start - padding) for s in box]
            hi = [min(n, s.stop + padding) for s, n in zip(box, labels.shape)]
            roi = labels[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            masks.append((label_id, (roi == label_id).astype(np.uint8),
                          (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])))
        self.individual_masks = masks
        return self.individual_masks

    def preprocess_masks(self, target_spacing: float, smooth_sigma: float = 0.5, n_jobs: int = -1) -> List[Tuple[int, np.ndarray]]:
        """Resample every cell mask to cubic voxels and smooth it.

        The shape features then measure the cell in um, not in voxels of the
        anisotropic image.  Always starts from the masks as extracted (kept for
        the autoencoder), so a re-run never smooths twice.

        Parameters
        ----------
        target_spacing : float
            Edge of the cubic voxels in um; 0 or less: the finest axis of the
            image.
        smooth_sigma : float
            Gaussian smoothing in cubic voxels (0 = none).
        n_jobs : int
            Parallel jobs.
        """
        spacing = self._mask_voxel_size(raw=True)
        target = float(target_spacing) if target_spacing and target_spacing > 0 \
            else min(spacing)

        # The masks as extracted: the autoencoder's input and every re-run's start
        if not hasattr(self, 'original_masks_for_autoencoder'):
            self.original_masks_for_autoencoder = list(self.individual_masks)

        def resample(item):
            # (label_id, mask, ...): bbox and dataset fields carried along
            return (item[0], isotropic_mask(item[1], spacing, target, smooth_sigma)) \
                + tuple(item[2:])

        self.individual_masks = map_cells(
            resample, self.original_masks_for_autoencoder, 'Resampling masks', n_jobs)
        self.mask_spacing = (target, target, target)
        self.feature_settings.update(target_spacing_um=target, smooth_sigma=float(smooth_sigma))
        self.voxel_grids = None
        smoothing = f'smoothed {smooth_sigma:g} voxel' if smooth_sigma > 0 else 'not smoothed'
        report('Masks', f'{cells(len(self.individual_masks))} on {target:g} um cubes, '
                        f'{smoothing} (image Z {spacing[0]:.4g}, Y {spacing[1]:.4g}, '
                        f'X {spacing[2]:.4g} um)')
        return self.individual_masks

    def extract_meshes(self, n_jobs: int = -1) -> List[Tuple[int, object]]:
        """Surface mesh of every cell mask, vertices in um in (z, y, x) order."""
        spacing = self._mask_voxel_size()
        self.voxel_grids = None

        def extract_single_mesh(item):
            label_id, mask = item[0], item[1]
            try:
                verts, faces, normals, values = measure.marching_cubes(
                    mask, level=0.5, spacing=spacing)
            except Exception:
                return (label_id, None)  # Failed
            if len(verts) < 4 or len(faces) < 1:
                return (label_id, None)  # Degenerate mesh
            return (label_id, {'vertices': verts, 'faces': faces,
                               'label_id': label_id, 'spacing': spacing})

        results = map_cells(extract_single_mesh, self.individual_masks,
                            'Surface meshes', n_jobs)
        self.meshes = [(label_id, mesh) for label_id, mesh in results if mesh is not None]
        failed = len(results) - len(self.meshes)
        report('Meshes', f'{len(self.meshes)} cell surfaces'
                         + (f' ({cells(failed)} gave none)' if failed else ''))
        return self.meshes

    def voxelize_meshes(self, grid_size: int, n_jobs: int = -1) -> np.ndarray:
        """Solid ``grid_size``^3 grids of the cells with a mesh (Zernike input).

        Each cell's mask scaled uniformly into the grid in um (see
        :func:`fit_to_cube`): aspect kept, centred, filled.
        """
        spacing = self._mask_voxel_size()
        masks = {item[0]: item[1] for item in self.individual_masks}

        def voxelize_single(entry):
            label_id, _mesh = entry
            return (fit_to_cube(masks[label_id], spacing, grid_size) > 0.5).astype(np.float32)

        self.voxel_grids = np.array(map_cells(voxelize_single, self.meshes,
                                              f'{grid_size}^3 grids', n_jobs))
        return self.voxel_grids

    def prepare_masks_for_autoencoder(self, target_size: int = 64, n_jobs: int = -1,
                                      use_current_masks: bool = False,
                                      align: bool = True) -> np.ndarray:
        """Every cell as a ``target_size``^3 grid for the autoencoder.

        Parameters
        ----------
        target_size : int
            Edge of the grids in voxels.
        n_jobs : int
            1 = one by one, else on threads.
        use_current_masks : bool
            The current individual_masks instead of the masks as extracted
            (before Preprocessing) -- multi-condition analysis.
        align : bool
            Turn each cell into its principal axes first
            (:func:`shape_descriptors.canonical_grid`): the embedding then
            learns shape, not how the cell lies in the tissue.  False: the
            cell as it lies (:func:`fit_to_cube`).

        Returns
        -------
        ndarray
            (n_cells, target_size, target_size, target_size); aspect kept,
            size normalised; a cell that fails is left empty.
        """
        raw = hasattr(self, 'original_masks_for_autoencoder') and not use_current_masks
        masks_to_use = self.original_masks_for_autoencoder if raw else self.individual_masks
        spacing = self._mask_voxel_size(raw=raw)
        to_grid = sd.canonical_grid if align else fit_to_cube

        def prepare_single_mask(item):
            try:
                return to_grid(item[1], spacing, target_size), True
            except Exception:
                return np.zeros((target_size,) * 3, np.float32), False

        results = map_cells(prepare_single_mask, masks_to_use, 'Autoencoder input', n_jobs)
        self.autoencoder_masks = np.array([grid for grid, _ok in results])
        self.autoencoder_aligned = bool(align)
        failed = sum(not ok for _grid, ok in results)
        source = 'masks as extracted' if raw else 'current masks'
        pose = 'turned into their principal axes, ' if align else 'as they lie, '
        report('AE input', f'{cells(len(results))} in {target_size}^3 grids, {pose}'
                           f'aspect kept ({source}: Z {spacing[0]:.4g}, '
                           f'Y {spacing[1]:.4g}, X {spacing[2]:.4g} um)'
                           + (f' -- {failed} failed, left empty' if failed else ''))
        return self.autoencoder_masks

    def compute_spectral_features(self, n_eigenvalues: int, normalization: str = 'areaindex', n_jobs: int = -1) -> np.ndarray:
        try:
            import robust_laplacian
            use_robust = True
        except ImportError:
            use_robust = False

        def compute_single_spectral(label_id, mesh, n_eigenvalues, normalization, use_robust):
            try:
                verts = mesh['vertices']
                faces = mesh['faces']

                if use_robust:
                    L, M = robust_laplacian.mesh_laplacian(verts, faces)

                    # Solve eigenvalue problem using sparse solver
                    import scipy.sparse.linalg as sla
                    try:
                        eigenvalues_all, eigenvectors = sla.eigsh(
                            L, k=min(n_eigenvalues+1, len(verts)-2), M=M, sigma=0, which='LM'
                        )
                        eigenvalues = np.real(eigenvalues_all[1:])  # Skip first trivial eigenvalue

                        # Pad if fewer eigenvalues than requested
                        if len(eigenvalues) < n_eigenvalues:
                            eigenvalues = np.pad(eigenvalues, (0, n_eigenvalues - len(eigenvalues)))
                        else:
                            eigenvalues = eigenvalues[:n_eigenvalues]

                    except Exception as sparse_error:
                        # Fallback to dense solver
                        L_dense = L.toarray()
                        M_dense = M.toarray()
                        eigenvalues_all, eigenvectors = np.linalg.eigh(L_dense, M_dense)
                        eigenvalues = np.real(eigenvalues_all[1:n_eigenvalues+1])

                    # Normalization
                    if normalization == 'area':
                        area = np.sum(M.diagonal())
                        eigenvalues = eigenvalues * area
                    elif normalization == 'index':
                        indices = np.arange(1, len(eigenvalues) + 1)
                        eigenvalues = eigenvalues / indices
                    elif normalization == 'areaindex':
                        area = np.sum(M.diagonal())
                        indices = np.arange(1, len(eigenvalues) + 1)
                        eigenvalues = eigenvalues * area / indices

                else:
                    # Fallback: Use cotangent Laplacian
                    import sys
                    from pathlib import Path
                    sys.path.insert(0, str(Path(__file__).parent.parent / 'notebooks'))
                    from shape_analysis_utils import compute_cotangent_laplacian
                    import scipy.sparse.linalg as sla

                    L, M = compute_cotangent_laplacian(verts, faces)

                    # Solve eigenvalue problem
                    try:
                        eigenvalues_all, eigenvectors = sla.eigsh(
                            L, k=min(n_eigenvalues+1, len(verts)-2), M=M, sigma=0, which='LM'
                        )
                        eigenvalues = np.real(eigenvalues_all[1:])

                        if len(eigenvalues) < n_eigenvalues:
                            eigenvalues = np.pad(eigenvalues, (0, n_eigenvalues - len(eigenvalues)))
                        else:
                            eigenvalues = eigenvalues[:n_eigenvalues]
                    except:
                        L_dense = L.toarray()
                        M_dense = M.toarray()
                        eigenvalues_all, eigenvectors = np.linalg.eigh(L_dense, M_dense)
                        eigenvalues = np.real(eigenvalues_all[1:n_eigenvalues+1])

                    # Compute area for normalization (vectorized)
                    v0 = verts[faces[:, 0]]
                    v1 = verts[faces[:, 1]]
                    v2 = verts[faces[:, 2]]
                    cross_products = np.cross(v1 - v0, v2 - v0)
                    area = 0.5 * np.linalg.norm(cross_products, axis=1).sum()

                    # Normalization
                    if normalization == 'area':
                        eigenvalues = eigenvalues * area
                    elif normalization == 'index':
                        indices = np.arange(1, len(eigenvalues) + 1)
                        eigenvalues = eigenvalues / indices
                    elif normalization == 'areaindex':
                        indices = np.arange(1, len(eigenvalues) + 1)
                        eigenvalues = eigenvalues * area / indices

                return eigenvalues

            except Exception as e:
                return np.zeros(n_eigenvalues)

        if n_jobs == 1:
            spectral_features = [
                compute_single_spectral(label_id, mesh, n_eigenvalues, normalization, use_robust)
                for label_id, mesh in progress(self.meshes, 'Spectral')]
        else:
            from joblib import Parallel, delayed
            import psutil

            # About 500 MB per worker for the eigenvalue problem
            available_ram_gb = psutil.virtual_memory().available / (1024**3)
            workers = max(1, min(pool_workers(n_jobs), int(available_ram_gb / 0.5)))
            spectral_features = Parallel(n_jobs=workers, backend='loky', batch_size='auto')(
                delayed(compute_single_spectral)(label_id, mesh, n_eigenvalues, normalization, use_robust)
                for label_id, mesh in progress(self.meshes, 'Spectral'))
        spectral_features = np.array(spectral_features, dtype=float)
        spectral_features[np.all(spectral_features == 0, axis=1)] = np.nan
        self.spectral_features = self._per_cell(spectral_features)
        self.feature_settings.update(spectral_normalization=normalization,
                                     spectral_laplacian='robust' if use_robust else 'cotangent')
        failed_count = int(np.isnan(self.spectral_features).all(axis=1).sum())
        laplacian = '' if use_robust else ', cotangent Laplacian (robust_laplacian not installed)'
        report('Spectral', f'{self.spectral_features.shape[1]} Laplace-Beltrami eigenvalues '
                           f'per cell ({normalization}{laplacian})'
                           + (f' -- {cells(failed_count)} failed, NaN' if failed_count else ''))
        return self.spectral_features

    def compute_curvature_features(self, n_jobs: int = -1, scale_um: float = 1.0) -> np.ndarray:
        """Mean curvature and shape index of every cell surface, by area.

        See :func:`shape_descriptors.surface_curvature`: curvatures read at
        about *scale_um*, scaled by the radius of the ball of equal area (a
        ball has mean curvature 1 whatever its size), and the area fractions of
        cups, ruts, saddles, ridges and caps.  Columns
        ``shape_descriptors.CURVATURE_FEATURES``.
        """
        width = len(sd.CURVATURE_FEATURES)
        self.curvature_features = self._cell_rows(
            lambda _m, _s, v, f: sd.surface_curvature(v, f, scale_um), width,
            'Curvature', n_jobs, surface=True)
        self.feature_settings['curvature_scale_um'] = float(scale_um)
        failed = int(np.isnan(self.curvature_features).all(axis=1).sum())
        report('Curvature', f'mean curvature and shape index at {scale_um:g} um, '
                            f'{width} per cell'
                            + (f' -- {cells(failed)} failed, NaN' if failed else ''))
        return self.curvature_features

    def compute_zernike_features(self, order: int = 10, n_jobs: int = -1) -> np.ndarray:
        """Rotation-invariant 3D Zernike descriptors of every cell volume.

        See :func:`shape_descriptors.zernike_invariants`: one value per (n, l)
        with n - l even, n <= *order* (35 for order 10), free of position,
        rotation and size; computed on the current (cubic) masks.
        """
        pairs = sd.zernike_pairs(order)
        self.zernike_features = self._cell_rows(
            lambda m, sp: sd.zernike_invariants(m, sp, order), len(pairs), 'Zernike', n_jobs)
        failed = int(np.isnan(self.zernike_features).all(axis=1).sum())
        report('Zernike', f'{len(pairs)} rotation-invariant 3D Zernike descriptors per cell '
                          f'(order {order})'
                          + (f' -- {cells(failed)} failed, NaN' if failed else ''))
        return self.zernike_features

    def compute_fractal_dimension(self, n_jobs: int = -1) -> np.ndarray:
        from joblib import Parallel, delayed

        def compute_single_fractal(label_id, mesh):
            try:
                verts = mesh['vertices']

                # Box-counting algorithm - OPTIMIZED
                # Count number of boxes needed at different scales

                # Get bounding box
                min_coords = verts.min(axis=0)
                max_coords = verts.max(axis=0)
                extent = max_coords - min_coords
                max_extent = extent.max()

                if max_extent == 0:
                    return 0.0

                # OPTIMIZED: Vectorized box counting with set-based uniqueness
                scales = np.arange(3, 10)  # Box sizes from 2^-3 to 2^-10
                box_sizes = max_extent / (2.0 ** scales)
                box_counts = np.zeros(len(scales), dtype=int)

                for i, box_size in enumerate(box_sizes):
                    # Discretize vertices into boxes
                    box_indices = ((verts - min_coords) / box_size).astype(np.int32)

                    # OPTIMIZED: Use set of tuples for faster uniqueness (vs np.unique sorting)
                    unique_boxes = len(set(map(tuple, box_indices)))
                    box_counts[i] = unique_boxes

                # Fractal dimension from slope of log-log plot
                if len(box_sizes) > 2:
                    # OPTIMIZED: Vectorized log computation
                    log_sizes = np.log(box_sizes)
                    log_counts = np.log(box_counts)

                    # Linear fit
                    slope, _ = np.polyfit(log_sizes, log_counts, 1)

                    # Fractal dimension is negative slope
                    fractal_dim = -slope
                else:
                    fractal_dim = 0.0

                return fractal_dim

            except Exception:
                return 0.0

        if n_jobs == 1:
            fractal_dims = [compute_single_fractal(label_id, mesh)
                            for label_id, mesh in progress(self.meshes, 'Fractal')]
        else:
            fractal_dims = Parallel(n_jobs=pool_workers(n_jobs), backend='loky',
                                    batch_size='auto')(
                delayed(compute_single_fractal)(label_id, mesh)
                for label_id, mesh in progress(self.meshes, 'Fractal'))

        self.fractal_features = np.array(fractal_dims).reshape(-1, 1)
        failed = int((self.fractal_features == 0).sum())
        report('Fractal', 'box-counting dimension per cell'
                          + (f' -- {cells(failed)} failed, zeros' if failed else ''))
        return self.fractal_features

    def compute_orientation_features(self, n_jobs: int = -1) -> np.ndarray:
        """
        Compute shape orientation features based on moment of inertia tensor.

        For each cell mesh, computes:
        - Principal axes (eigenvectors of inertia tensor)
        - Elongation: (lambda1 - lambda2) / lambda1
        - Flatness: (lambda2 - lambda3) / lambda1
        - Sphericity: lambda3 / lambda1
        - Orientation angles (azimuth, elevation) of principal axis
        - Alignment with XY plane

        Parameters
        ----------
        n_jobs : int
            Number of parallel jobs (-1 for all cores, limited to 8)

        Returns
        -------
        orientation_features : ndarray
            Array of shape (n_cells, 9) with orientation features
        """
        from scipy.linalg import eigh
        from joblib import Parallel, delayed

        if not self.meshes:
            raise ValueError("No meshes available. Run extract_meshes() first.")

        def compute_single_orientation(label_id, mesh):
            """Compute orientation features for a single mesh"""
            vertices = mesh['vertices'][:, ::-1]    # (z, y, x) um -> (x, y, z)

            # Compute centroid
            centroid = vertices.mean(axis=0)

            # Center vertices
            centered = vertices - centroid

            # Compute moment of inertia tensor (covariance matrix)
            inertia_tensor = np.dot(centered.T, centered) / len(vertices)

            # Eigendecomposition (sorted by eigenvalue)
            eigenvalues, eigenvectors = eigh(inertia_tensor)

            # Sort in descending order (largest eigenvalue = principal axis)
            idx = eigenvalues.argsort()[::-1]
            eigenvalues = eigenvalues[idx]
            eigenvectors = eigenvectors[:, idx]

            # Prevent division by zero
            lambda1, lambda2, lambda3 = eigenvalues
            if lambda1 < 1e-10:
                return [label_id, 0, 0, 1, 0, 0, 0, 0, 0]

            # Shape descriptors
            elongation = (lambda1 - lambda2) / lambda1 if lambda1 > 0 else 0
            flatness = (lambda2 - lambda3) / lambda1 if lambda1 > 0 else 0
            sphericity = lambda3 / lambda1 if lambda1 > 0 else 0

            # Principal axis direction (first eigenvector)
            principal_axis = eigenvectors[:, 0]

            # A principal axis is a line -- both signs are the same axis.
            # Azimuth: its direction in the XY plane (radians, 0-pi)
            azimuth = np.arctan2(principal_axis[1], principal_axis[0]) % np.pi

            # Elevation angle from XY plane (radians, 0 to pi/2)
            xy_magnitude = np.sqrt(principal_axis[0]**2 + principal_axis[1]**2)
            elevation = np.arctan2(abs(principal_axis[2]), xy_magnitude)

            # Alignment with XY plane (0 = perpendicular, 1 = parallel)
            xy_alignment = np.abs(np.cos(elevation))

            # Alignment with Z axis (0 = perpendicular, 1 = parallel)
            z_alignment = np.abs(np.sin(elevation))

            return [
                label_id,
                elongation,
                flatness,
                sphericity,
                azimuth,
                elevation,
                xy_alignment,
                z_alignment,
                lambda1 / (lambda1 + lambda2 + lambda3)  # anisotropy
            ]

        if n_jobs == 1:
            orientation_results = [compute_single_orientation(label_id, mesh)
                                   for label_id, mesh in progress(self.meshes, 'Shape axes')]
        else:
            orientation_results = Parallel(n_jobs=pool_workers(n_jobs), backend='loky',
                                           batch_size='auto')(
                delayed(compute_single_orientation)(label_id, mesh)
                for label_id, mesh in progress(self.meshes, 'Shape axes'))

        # Convert to array (drop label_id column)
        self.orientation_features = np.array([r[1:] for r in orientation_results])
        report('Shape axes', 'elongation, flatness, sphericity, azimuth, elevation, '
                             'XY and Z alignment, anisotropy per cell')
        return self.orientation_features

    def compute_form_features(self, n_jobs: int = -1) -> np.ndarray:
        """Overall form of every cell, free of size and pose.

        Columns ``shape_descriptors.FORM_FEATURES``: elongation and flatness
        of the volume's principal spreads, sphericity and solidity of the
        surface.  This is the shape part of the orientation features; the
        embedding uses it instead of them.
        """
        self.form_features = self._cell_rows(sd.form_features, len(sd.FORM_FEATURES),
                                             'Form', n_jobs, surface=True)
        failed = int(np.isnan(self.form_features).all(axis=1).sum())
        report('Form', 'elongation, flatness, sphericity, solidity per cell'
                       + (f' -- {cells(failed)} failed, NaN' if failed else ''))
        return self.form_features

    def compute_process_features(self, n_jobs: int = -1,
                                 step_um: Optional[float] = None,
                                 min_reach_um: float = 1.0) -> np.ndarray:
        """The processes of every cell: how much of it is thin, and its skeleton.

        :func:`shape_descriptors.process_features` on the masks as extracted,
        resampled by their shape to cubic voxels of *step_um* (default half
        the finest image axis: the native pixel is resolved, where the cubes
        of :meth:`preprocess_masks` are too coarse for parts 1 um across).
        Columns ``shape_descriptors.PROCESS_FEATURES``: the share of the
        volume thinner than 1, 2, 3, 4 and 6 um across (openings by balls of
        those diameters -- in um on purpose), the skeleton's endpoints and
        branches, their total length and the longest branch over the
        equivalent radius (*min_reach_um*: how far a branch must reach
        beyond the body to count).  The autoencoder compresses such parts --
        about 1% of a cell's volume -- away; this group measures them.
        """
        step = (sd.fine_step(self._mask_voxel_size(raw=True)) if step_um is None
                else float(step_um))
        self.process_features = self._cell_rows(
            lambda m, sp: sd.process_features(m, sp, step, min_reach_um),
            len(sd.PROCESS_FEATURES), 'Processes', n_jobs, raw=True)
        self.feature_settings.update(process_step_um=step,
                                     process_min_reach_um=float(min_reach_um))
        median = {name: np.nanmedian(values) for name, values
                  in zip(sd.PROCESS_FEATURES, self.process_features.T)}
        failed = int(np.isnan(self.process_features).all(axis=1).sum())
        report('Processes', f"on {step:.3g} um cubes: a median "
                            f"{median['proc_thin_2um']:.1%} of a cell thinner than "
                            f"2 um, {median['proc_endpoints']:.0f} tips on "
                            f"{median['proc_branches']:.0f} branches"
                            + (f' -- {cells(failed)} failed, NaN' if failed else ''))
        return self.process_features

    def compute_pose_features(self, n_jobs: int = -1) -> np.ndarray:
        """How every cell's long axis lies in the image (never in the embedding).

        Columns ``shape_descriptors.POSE_FEATURES``: cos and sin of twice the
        azimuth (an axis has no sign) and the elevation from the XY plane --
        an explanatory variable of its own (alignment to a surface, a vessel,
        the lining), not shape.
        """
        self.pose_features = self._cell_rows(sd.pose_features, len(sd.POSE_FEATURES),
                                             'Pose', n_jobs)
        report('Pose', 'long-axis azimuth (cos 2a, sin 2a) and elevation per cell, '
                       'kept out of the shape embedding')
        return self.pose_features

    def compute_cell_polarity(self, nuclei_labels: Optional[np.ndarray] = None,
                              toward: str = '+z', radius_um: float = 100.0,
                              n_jobs: int = -1) -> np.ndarray:
        """How every cell is built along the tissue's "up" (never in the embedding).

        "Up" is the local normal of the cell layer at the cell
        (:func:`shape_descriptors.tissue_up`, plane fit through the cells
        within *radius_um*), signed towards the tissue surface: *toward*
        ``'+z'`` (higher Z) or ``'-z'``.  Columns
        ``shape_descriptors.POLARITY_FEATURES``: volume balance, base and apex
        breadth, taper, tilt of the short axis, nucleus height and sideways
        offset (NaN without *nuclei_labels*: notebook G's nuclei, which carry
        their cell's label).  Read on the masks as extracted, at the image's
        voxel size.  Also kept: ``cell_centroids_um`` (z, y, x in the image),
        ``tissue_normals`` and ``cell_extent_um`` (bottom and top along the
        normal, from the centroid) -- the input of
        :meth:`compute_tissue_coordinates`.
        """
        direction = {'+z': (1.0, 0.0, 0.0), '-z': (-1.0, 0.0, 0.0)}[toward]
        raw = hasattr(self, 'original_masks_for_autoencoder')
        masks = self.original_masks_for_autoencoder if raw else self.individual_masks
        spacing = self._mask_voxel_size(raw=raw)
        centroids = self._mask_centroids(masks, spacing)
        normals = np.empty_like(centroids)
        for _dataset, mine in self._dataset_groups():
            normals[mine] = sd.tissue_up(centroids[mine], radius_um, direction)
        width = len(sd.POLARITY_FEATURES)

        def row(k):
            item = masks[k]
            try:
                if np.count_nonzero(item[1]) < 27:
                    raise ValueError('too few voxels')
                nucleus = None
                if nuclei_labels is not None and len(item) >= 3 and not isinstance(item[0], str):
                    z0, z1, y0, y1, x0, x1 = item[2]
                    nucleus = nuclei_labels[z0:z1, y0:y1, x0:x1] == item[0]
                return np.concatenate([sd.cell_polarity(item[1], spacing, normals[k], nucleus),
                                       sd.height_extent(item[1], spacing, normals[k])])
            except Exception:
                return np.full(width + 2, np.nan)

        rows = map_cells(row, list(range(len(masks))), 'Polarity', n_jobs)
        rows = np.vstack(rows) if rows else np.empty((0, width + 2))
        self.cell_polarity, self.cell_extent_um = rows[:, :width], rows[:, width:]
        self.tissue_normals, self.cell_centroids_um = normals, centroids
        self.tissue_radius_um = float(radius_um)
        named = dict(zip(sd.POLARITY_FEATURES, self.cell_polarity.T))
        with np.errstate(invalid='ignore'):
            tapered = np.nanmean(named['pol_taper'] < 1) * 100
            tilt = np.degrees(np.arccos(np.clip(np.abs(normals[:, 0]), 0, 1)))
        with_nucleus = int(np.isfinite(named['pol_nucleus_height']).sum())
        report('Polarity', f"along the tissue normal (layer within {radius_um:g} um, surface "
                           f"towards {toward}; normal {np.median(tilt):.0f} deg from Z): "
                           f"volume balance {np.nanmedian(named['pol_volume_balance']):.2f}, "
                           f"narrowing upwards in {tapered:.0f}%"
                           + (f"; nucleus at {np.nanmedian(named['pol_nucleus_height']):.2f} "
                              f"of the height ({cells(with_nucleus)})" if with_nucleus
                              else '; no nuclei'))
        return self.cell_polarity

    def _dataset_groups(self):
        """(dataset, boolean row mask) for every dataset of the cells (one
        unless several were loaded together)."""
        datasets = np.array([item[3] if len(item) == 5 else 0 for item in self.individual_masks])
        return [(d, datasets == d) for d in np.unique(datasets)]

    def _mask_centroids(self, masks, spacing) -> np.ndarray:
        """Centroids (z, y, x) in um in the image, from the masks and their
        bounding boxes (the table's positions where a mask has no box)."""
        fallback = None
        centroids = np.empty((len(masks), 3))
        for k, item in enumerate(masks):
            try:
                corner = np.array(item[2][0::2], float) * np.asarray(spacing, float)
                centroids[k] = sd._voxel_points(item[1], spacing).mean(axis=0) + corner
            except Exception:
                if fallback is None:
                    fallback = self.cell_positions_um()[:, ::-1]
                centroids[k] = fallback[k]
        return centroids

    def _cell_bounds(self, masks) -> Tuple[np.ndarray, np.ndarray]:
        """First and last voxel of every cell along z, y and x in the image
        (``(z_first, z_last, y_first, y_last, x_first, x_last)``, NaN without a
        box) and its number of voxels."""
        bounds = np.full((len(masks), 6), np.nan)
        voxels = np.zeros(len(masks))
        for k, item in enumerate(masks):
            inside = np.asarray(item[1]) > 0
            voxels[k] = np.count_nonzero(inside)
            if len(item) < 3 or not voxels[k]:
                continue
            for axis in range(3):
                others = tuple(a for a in range(3) if a != axis)
                occupied = np.flatnonzero(inside.any(axis=others))
                bounds[k, 2 * axis] = item[2][2 * axis] + occupied[0]
                bounds[k, 2 * axis + 1] = item[2][2 * axis] + occupied[-1]
        return bounds, voxels

    def _volume_shape(self, dataset) -> Optional[Tuple[int, int, int]]:
        """The labels' shape (z, y, x) of *dataset*: its own volume when
        several were loaded together; None when unknown."""
        if any(len(item) == 5 for item in self.individual_masks):
            return (getattr(self, 'dataset_shapes', None) or {}).get(dataset)
        return None if self.labels is None else tuple(self.labels.shape)

    def compute_tissue_coordinates(self, density_radius_um: float = 30.0,
                                   radius_um: Optional[float] = None,
                                   surface_quantile: float = 0.95) -> pd.DataFrame:
        """Where every cell sits in its layer and in the image (needs
        :meth:`compute_cell_polarity`).

        :func:`morphology_continuum.tissue_coordinates`: depth of the centroid
        below the local tissue surface (the upper envelope of the cell tops
        within *radius_um*, default the polarity's layer radius, along the
        normal), distance to the nearest cell, neighbours within
        *density_radius_um*, gap to the nearest cell between equivalent
        spheres.  :func:`morphology_continuum.image_coordinates`: the centroid
        in the image, the empty space between the cell and the nearest face of
        its volume, the tilt of the layer from the optical axis.  Read on the
        masks as extracted, at the image's voxel size.

        Returns
        -------
        DataFrame
            ``label_id`` and the coordinates; also in ``tissue_coordinates``.
        """
        import morphology_continuum as mc

        if self.tissue_normals is None or self.cell_extent_um is None:
            raise ValueError('Run compute_cell_polarity() first')
        radius = radius_um if radius_um is not None else getattr(self, 'tissue_radius_um', 100.0)
        raw = hasattr(self, 'original_masks_for_autoencoder')
        masks = self.original_masks_for_autoencoder if raw else self.individual_masks
        spacing = self._mask_voxel_size(raw=raw)
        bounds, voxels = self._cell_bounds(masks)
        radii = np.where(voxels > 0, np.cbrt(3 * voxels * np.prod(spacing) / (4 * np.pi)), np.nan)
        parts = []
        for dataset, mine in self._dataset_groups():
            layer = mc.tissue_coordinates(self.cell_centroids_um[mine], self.tissue_normals[mine],
                                          self.cell_extent_um[mine, 1], radius, density_radius_um,
                                          surface_quantile, radii_um=radii[mine])
            image = mc.image_coordinates(self.cell_centroids_um[mine], self.tissue_normals[mine],
                                         bounds[mine], self._volume_shape(dataset), spacing)
            part = pd.concat([layer, image], axis=1)
            part.index = np.flatnonzero(mine)
            parts.append(part)
        table = pd.concat(parts).sort_index().reset_index(drop=True)
        table.insert(0, 'label_id', self.get_label_ids())
        self.tissue_coordinates = table
        depth = table['layer_depth_um']
        neighbours = f'n_neighbours_{density_radius_um:g}um'
        report('Tissue', f'centroids {np.nanmedian(depth):.1f} um below the local surface '
                         f'(10-90%: {np.nanpercentile(depth, 10):.1f}-'
                         f'{np.nanpercentile(depth, 90):.1f}); nearest cell '
                         f'{table["nn_distance_um"].median():.1f} um, gap '
                         f'{table["gap_to_neighbour_um"].median():.1f} um; '
                         f'{table[neighbours].median():.0f} neighbours within '
                         f'{density_radius_um:g} um')
        edge = table['edge_gap_um']
        report('Image', (f'{cells(int((edge == 0).sum()))} cut by the edge of the image'
                         if edge.notna().any() else 'edge of the image unknown')
               + f"; layer {table['layer_tilt_deg'].median():.0f} deg from the image plane")
        return table

    def cell_grids(self, indices: Sequence[int], size: int = 64) -> np.ndarray:
        """Chosen cells in their own principal axes
        (:func:`shape_descriptors.canonical_grid`), from the masks as
        extracted -- for galleries."""
        raw = hasattr(self, 'original_masks_for_autoencoder')
        masks = self.original_masks_for_autoencoder if raw else self.individual_masks
        spacing = self._mask_voxel_size(raw=raw)
        return np.stack([sd.canonical_grid(masks[int(i)][1], spacing, size) for i in indices])

    def shape_feature_table(self) -> pd.DataFrame:
        """The named per-cell features (form, pose, curvature, polarity,
        processes, SPHARM misfit) by label id, for the results table."""
        table = pd.DataFrame({'label_id': self.get_label_ids()})
        for attr, names in (('form_features', sd.FORM_FEATURES),
                            ('pose_features', sd.POSE_FEATURES),
                            ('curvature_features', sd.CURVATURE_FEATURES),
                            ('cell_polarity', sd.POLARITY_FEATURES),
                            ('process_features', sd.PROCESS_FEATURES)):
            values = getattr(self, attr, None)
            if values is not None and values.shape[1] == len(names):
                for k, name in enumerate(names):
                    table[name] = values[:, k]
        if self.spharm_residual is not None:
            table['spharm_residual'] = self.spharm_residual
        return table

    def compute_polarity_features(self, use_spatial_graph: bool = True, k_neighbors: int = 10) -> Dict:
        """
        Compute tissue-level polarity features based on orientation alignment.

        Analyzes how cells are oriented relative to:
        - Global tissue mean orientation
        - Local neighborhood orientations
        - Spatial gradients

        Parameters
        ----------
        use_spatial_graph : bool
            If True, use existing spatial graph for neighbors
            If False, compute k-nearest neighbors
        k_neighbors : int
            Number of neighbors for local alignment (if not using spatial graph)

        Returns
        -------
        polarity_dict : dict
            Dictionary containing:
            - 'mean_azimuth': Tissue-level mean orientation angle (radians)
            - 'polarity_strength': Order parameter (0=random, 1=aligned)
            - 'local_alignment': Per-cell alignment with neighbors (array)
            - 'alignment_with_mean': Per-cell alignment with tissue mean (array)
        """
        from scipy.spatial import KDTree

        if self.orientation_features is None:
            raise ValueError("No orientation features available. Run compute_orientation_features() first.")

        # Principal axes are lines (azimuth modulo pi): circular statistics on
        # doubled angles, so both ends of an axis count as one direction
        azimuths = 2 * self.orientation_features[:, 3]

        # Compute mean orientation using circular statistics
        mean_x = np.mean(np.cos(azimuths))
        mean_y = np.mean(np.sin(azimuths))
        mean_azimuth = np.arctan2(mean_y, mean_x)
        if mean_azimuth < 0:
            mean_azimuth += 2 * np.pi

        # Polarity strength (order parameter)
        polarity_strength = np.sqrt(mean_x**2 + mean_y**2)

        # Alignment with tissue mean
        angle_diffs = np.abs(azimuths - mean_azimuth)
        angle_diffs = np.minimum(angle_diffs, 2*np.pi - angle_diffs)  # Handle circular wraparound
        alignment_with_mean = np.cos(angle_diffs)  # 1 = parallel, -1 = perpendicular

        # Get cell positions -- from metadata if available, else from bbox centroids
        positions = self._get_cell_positions()

        # Verify dimensions match
        if len(positions) != len(azimuths):
            print(f"  Warning: {len(positions)} positions for {len(azimuths)} cells -- "
                  f"polarity from the first {min(len(positions), len(azimuths))}")
            n_cells = min(len(positions), len(azimuths))
            positions = positions[:n_cells]
            azimuths = azimuths[:n_cells]

        if use_spatial_graph and self.spatial_graph is not None:
            # Use existing spatial graph (sparse matrix)
            neighbours = 'spatial graph'
            from scipy.sparse import issparse, csr_matrix

            adj = self.spatial_graph
            if not issparse(adj):
                import networkx as nx
                adj = nx.adjacency_matrix(adj)
            adj = adj.tocsr()

            # Vectorized: compute cos(angle_diff) weighted by adjacency
            cos_az = np.cos(azimuths)
            sin_az = np.sin(azimuths)
            # cos(a_i - a_j) = cos(a_i)cos(a_j) + sin(a_i)sin(a_j)
            neighbor_cos_sum = np.array(adj.astype(bool).dot(cos_az)).flatten()
            neighbor_sin_sum = np.array(adj.astype(bool).dot(sin_az)).flatten()
            neighbor_counts = np.array(adj.astype(bool).sum(axis=1)).flatten()

            # local_alignment[i] = mean_j cos(a_i - a_j) where j are neighbors
            local_alignment = np.divide(
                cos_az * neighbor_cos_sum + sin_az * neighbor_sin_sum,
                neighbor_counts,
                out=np.zeros(len(azimuths)),
                where=neighbor_counts > 0
            )
        else:
            # Batch k-NN query (single call instead of per-cell loop)
            neighbours = f'{k_neighbors} nearest cells'
            kdtree = KDTree(positions)
            distances, indices = kdtree.query(positions, k=k_neighbors + 1)
            neighbor_indices = indices[:, 1:]  # (n_cells, k) -- exclude self

            # Vectorized angle difference computation
            neighbor_azimuths = azimuths[neighbor_indices]  # (n_cells, k)
            angle_diffs = np.abs(azimuths[:, None] - neighbor_azimuths)
            angle_diffs = np.minimum(angle_diffs, 2 * np.pi - angle_diffs)
            local_alignment = np.mean(np.cos(angle_diffs), axis=1)

        mean_azimuth = mean_azimuth / 2     # back from doubled angles: 0-pi
        polarity_dict = {
            'mean_azimuth': mean_azimuth,
            'polarity_strength': polarity_strength,
            'local_alignment': local_alignment,
            'alignment_with_mean': alignment_with_mean
        }

        # Store per-cell polarity as a feature array for combine_features()
        self.polarity_features = np.column_stack([
            local_alignment,
            alignment_with_mean
        ])

        report('Alignment', f'tissue axis {np.degrees(mean_azimuth):.1f} deg, strength '
                           f'{polarity_strength:.3f} (0 random, 1 aligned); alignment '
                           f'with the {neighbours} {local_alignment.mean():.3f}')
        return polarity_dict

    def detect_morphology_hotspots(self, method: str = 'local_clustering', bandwidth: float = None,
                                   min_cluster_size: int = 15, morphology_weight: float = 0.7,
                                   n_pcs: int = 5, spatial_eps_factor: float = 0.05,
                                   morph_min_samples: int = 3,
                                   gi_threshold: float = 2.0, gi_k: int = 15,
                                   dbscan_spatial_weight: float = 0.5,
                                   kde_bandwidth: Optional[float] = None,
                                   kde_percentile: int = 80,
                                   kde_eps: Optional[float] = None,
                                   features: Optional[np.ndarray] = None,
                                   view: str = '') -> Dict:
        """
        Detect spatial regions with distinct morphology patterns (hotspots).
        Reports one line; *view* names the features in it (e.g. 'AE').

        Uses spatial clustering of morphological features to identify regions where
        cells have similar morphology that differs from the global population.

        Parameters
        ----------
        method : str
            Hotspot detection method:
            - 'local_clustering': Getis-Ord Gi* statistic (local spatial autocorrelation)
            - 'dbscan': Density-based spatial clustering
            - 'kde': Kernel density estimation on morphologyxspace
            - 'morphology_first': Cluster by morphology first, then find spatial groupings
        bandwidth : float
            Bandwidth for KDE method (in spatial units)
        min_cluster_size : int
            Minimum cluster size for DBSCAN method
        morphology_weight : float
            Weight for morphology vs spatial features (0-1). Higher = more morphology emphasis.
        n_pcs : int
            Number of PCA components to use for morphology (morphology_first method)
        spatial_eps_factor : float
            Factor for spatial clustering eps (lower = tighter grouping)
        morph_min_samples : int
            HDBSCAN min_samples parameter (higher = stricter clustering)

        Returns
        -------
        hotspot_dict : dict
            Dictionary containing:
            - 'hotspot_labels': Per-cell hotspot assignment (-1 = no hotspot, >=0 = hotspot ID)
            - 'hotspot_scores': Per-cell hotspot strength (method-dependent)
            - 'n_hotspots': Number of detected hotspots
            - 'hotspot_centers': Spatial centers of each hotspot
            - 'hotspot_morphologies': Mean morphology of each hotspot
        """
        # Use supplied features or fall back to combined_features
        if features is None:
            features = self.combined_features
        if features is None:
            raise ValueError("No features available. Pass features= or run combine_features() first.")

        from sklearn.preprocessing import StandardScaler
        from scipy.spatial import KDTree


        # Get spatial positions
        positions = self._get_cell_positions()
        n_cells = len(positions)

        # Reduce features to n_pcs PCA components for all methods
        n_comp = min(n_pcs, features.shape[1])
        feat_scaled = StandardScaler().fit_transform(features)
        feat_pca = PCA(n_components=n_comp).fit_transform(feat_scaled)

        if method == 'local_clustering':
            # Per-PC Gi* statistic, combined via max absolute z-score.
            # This detects spatial clustering of ANY morphological axis,
            # not just overall "unusualness".

            k_neighbors = min(gi_k, n_cells - 1)

            # Batch k-NN query
            kdtree = KDTree(positions)
            _, indices = kdtree.query(positions, k=k_neighbors + 1)
            neighbor_idx = indices[:, 1:]  # (n_cells, k) -- exclude self

            # Compute Gi* for each PC
            gi_per_pc = np.zeros((n_cells, n_comp))
            for pc in range(n_comp):
                x = feat_pca[:, pc]
                x_mean = x.mean()
                x_std = x.std()
                if x_std < 1e-10:
                    continue
                # Vectorized local mean for all cells at once
                neighbor_vals = x[neighbor_idx]  # (n_cells, k)
                local_means = neighbor_vals.mean(axis=1)
                gi_per_pc[:, pc] = (local_means - x_mean) / (x_std / np.sqrt(k_neighbors))

            # Combine: max |Gi*| across PCs (detects enrichment along any axis)
            hotspot_scores = np.max(np.abs(gi_per_pc), axis=1)

            hotspot_labels = np.where(hotspot_scores > gi_threshold, 1, -1)

            # Group significant cells into spatial clusters
            hotspot_positions = positions[hotspot_labels == 1]
            if len(hotspot_positions) > 0:
                from sklearn.cluster import DBSCAN

                spatial_extent = positions.max(axis=0) - positions.min(axis=0)
                eps = np.mean(spatial_extent) * spatial_eps_factor

                db = DBSCAN(eps=eps, min_samples=min_cluster_size)
                hotspot_cluster_labels = db.fit_predict(hotspot_positions)

                full_hotspot_labels = np.full(n_cells, -1, dtype=int)
                hotspot_idx = np.where(hotspot_labels == 1)[0]
                full_hotspot_labels[hotspot_idx] = hotspot_cluster_labels
                hotspot_labels = full_hotspot_labels

                n_hotspots = len(np.unique(hotspot_cluster_labels[hotspot_cluster_labels >= 0]))
            else:
                n_hotspots = 0

        elif method == 'dbscan':
            # DBSCAN on combined morphology + spatial features
            from sklearn.cluster import DBSCAN

            positions_scaled = StandardScaler().fit_transform(positions)
            morph_scaled = StandardScaler().fit_transform(feat_pca)

            combined = np.hstack([
                positions_scaled * dbscan_spatial_weight,
                morph_scaled * (1 - dbscan_spatial_weight)
            ])

            db = DBSCAN(eps=0.5, min_samples=min_cluster_size)
            hotspot_labels = db.fit_predict(combined)

            # Vectorized hotspot scores (relative cluster size)
            hotspot_scores = np.zeros(n_cells)
            for cid in np.unique(hotspot_labels):
                if cid < 0:
                    continue
                mask = hotspot_labels == cid
                hotspot_scores[mask] = mask.sum() / n_cells

            n_hotspots = len(np.unique(hotspot_labels[hotspot_labels >= 0]))

        elif method == 'kde':
            # Kernel Density Estimation on morphology + space
            from sklearn.neighbors import KernelDensity

            positions_scaled = StandardScaler().fit_transform(positions)
            morph_scaled = StandardScaler().fit_transform(feat_pca)

            combined = np.hstack([positions_scaled, morph_scaled])

            bw = kde_bandwidth if kde_bandwidth is not None else bandwidth
            if bw is None:
                # Scott's rule for standardized data
                n_features = combined.shape[1]
                bw = n_cells ** (-1.0 / (n_features + 4))

            kde = KernelDensity(bandwidth=bw, kernel='gaussian')
            kde.fit(combined)

            log_density = kde.score_samples(combined)
            hotspot_scores = np.exp(log_density)

            threshold = np.percentile(hotspot_scores, kde_percentile)
            n_candidates = (hotspot_scores > threshold).sum()
            hotspot_labels = np.where(hotspot_scores > threshold, 1, -1)

            # Group into spatial clusters using raw positions (not scaled)
            hotspot_positions = positions[hotspot_labels == 1]
            if len(hotspot_positions) > 0:
                from sklearn.cluster import DBSCAN
                from scipy.spatial import KDTree

                if kde_eps is not None and kde_eps > 0:
                    eps = kde_eps
                else:
                    # Adaptive eps: median distance to k-th nearest neighbor
                    k_eps = min(min_cluster_size, len(hotspot_positions) - 1)
                    if k_eps > 0:
                        tree = KDTree(hotspot_positions)
                        dists, _ = tree.query(hotspot_positions, k=k_eps + 1)
                        eps = np.median(dists[:, -1]) * 1.5
                    else:
                        spatial_extent = positions.max(axis=0) - positions.min(axis=0)
                        eps = np.mean(spatial_extent) * spatial_eps_factor

                db = DBSCAN(eps=eps, min_samples=min_cluster_size)
                hotspot_cluster_labels = db.fit_predict(hotspot_positions)

                full_hotspot_labels = np.full(n_cells, -1, dtype=int)
                hotspot_idx = np.where(hotspot_labels == 1)[0]
                full_hotspot_labels[hotspot_idx] = hotspot_cluster_labels
                hotspot_labels = full_hotspot_labels

                n_hotspots = len(np.unique(hotspot_cluster_labels[hotspot_cluster_labels >= 0]))
            else:
                n_hotspots = 0

        elif method == 'morphology_first':
            # Cluster by morphology first, then find spatial groupings
            from sklearn.cluster import HDBSCAN, DBSCAN

            positions_scaled = StandardScaler().fit_transform(positions)
            morph_scaled = StandardScaler().fit_transform(feat_pca)

            # Step 1: Cluster by morphology using the provided features
            morph_clusterer = HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=morph_min_samples
            )
            morph_clusters = morph_clusterer.fit_predict(morph_scaled)

            n_morph_clusters = len(np.unique(morph_clusters[morph_clusters >= 0]))
            n_noise = (morph_clusters == -1).sum()

            # Step 2: Within each morphology cluster, find spatial sub-clusters
            hotspot_labels = np.full(n_cells, -1, dtype=int)
            hotspot_scores = np.zeros(n_cells)
            hotspot_id = 0

            for morph_id in range(n_morph_clusters):
                morph_mask = morph_clusters == morph_id
                n_in_cluster = morph_mask.sum()

                if n_in_cluster < min_cluster_size:
                    continue

                cluster_positions = positions_scaled[morph_mask]
                cluster_indices = np.where(morph_mask)[0]

                spatial_extent = cluster_positions.max(axis=0) - cluster_positions.min(axis=0)
                eps = max(np.mean(spatial_extent) * spatial_eps_factor, 0.1)

                # Scale min_samples with cluster size (not fixed at 3)
                spatial_min_samples = max(min_cluster_size // 3,
                                          min(min_cluster_size, n_in_cluster // 10))

                spatial_clusterer = DBSCAN(eps=eps, min_samples=spatial_min_samples)
                spatial_clusters = spatial_clusterer.fit_predict(cluster_positions)

                # Score = mean silhouette within the spatial sub-cluster
                # (higher = tighter spatial grouping, replaces arbitrary ID-based score)
                cluster_morph = morph_scaled[morph_mask]
                for spatial_id in np.unique(spatial_clusters):
                    if spatial_id < 0:
                        continue
                    spatial_mask = spatial_clusters == spatial_id
                    if spatial_mask.sum() >= min_cluster_size:
                        cell_indices = cluster_indices[spatial_mask]
                        hotspot_labels[cell_indices] = hotspot_id

                        # Score: morphological compactness (inverse mean distance
                        # to cluster centroid in feature space)
                        centroid = cluster_morph[spatial_mask].mean(axis=0)
                        dists = np.linalg.norm(
                            cluster_morph[spatial_mask] - centroid, axis=1
                        )
                        compactness = 1.0 / (1.0 + dists.mean())
                        hotspot_scores[cell_indices] = compactness
                        hotspot_id += 1

            n_hotspots = hotspot_id

        else:
            raise ValueError(f"Unknown hotspot method: {method}")

        # Compute hotspot centers and morphologies
        hotspot_centers = []
        hotspot_morphologies = []

        for hotspot_id in range(n_hotspots):
            hotspot_mask = hotspot_labels == hotspot_id
            if hotspot_mask.sum() > 0:
                center = positions[hotspot_mask].mean(axis=0)
                morphology = features[hotspot_mask].mean(axis=0)
                hotspot_centers.append(center)
                hotspot_morphologies.append(morphology)

        hotspot_dict = {
            'hotspot_labels': hotspot_labels,
            'hotspot_scores': hotspot_scores,
            'n_hotspots': n_hotspots,
            'hotspot_centers': np.array(hotspot_centers) if hotspot_centers else np.array([]),
            'hotspot_morphologies': np.array(hotspot_morphologies) if hotspot_morphologies else np.array([])
        }

        in_hotspots = int((hotspot_labels >= 0).sum())
        report('Hotspots', (f'{view}: ' if view else '')
               + f'{n_hotspots} by {method}, {in_hotspots} of {n_cells} cells '
               f'({in_hotspots / n_cells:.0%})')

        return hotspot_dict

    def compute_spharm_features(self, degree: int = 10, n_jobs: int = -1) -> np.ndarray:
        """Per-degree SPHARM amplitudes of every cell surface.

        See :func:`shape_descriptors.spharm_invariants`: for l = 1 .. *degree*
        the amplitude of degree l relative to degree 0 -- free of position,
        rotation and size.  The misfit of the radial function goes to
        ``spharm_residual``: a cell that is not star-shaped (folds, processes
        bent back) fits badly and its amplitudes say little.  A cell whose
        centroid lies outside it has no radial function: NaN amplitudes (the
        embedding gives it the group's median), its misfit kept.
        """
        def fit(_m, _s, v, f):
            amplitudes, residual = sd.spharm_invariants(v, f, degree)
            return np.append(amplitudes, residual)

        rows = self._cell_rows(fit, degree + 1, 'SPHARM', n_jobs, surface=True)
        self.spharm_features, self.spharm_residual = rows[:, :degree], rows[:, degree]
        failed = int(np.isnan(self.spharm_residual).sum())
        outside = int(np.sum(np.isnan(self.spharm_features).all(axis=1)) - failed)
        poor = int(np.nansum(self.spharm_residual > 0.1))
        report('SPHARM', f'{degree} per-degree amplitudes per cell; '
                         f'{cells(poor)} not star-shaped (misfit > 10%)'
                         + (f', {cells(outside)} with the centroid outside the cell '
                            '(no radial function, amplitudes NaN)' if outside else '')
                         + (f' -- {cells(failed)} failed, NaN' if failed else ''))
        return self.spharm_features

    def train_autoencoder(self, latent_dim: int, epochs: int, batch_size: int,
                          learning_rate: float, use_gpu: bool = True,
                          val_fraction: float = 0.1, seed: int = 0, loss: str = 'bce'
                          ) -> Tuple[object, np.ndarray, Dict[str, List[float]]]:
        """Train the 3D autoencoder on ``autoencoder_masks``; embed every cell.

        A *val_fraction* of the cells is held out: their loss per epoch shows
        whether the network learns shapes or memorises cells, and the weights
        of the epoch where it is lowest are kept.  Each batch is given one of
        the four half turns of :func:`shape_descriptors.axis_flips` (the signs
        of a cell's principal axes are a guess), and the embedding is the mean
        over the four (:meth:`encode_autoencoder`).

        Parameters
        ----------
        latent_dim, epochs, batch_size, learning_rate
            Size of the embedding, passes over the training cells, cells per
            step, Adam step size.
        use_gpu : bool
            Train on the GPU when there is one.
        val_fraction : float
            Share of the cells held out (0: none, the last epoch is kept).
        seed : int
            The cells held out, the batch order and the half turns.
        loss : {'bce', 'bce+dice'}
            ``'bce'``: the mean BCE over all voxels (earlier models).
            ``'bce+dice'``: plus each cell's soft Dice loss, which keeps more of
            the thin processes (NA13, 139 held-out cells, 128-d against 64-d
            BCE: IoU 0.81 -> 0.82, surface F1 0.85 -> 0.87, the grids' thin
            parts kept 0.30 -> 0.38).  Stored in ``autoencoder_config`` and
            saved with the network.

        Returns
        -------
        model, embeddings, losses
            ``losses = {'train': [...], 'val': [...]}`` per epoch (val empty
            without held-out cells); also in ``autoencoder_losses``.
        """
        if loss not in AUTOENCODER_LOSSES:
            raise ValueError(f'loss must be one of {list(AUTOENCODER_LOSSES)}, '
                             f'not {loss!r}')
        if self.autoencoder_masks is None or len(self.autoencoder_masks) == 0:
            raise ValueError('No autoencoder input -- run prepare_masks_for_autoencoder() first')
        device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
        grids = np.asarray(self.autoencoder_masks, np.float32)
        input_size = grids.shape[1]
        model = Voxel3DAutoencoder(latent_dim=latent_dim, input_size=input_size).to(device)
        self.autoencoder_model = model
        self.autoencoder_config = {'latent_dim': int(latent_dim), 'input_size': int(input_size),
                                   'aligned': bool(self.autoencoder_aligned),
                                   'loss': loss}

        n = len(grids)
        n_val = min(int(round(val_fraction * n)), n - 1) if val_fraction > 0 else 0
        order = np.random.default_rng(seed).permutation(n)
        val_cells, train_cells = np.sort(order[:n_val]), np.sort(order[n_val:])
        self.autoencoder_val_cells = val_cells

        data = torch.from_numpy(grids).unsqueeze(1)
        if device.type == 'cuda':
            data = data.to(device)
        loader = DataLoader(TensorDataset(data[train_cells]), batch_size=batch_size,
                            shuffle=True, generator=torch.Generator().manual_seed(seed))
        turns = torch.Generator().manual_seed(seed + 1)
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        losses = {'train': [], 'val': []}
        best, kept_epoch, kept_weights = np.inf, None, None
        for epoch in range(epochs):
            model.train()
            total = 0.0
            for (batch,) in loader:
                batch = batch.to(device)
                dims = _HALF_TURNS[int(torch.randint(4, (1,), generator=turns))]
                if dims:
                    batch = torch.flip(batch, dims)
                reconstructed, _ = model(batch)
                batch_loss = _reconstruction_loss(reconstructed, batch, loss)
                optimizer.zero_grad()
                batch_loss.backward()
                optimizer.step()
                total += batch_loss.item() * len(batch)
            losses['train'].append(total / len(train_cells))
            if n_val:
                losses['val'].append(self._autoencoder_loss(data[val_cells], batch_size,
                                                            device, loss))
                if losses['val'][-1] < best:
                    best, kept_epoch = losses['val'][-1], epoch + 1
                    kept_weights = {key: value.detach().clone()
                                    for key, value in model.state_dict().items()}
            if (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
                held = f", held out {losses['val'][-1]:.4f}" if n_val else ''
                print(f"  Epoch {epoch + 1}/{epochs}: loss {losses['train'][-1]:.4f}{held}")

        held = 'no cells held out'
        if kept_weights is not None:
            model.load_state_dict(kept_weights)
            held = (f'held-out loss {best:.4f} ({cells(n_val)}), the weights of '
                    f'epoch {kept_epoch} kept')
        elif n_val:
            held = f'held-out loss not finite ({cells(n_val)}), the last weights kept'
        self.autoencoder_losses = losses
        embeddings = self.encode_autoencoder(use_gpu=use_gpu)
        report('Autoencoder', f'{latent_dim}-d latent, {AUTOENCODER_LOSSES[loss]}, '
                              f'{epochs} epochs on {cells(len(train_cells))}, {held}, '
                              f'{device.type}')
        return model, embeddings, losses

    def _autoencoder_loss(self, data: torch.Tensor, batch_size: int, device,
                          loss: str = 'bce') -> float:
        """The loss of the current autoencoder on *data*: the mean BCE over all
        voxels, plus for ``'bce+dice'`` the mean soft Dice loss of the cells."""
        self.autoencoder_model.eval()
        total = 0.0
        with torch.no_grad():
            for start in range(0, len(data), batch_size):
                batch = data[start:start + batch_size].to(device)
                prob = self.autoencoder_model(batch)[0]
                total += _reconstruction_loss(prob, batch, loss).item() * len(batch)
        return total / len(data)

    def encode_autoencoder(self, model: Optional[object] = None, use_gpu: bool = True,
                           batch_size: int = 32) -> np.ndarray:
        """Embed ``autoencoder_masks``: the mean latent over the four half turns.

        With a loaded (frozen) model the grids must be of its size and
        alignment -- prepare them with ``target_size`` and ``align`` of
        ``autoencoder_config``.
        """
        model = model if model is not None else self.autoencoder_model
        if model is None:
            raise ValueError('No autoencoder -- train one or load_autoencoder()')
        self.autoencoder_embeddings = _encode_grids(model, self.autoencoder_masks, use_gpu,
                                                    batch_size)
        return self.autoencoder_embeddings

    def save_autoencoder(self, path) -> Path:
        """The trained autoencoder with its grid size, latent size, alignment
        and loss."""
        if self.autoencoder_model is None or self.autoencoder_config is None:
            raise ValueError('No trained autoencoder to save')
        path = Path(path)
        torch.save({'state_dict': self.autoencoder_model.state_dict(),
                    **self.autoencoder_config}, path)
        report('Autoencoder', f'saved -- {path.name}')
        return path

    def load_autoencoder(self, path) -> Dict:
        """A saved autoencoder, frozen: :meth:`encode_autoencoder` applies it.

        Train once on cells pooled from every dataset, then embed each dataset
        with the same network -- separately trained autoencoders have
        unrelated latent axes.
        """
        checkpoint = torch.load(Path(path), map_location='cpu', weights_only=True)
        self.autoencoder_model, config = _frozen_autoencoder(checkpoint)
        self.autoencoder_config = config
        alignment = 'aligned' if config['aligned'] else 'as they lie'
        trained = AUTOENCODER_LOSSES.get(config['loss'], config['loss'])
        report('Autoencoder', f"frozen {config['latent_dim']}-d, {config['input_size']}^3 "
                              f'grids, {alignment}, {trained} -- {Path(path).name}')
        return config

    def extract_embeddings(self, model: object, use_gpu: bool = True) -> np.ndarray:
        """Embeddings of ``autoencoder_masks`` by *model* (see :meth:`encode_autoencoder`)."""
        return self.encode_autoencoder(model, use_gpu)

    def combine_features(self, use_spectral: bool = True, use_autoencoder: bool = True,
                        use_curvature: bool = False, use_zernike: bool = False,
                        use_fractal: bool = False, use_orientation: bool = False,
                        use_spharm: bool = False, use_polarity: bool = False) -> np.ndarray:
        """
        Combine selected morphological features into a single feature matrix.

        Parameters
        ----------
        use_spectral : bool
            Include spectral (Laplace-Beltrami eigenvalues) features
        use_autoencoder : bool
            Include autoencoder embedding features
        use_curvature : bool
            Include surface curvature features
        use_zernike : bool
            Include Zernike moment features
        use_fractal : bool
            Include fractal dimension features
        use_orientation : bool
            Include orientation features
        use_spharm : bool
            Include spherical harmonic (SPHARM) features
        use_polarity : bool
            Include tissue polarity features (computed from orientation)

        Returns
        -------
        combined_features : ndarray
            Combined feature matrix of shape (n_cells, total_features)
        """
        print("\nCombining selected features...")

        features_to_combine = []
        feature_names = []

        if use_spectral and self.spectral_features is not None:
            features_to_combine.append(self.spectral_features)
            feature_names.append(f"Spectral ({self.spectral_features.shape[1]})")

        if use_autoencoder and self.autoencoder_embeddings is not None:
            features_to_combine.append(self.autoencoder_embeddings)
            feature_names.append(f"Autoencoder ({self.autoencoder_embeddings.shape[1]})")

        if use_curvature and self.curvature_features is not None:
            features_to_combine.append(self.curvature_features)
            feature_names.append(f"Curvature ({self.curvature_features.shape[1]})")

        if use_zernike and self.zernike_features is not None:
            features_to_combine.append(self.zernike_features)
            feature_names.append(f"Zernike ({self.zernike_features.shape[1]})")

        if use_fractal and self.fractal_features is not None:
            features_to_combine.append(self.fractal_features)
            feature_names.append(f"Fractal ({self.fractal_features.shape[1]})")

        if use_orientation and self.orientation_features is not None:
            features_to_combine.append(self.orientation_features)
            feature_names.append(f"Orientation ({self.orientation_features.shape[1]})")

        if use_spharm and self.spharm_features is not None:
            features_to_combine.append(self.spharm_features)
            feature_names.append(f"SPHARM ({self.spharm_features.shape[1]})")

        if use_polarity and self.polarity_features is not None:
            features_to_combine.append(self.polarity_features)
            feature_names.append(f"Polarity ({self.polarity_features.shape[1]})")

        if len(features_to_combine) == 0:
            raise ValueError("No features selected for combination")

        self.combined_features = np.concatenate(features_to_combine, axis=1)
        self.embedding_transforms = None    # not the balanced embedding

        print(f"  Selected features: {', '.join(feature_names)}")
        print(f"  Combined features: {self.combined_features.shape}")

        return self.combined_features

    def shape_groups(self, use_spectral: bool = True, use_autoencoder: bool = True,
                     use_curvature: bool = False, use_zernike: bool = False,
                     use_fractal: bool = False, use_form: bool = False,
                     use_spharm: bool = False, use_process: bool = False
                     ) -> List[Tuple[str, np.ndarray]]:
        """The selected shape feature groups, ``(name, cells x features)``.

        Shape only: pose (orientation, elevation) and tissue context (polarity,
        neighbours, position) are not offered -- they explain shape or are
        explained by it, they are not part of it.
        """
        flags = dict(use_spectral=use_spectral, use_autoencoder=use_autoencoder,
                     use_curvature=use_curvature, use_zernike=use_zernike,
                     use_fractal=use_fractal, use_form=use_form, use_spharm=use_spharm,
                     use_process=use_process)
        chosen = [(attr, name) for flag, attr, name in SHAPE_GROUPS if flags[flag]]
        groups = [(name, np.asarray(getattr(self, attr), float)) for attr, name in chosen
                  if getattr(self, attr, None) is not None]
        rows = {name: len(values) for name, values in groups}
        if len(set(rows.values())) > 1:
            raise ValueError(f'Feature groups of different cell counts: {rows}')
        return groups

    def balanced_features(self, n_components_per_group: int = 10, **groups
                          ) -> np.ndarray:
        """The chosen groups, each standardised, PCA-reduced to
        ``n_components_per_group`` dimensions and divided by the SD of its
        first component, side by side -- a view; the embedding is
        :meth:`combine_features_balanced`.

        Groups as in :meth:`shape_groups` (``use_form``, ``use_spharm``, ...).
        Every group's main axis enters with unit variance, whether the group
        has 121 columns or 4, and its other components keep their spread
        relative to it (multiple factor analysis): a component of almost no
        spread weighs next to nothing, as in the group itself.  Cells whose
        features failed (NaN) take the group's median, so they stay in the
        table without pulling the embedding.
        """
        return self._balanced(n_components_per_group, groups)[0]

    def _balanced(self, n_components_per_group: int, groups: Dict
                  ) -> Tuple[np.ndarray, List[Dict]]:
        """:meth:`balanced_features` and what was fitted to every group: its
        fill values (the medians), standardisation, PCA and the SD of its
        first component (``first_sd``)."""
        reduced, names, filled, transforms = [], [], set(), []
        for name, raw in self.shape_groups(**groups):
            missing = ~np.isfinite(raw)
            median = np.nanmedian(np.where(missing, np.nan, raw), axis=0)
            fill = np.where(np.isfinite(median), median, 0.0)
            if missing.any():
                raw = np.where(missing, fill, raw)
                filled.update(np.flatnonzero(missing.any(axis=1)).tolist())
            n_comp = min(n_components_per_group, raw.shape[1], len(raw))
            scaler, pca = StandardScaler(), PCA(n_components=n_comp)
            scores = pca.fit_transform(scaler.fit_transform(raw))
            first_sd = _first_sd(pca)
            reduced.append(scores / first_sd)
            transforms.append({'name': name, 'fill': fill, 'scaler': scaler, 'pca': pca,
                               'first_sd': first_sd})
            names.append(f'{name} {raw.shape[1]}->{n_comp}')
        if not reduced:
            raise ValueError('No feature groups selected or computed')
        self._balanced_note = (', '.join(names), len(filled))
        return np.concatenate(reduced, axis=1), transforms

    def combine_features_balanced(self, n_components_per_group: int = 10,
                                  **groups) -> np.ndarray:
        """The shape embedding: :meth:`balanced_features` of the chosen groups;
        what was fitted to each group is kept (``embedding_transforms``) for
        :meth:`save_shape_space`."""
        self.combined_features, self.embedding_transforms = self._balanced(
            n_components_per_group, groups)
        names, filled = self._balanced_note
        report('Embedding', f'{names} = {self.combined_features.shape[1]} dims, each '
                            "group's main axis at unit variance"
                            + (f'; {cells(filled)} with failed features take the median'
                               if filled else ''))
        return self.combined_features

    def cell_volumes_um3(self) -> np.ndarray:
        """Volume of every cell from its current mask, in um^3."""
        voxel = float(np.prod(self._mask_voxel_size()))
        return np.array([np.count_nonzero(item[1]) * voxel for item in self.individual_masks])

    def apply_pca(self, n_components: int) -> np.ndarray:
        """The shape modes: the principal components of ``combined_features``.

        The balanced embedding (:meth:`combine_features_balanced`) enters as
        it is: its groups are scaled by their main axes already, and
        standardising its columns one by one would give a component of almost
        no spread the weight of a main axis.  Features put side by side by
        :meth:`combine_features`, in mixed units, are standardised first
        (``scaler``; None for the balanced embedding).
        """
        features, self.scaler = self.combined_features, None
        if self.embedding_transforms is None:
            self.scaler = StandardScaler()
            features = self.scaler.fit_transform(features)
        self.pca_model = PCA(n_components=n_components)
        self.pca_features = self.pca_model.fit_transform(features)

        variance_explained = self.pca_model.explained_variance_ratio_
        report('PCA', f'{self.pca_features.shape[1]} components explain '
                      f'{variance_explained.sum():.0%} of the variance (PC1 '
                      f'{variance_explained[0]:.0%})')
        return self.pca_features

    def save_shape_space(self, path, archetypes: Optional[Dict] = None,
                         source: str = '') -> Path:
        """The shape embedding frozen with its archetypes, for other datasets.

        Every step from the feature groups to the shape modes as fitted here
        -- each group's fill values (medians), standardisation, PCA and first
        SD (:meth:`combine_features_balanced`), the PCA of the embedding
        (:meth:`apply_pca`) --, the autoencoder when it is a group,
        how the cells were measured (``feature_settings``, the image's voxel
        size) and optionally the archetypes.  Fit once, on cells pooled from
        every animal; :meth:`embed_in_shape_space` then places each dataset's
        cells in the same coordinates, and archetype k is the same corner in
        all.  Arrays and network weights only: loading runs no pickled code.

        Parameters
        ----------
        path : str or Path
            The file (``.pt``).
        archetypes : dict, optional
            ``morphology_continuum.archetype_reference`` of the cells here.
        source : str
            Where the cells came from, e.g. the dataset names.

        Returns
        -------
        Path
        """
        transforms = self.embedding_transforms
        if not transforms or self.pca_model is None:
            raise ValueError('No shape embedding made here to freeze -- run '
                             'combine_features_balanced() and apply_pca() first')
        width = sum(int(t['pca'].n_components_) for t in transforms)
        if self.scaler is not None or int(self.pca_model.n_features_in_) != width:
            raise ValueError(f'The PCA was fitted on {self.pca_model.n_features_in_} features, '
                             f'the balanced embedding has {width} -- run apply_pca() on the '
                             'embedding of combine_features_balanced()')
        autoencoder = None
        if any(t['name'] == 'Autoencoder' for t in transforms):
            if self.autoencoder_model is None or self.autoencoder_config is None:
                raise ValueError('The embedding holds autoencoder features but no autoencoder '
                                 'is loaded -- train or load the network that made them')
            autoencoder = {'state_dict': {key: value.detach().cpu() for key, value
                                          in self.autoencoder_model.state_dict().items()},
                           **self.autoencoder_config}
        space = {
            'version': 2,
            'groups': [{'name': t['name'], 'fill': t['fill'], 'mean': t['scaler'].mean_,
                        'scale': t['scaler'].scale_, 'pca_mean': t['pca'].mean_,
                        'components': t['pca'].components_, 'first_sd': t['first_sd']}
                       for t in transforms],
            'modes': {'mean': np.zeros(width), 'scale': np.ones(width),
                      'pca_mean': self.pca_model.mean_, 'components': self.pca_model.components_,
                      'explained': self.pca_model.explained_variance_ratio_},
            'archetypes': archetypes, 'settings': self._measurement(),
            'n_cells': int(self.pca_model.n_samples_), 'source': str(source)}
        path = Path(path)
        torch.save({**_tensors(space), 'autoencoder': autoencoder}, path)
        report('Shape space', f'{len(transforms)} groups, {width} dims -> '
                              f'{self.pca_model.n_components_} shape modes'
                              + (f", {len(archetypes['archetypes'])} archetypes"
                                 if archetypes else '')
                              + (', the autoencoder' if autoencoder else '')
                              + f"; {cells(space['n_cells'])} -- {path.name}")
        return path

    @staticmethod
    def load_shape_space(path) -> Dict:
        """A shape space saved by :meth:`save_shape_space`: its arrays, and its
        autoencoder rebuilt and frozen (``autoencoder['model']``, None without).

        A space saved before the groups were scaled by their main axes
        (version 1, its modes standardise every group component) reads as it
        was saved: each group with ``first_sd`` 1.

        Raises
        ------
        ValueError
            A file of another version.
        """
        saved = torch.load(Path(path), map_location='cpu', weights_only=True)
        version = saved.get('version')
        if version not in (1, 2):
            raise ValueError(f'{Path(path).name}: a shape space of version {version} -- this '
                             'pipeline reads versions 1 and 2')
        checkpoint = saved.pop('autoencoder', None)
        space = _arrays(saved)
        if version == 1:
            for group in space['groups']:
                group['first_sd'] = 1.0
        space['autoencoder'] = None
        if checkpoint is not None:
            model, config = _frozen_autoencoder(checkpoint)
            space['autoencoder'] = {'model': model, **config}
        corners = space['archetypes']
        report('Shape space', f"{space['source'] or 'reference'}: {cells(space['n_cells'])}, "
                              f"{len(space['modes']['components'])} shape modes"
                              + (f", {len(corners['archetypes'])} archetypes" if corners else '')
                              + (', group components standardised one by one (version 1)'
                                 if version == 1 else '')
                              + f' -- {Path(path).name}')
        return space

    def embed_in_shape_space(self, space: Dict, use_gpu: bool = True) -> np.ndarray:
        """This dataset's cells in the shape modes of a saved shape space.

        Every group is filled, standardised, reduced and scaled with the
        reference's transforms -- nothing is refitted --, and the autoencoder
        group comes from the space's frozen network (this dataset's own
        embeddings stay as they are): the cells land in the reference's
        coordinates, and its archetypes apply to them.  Settings measured
        otherwise than for the reference are reported.

        Parameters
        ----------
        space : dict
            :meth:`load_shape_space`.
        use_gpu : bool
            Run the space's autoencoder on the GPU when there is one.

        Returns
        -------
        ndarray
            (n, modes) coordinates, as ``pca_features`` of the reference.

        Raises
        ------
        ValueError
            A group not computed here or with other columns, or autoencoder
            grids of another size or alignment than the space's network saw.
        """
        reduced = []
        for group in space['groups']:
            raw = self._shape_space_group(group['name'], space['autoencoder'], use_gpu)
            if raw.shape[1] != len(group['fill']):
                raise ValueError(f"{group['name']}: {raw.shape[1]} features per cell here, "
                                 f"{len(group['fill'])} in the shape space -- compute them "
                                 "with the reference's settings")
            raw = np.where(np.isfinite(raw), raw, group['fill'])
            reduced.append(_standardise_and_reduce(raw, group) / group['first_sd'])
        rows = {group['name']: len(values) for group, values in zip(space['groups'], reduced)}
        if len(set(rows.values())) > 1:
            raise ValueError(f'Feature groups of different cell counts: {rows}')
        coords = _standardise_and_reduce(np.concatenate(reduced, axis=1), space['modes'])
        network = space['autoencoder']
        report('Shape space', f'{cells(len(coords))} placed in its {coords.shape[1]} shape modes, '
                              'nothing refitted'
                              + (f", autoencoder frozen ({network['input_size']}^3 grids)"
                                 if network else ''))
        mine = self._measurement()
        differ = [f'{key} {mine[key]} here, {value} in the reference'
                  for key, value in space['settings'].items()
                  if mine.get(key) is not None and value is not None and mine[key] != value]
        if differ:
            report('Shape space', 'settings differ from the reference -- ' + '; '.join(differ)
                                  + ': the shape features depend on them')
        return coords

    def _shape_space_group(self, name: str, network: Optional[Dict],
                           use_gpu: bool) -> np.ndarray:
        """The values of shape group *name* here -- for the autoencoder, the
        grids embedded by the shape space's network."""
        if name == 'Autoencoder':
            if network is None:
                raise ValueError('The shape space has autoencoder features but no network')
            prepare = (f"prepare_masks_for_autoencoder(target_size={network['input_size']}, "
                       f"align={network['aligned']})")
            if self.autoencoder_masks is None:
                raise ValueError(f'No autoencoder grids -- {prepare} first')
            if bool(self.autoencoder_aligned) != network['aligned']:
                saw = 'turned into their principal axes (aligned)' if network['aligned'] \
                    else 'as they lie (not aligned)'
                raise ValueError(f"The shape space's autoencoder saw the cells {saw} -- {prepare}")
            return _encode_grids(network['model'], self.autoencoder_masks, use_gpu).astype(float)
        attribute = {group: attr for _flag, attr, group in SHAPE_GROUPS}.get(name)
        values = getattr(self, attribute, None) if attribute else None
        if values is None:
            raise ValueError(f'No {name} features -- compute them as for the reference')
        return np.asarray(values, float)

    def _measurement(self) -> Dict:
        """How the cells were measured, as far as a shape space can check:
        the image's voxel size and ``feature_settings``."""
        spacing = getattr(self, 'original_voxel_spacing', None)
        return {'image_spacing_um': None if spacing is None else [float(v) for v in spacing],
                **self.feature_settings}

    def discover_optimal_clusters(
        self,
        k_range: Optional[List[int]] = None,
        features: Optional[np.ndarray] = None,
        use_umap: bool = True,
        leiden_k_neighbors: int = 15,
        n_resolutions: int = 30,
        cross_validate: bool = False,
    ) -> Dict:
        """Sweep clustering parameters and score each k for stability and quality.

        Runs Leiden at multiple resolutions, computes silhouette scores and
        pairwise stability (ARI between adjacent resolutions).  Returns a
        recommended k with supporting diagnostics.

        If ``cross_validate=True``, runs discovery on BOTH UMAP and PCA
        features and only recommends k values that are stable in both spaces.

        Parameters
        ----------
        k_range : list of int or None
            Candidate cluster counts to evaluate.  If None, uses 2..20.
        features : ndarray or None
            Feature matrix for clustering.  Falls back to UMAP or PCA.
        use_umap : bool
            If True and UMAP features exist, cluster on UMAP embeddings.
        leiden_k_neighbors : int
            k for the k-NN graph in Leiden.
        n_resolutions : int
            Number of resolution values to sweep (log-spaced).

        Returns
        -------
        dict
            ``recommended_k``, ``k_values``, ``silhouette_scores``,
            ``stability_scores``, ``resolution_map``, ``all_labels``.
        """
        from sklearn.metrics import silhouette_score, adjusted_rand_score
        from sklearn.neighbors import kneighbors_graph
        from sklearn.preprocessing import StandardScaler

        # Select features
        if use_umap and self.umap_features is not None:
            feat = self.umap_features
        elif features is not None:
            feat = features
        elif self.pca_features is not None:
            feat = self.pca_features
        elif self.combined_features is not None:
            feat = self.combined_features
        else:
            raise ValueError("No features available.")

        feat_scaled = StandardScaler().fit_transform(feat)
        n_cells = len(feat_scaled)

        if k_range is None:
            k_range = list(range(2, min(21, n_cells // 5)))

        try:
            import leidenalg
            import igraph as ig
        except ImportError:
            raise ImportError("leidenalg required for cluster discovery.")

        # Build k-NN graph once
        k = min(leiden_k_neighbors, n_cells - 1)
        knn_graph = kneighbors_graph(feat_scaled, n_neighbors=k, mode='distance')
        sources, targets = knn_graph.nonzero()
        similarities = 1.0 / (1.0 + knn_graph.data)
        edges = list(zip(sources.tolist(), targets.tolist()))
        g = ig.Graph(n=n_cells, edges=edges, directed=False)
        g.es['weight'] = similarities.tolist()

        # Sweep resolutions with multiple seeds for robust stability estimation.
        # For each resolution, run Leiden with n_seeds different random seeds.
        # Stability = mean ARI across seeds at the same resolution producing the same k.
        n_seeds = 5
        resolutions = np.logspace(-2, 1, n_resolutions)
        sweep_results = []  # (resolution, seed, n_clusters, labels)

        for res in resolutions:
            for s in range(n_seeds):
                partition = leidenalg.find_partition(
                    g,
                    leidenalg.RBConfigurationVertexPartition,
                    weights='weight',
                    resolution_parameter=res,
                    n_iterations=-1,
                    seed=42 + s
                )
                labels = np.array(partition.membership)
                n_clust = len(set(labels))
                sweep_results.append((res, s, n_clust, labels))

        # Group by k: collect all (resolution, seed, labels) that produced each k
        from collections import defaultdict
        k_to_entries = defaultdict(list)  # k -> [(res, seed, labels), ...]
        for res, s, nc, labels in sweep_results:
            if nc in k_range:
                k_to_entries[nc].append((res, s, labels))

        # Evaluate each k
        silhouette_scores = {}
        stability_scores = {}
        resolution_map = {}
        all_labels = {}

        for nc in sorted(k_to_entries.keys()):
            entries = k_to_entries[nc]

            # Pick representative labels: from the most common resolution for this k
            res_counts = defaultdict(int)
            for res, s, lab in entries:
                res_counts[res] += 1
            best_res = max(res_counts, key=res_counts.get)
            best_entries = [(s, lab) for res, s, lab in entries if res == best_res]
            labels = best_entries[0][1]  # seed=0 at best resolution
            resolution_map[nc] = best_res
            all_labels[nc] = labels

            # Silhouette score
            if nc >= 2 and nc < n_cells:
                try:
                    sil = silhouette_score(feat_scaled, labels,
                                          sample_size=min(2000, n_cells),
                                          random_state=42)
                except ValueError:
                    sil = -1.0
            else:
                sil = -1.0
            silhouette_scores[nc] = sil

            # Stability: mean ARI across ALL pairs of labelings that produced this k
            # (across different resolutions AND seeds)
            all_labs = [lab for _, _, lab in entries]
            if len(all_labs) >= 2:
                ari_vals = []
                # Sample pairs to avoid O(n^2) for many entries
                n_pairs = min(20, len(all_labs) * (len(all_labs) - 1) // 2)
                rng_ari = np.random.RandomState(42)
                for _ in range(n_pairs):
                    i, j = rng_ari.choice(len(all_labs), 2, replace=False)
                    ari_vals.append(adjusted_rand_score(all_labs[i], all_labs[j]))
                stability_scores[nc] = np.mean(ari_vals)
            else:
                stability_scores[nc] = 0.0

        if not silhouette_scores:
            print("  No valid k values found in sweep range.")
            return {'recommended_k': k_range[len(k_range) // 2],
                    'k_values': [], 'silhouette_scores': {},
                    'stability_scores': {}, 'resolution_map': {},
                    'all_labels': {}}

        # Combined score: normalize silhouette and stability, average
        k_vals = sorted(silhouette_scores.keys())
        sil_arr = np.array([silhouette_scores[k] for k in k_vals])
        stab_arr = np.array([stability_scores[k] for k in k_vals])

        # Normalize to [0, 1]
        def _norm(x):
            r = x.max() - x.min()
            return (x - x.min()) / r if r > 0 else np.ones_like(x) * 0.5

        sil_norm = _norm(sil_arr)
        stab_norm = _norm(stab_arr)

        # Score = silhouette * stability.  This naturally zeros out
        # unstable k values and rewards k that is both well-separated
        # AND reproducible across resolutions.
        # Exclude k=2 (trivially stable, not biologically useful).
        k_arr = np.array(k_vals, dtype=float)
        product = sil_arr * stab_arr
        product[k_arr < 3] = 0.0

        combined = _norm(product) if product.max() > 0 else product

        # Among top scorers (within 5% of max), pick smallest k (parsimony)
        if product.max() > 0:
            threshold = product.max() * 0.95
            candidates = [k_vals[i] for i in range(len(k_vals))
                         if product[i] >= threshold]
            recommended_k = min(candidates)
            best_idx = k_vals.index(recommended_k)
        else:
            best_idx = np.argmax(sil_arr)
            recommended_k = k_vals[best_idx]

        space = 'UMAP' if use_umap else 'PCA'
        report('Discovery', f'Leiden on the {space}, {n_resolutions} resolutions: k = '
                            f'{recommended_k} (silhouette {silhouette_scores[recommended_k]:.3f}, '
                            f'stability {stability_scores[recommended_k]:.2f})')
        for name, values in (('k', k_vals),
                             ('silhouette', [f'{silhouette_scores[k]:.2f}' for k in k_vals]),
                             ('stability', [f'{stability_scores[k]:.2f}' for k in k_vals])):
            print(' ' * 13 + f'{name:<11}' + ''.join(f'{v:>5}' for v in values))

        result = {
            'recommended_k': recommended_k,
            'k_values': k_vals,
            'silhouette_scores': silhouette_scores,
            'stability_scores': stability_scores,
            'combined_scores': dict(zip(k_vals, combined)),
            'resolution_map': resolution_map,
            'all_labels': all_labels,
        }

        # Cross-validate: run on the OTHER feature space and intersect
        if cross_validate and self.pca_features is not None and self.umap_features is not None:
            alt_umap = not use_umap  # run the opposite space
            alt_space = 'PCA' if use_umap else 'UMAP'
            alt_result = self.discover_optimal_clusters(
                k_range=k_range,
                use_umap=alt_umap,
                leiden_k_neighbors=leiden_k_neighbors,
                n_resolutions=n_resolutions,
                cross_validate=False,  # prevent recursion
            )

            # Find k values stable in both spaces (stability > 0.5)
            min_stab = 0.5
            primary_stable = {k for k in k_vals
                             if stability_scores.get(k, 0) >= min_stab and k >= 3}
            alt_stable = {k for k in alt_result['k_values']
                         if alt_result['stability_scores'].get(k, 0) >= min_stab and k >= 3}
            both_stable = sorted(primary_stable & alt_stable)

            if both_stable:
                # Among jointly stable k values, pick best by primary product score
                best_k = max(both_stable,
                            key=lambda k: product[k_vals.index(k)]
                            if k in k_vals else 0)
                result['recommended_k'] = best_k
                result['cross_validated'] = True
                result['alt_stability'] = alt_result['stability_scores']
                result['jointly_stable'] = both_stable
                report('Both', f'k stable (>= {min_stab}) on {space} and {alt_space}: '
                               f'{both_stable} -> k = {best_k}')
            else:
                report('Both', f'no k stable on both {space} and {alt_space} -- keeping '
                               f'k = {recommended_k}')
                result['cross_validated'] = False
                result['jointly_stable'] = []

        self.cluster_discovery = result
        return result

    @staticmethod
    def reduce_to_umap(features: np.ndarray, n_pca: int = 20,
                       n_neighbors: int = 15, min_dist: float = 0.1,
                       spread: float = 1.0) -> np.ndarray:
        """Standalone PCA + UMAP reduction (does not modify pipeline state).

        Parameters
        ----------
        features : ndarray
            Raw feature matrix (n_cells, n_features).
        n_pca : int
            Number of PCA components before UMAP.
        n_neighbors, min_dist, spread : float
            UMAP parameters. Higher spread = more space between clusters.

        Returns
        -------
        ndarray
            (n_cells, 2) UMAP embedding.
        """
        from umap import UMAP
        import warnings

        n_comp = min(n_pca, features.shape[1])
        scaled = StandardScaler().fit_transform(features)
        pca_out = PCA(n_components=n_comp).fit_transform(scaled)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=UserWarning, module='umap')
            embedding = UMAP(
                n_neighbors=n_neighbors, min_dist=min_dist,
                spread=spread, random_state=42
            ).fit_transform(pca_out)
        return embedding

    def apply_umap(self, n_neighbors: int, min_dist: float,
                   spread: float = 1.0) -> np.ndarray:
        from umap import UMAP
        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=UserWarning, module='umap')
            self.umap_model = UMAP(
                n_neighbors=n_neighbors, min_dist=min_dist,
                spread=spread, random_state=42
            )
            self.umap_features = self.umap_model.fit_transform(self.pca_features)

        report('UMAP', f'2D map of the PCA (neighbours {n_neighbors}, min distance '
                       f'{min_dist:g}, spread {spread:g})')

        return self.umap_features

    def cluster_cells(self, n_clusters: int, method: str = 'kmeans', use_combined: bool = True,
                     use_umap: bool = False, leiden_k_neighbors: int = 15,
                     leiden_resolution: Optional[float] = None, view: str = '') -> np.ndarray:
        """
        Cluster cells using various algorithms; reports one line (``view``
        names the clustering in it, e.g. 'AE').

        Parameters
        ----------
        n_clusters : int
            Number of clusters to find. For graph-based methods (leiden, louvain),
            used as target when leiden_resolution is None (auto-tuning).
        method : str
            Clustering method: 'kmeans', 'hierarchical', 'gmm', 'hdbscan',
            'leiden', or 'louvain'.
        use_combined : bool
            If True, use combined features (based on user's feature selection).
            If False, use only PCA features.
        use_umap : bool
            If True, cluster on UMAP embeddings (often aligns better visually).
            If False, use combined/PCA features.
        leiden_k_neighbors : int
            Number of neighbors for the k-NN graph in leiden/louvain methods.
        leiden_resolution : float or None
            Resolution parameter for leiden/louvain. Higher = more clusters.
            If None, auto-tunes to approximate n_clusters.
        """
        # Select features for clustering
        if use_umap and hasattr(self, 'umap_features') and self.umap_features is not None:
            features = self.umap_features
            feature_name = "UMAP embeddings"
        elif use_combined and hasattr(self, 'combined_features') and self.combined_features is not None:
            features = self.combined_features
            feature_name = "combined features"
        elif hasattr(self, 'pca_features') and self.pca_features is not None:
            features = self.pca_features
            feature_name = "PCA features"
        else:
            # Provide helpful error message
            error_msg = "No features available for clustering.\n"
            if use_combined:
                error_msg += "  - combined_features is None: Run combine_features() first\n"
                error_msg += "  - Ensure you selected at least one feature type in the morphometric widget\n"
                error_msg += "  - Feature types: spectral, autoencoder, curvature, zernike, fractal, orientation, spharm\n"
            if use_umap:
                error_msg += "  - umap_features is None: Run compute_umap() first\n"
            if not use_combined and not use_umap:
                error_msg += "  - pca_features is None: Run apply_pca() first\n"
            raise ValueError(error_msg)

        detail = ''     # method settings for the report line

        # Standardize features for all methods (critical when using combined
        # features with mixed scales; harmless on UMAP/PCA which are already
        # roughly scaled).
        from sklearn.preprocessing import StandardScaler
        features_scaled = StandardScaler().fit_transform(features)

        if method == 'kmeans':
            # Fast K-means with k-means++ initialization (only 1 init needed)
            from sklearn.cluster import MiniBatchKMeans
            # Use MiniBatchKMeans for speed, or regular KMeans with n_init=1
            if len(features) > 1000:
                # MiniBatch for large datasets
                kmeans = MiniBatchKMeans(
                    n_clusters=n_clusters,
                    random_state=42,
                    batch_size=256,
                    n_init=3,
                    max_iter=100
                )
            else:
                # Regular KMeans but faster settings
                kmeans = KMeans(
                    n_clusters=n_clusters,
                    random_state=42,
                    n_init=3,  # Reduced from 10 for speed
                    max_iter=100,
                    algorithm='elkan'  # Faster for dense data
                )
            self.cluster_labels = kmeans.fit_predict(features_scaled)
            self.cluster_model = kmeans

        elif method == 'hierarchical':
            from sklearn.cluster import AgglomerativeClustering
            hierarchical = AgglomerativeClustering(
                n_clusters=n_clusters,
                linkage='ward'
            )
            self.cluster_labels = hierarchical.fit_predict(features_scaled)
            self.cluster_model = hierarchical

        elif method == 'gmm':
            from sklearn.mixture import GaussianMixture
            gmm = GaussianMixture(
                n_components=n_clusters,
                random_state=42,
                max_iter=100,
                n_init=3
            )
            self.cluster_labels = gmm.fit_predict(features_scaled)
            self.cluster_model = gmm

        elif method == 'hdbscan':
            # HDBSCAN - density-based clustering with variable cluster sizes
            from sklearn.cluster import HDBSCAN

            # min_cluster_size controls minimum cluster size
            # min_samples controls noise sensitivity (higher = more conservative)
            min_cluster_size = max(5, len(features) // 50)  # At least 2% of cells
            min_samples = max(3, min_cluster_size // 2)
            detail = f', min cluster size {min_cluster_size}'

            hdbscan = HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                metric='euclidean',
                cluster_selection_method='eom'  # Excess of Mass - better for varying densities
            )
            self.cluster_labels = hdbscan.fit_predict(features_scaled)
            self.cluster_model = hdbscan

        elif method == 'leiden':
            # Leiden community detection (graph-based, often better for biological data)
            try:
                import leidenalg
                import igraph as ig
            except ImportError:
                print("WARNING: leidenalg / igraph not installed (pip install leidenalg "
                      "python-igraph) -- Louvain instead")
                method = 'louvain'

            if method == 'leiden':
                from sklearn.neighbors import kneighbors_graph

                k = leiden_k_neighbors
                knn_graph = kneighbors_graph(features_scaled, n_neighbors=k, mode='distance')

                # Convert distances to similarities (high weight = strong connection)
                sources, targets = knn_graph.nonzero()
                distances = knn_graph.data
                similarities = 1.0 / (1.0 + distances)
                edges = list(zip(sources.tolist(), targets.tolist()))

                g = ig.Graph(n=len(features), edges=edges, directed=False)
                g.es['weight'] = similarities.tolist()

                if leiden_resolution is not None:
                    # Use explicit resolution
                    detail = f', resolution {leiden_resolution:.3g}'
                    partition = leidenalg.find_partition(
                        g,
                        leidenalg.RBConfigurationVertexPartition,
                        weights='weight',
                        resolution_parameter=leiden_resolution,
                        n_iterations=-1,
                        seed=42
                    )
                else:
                    # Auto-tune resolution to approximate n_clusters via bisection
                    lo, hi = 0.01, 5.0
                    best_partition = None
                    best_diff = float('inf')

                    for iteration in range(20):
                        mid = (lo + hi) / 2.0
                        part = leidenalg.find_partition(
                            g,
                            leidenalg.RBConfigurationVertexPartition,
                            weights='weight',
                            resolution_parameter=mid,
                            n_iterations=-1,
                            seed=42
                        )
                        n_found = len(set(part.membership))
                        diff = abs(n_found - n_clusters)

                        if diff < best_diff:
                            best_diff = diff
                            best_partition = part

                        if n_found == n_clusters:
                            break
                        elif n_found < n_clusters:
                            lo = mid
                        else:
                            hi = mid

                    partition = best_partition
                    detail = (f', resolution {(lo + hi) / 2.0:.3g} tuned to '
                              f'{n_clusters} clusters')

                self.cluster_labels = np.array(partition.membership)
                self.cluster_model = partition

        if method == 'louvain':
            # Louvain community detection (alternative to Leiden)
            try:
                from sklearn.neighbors import kneighbors_graph
                from sknetwork.clustering import Louvain

                k = leiden_k_neighbors
                knn_dist = kneighbors_graph(features_scaled, n_neighbors=k, mode='distance')

                # Convert distances to similarities for connectivity weights
                knn_sim = knn_dist.copy()
                knn_sim.data = 1.0 / (1.0 + knn_sim.data)

                resolution = leiden_resolution if leiden_resolution is not None else 1.0

                if leiden_resolution is not None:
                    detail = f', resolution {resolution:.3g}'
                    louvain = Louvain(resolution=resolution, random_state=42)
                    self.cluster_labels = louvain.fit_predict(knn_sim)
                else:
                    # Auto-tune resolution to approximate n_clusters
                    lo, hi = 0.01, 5.0
                    best_labels = None
                    best_diff = float('inf')

                    for iteration in range(20):
                        mid = (lo + hi) / 2.0
                        louvain = Louvain(resolution=mid, random_state=42)
                        labels = louvain.fit_predict(knn_sim)
                        n_found = len(np.unique(labels))
                        diff = abs(n_found - n_clusters)

                        if diff < best_diff:
                            best_diff = diff
                            best_labels = labels

                        if n_found == n_clusters:
                            break
                        elif n_found < n_clusters:
                            lo = mid
                        else:
                            hi = mid

                    self.cluster_labels = best_labels
                    detail = (f', resolution {(lo + hi) / 2.0:.3g} tuned to '
                              f'{n_clusters} clusters')

                self.cluster_model = louvain
            except ImportError:
                print("WARNING: scikit-network not installed (pip install scikit-network) "
                      "-- k-means instead")
                method = 'kmeans'

                # Fallback to k-means
                kmeans = KMeans(
                    n_clusters=n_clusters,
                    random_state=42,
                    n_init=3,
                    max_iter=100,
                    algorithm='elkan'
                )
                self.cluster_labels = kmeans.fit_predict(features_scaled)
                self.cluster_model = kmeans

        if method not in ['kmeans', 'hierarchical', 'gmm', 'hdbscan', 'leiden', 'louvain']:
            raise ValueError(f"Unknown clustering method: {method}")

        unique, counts = np.unique(self.cluster_labels, return_counts=True)
        sizes = dict(zip(unique.tolist(), counts.tolist()))
        noise = sizes.pop(-1, 0)
        report('Clusters', (f'{view}: ' if view else '')
               + f'{len(sizes)} by {method} on the {feature_name}{detail}; sizes '
               + ' '.join(str(sizes[c]) for c in sorted(sizes))
               + (f', {noise} noise' if noise else ''))
        return self.cluster_labels

    def compute_intensity_features(self, intensity_img: Optional[np.ndarray] = None) -> pd.DataFrame:
        if intensity_img is None:
            intensity_img = self.intensity_img

        if intensity_img is None:
            print("No intensity image available")
            return None

        print("\nComputing intensity features...")

        intensity_features = []

        for item in tqdm(self.individual_masks, desc="Intensity features"):
            # Handle all formats
            if len(item) == 5:
                label_id, mask, bbox, dataset_idx, dataset_label = item
            elif len(item) == 3:
                label_id, mask, bbox = item
                # Extract ROI from intensity image using bbox
                z_min, z_max, y_min, y_max, x_min, x_max = bbox

                # Handle intensity image dimension mismatch (intensity may have fewer Z slices)
                z_min_int = min(z_min, intensity_img.shape[0])
                z_max_int = min(z_max, intensity_img.shape[0])
                y_min_int = min(y_min, intensity_img.shape[1])
                y_max_int = min(y_max, intensity_img.shape[1])
                x_min_int = min(x_min, intensity_img.shape[2])
                x_max_int = min(x_max, intensity_img.shape[2])

                # Extract intensity ROI
                intensity_roi = intensity_img[z_min_int:z_max_int, y_min_int:y_max_int, x_min_int:x_max_int]

                # Get intensities only where mask is positive
                # Resize mask if needed to match intensity ROI
                if intensity_roi.shape != mask.shape:
                    # Mask might extend beyond intensity image - crop mask
                    mask_cropped = mask[:intensity_roi.shape[0], :intensity_roi.shape[1], :intensity_roi.shape[2]]
                    cell_intensities = intensity_roi[mask_cropped > 0]
                else:
                    cell_intensities = intensity_roi[mask > 0]
            else:
                # Old format: full-size mask
                label_id, mask = item
                cell_intensities = intensity_img[mask > 0]

            if len(cell_intensities) > 0:
                intensity_features.append({
                    'label_id': label_id,
                    'intensity_mean': cell_intensities.mean(),
                    'intensity_max': cell_intensities.max(),
                    'intensity_min': cell_intensities.min(),
                    'intensity_std': cell_intensities.std()
                })
            else:
                # No intensity data for this cell (outside intensity image bounds)
                intensity_features.append({
                    'label_id': label_id,
                    'intensity_mean': 0.0,
                    'intensity_max': 0.0,
                    'intensity_min': 0.0,
                    'intensity_std': 0.0
                })

        intensity_df = pd.DataFrame(intensity_features)
        print(f"Computed intensity features: {intensity_df.shape}")

        return intensity_df

    def build_spatial_graph(self, method: str = 'knn', k: int = 10, radius: float = None) -> np.ndarray:
        """
        Build spatial neighborhood graph from cell centroids.

        Parameters:
        - method: 'knn' (k-nearest neighbors), 'radius' (distance threshold), or 'delaunay'
        - k: number of neighbors for knn
        - radius: distance threshold for radius method

        Returns:
        - adjacency_matrix: sparse matrix (n_cells x n_cells)
        """
        # Extract centroids
        positions = self._get_cell_positions()
        n_cells = len(positions)
        detail = ''

        from scipy.spatial import cKDTree, Delaunay
        from scipy.sparse import lil_matrix

        adjacency = lil_matrix((n_cells, n_cells), dtype=np.float32)

        if method == 'knn':
            # k-NN graph - OPTIMIZED with cKDTree
            detail = f', k {k}'
            tree = cKDTree(positions)
            distances, indices = tree.query(positions, k=k+1)  # +1 because includes self

            # Gaussian weights with adaptive bandwidth (median k-NN distance)
            median_dist = np.median(distances[:, 1:])
            sigma = median_dist * 1.5

            for i in range(n_cells):
                for j, dist in zip(indices[i, 1:], distances[i, 1:]):  # Skip self
                    adjacency[i, j] = np.exp(-dist**2 / (2 * sigma**2))
                    adjacency[j, i] = adjacency[i, j]  # Symmetric

        elif method == 'radius':
            # Radius graph - OPTIMIZED with cKDTree
            if radius is None:
                # Auto-compute radius as median k-NN distance
                tree = cKDTree(positions)
                distances, _ = tree.query(positions, k=6)
                radius = np.median(distances[:, -1]) * 1.5
                detail = ' (auto)'
            detail = f', radius {radius:.3g}{detail}'
            tree = cKDTree(positions)
            pairs = tree.query_pairs(r=radius, output_type='ndarray')

            for i, j in pairs:
                dist = np.linalg.norm(positions[i] - positions[j])
                weight = 1.0 / (1.0 + dist)
                adjacency[i, j] = weight
                adjacency[j, i] = weight

        elif method == 'delaunay':
            # Delaunay triangulation - natural neighbors
            tri = Delaunay(positions)

            # Extract edges from simplices
            for simplex in tri.simplices:
                for i in range(len(simplex)):
                    for j in range(i+1, len(simplex)):
                        idx_i, idx_j = simplex[i], simplex[j]
                        dist = np.linalg.norm(positions[idx_i] - positions[idx_j])
                        weight = 1.0 / (1.0 + dist)
                        adjacency[idx_i, idx_j] = weight
                        adjacency[idx_j, idx_i] = weight

        adjacency = adjacency.tocsr()  # Convert to CSR for efficient operations
        n_edges = adjacency.nnz // 2  # Divide by 2 because symmetric
        report('Graph', f'{method} of the cell centroids{detail}: {n_edges} edges, '
                        f'{n_edges * 2 / n_cells:.1f} neighbours per cell')

        self.spatial_graph = adjacency
        return adjacency

    def compute_spatial_features(self, feature_matrix: np.ndarray = None) -> pd.DataFrame:
        """
        Compute spatial features based on neighborhood graph.

        Parameters:
        - feature_matrix: (n_cells x n_features) matrix to analyze spatially
                         If None, uses combined_features

        Returns:
        - DataFrame with spatial statistics
        """
        if self.spatial_graph is None:
            raise ValueError("Spatial graph not built. Run build_spatial_graph() first.")

        if feature_matrix is None:
            # Prefer PCA features for neighborhood similarity (lower-dimensional,
            # avoids curse of dimensionality in cosine similarity)
            if self.pca_features is not None:
                feature_matrix = self.pca_features
            elif self.combined_features is not None:
                feature_matrix = self.combined_features
            else:
                raise ValueError("No feature matrix available")

        n_cells = feature_matrix.shape[0]
        from scipy.sparse import issparse, csr_matrix

        # Ensure spatial_graph is sparse CSR for fast row access
        adj = self.spatial_graph
        if not issparse(adj):
            adj = csr_matrix(adj)
        elif not isinstance(adj, csr_matrix):
            adj = adj.tocsr()

        # 1. Local density (number of neighbors)
        degrees = np.array(adj.sum(axis=1)).flatten()

        # 2. Neighborhood feature similarity (sparse, avoids N^2 cosine matrix)
        from sklearn.preprocessing import normalize
        feat_normed = normalize(feature_matrix, norm='l2', axis=1)

        # (adj @ feat_normed) gives sum of neighbor feature vectors per cell;
        # dotting each row with its own normed vector gives sum of cosine sims.
        neighbor_feat_sum = adj.dot(feat_normed)  # (n_cells, n_features)
        # Per-cell: sum_j w_ij cos(i,j) = row_i(neighbor_feat_sum) . feat_normed[i]
        cosine_sums = np.array(
            (neighbor_feat_sum * feat_normed).sum(axis=1)
        ).flatten()
        neighbor_counts = np.array(adj.astype(bool).sum(axis=1)).flatten()
        neighborhood_sim = np.divide(
            cosine_sums, neighbor_counts,
            out=np.zeros(n_cells), where=neighbor_counts > 0
        )

        # 3. Cluster homogeneity (vectorized via sparse matrix ops)
        if self.cluster_labels is not None:
            # Build binary indicator matrix: (n_cells, n_clusters)
            labels = self.cluster_labels
            n_clusters = len(np.unique(labels[labels >= 0]))
            indicator = csr_matrix(
                (np.ones(n_cells), (np.arange(n_cells), labels)),
                shape=(n_cells, labels.max() + 1)
            )
            # For each cell, count how many neighbors share the same cluster
            same_cluster_counts = np.array(
                (adj.astype(bool).dot(indicator)).multiply(indicator).sum(axis=1)
            ).flatten()
            cluster_homogeneity = np.divide(
                same_cluster_counts, neighbor_counts,
                out=np.zeros(n_cells), where=neighbor_counts > 0
            )
        else:
            cluster_homogeneity = np.zeros(n_cells)

        # 4. Spatial autocorrelation (Moran's I) for first PC -- vectorized
        morans = ''
        if hasattr(self, 'pca_features') and self.pca_features is not None:
            pc1 = self.pca_features[:, 0]
            pc1_centered = pc1 - pc1.mean()

            # Moran's I = (N/W) * (x^T W x) / (x^T x)
            W_total = adj.sum()
            numerator = pc1_centered @ adj.dot(pc1_centered)
            denominator = (pc1_centered ** 2).sum()
            morans_i = (n_cells / W_total) * (numerator / denominator)
            morans = f"; Moran's I of PC1 {morans_i:.2f}"

        # Build DataFrame
        spatial_df = pd.DataFrame({
            'local_density': degrees,
            'neighborhood_similarity': neighborhood_sim,
            'cluster_homogeneity': cluster_homogeneity
        })

        report('Neighbours', f'local density {degrees.mean():.1f}, shape similarity '
                             f'{neighborhood_sim.mean():.2f}, same cluster '
                             f'{cluster_homogeneity.mean():.0%} (means over the cells)'
                             f'{morans}')
        self.spatial_features = spatial_df
        return spatial_df

    def neighborhood_enrichment_test(
        self,
        cluster_labels: Optional[np.ndarray] = None,
        n_permutations: int = 1000,
        seed: int = 42,
        view: str = '',
    ) -> Dict:
        """Test whether cluster pairs neighbor each other more/less than chance.

        Reports one line; *view* names the clustering in it (e.g. 'AE').

        Parameters
        ----------
        cluster_labels : ndarray or None
            Cluster assignments. If None, uses ``self.cluster_labels``.
        n_permutations : int
            Number of label permutations for the null distribution.
        seed : int
            Random seed for reproducibility.

        Returns
        -------
        dict
            ``observed`` (n_clust, n_clust), ``z_scores``, ``p_values``,
            ``cluster_ids``.
        """
        from scipy.sparse import issparse, triu

        if self.spatial_graph is None:
            raise ValueError("Spatial graph required. Run build_spatial_graph() first.")

        labels = cluster_labels if cluster_labels is not None else self.cluster_labels
        if labels is None:
            raise ValueError("No cluster labels available.")

        adj = self.spatial_graph
        # Extract upper-triangle edges (undirected)
        upper = triu(adj, format='coo')
        src, dst = upper.row, upper.col

        unique_ids = sorted(set(labels[labels >= 0]))
        n_clust = len(unique_ids)
        id_map = {c: i for i, c in enumerate(unique_ids)}

        # Map labels to contiguous indices (-1 stays -1)
        mapped = np.array([id_map.get(l, -1) for l in labels])

        def _count_pairs(lab):
            counts = np.zeros((n_clust, n_clust), dtype=np.float64)
            ls, ld = lab[src], lab[dst]
            valid = (ls >= 0) & (ld >= 0)
            ls, ld = ls[valid], ld[valid]
            np.add.at(counts, (ls, ld), 1)
            np.add.at(counts, (ld, ls), 1)  # symmetric
            return counts

        observed = _count_pairs(mapped)

        rng = np.random.RandomState(seed)
        perm_counts = np.zeros((n_permutations, n_clust, n_clust))
        for i in range(n_permutations):
            perm_labels = rng.permutation(mapped)
            perm_counts[i] = _count_pairs(perm_labels)

        perm_mean = perm_counts.mean(axis=0)
        perm_std = perm_counts.std(axis=0) + 1e-10

        z_scores = (observed - perm_mean) / perm_std
        # Two-tailed p-value from permutation distribution
        p_values = np.minimum(
            (np.sum(perm_counts >= observed[None], axis=0) + 1) / (n_permutations + 1),
            (np.sum(perm_counts <= observed[None], axis=0) + 1) / (n_permutations + 1),
        ) * 2

        self.enrichment_results = {
            'observed': observed,
            'z_scores': z_scores,
            'p_values': p_values,
            'cluster_ids': unique_ids,
        }
        high = np.unravel_index(np.argmax(z_scores), z_scores.shape)
        low = np.unravel_index(np.argmin(z_scores), z_scores.shape)

        def pair(ij):
            return f'C{unique_ids[ij[0]]}-C{unique_ids[ij[1]]}'

        report('Enrichment', (f'{view}: ' if view else '')
               + f'{n_clust} clusters, {len(src)} neighbour pairs, {n_permutations} '
               f'permutations; most together {pair(high)} z {z_scores[high]:+.1f}, '
               f'most apart {pair(low)} z {z_scores[low]:+.1f}')
        return self.enrichment_results

    def compute_spatial_gradients(
        self,
        feature_dict: Optional[Dict[str, np.ndarray]] = None,
        k_neighbors: int = 6,
    ) -> Dict:
        """Estimate spatial gradients of morphological features.

        For each feature, computes a local weighted gradient vector at each
        cell using its k nearest spatial neighbors.  High gradient magnitude
        indicates morphological transition zones / tissue boundaries.

        Parameters
        ----------
        feature_dict : dict or None
            ``{name: (n_cells,) array}``.  If None, auto-selects from
            available pipeline features (lambda1, elongation, mean curvature,
            PC1).
        k_neighbors : int
            Number of spatial neighbors for gradient estimation.

        Returns
        -------
        dict
            ``gradient_vectors`` (n_cells, n_features, 2),
            ``gradient_magnitude`` (n_cells, n_features),
            ``feature_names``, ``positions``.
        """
        from scipy.spatial import KDTree

        positions = self._get_cell_positions()
        n_cells = len(positions)

        if feature_dict is None:
            feature_dict = {}
            if self.spectral_features is not None:
                feature_dict['lambda1'] = self.spectral_features[:, 0]
            if self.orientation_features is not None:
                feature_dict['elongation'] = self.orientation_features[:, 0]
            if self.curvature_features is not None:
                feature_dict['curvature'] = self.curvature_features[:, 0]
            if self.pca_features is not None:
                feature_dict['PC1'] = self.pca_features[:, 0]

        if not feature_dict:
            raise ValueError("No features available for gradient computation.")

        names = list(feature_dict.keys())
        n_feat = len(names)

        # Batch k-NN
        kdtree = KDTree(positions[:, :2])  # 2D tissue plane
        distances, indices = kdtree.query(positions[:, :2], k=k_neighbors + 1)
        neighbor_idx = indices[:, 1:]
        neighbor_dist = distances[:, 1:]

        # Inverse-distance weights (avoid div-by-zero)
        weights = 1.0 / (neighbor_dist + 1e-10)

        gradients = np.zeros((n_cells, n_feat, 2))
        magnitudes = np.zeros((n_cells, n_feat))

        for fi, name in enumerate(names):
            vals = np.asarray(feature_dict[name], float)
            # A cell whose features failed (NaN) takes the median, as in the embedding
            vals = np.where(np.isfinite(vals), vals, np.nanmedian(vals))
            # For each cell: weighted sum of (f_j - f_i) * (pos_j - pos_i) / |pos_j - pos_i|^2
            for dim in range(2):
                delta_pos = positions[neighbor_idx, dim] - positions[:, dim:dim+1]
                delta_f = vals[neighbor_idx] - vals[:, None]
                # Weighted least-squares gradient component
                grad_dim = np.sum(weights * delta_f * delta_pos, axis=1) / \
                           np.sum(weights * delta_pos**2 + 1e-10, axis=1)
                gradients[:, fi, dim] = grad_dim

            magnitudes[:, fi] = np.linalg.norm(gradients[:, fi], axis=1)

        self.spatial_gradients = {
            'gradient_vectors': gradients,
            'gradient_magnitude': magnitudes,
            'feature_names': names,
            'positions': positions,
        }
        report('Gradients', f'mean |gradient| in XY over the {k_neighbors} nearest cells: ' + ', '.join(f'{name} {magnitudes[:, fi].mean():.3g}'
                                                  for fi, name in enumerate(names)))
        return self.spatial_gradients

    def find_cluster_representatives(
        self,
        feature_matrix: Optional[np.ndarray] = None,
        cluster_labels: Optional[np.ndarray] = None,
    ) -> Dict[int, Dict]:
        """Find medoid and outlier cells for each cluster.

        Parameters
        ----------
        feature_matrix : ndarray or None
            Feature space for distance computation.  Falls back to
            ``combined_features``.
        cluster_labels : ndarray or None
            Cluster assignments.  Falls back to ``self.cluster_labels``.

        Returns
        -------
        dict
            ``{cluster_id: {'medoid_idx', 'outlier_idx', 'medoid_mip',
            'outlier_mip', ...}}``.
        """
        if feature_matrix is None:
            feature_matrix = self.combined_features
        if feature_matrix is None:
            raise ValueError("No feature matrix available.")

        labels = cluster_labels if cluster_labels is not None else self.cluster_labels
        if labels is None:
            raise ValueError("No cluster labels available.")


        representatives = {}
        for cid in sorted(set(labels)):
            if cid < 0:
                continue
            mask = labels == cid
            idx_in_full = np.where(mask)[0]
            feats = feature_matrix[mask]

            centroid = feats.mean(axis=0)
            dists = np.linalg.norm(feats - centroid, axis=1)

            medoid_local = np.argmin(dists)
            outlier_local = np.argmax(dists)
            medoid_idx = idx_in_full[medoid_local]
            outlier_idx = idx_in_full[outlier_local]

            # Extract MIP and 3D mask
            def _get_mask_data(cell_idx):
                item = self.individual_masks[cell_idx]
                mask_3d = item[1] if len(item) >= 2 else None
                if mask_3d is None:
                    return np.zeros((32, 32), dtype=np.float32), None
                mip = mask_3d.max(axis=0).astype(np.float32)
                return mip, mask_3d

            medoid_mip, medoid_mask_3d = _get_mask_data(medoid_idx)
            outlier_mip, _ = _get_mask_data(outlier_idx)

            representatives[cid] = {
                'medoid_idx': medoid_idx,
                'outlier_idx': outlier_idx,
                'medoid_label': self.get_label_ids()[medoid_idx],
                'outlier_label': self.get_label_ids()[outlier_idx],
                'medoid_mip': medoid_mip,
                'medoid_mask_3d': medoid_mask_3d,
                'outlier_mip': outlier_mip,
                'medoid_dist': dists[medoid_local],
                'outlier_dist': dists[outlier_local],
                'cluster_size': mask.sum(),
            }

        report('Examples', f'{len(representatives)} clusters')
        self.cluster_representatives = representatives
        return representatives

    def anatomical_proximity_analysis(
        self,
        structure_mask: np.ndarray,
        structure_name: str = 'structure',
        distance_thresholds: Optional[List[float]] = None,
        cluster_labels: Optional[np.ndarray] = None,
        n_permutations: int = 1000,
        seed: int = 42,
        precomputed_distances: Optional[np.ndarray] = None,
    ) -> Dict:
        """Test whether morphological clusters are enriched near anatomical structures.

        Loads a binary mask (e.g. vessels, nerves) and for each cluster tests
        whether its cells are closer to the structure than expected by chance.

        Parameters
        ----------
        structure_mask : ndarray
            Binary 3D mask of the anatomical structure (same shape as labels).
        structure_name : str
            Label for the structure (for printing/plotting).
        distance_thresholds : list of float or None
            Distance bins in pixels for proximity analysis.
            If None, auto-computed as [10, 25, 50, 100].
        cluster_labels : ndarray or None
            Cluster assignments.  Falls back to ``self.cluster_labels``.
        n_permutations : int
            Permutations for enrichment test.
        seed : int
            Random seed.

        Returns
        -------
        dict
            Per-cluster distance statistics, enrichment z-scores,
            proximity fractions per threshold.
        """
        from scipy import ndimage
        import time

        labels_arr = cluster_labels if cluster_labels is not None else self.cluster_labels
        if labels_arr is None:
            raise ValueError("No cluster labels available.")

        if distance_thresholds is None:
            distance_thresholds = [10, 25, 50, 100]


        # --- Distance computation (cached if precomputed_distances provided) ---
        t0 = time.time()
        positions = self._get_cell_positions()
        n_cells = len(positions)

        if precomputed_distances is not None:
            cell_distances = precomputed_distances
        elif self.labels is not None and self.labels.shape == structure_mask.shape:
            dist_map = ndimage.distance_transform_edt(
                ~structure_mask.astype(bool),
                sampling=getattr(self, 'original_voxel_spacing', None))

            label_ids = self.get_label_ids()
            min_dists = ndimage.minimum(dist_map, self.labels, index=label_ids)
            cell_distances = np.array(min_dists, dtype=np.float64)
        else:
            # Fallback: centroid-based (fast, approximate)
            spacing = getattr(self, 'original_voxel_spacing', (1.0, 1.0, 1.0))
            # Distance transform on a downsampled version for speed
            downsample = max(1, min(structure_mask.shape) // 256)
            if downsample > 1:
                from scipy.ndimage import zoom
                mask_small = zoom(structure_mask.astype(np.float32),
                                 1.0 / downsample, order=0) > 0.5
                dist_small = ndimage.distance_transform_edt(
                    ~mask_small, sampling=[s * downsample for s in spacing])
            else:
                dist_small = ndimage.distance_transform_edt(
                    ~structure_mask.astype(bool), sampling=spacing)
                downsample = 1

            cell_distances = np.zeros(n_cells)
            for i in range(n_cells):
                # positions are (x, y, z); dist_map is (z, y, x)
                aniso = getattr(self, 'original_anisotropy', 1.0)
                z = int(np.clip(positions[i, 2] / aniso / downsample, 0,
                               dist_small.shape[0] - 1))
                y = int(np.clip(positions[i, 1] / downsample, 0,
                               dist_small.shape[1] - 1))
                x = int(np.clip(positions[i, 0] / downsample, 0,
                               dist_small.shape[2] - 1))
                cell_distances[i] = dist_small[z, y, x]

        dt = time.time() - t0

        # Per-cluster statistics
        unique_clusters = sorted(set(labels_arr[labels_arr >= 0]))
        cluster_stats = {}
        for cid in unique_clusters:
            mask = labels_arr == cid
            d = cell_distances[mask]
            cluster_stats[cid] = {
                'mean_distance': d.mean(),
                'median_distance': np.median(d),
                'min_distance': d.min(),
                'std_distance': d.std(),
                'n_cells': mask.sum(),
            }
            for thresh in distance_thresholds:
                frac = (d <= thresh).sum() / len(d)
                cluster_stats[cid][f'within_{thresh}px'] = frac

        # Vectorized permutation test
        rng = np.random.RandomState(seed)
        n_clust = len(unique_clusters)
        observed_medians = np.array([cluster_stats[c]['median_distance']
                                     for c in unique_clusters])

        # Pre-sort distances and use index-based median for speed
        cluster_sizes = np.array([cluster_stats[c]['n_cells']
                                  for c in unique_clusters])
        perm_medians = np.zeros((n_permutations, n_clust))
        for p in range(n_permutations):
            perm_idx = rng.permutation(n_cells)
            perm_dists = cell_distances[perm_idx]
            # Split into cluster-sized chunks and compute medians
            offset = 0
            for ci, sz in enumerate(cluster_sizes):
                perm_medians[p, ci] = np.median(perm_dists[offset:offset + sz])
                offset += sz

        perm_mean = perm_medians.mean(axis=0)
        perm_std = perm_medians.std(axis=0) + 1e-10
        z_scores = (observed_medians - perm_mean) / perm_std
        # Negative z = closer than expected (enriched near structure)
        p_values = (np.sum(perm_medians <= observed_medians[None], axis=0) + 1) / \
                   (n_permutations + 1)

        for ci, cid in enumerate(unique_clusters):
            cluster_stats[cid]['z_score'] = z_scores[ci]
            cluster_stats[cid]['p_value'] = p_values[ci]

        result = {
            'structure_name': structure_name,
            'cell_distances': cell_distances,
            'cluster_stats': cluster_stats,
            'cluster_ids': unique_clusters,
            'distance_thresholds': distance_thresholds,
            'z_scores': dict(zip(unique_clusters, z_scores)),
            'p_values': dict(zip(unique_clusters, p_values)),
        }

        report('Proximity', f"{structure_name}: {int(structure_mask.sum())} voxels; cells "
                            f'at median {np.median(cell_distances):.1f} um '
                            f'({cell_distances.min():.1f} to {cell_distances.max():.1f}), '
                            f'{n_permutations} permutations')
        print(' ' * 13 + f"{'cluster':<9}{'median um':>10}{'z':>8}{'p':>9}    "
              + ''.join(f"{f'< {t} um':>9}" for t in distance_thresholds))
        for cid in unique_clusters:
            s = cluster_stats[cid]
            sig = '***' if s['p_value'] < 0.001 else '**' if s['p_value'] < 0.01 \
                  else '*' if s['p_value'] < 0.05 else ''
            print(' ' * 13 + f"{f'C{cid}':<9}{s['median_distance']:>10.1f}"
                  f"{s['z_score']:>8.2f}{s['p_value']:>9.3f} {sig:<3}"
                  + ''.join(f"{s[f'within_{t}px']:>9.0%}" for t in distance_thresholds))

        return result

    def save_anndata(self, path: str, results_df=None) -> None:
        """Save all pipeline state to an AnnData .h5ad file.

        Packs features, embeddings, cluster labels, and metadata into
        a single file that can be reloaded to resume analysis without
        recomputing features.

        Parameters
        ----------
        path : str
            Output path (should end in .h5ad).
        results_df : DataFrame, optional
            The notebook's results_df.  Stored as ``adata.obs``.
        """
        import anndata as ad
        from scipy.sparse import issparse


        # X = combined features (primary data matrix)
        X = self.combined_features if self.combined_features is not None else np.empty((0, 0))
        n_cells = X.shape[0] if X.shape[0] > 0 else len(self.get_label_ids())

        # obs = per-cell metadata
        obs_dict = {'label_id': self.get_label_ids()[:n_cells]}
        if results_df is not None:
            for col in results_df.columns:
                obs_dict[col] = results_df[col].values[:n_cells]
        elif self.cluster_labels is not None:
            obs_dict['cluster'] = self.cluster_labels[:n_cells]

        import pandas as pd
        obs = pd.DataFrame(obs_dict, index=[str(i) for i in range(n_cells)])

        # obsm = embeddings (PCA, UMAP, etc.)
        obsm = {}
        if self.pca_features is not None:
            obsm['X_pca'] = self.pca_features
        if self.umap_features is not None:
            obsm['X_umap'] = self.umap_features
        if self.autoencoder_embeddings is not None:
            obsm['X_ae'] = self.autoencoder_embeddings

        # Individual feature groups stored in obsm (variable column counts)
        for attr, name in [
            ('spectral_features', 'X_spectral'),
            ('curvature_features', 'X_curvature'),
            ('zernike_features', 'X_zernike'),
            ('fractal_features', 'X_fractal'),
            ('orientation_features', 'X_orientation'),
            ('spharm_features', 'X_spharm'),
            ('polarity_features', 'X_polarity'),
            ('form_features', 'X_form'),
            ('pose_features', 'X_pose'),
            ('cell_polarity', 'X_cell_polarity'),
            ('tissue_normals', 'X_tissue_normal'),
            ('process_features', 'X_process'),
        ]:
            feat = getattr(self, attr, None)
            if feat is not None:
                obsm[name] = feat
        if self.spharm_residual is not None:
            obsm['X_spharm_residual'] = np.asarray(self.spharm_residual, float)[:, None]

        # obsp = spatial graph
        obsp = {}
        if self.spatial_graph is not None:
            g = self.spatial_graph
            if issparse(g):
                obsp['spatial_graph'] = g
            else:
                from scipy.sparse import csr_matrix
                obsp['spatial_graph'] = csr_matrix(g)

        # uns = unstructured metadata
        uns = {
            'original_anisotropy': getattr(self, 'original_anisotropy', 1.0),
            'original_voxel_spacing': np.array(getattr(self, 'original_voxel_spacing', (1.0, 1.0, 1.0)), dtype=np.float64),
        }
        if hasattr(self, 'cluster_discovery') and self.cluster_discovery:
            # Store scalar fields only (anndata doesn't support nested dicts well)
            cd = self.cluster_discovery
            uns['discovery_recommended_k'] = cd.get('recommended_k', 0)
            uns['discovery_k_values'] = np.array(cd.get('k_values', []))
        if hasattr(self, 'enrichment_results') and self.enrichment_results:
            uns['enrichment_z_scores'] = self.enrichment_results['z_scores']
            uns['enrichment_cluster_ids'] = np.array(self.enrichment_results['cluster_ids'])

        adata = ad.AnnData(
            X=X,
            obs=obs,
            obsm=obsm,
            obsp=obsp,
            uns=uns,
        )

        adata.write_h5ad(path)
        report('AnnData', f'{n_cells} cells, {X.shape[1]} features, '
                          f"{', '.join(k.replace('X_', '') for k in obsm)} -- {Path(path).name}")

    def load_anndata(self, path: str) -> 'pd.DataFrame':
        """Load pipeline state from an AnnData .h5ad file.

        Restores features, embeddings, cluster labels, and metadata
        so analysis cells can be re-run without recomputing features.

        Parameters
        ----------
        path : str
            Path to .h5ad file.

        Returns
        -------
        DataFrame
            Reconstructed results_df from ``adata.obs``.
        """
        import anndata as ad
        import pandas as pd

        adata = ad.read_h5ad(path)

        n_cells = adata.n_obs

        # Restore X = combined features
        if adata.X is not None and adata.X.shape[1] > 0:
            self.combined_features = np.array(adata.X)

        # Restore embeddings
        if 'X_pca' in adata.obsm:
            self.pca_features = np.array(adata.obsm['X_pca'])
        if 'X_umap' in adata.obsm:
            self.umap_features = np.array(adata.obsm['X_umap'])
        if 'X_ae' in adata.obsm:
            self.autoencoder_embeddings = np.array(adata.obsm['X_ae'])

        # Restore feature groups from obsm
        for name, attr in [
            ('X_spectral', 'spectral_features'),
            ('X_curvature', 'curvature_features'),
            ('X_zernike', 'zernike_features'),
            ('X_fractal', 'fractal_features'),
            ('X_orientation', 'orientation_features'),
            ('X_spharm', 'spharm_features'),
            ('X_polarity', 'polarity_features'),
            ('X_form', 'form_features'),
            ('X_pose', 'pose_features'),
            ('X_cell_polarity', 'cell_polarity'),
            ('X_tissue_normal', 'tissue_normals'),
            ('X_process', 'process_features'),
        ]:
            if name in adata.obsm:
                setattr(self, attr, np.array(adata.obsm[name]))
        if 'X_spharm_residual' in adata.obsm:
            self.spharm_residual = np.array(adata.obsm['X_spharm_residual']).ravel()

        # Restore spatial graph
        if 'spatial_graph' in adata.obsp:
            self.spatial_graph = adata.obsp['spatial_graph']

        # Restore cluster labels
        if 'cluster' in adata.obs.columns:
            self.cluster_labels = adata.obs['cluster'].values.astype(int)

        # Restore uns
        if 'original_anisotropy' in adata.uns:
            self.original_anisotropy = float(adata.uns['original_anisotropy'])
        if 'original_voxel_spacing' in adata.uns:
            self.original_voxel_spacing = tuple(adata.uns['original_voxel_spacing'])

        # Reconstruct results_df from obs
        results_df = adata.obs.copy()
        results_df.index = range(len(results_df))

        loaded_features = [name.replace('X_', '') for name in adata.obsm.keys()
                          if name.startswith('X_') and name not in ('X_pca', 'X_umap', 'X_ae')]
        report('Resumed', f'{len(results_df)} cells, {results_df.shape[1]} columns; '
                          f"features {', '.join(loaded_features) or 'none'} -- "
                          f'{Path(path).name}')

        return results_df

    def get_napari_scale(self) -> tuple:
        """
        Get napari scale tuple based on original voxel spacing.
        Returns (Z, Y, X) relative scale for proper anisotropic visualization.
        Normalized to smallest voxel dimension.
        """
        if hasattr(self, 'original_voxel_spacing'):
            # Normalize to smallest dimension for napari display
            voxel_z, voxel_y, voxel_x = self.original_voxel_spacing
            min_voxel = min(voxel_z, voxel_y, voxel_x)
            return (voxel_z / min_voxel, voxel_y / min_voxel, voxel_x / min_voxel)
        else:
            # Fallback to isotropic if not set
            return (1.0, 1.0, 1.0)

    def generate_summary_stats(self) -> Dict:
        summary = {
            'n_cells': len(self.individual_masks) if self.individual_masks else 0,
            'n_meshes': len(self.meshes) if self.meshes else 0,
            'spectral_features_shape': self.spectral_features.shape if self.spectral_features is not None else None,
            'embeddings_shape': self.autoencoder_embeddings.shape if self.autoencoder_embeddings is not None else None,
            'pca_variance_explained': self.pca_model.explained_variance_ratio_.sum() if self.pca_model else None,
            'n_clusters': len(np.unique(self.cluster_labels)) if self.cluster_labels is not None else None
        }

        return summary

    def load_classification_labels(
        self,
        label_generator,
        source: str = 'clustering',
        **kwargs
    ):
        """
        Load or generate classification labels.

        Parameters:
        - label_generator: LabelGenerator instance
        - source: 'clustering', 'metadata', or 'file'
        - kwargs: Additional arguments for label generation
        """
        # Check that label_generator has required methods
        required_methods = ['from_clustering', 'from_metadata', 'from_file']
        if not all(hasattr(label_generator, method) for method in required_methods):
            raise TypeError("label_generator must be LabelGenerator instance with methods: " + ", ".join(required_methods))

        label_ids = np.array(self.get_label_ids())

        if source == 'clustering':
            if self.cluster_labels is None:
                raise ValueError("No cluster labels available. Run clustering first.")
            labels, class_mapping = label_generator.from_clustering(
                self.cluster_labels,
                label_ids,
                **kwargs
            )
        elif source == 'metadata':
            if self.metadata is None:
                raise ValueError("No metadata available.")
            labels, class_mapping = label_generator.from_metadata(
                self.metadata,
                label_ids,
                **kwargs
            )
        elif source == 'file':
            labels, class_mapping = label_generator.from_file(**kwargs)
        else:
            raise ValueError(f"Unknown source: {source}")

        self.classification_labels = labels
        self.class_mapping = class_mapping

        print(f"Loaded {len(labels)} classification labels with {len(class_mapping)} classes")

        return labels, class_mapping

    def save_classification_labels(self, filepath: str, include_splits: bool = True):
        """
        Save classification labels to file.

        Parameters:
        - filepath: Path to save labels
        - include_splits: Include train/val/test splits
        """
        if self.classification_labels is None:
            raise ValueError("No classification labels to save")

        try:
            from .label_generator import LabelGenerator
        except ImportError:
            from label_generator import LabelGenerator
        label_gen = LabelGenerator()
        label_gen.labels = self.classification_labels
        label_gen.label_names = np.array(self.get_label_ids())
        label_gen.class_mapping = self.class_mapping
        label_gen.train_indices = self.label_train_indices
        label_gen.val_indices = self.label_val_indices
        label_gen.test_indices = self.label_test_indices

        label_gen.save_labels(filepath, include_splits=include_splits)

    def split_labels_for_training(
        self,
        train_size: float = 0.7,
        val_size: float = 0.15,
        test_size: float = 0.15,
        stratify: bool = True,
        random_state: int = 42
    ):
        """
        Split classification labels into train/val/test sets.

        Parameters:
        - train_size: Fraction for training
        - val_size: Fraction for validation
        - test_size: Fraction for testing
        - stratify: Maintain class distribution
        - random_state: Random seed

        Returns:
        - train_indices, val_indices, test_indices
        """
        if self.classification_labels is None:
            raise ValueError("No classification labels available")

        try:
            from .label_generator import LabelGenerator
        except ImportError:
            from label_generator import LabelGenerator
        label_gen = LabelGenerator()
        label_gen.labels = self.classification_labels
        label_gen.label_names = np.array(self.get_label_ids())
        label_gen.class_mapping = self.class_mapping

        train_idx, val_idx, test_idx = label_gen.train_val_test_split(
            train_size=train_size,
            val_size=val_size,
            test_size=test_size,
            stratify=stratify,
            random_state=random_state
        )

        self.label_train_indices = train_idx
        self.label_val_indices = val_idx
        self.label_test_indices = test_idx

        return train_idx, val_idx, test_idx

    def train_conditional_autoencoder(
        self,
        latent_dim: int = 32,
        embedding_dim: int = 64,
        epochs: int = 100,
        batch_size: int = 16,
        learning_rate: float = 1e-3,
        device: str = 'cuda',
        save_path: Optional[str] = None,
        verbose: bool = True
    ) -> dict:
        """
        Train class-conditional autoencoder for classification.

        Parameters:
        - latent_dim: Latent space dimension
        - embedding_dim: Class embedding dimension
        - epochs: Training epochs
        - batch_size: Batch size
        - learning_rate: Learning rate
        - device: 'cuda' or 'cpu'
        - save_path: Path to save model
        - verbose: Print progress

        Returns:
        - history: Training history dict
        """
        try:
            from .conditional_autoencoder import ConditionalVoxel3DAutoencoder, train_conditional_autoencoder
        except ImportError:
            from conditional_autoencoder import ConditionalVoxel3DAutoencoder, train_conditional_autoencoder

        if self.classification_labels is None:
            raise ValueError("No classification labels. Run load_classification_labels() first.")

        if len(self.individual_masks) == 0:
            raise ValueError("No individual masks. Run extract_individual_masks() first.")

        if self.label_train_indices is None:
            print("No train/val split found. Creating default split...")
            self.split_labels_for_training()

        print(f"\nTraining conditional autoencoder...")
        print(f"  Classes: {len(self.class_mapping)}")
        print(f"  Training samples: {len(self.label_train_indices)}")
        print(f"  Validation samples: {len(self.label_val_indices)}")

        # Prepare masks for autoencoder (resize to uniform size)
        if not hasattr(self, 'autoencoder_masks') or self.autoencoder_masks is None or len(self.autoencoder_masks) != len(self.individual_masks):
            print("  Preparing masks for autoencoder (resizing to 64^3)...")
            self.prepare_masks_for_autoencoder(target_size=64, n_jobs=-1)

        train_data = []
        for idx in self.label_train_indices:
            mask = self.autoencoder_masks[idx]
            label = self.classification_labels[idx]
            train_data.append((mask, label))

        val_data = []
        for idx in self.label_val_indices:
            mask = self.autoencoder_masks[idx]
            label = self.classification_labels[idx]
            val_data.append((mask, label))

        mask_size = train_data[0][0].shape[0]

        model = ConditionalVoxel3DAutoencoder(
            latent_dim=latent_dim,
            input_size=mask_size,
            n_classes=len(self.class_mapping),
            embedding_dim=embedding_dim,
            use_film=True
        )

        if save_path is None:
            from pathlib import Path
            save_path = Path('results') / 'conditional_autoencoder_best.pth'
            save_path.parent.mkdir(exist_ok=True)

        history = train_conditional_autoencoder(
            model=model,
            train_data=train_data,
            val_data=val_data,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            device=device,
            save_path=save_path,
            verbose=verbose
        )

        model.load_state_dict(torch.load(save_path, weights_only=False))
        self.conditional_autoencoder_model = model

        print(f"\nConditional autoencoder training complete")
        print(f"  Final train loss: {history['train_loss'][-1]:.6f}")
        print(f"  Final val loss: {history['val_loss'][-1]:.6f}")

        return history

    def classify_cells(
        self,
        batch_size: int = 8,
        device: str = 'cuda',
        compute_uncertainty: bool = True,
        detect_anomalies: bool = True,
        anomaly_percentile: float = 95.0,
        verbose: bool = True
    ) -> Dict:
        """
        Classify all cells using conditional autoencoder.

        Parameters:
        - batch_size: Batch size for inference
        - device: 'cuda' or 'cpu'
        - compute_uncertainty: Compute uncertainty metrics
        - detect_anomalies: Detect anomalous cells
        - anomaly_percentile: Percentile threshold for anomaly detection (default: 95)
        - verbose: Print progress

        Returns:
        - results: Dict with predictions, uncertainties, anomalies
        """
        try:
            from .diffusion_classifier import DiffusionInspiredClassifier
            from .uncertainty import UncertaintyQuantifier
            from .anomaly_detector import AnomalyDetector
        except ImportError:
            from diffusion_classifier import DiffusionInspiredClassifier
            from uncertainty import UncertaintyQuantifier
            from anomaly_detector import AnomalyDetector

        if self.conditional_autoencoder_model is None:
            raise ValueError("No trained conditional autoencoder. Run train_conditional_autoencoder() first.")

        print("\nClassifying cells...")

        classifier = DiffusionInspiredClassifier(
            model=self.conditional_autoencoder_model,
            class_mapping=self.class_mapping,
            device=device
        )

        # Prepare masks if not already done
        if not hasattr(self, 'autoencoder_masks') or self.autoencoder_masks is None or len(self.autoencoder_masks) != len(self.individual_masks):
            print("  Preparing masks for classification (resizing to 64^3)...")
            self.prepare_masks_for_autoencoder(target_size=64, n_jobs=-1)

        # Use prepared autoencoder masks (uniform size)
        masks = self.autoencoder_masks

        predictions = classifier.classify_batch(
            masks=masks,
            batch_size=batch_size,
            verbose=verbose
        )

        self.predicted_classes = np.array([p['predicted_class_id'] for p in predictions])
        self.class_confidences = np.array([p['confidence'] for p in predictions])

        results = {
            'predictions': predictions,
            'predicted_classes': self.predicted_classes,
            'confidences': self.class_confidences
        }

        if compute_uncertainty:
            print("Computing uncertainty metrics...")
            uncertainty_q = UncertaintyQuantifier()
            uncertainty_metrics = uncertainty_q.compute_uncertainty_metrics(
                predictions,
                true_labels=self.classification_labels if self.classification_labels is not None else None
            )
            results['uncertainty_metrics'] = uncertainty_metrics

        if detect_anomalies:
            print("Detecting anomalies...")
            anomaly_detector = AnomalyDetector()

            anomaly_scores = anomaly_detector.compute_anomaly_scores_from_predictions(predictions)

            # Check if we're in multi-condition mode (applying trained model to new unlabeled data)
            # In multi-condition mode, self.classification_labels is None and train indices are from original data
            is_multi_condition = (self.classification_labels is None)

            # Only use train indices if not in multi-condition mode
            # In multi-condition mode, we're applying a trained model to new data
            # so we shouldn't filter by training indices
            if is_multi_condition or self.label_train_indices is None:
                # Fit threshold on all current data
                anomaly_detector.fit_threshold(anomaly_scores, method='percentile', percentile=anomaly_percentile)
            else:
                # Single condition mode - check if train indices are valid for current data
                if len(self.label_train_indices) > 0:
                    max_idx = max(self.label_train_indices)
                    if max_idx < len(anomaly_scores):
                        # Valid indices - use train subset
                        train_scores = anomaly_scores[self.label_train_indices]
                        anomaly_detector.fit_threshold(train_scores, method='percentile', percentile=anomaly_percentile)
                    else:
                        # Invalid indices - use all data
                        anomaly_detector.fit_threshold(anomaly_scores, method='percentile', percentile=anomaly_percentile)
                else:
                    # Empty indices - use all data
                    anomaly_detector.fit_threshold(anomaly_scores, method='percentile', percentile=anomaly_percentile)

            is_anomaly, anomaly_indices = anomaly_detector.detect_anomalies(anomaly_scores)
            anomaly_stats = anomaly_detector.get_anomaly_statistics(anomaly_scores, is_anomaly)

            self.anomaly_scores = anomaly_scores

            results['anomaly_scores'] = anomaly_scores
            results['is_anomaly'] = is_anomaly
            results['anomaly_indices'] = anomaly_indices
            results['anomaly_stats'] = anomaly_stats

            print(f"  Detected {anomaly_stats['n_anomalies']} anomalies ({anomaly_stats['anomaly_rate']*100:.1f}%)")

        # Store features for visualization only if they match current data
        # Check that features match the number of cells we just classified
        n_cells = len(self.predicted_classes)

        if hasattr(self, 'combined_features') and self.combined_features is not None:
            if len(self.combined_features) == n_cells:
                results['features'] = self.combined_features.copy()
            else:
                print(f"  Note: Combined features ({len(self.combined_features)}) don't match current cells ({n_cells}), not storing")
        elif hasattr(self, 'spectral_features') and self.spectral_features is not None:
            if len(self.spectral_features) == n_cells:
                results['features'] = self.spectral_features.copy()
            else:
                print(f"  Note: Spectral features ({len(self.spectral_features)}) don't match current cells ({n_cells}), not storing")

        print(f"\nClassification complete")
        print(f"  Mean confidence: {self.class_confidences.mean():.3f}")
        print(f"  Class distribution:")
        for class_id, class_name in self.class_mapping.items():
            count = (self.predicted_classes == class_id).sum()
            pct = 100 * count / len(self.predicted_classes)
            print(f"    {class_name}: {count} cells ({pct:.1f}%)")

        return results

    def compare_multiple_conditions(self, condition_paths, condition_names, batch_size=8,
                                    compute_uncertainty=True, detect_anomalies=True,
                                    anomaly_threshold_percentile=95, verbose=True):
        """
        Load and classify multiple conditions for comparison.

        Parameters
        ----------
        condition_paths : list of str
            List of file paths to mask TIFF files for each condition
        condition_names : list of str
            List of condition names (must match length of condition_paths)
        batch_size : int
            Batch size for classification
        compute_uncertainty : bool
            Whether to compute uncertainty quantification
        detect_anomalies : bool
            Whether to detect anomalies
        anomaly_threshold_percentile : float
            Percentile for anomaly threshold
        verbose : bool
            Print progress

        Returns
        -------
        dict
            Dictionary mapping condition names to classification results
        """
        if len(condition_paths) != len(condition_names):
            raise ValueError(f"Number of paths ({len(condition_paths)}) must match number of names ({len(condition_names)})")

        if self.trained_model is None:
            raise ValueError("No trained classifier found. Train classifier first on reference condition.")

        all_results = {}

        for i, (path, name) in enumerate(zip(condition_paths, condition_names)):
            if verbose:
                print(f"\n{'='*70}")
                print(f"Processing condition {i+1}/{len(condition_paths)}: {name}")
                print(f"{'='*70}")
                print(f"Loading masks from: {path}")

            self.load_masks(path)
            self.extract_individual_masks()

            if verbose:
                print(f"Extracted {len(self.individual_masks)} cells")
                print(f"Classifying using trained model...")

            results = self.classify_cells(
                batch_size=batch_size,
                compute_uncertainty=compute_uncertainty,
                detect_anomalies=detect_anomalies,
                anomaly_threshold_percentile=anomaly_threshold_percentile,
                verbose=verbose
            )

            results['condition_name'] = name
            all_results[name] = results

            if verbose:
                print(f"\nCondition '{name}' complete")
                print(f"  Cells classified: {len(results['predicted_classes'])}")
                print(f"  Mean confidence: {results['confidences'].mean():.3f}")
                if detect_anomalies:
                    anomaly_rate = results['is_anomaly'].sum() / len(results['is_anomaly']) * 100
                    print(f"  Anomaly rate: {anomaly_rate:.1f}%")

        if verbose:
            print(f"\n{'='*70}")
            print(f"Multi-Condition Comparison Complete")
            print(f"{'='*70}")
            print(f"Processed {len(all_results)} conditions:")
            for name in condition_names:
                n_cells = len(all_results[name]['predicted_classes'])
                print(f"  {name}: {n_cells} cells")

        return all_results


# The four poses a canonical grid may take (dims of a (batch, 1, z, y, x) tensor)
_HALF_TURNS = ((), (2, 3), (2, 4), (3, 4))

# The losses train_autoencoder offers, and their names in reports
AUTOENCODER_LOSSES = {'bce': 'BCE', 'bce+dice': 'BCE + Dice'}


def _soft_dice_loss(prob: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1 - soft Dice of each grid of a batch, shape (batch,): every cell's own
    overlap, whatever its volume (the +1 keeps an empty grid defined)."""
    overlap = (prob * target).flatten(1).sum(1)
    total = prob.flatten(1).sum(1) + target.flatten(1).sum(1)
    return 1 - (2 * overlap + 1) / (total + 1)


def _reconstruction_loss(prob: torch.Tensor, target: torch.Tensor,
                         loss: str) -> torch.Tensor:
    """The autoencoder's loss on a batch: the mean BCE over all voxels, plus
    for ``'bce+dice'`` the mean soft Dice loss of the cells.  Thin processes,
    about 1% of a cell's volume, hardly move the BCE; in each cell's own
    overlap they count."""
    value = nn.functional.binary_cross_entropy(prob, target)
    if loss == 'bce+dice':
        value = value + _soft_dice_loss(prob, target).mean()
    return value


class Voxel3DAutoencoder(nn.Module):

    def __init__(self, latent_dim=32, input_size=64):
        super(Voxel3DAutoencoder, self).__init__()

        self.input_size = input_size

        # Encoder (input_size -> ... -> latent_spatial_size)
        # With 4 stride-2 layers: size -> size/2 -> size/4 -> size/8 -> size/16
        self.latent_spatial_size = input_size // 16
        if self.latent_spatial_size < 1:
            self.latent_spatial_size = 1

        self.encoder = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv3d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv3d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
        )

        # Latent space
        self.encoded_size = 128 * self.latent_spatial_size ** 3
        self.fc_encode = nn.Linear(self.encoded_size, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, self.encoded_size)

        # Decoder (latent_spatial_size -> ... -> input_size)
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose3d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose3d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose3d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )

    def encode(self, x):
        """The latent vector of a batch."""
        return self.fc_encode(self.encoder(x).view(x.size(0), -1))

    def forward(self, x):
        # Encode
        x = self.encoder(x)
        x = x.view(x.size(0), -1)
        latent = self.fc_encode(x)

        # Decode
        x = self.fc_decode(latent)
        x = x.view(x.size(0), 128, self.latent_spatial_size, self.latent_spatial_size, self.latent_spatial_size)
        reconstructed = self.decoder(x)

        return reconstructed, latent




def validate_mask_quality(labels: np.ndarray) -> Dict:
    # Use bincount for O(1) size calculation instead of O(n) loop
    sizes = np.bincount(labels.ravel())
    sizes = sizes[1:]  # Exclude background (label 0)
    n_cells = len(sizes)

    validation = {
        'n_cells': n_cells,
        'size_mean': sizes.mean(),
        'size_std': sizes.std(),
        'size_min': sizes.min(),
        'size_max': sizes.max(),
        'warnings': []
    }

    if n_cells < 10:
        validation['warnings'].append(f"Very few cells detected ({n_cells})")

    if sizes.min() < 100:
        validation['warnings'].append(f"Very small cells detected (min size: {sizes.min()} voxels)")

    return validation


def save_features(features: np.ndarray, path: str, format: str = 'csv'):
    if format == 'csv':
        df = pd.DataFrame(features)
        df.to_csv(path, index=False)
    elif format == 'npz':
        np.savez_compressed(path, features=features)
    else:
        raise ValueError(f"Unknown format: {format}")


def load_trained_model(path: str, latent_dim: int = 32, device: str = 'cpu'):
    model = Voxel3DAutoencoder(latent_dim=latent_dim)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model
