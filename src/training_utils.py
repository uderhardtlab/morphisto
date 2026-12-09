"""Utilities for human-in-the-loop Cellpose model fine-tuning."""

import json
import gc
import shutil
import logging
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Any, Union

import numpy as np
import tifffile
import matplotlib.pyplot as plt

if TYPE_CHECKING:
    from training_record import TrainingRun

logger = logging.getLogger(__name__)


@dataclass
class TrainingIteration:
    """Records a single fine-tuning iteration."""

    iteration_id: int
    timestamp: str  # ISO format
    model_path: Path
    masks_path: Path
    n_training_images: int
    n_epochs: int
    learning_rate: float
    train_loss_final: float
    test_loss_final: Optional[float] = None
    base_model: Optional[str] = None
    correction_stats: Optional[Dict[str, int]] = None
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        d = asdict(self)
        d['model_path'] = str(d['model_path'])
        d['masks_path'] = str(d['masks_path'])
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'TrainingIteration':
        """Create from dictionary."""
        d['model_path'] = Path(d['model_path'])
        d['masks_path'] = Path(d['masks_path'])
        return cls(**d)


@dataclass
class TrainingConfig:
    """Configuration for Cellpose fine-tuning."""

    learning_rate: float = 1e-5
    n_epochs: int = 100
    weight_decay: float = 0.1
    batch_size: int = 8
    min_masks_per_image: int = 5
    use_gpu: bool = True
    model_name_prefix: str = "nuclei_finetuned"
    # Normalization applied during training. True = Cellpose per-slice [1,99];
    # a dict such as {'lowhigh': [low, high]} applies one fixed global range to
    # every slice, matching a fixed-range inference normalization.
    normalize: Union[bool, Dict[str, Any]] = True
    # What inference must do, written to the model's '_norm.json' sidecar.
    # None = record ``normalize`` when it is a fixed range.  Per-source
    # training (slices pre-normalized, normalize=False) records
    # normalization.PER_VOLUME_TISSUE: each volume's own tissue range.
    inference_norm: Optional[Dict[str, Any]] = None
    # Keep the checkpoint with the best held-out test F1 instead of the final
    # (possibly overfit) model. Requires a test set; ignored without one.
    save_best: bool = True
    checkpoint_every: int = 10
    # Images drawn per epoch (None = every training image, Cellpose's default).
    # Cellpose's learning-rate schedule is tied to the epoch count -- 10 warm-up
    # epochs, and a halving decay over the last 50 only when n_epochs >= 100 --
    # so a smaller epoch keeps the full schedule at a fraction of the steps.
    nimg_per_epoch: Optional[int] = None
    # Mask-reconstruction settings used to score checkpoints and the baseline
    # comparison; set them to the ones used for inference.
    eval_flow_threshold: float = 0.4
    eval_cellprob_threshold: float = 0.0


def suggest_learning_rate(batch_size: int, base_lr: float = 1e-5,
                          base_batch: int = 1) -> float:
    """
    Scale the learning rate linearly with batch size.

    Cellpose-SAM fine-tuning is calibrated at batch_size=1 with lr=1e-5. Raising
    the batch size averages gradients over more patches, so the learning rate is
    scaled up proportionally to keep a comparable per-step update magnitude
    (the linear scaling rule).

    Parameters
    ----------
    batch_size : int
        Batch size to be used for training.
    base_lr : float
        Reference learning rate at base_batch (default 1e-5).
    base_batch : int
        Reference batch size base_lr was calibrated for (default 1).

    Returns
    -------
    float
        base_lr * (batch_size / base_batch).
    """
    if base_batch <= 0:
        return float(base_lr)
    return float(base_lr) * (float(batch_size) / float(base_batch))


def prepare_training_data(
    image: np.ndarray,
    corrected_masks: np.ndarray,
    output_dir: Path,
    slice_axis: int = 0,
    min_masks_per_slice: int = 5,
    mask_suffix: str = "_masks"
) -> Tuple[Path, int]:
    """
    Prepare 3D image/mask pairs for Cellpose training.

    Cellpose 4 trains on 2D slices. This function extracts Z-slices
    from 3D volumes and saves them with proper naming convention.

    Parameters
    ----------
    image : np.ndarray
        3D nuclei channel image (Z, Y, X)
    corrected_masks : np.ndarray
        3D corrected segmentation masks (Z, Y, X)
    output_dir : Path
        Directory to save training data
    slice_axis : int
        Axis to slice along (0 = Z, default)
    min_masks_per_slice : int
        Minimum objects per slice to include in training
    mask_suffix : str
        Suffix for mask files (default: _masks)

    Returns
    -------
    train_dir : Path
        Directory containing prepared training data
    n_slices : int
        Number of valid slices saved
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if image.shape != corrected_masks.shape:
        raise ValueError(
            f"Image shape {image.shape} does not match mask shape {corrected_masks.shape}"
        )

    n_slices = image.shape[slice_axis]
    valid_count = 0

    print(f"Preparing training data from {n_slices} slices...")

    for i in range(n_slices):
        # Extract slice
        if slice_axis == 0:
            img_slice = image[i]
            mask_slice = corrected_masks[i]
        elif slice_axis == 1:
            img_slice = image[:, i, :]
            mask_slice = corrected_masks[:, i, :]
        else:
            img_slice = image[:, :, i]
            mask_slice = corrected_masks[:, :, i]

        # Count unique labels in this slice (excluding background)
        unique_labels = np.unique(mask_slice)
        n_objects = len(unique_labels[unique_labels > 0])

        if n_objects >= min_masks_per_slice:
            # Relabel slice masks to be contiguous (1, 2, 3, ...)
            mask_relabeled = _relabel_sequential(mask_slice)

            # Save with Cellpose naming convention:
            # image: slice_0000.tif
            # mask:  slice_0000_masks.tif
            slice_name = f"slice_{i:04d}"
            img_path = output_dir / f"{slice_name}.tif"
            mask_path = output_dir / f"{slice_name}{mask_suffix}.tif"

            # Normalize image to 0-255 for Cellpose
            img_norm = _normalize_image(img_slice)
            tifffile.imwrite(img_path, img_norm)

            # Save masks as uint16
            tifffile.imwrite(mask_path, mask_relabeled.astype(np.uint16))

            valid_count += 1

    print(f"  Saved {valid_count}/{n_slices} slices with >= {min_masks_per_slice} objects")
    return output_dir, valid_count


def prepare_smart_training_data(
    image: np.ndarray,
    original_masks: np.ndarray,
    corrected_masks: np.ndarray,
    output_dir: Path,
    max_slices: int = 8,
    min_slice_spacing: int = 5,
    include_orthogonal: bool = True,
    anisotropy: float = 1.0,
    min_masks_per_slice: int = 5,  # Match Cellpose's min_train_masks default
    mask_suffix: str = "_masks"
) -> Tuple[Path, int, Dict[str, Any]]:
    """
    Prepare training data using well-spaced slices containing corrections.

    Following Cellpose recommendations for 3D data:
    - Uses FULL slices (not crops) so all cells are properly labeled
    - Selects slices containing corrected cells
    - Ensures slices are well-spaced to avoid redundancy
    - Optionally includes orthogonal views (YZ, XZ) for diversity

    Parameters
    ----------
    image : np.ndarray
        3D nuclei channel image (Z, Y, X)
    original_masks : np.ndarray
        3D original segmentation masks (before corrections)
    corrected_masks : np.ndarray
        3D corrected segmentation masks (after corrections)
    output_dir : Path
        Directory to save training data
    max_slices : int
        Maximum number of slices to use (default: 8)
    min_slice_spacing : int
        Minimum Z-distance between selected slices (default: 5)
    include_orthogonal : bool
        Include YZ and XZ slices for view diversity (default: True)
        Automatically disabled if anisotropy > 1.5
    anisotropy : float
        Z/XY voxel size ratio (default: 1.0). If > 1.5, orthogonal
        slices are skipped because cells appear stretched in YZ/XZ views
    min_masks_per_slice : int
        Minimum objects per slice to include (default: 3)
    mask_suffix : str
        Suffix for mask files (default: _masks)

    Returns
    -------
    train_dir : Path
        Directory containing prepared training data
    n_slices : int
        Number of slices saved
    stats : dict
        Statistics about the selection
    """
    from skimage.measure import regionprops

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Auto-disable orthogonal slices for anisotropic data
    # Cells appear stretched in YZ/XZ views, which confuses the model
    if anisotropy > 1.5 and include_orthogonal:
        print(f"  Anisotropy {anisotropy:.1f}x detected - skipping orthogonal slices")
        include_orthogonal = False

    if image.shape != corrected_masks.shape:
        raise ValueError(
            f"Image shape {image.shape} does not match mask shape {corrected_masks.shape}"
        )

    # Identify modified and added labels
    original_labels = set(np.unique(original_masks)) - {0}
    corrected_labels = set(np.unique(corrected_masks)) - {0}
    added_labels = corrected_labels - original_labels

    modified_labels = set()
    shared_labels = original_labels & corrected_labels
    for label in shared_labels:
        orig_mask = original_masks == label
        corr_mask = corrected_masks == label
        if not np.array_equal(orig_mask, corr_mask):
            modified_labels.add(label)

    target_labels = added_labels | modified_labels

    print(f"Preparing smart training data...")
    print(f"  Corrected labels: {len(target_labels)} ({len(modified_labels)} modified, {len(added_labels)} added)")

    if not target_labels:
        print("  WARNING: No corrections found. Using evenly-spaced slices.")
        # Fall back to evenly spaced slices
        n_z = image.shape[0]
        step = max(1, n_z // max_slices)
        selected_z = list(range(0, n_z, step))[:max_slices]
    else:
        # Find Z-slices containing corrected labels
        props = regionprops(corrected_masks.astype(np.int32))
        target_props = [p for p in props if p.label in target_labels]

        # Get all Z-slices containing corrections
        correction_slices = set()
        for prop in target_props:
            min_z, _, _, max_z, _, _ = prop.bbox
            # Use the middle slice of each corrected object (most representative)
            mid_z = (min_z + max_z) // 2
            correction_slices.add(mid_z)

        correction_slices = sorted(correction_slices)
        print(f"  Slices with corrections: {len(correction_slices)} (Z={correction_slices})")

        # Select well-spaced slices prioritizing those with corrections
        selected_z = _select_spaced_slices(
            correction_slices,
            total_z=image.shape[0],
            max_slices=max_slices,
            min_spacing=min_slice_spacing
        )

    print(f"  Selected Z-slices: {selected_z}")

    # Save XY slices
    slice_count = 0
    for z in selected_z:
        img_slice = image[z]
        mask_slice = corrected_masks[z]

        # Check minimum masks
        n_objects = len(np.unique(mask_slice)) - 1
        if n_objects < min_masks_per_slice:
            continue

        # Relabel sequentially
        mask_relabeled = _relabel_sequential(mask_slice)

        # Save
        slice_name = f"xy_z{z:04d}"
        img_path = output_dir / f"{slice_name}.tif"
        mask_path = output_dir / f"{slice_name}{mask_suffix}.tif"

        img_norm = _normalize_image(img_slice)
        tifffile.imwrite(img_path, img_norm)
        tifffile.imwrite(mask_path, mask_relabeled.astype(np.uint16))
        slice_count += 1

    # Optionally add orthogonal views (YZ, XZ) for diversity
    ortho_count = 0
    if include_orthogonal and len(target_labels) > 0:
        # Find Y and X positions of corrected cells for orthogonal slices
        target_props = [p for p in regionprops(corrected_masks.astype(np.int32))
                       if p.label in target_labels]

        # Get representative Y positions
        y_positions = sorted(set(int(p.centroid[1]) for p in target_props))
        x_positions = sorted(set(int(p.centroid[2]) for p in target_props))

        # Select 1-2 YZ slices
        n_yz = min(2, len(y_positions))
        if n_yz > 0:
            step = max(1, len(y_positions) // n_yz)
            for i in range(0, len(y_positions), step)[:n_yz]:
                y = y_positions[i]
                img_slice = image[:, y, :]  # ZX view
                mask_slice = corrected_masks[:, y, :]

                n_objects = len(np.unique(mask_slice)) - 1
                if n_objects >= min_masks_per_slice:
                    mask_relabeled = _relabel_sequential(mask_slice)
                    slice_name = f"yz_y{y:04d}"
                    tifffile.imwrite(output_dir / f"{slice_name}.tif",
                                    _normalize_image(img_slice))
                    tifffile.imwrite(output_dir / f"{slice_name}{mask_suffix}.tif",
                                    mask_relabeled.astype(np.uint16))
                    ortho_count += 1

        # Select 1-2 XZ slices
        n_xz = min(2, len(x_positions))
        if n_xz > 0:
            step = max(1, len(x_positions) // n_xz)
            for i in range(0, len(x_positions), step)[:n_xz]:
                x = x_positions[i]
                img_slice = image[:, :, x]  # ZY view
                mask_slice = corrected_masks[:, :, x]

                n_objects = len(np.unique(mask_slice)) - 1
                if n_objects >= min_masks_per_slice:
                    mask_relabeled = _relabel_sequential(mask_slice)
                    slice_name = f"xz_x{x:04d}"
                    tifffile.imwrite(output_dir / f"{slice_name}.tif",
                                    _normalize_image(img_slice))
                    tifffile.imwrite(output_dir / f"{slice_name}{mask_suffix}.tif",
                                    mask_relabeled.astype(np.uint16))
                    ortho_count += 1

    total_slices = slice_count + ortho_count

    stats = {
        'n_corrected_labels': len(target_labels),
        'n_modified': len(modified_labels),
        'n_added': len(added_labels),
        'selected_z': selected_z,
        'n_xy_slices': slice_count,
        'n_ortho_slices': ortho_count,
        'total_slices': total_slices,
        'anisotropy': anisotropy,
        'orthogonal_skipped': anisotropy > 1.5
    }

    print(f"  Saved {slice_count} XY slices + {ortho_count} orthogonal slices = {total_slices} total")

    return output_dir, total_slices, stats


def _select_spaced_slices(
    priority_slices: List[int],
    total_z: int,
    max_slices: int,
    min_spacing: int
) -> List[int]:
    """
    Select well-spaced slices, prioritizing those in priority_slices.

    Parameters
    ----------
    priority_slices : list of int
        Z-indices that should be prioritized (contain corrections)
    total_z : int
        Total number of Z-slices in volume
    max_slices : int
        Maximum number of slices to select
    min_spacing : int
        Minimum distance between selected slices

    Returns
    -------
    selected : list of int
        Selected Z-indices, sorted
    """
    if not priority_slices:
        # No priority slices, just use evenly spaced
        step = max(1, total_z // max_slices)
        return list(range(0, total_z, step))[:max_slices]

    selected = []
    remaining = list(priority_slices)

    # Greedy selection: pick slices that are well-spaced
    while remaining and len(selected) < max_slices:
        if not selected:
            # Start with the middle priority slice
            mid_idx = len(remaining) // 2
            selected.append(remaining.pop(mid_idx))
        else:
            # Find the remaining slice that maximizes minimum distance to selected
            best_slice = None
            best_min_dist = -1

            for z in remaining:
                min_dist = min(abs(z - s) for s in selected)
                if min_dist > best_min_dist:
                    best_min_dist = min_dist
                    best_slice = z

            if best_min_dist >= min_spacing:
                remaining.remove(best_slice)
                selected.append(best_slice)
            else:
                # Can't find well-spaced slice, stop
                break

    # If we haven't reached max_slices, add evenly-spaced non-priority slices
    if len(selected) < max_slices:
        all_z = set(range(total_z))
        used_z = set(selected)

        for z in sorted(all_z - used_z):
            if len(selected) >= max_slices:
                break
            min_dist = min(abs(z - s) for s in selected) if selected else float('inf')
            if min_dist >= min_spacing:
                selected.append(z)

    return sorted(selected)


def _relabel_sequential(mask: np.ndarray) -> np.ndarray:
    """Relabel mask to have contiguous labels starting from 1."""
    unique_labels = np.unique(mask)
    unique_labels = unique_labels[unique_labels > 0]

    relabeled = np.zeros_like(mask)
    for new_label, old_label in enumerate(unique_labels, start=1):
        relabeled[mask == old_label] = new_label

    return relabeled


def _normalize_image(image: np.ndarray,
                     percentile_low: float = 1.0,
                     percentile_high: float = 99.0) -> np.ndarray:
    """
    Normalize image to 0-255 uint8 using percentile normalization.

    Uses [1, 99] percentiles by default to match Cellpose's internal
    normalization exactly. This ensures consistency between training
    data preparation and inference.

    Parameters
    ----------
    image : np.ndarray
        Input image (any dtype)
    percentile_low : float
        Lower percentile for normalization (default 1.0)
    percentile_high : float
        Upper percentile for normalization (default 99.0, matches Cellpose)

    Returns
    -------
    np.ndarray
        Normalized image as uint8 (0-255)
    """
    img_float = image.astype(np.float32)
    img_min = np.percentile(img_float, percentile_low)
    img_max = np.percentile(img_float, percentile_high)

    if img_max - img_min > 0:
        img_norm = (img_float - img_min) / (img_max - img_min)
        img_norm = np.clip(img_norm * 255, 0, 255)
    else:
        img_norm = np.zeros_like(img_float)

    return img_norm.astype(np.uint8)


def _norm_dict(normalize: Union[bool, Dict[str, Any]]) -> Dict[str, Any]:
    """Cellpose ``normalize`` argument as a dict.

    Cellpose writes a *bool* ``normalize`` into its module-level
    ``models.normalize_default`` (train_seg and CellposeModel.eval both do),
    so one ``normalize=False`` call -- per-source training -- would switch
    normalization off for every later call in the kernel that passes a range
    (``{'lowhigh': ...}`` merges with the mutated default).  A dict is merged
    into a copy and leaves the default untouched.
    """
    if isinstance(normalize, dict):
        return dict(normalize)
    return {'normalize': bool(normalize)}


class _CellposeDefaultsGuard:
    """Restore ``cellpose.models.normalize_default`` on exit, in place (other
    modules hold references to the same dict)."""

    def __enter__(self):
        from cellpose import models
        self._defaults = models.normalize_default
        self._saved = dict(self._defaults)
        return self

    def __exit__(self, *exc):
        self._defaults.clear()
        self._defaults.update(self._saved)
        return False


def describe_lr_schedule(n_epochs: int) -> str:
    """Cellpose train_seg's learning-rate schedule for *n_epochs*."""
    if n_epochs > 300:
        return (f"warm-up 10 epochs, constant to epoch {n_epochs - 100}, "
                f"then halved every 10 epochs")
    if n_epochs > 99:
        return (f"warm-up 10 epochs, constant to epoch {n_epochs - 50}, "
                f"then halved every 5 epochs (LR ~0 for the last ~15)")
    return ("warm-up 10 epochs, then constant -- no decay below 100 epochs "
            "(use 100 epochs and fewer images per epoch for a decayed finish)")


def cellpose_lr_schedule(n_epochs: int, learning_rate: float) -> np.ndarray:
    """Per-epoch learning rate of Cellpose train_seg (mirrors cellpose/train.py)."""
    lr = np.linspace(0, learning_rate, 10)
    lr = np.append(lr, learning_rate * np.ones(max(0, n_epochs - 10)))
    if n_epochs > 300:
        lr = lr[:-100]
        for _ in range(10):
            lr = np.append(lr, lr[-1] / 2 * np.ones(10))
    elif n_epochs > 99:
        lr = lr[:-50]
        for _ in range(10):
            lr = np.append(lr, lr[-1] / 2 * np.ones(5))
    return lr[:n_epochs]


def _evaluate_model_on_images(
    model,
    images: List[np.ndarray],
    labels: List[np.ndarray],
    iou_threshold: float = 0.5,
    normalize: Union[bool, Dict[str, Any]] = True,
    flow_threshold: float = 0.4,
    cellprob_threshold: float = 0.0,
    names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Evaluate a Cellpose model on a set of images with ground truth labels.

    Parameters
    ----------
    model : CellposeModel
        The model to evaluate
    images : list of np.ndarray
        Test images (2D)
    labels : list of np.ndarray
        Ground truth label images
    iou_threshold : float
        IoU threshold for matching (default: 0.5)
    names : list of str, optional
        Image names for the per-image rows (default: their index).

    Returns
    -------
    metrics : dict
        Aggregated precision, recall, f1, mean_iou and TP/FP/FN counts, plus
        ``per_image``: one row of counts per image.
    """
    total_tp = 0
    total_fp = 0
    total_fn = 0
    all_ious = []
    per_image = []

    # Suppress cellpose warnings during evaluation
    cellpose_logger = logging.getLogger('cellpose')
    original_level = cellpose_logger.level
    cellpose_logger.setLevel(logging.ERROR)

    try:
        for i, (img, gt) in enumerate(zip(images, labels)):
            # Run inference on a copy: cellpose normalizes float input in
            # place, so the same float32 array would degrade on every pass
            # (checkpoint selection evaluates the test set a dozen times)
            pred, _, _ = model.eval(np.array(img, copy=True), diameter=None,
                                    normalize=_norm_dict(normalize),
                                    flow_threshold=flow_threshold,
                                    cellprob_threshold=cellprob_threshold)

            # Evaluate this image
            metrics = evaluate_segmentation(gt, pred, iou_threshold)
            total_tp += metrics['true_positives']
            total_fp += metrics['false_positives']
            total_fn += metrics['false_negatives']
            if metrics['mean_iou'] > 0:
                all_ious.append(metrics['mean_iou'])
            per_image.append({
                'image': str(names[i]) if names is not None else str(i),
                'n_gt': int(metrics['n_gt']), 'n_pred': int(metrics['n_pred']),
                'tp': int(metrics['true_positives']),
                'fp': int(metrics['false_positives']),
                'fn': int(metrics['false_negatives']),
                'mean_iou': float(metrics['mean_iou']),
            })
    finally:
        cellpose_logger.setLevel(original_level)

    # Compute aggregate metrics
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    mean_iou = np.mean(all_ious) if all_ious else 0.0

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'mean_iou': mean_iou,
        'true_positives': total_tp,
        'false_positives': total_fp,
        'false_negatives': total_fn,
        'per_image': per_image,
    }


def _select_best_checkpoint(
    final_path: Path,
    model_name: str,
    test_images: List[np.ndarray],
    test_labels: List[np.ndarray],
    normalize: Union[bool, Dict[str, Any]] = True,
    use_gpu: bool = True,
    eval_kwargs: Optional[Dict[str, float]] = None,
) -> Tuple[Path, List[Dict[str, Any]]]:
    """
    Replace the final model with the checkpoint that has the best test F1.

    With save_each=True, train_seg writes '<model>_epoch_XXXX' checkpoints plus
    the final '<model>'. Cellpose returns the final model, which on a small set
    can be past the overfitting point. This evaluates every checkpoint on the
    held-out test set, copies the best-F1 one onto the final filename, then
    deletes the intermediate checkpoints.

    Parameters
    ----------
    final_path : Path
        Path to the final model saved by train_seg.
    model_name : str
        Model name prefix used to find '<model>_epoch_*' checkpoints.
    test_images, test_labels : list of np.ndarray
        Held-out evaluation set.
    normalize : bool or dict
        Normalization used during evaluation (match training).
    use_gpu : bool
        Whether to evaluate on GPU.

    Returns
    -------
    final_path : Path
        Now holding the best checkpoint's weights.
    scores : list of dict
        Per candidate: ``checkpoint`` ('0010' ... or 'final'), precision,
        recall, f1, mean_iou and ``kept``.
    """
    from cellpose import models
    import torch

    models_dir = final_path.parent
    epoch_ckpts = sorted(models_dir.glob(f"{model_name}_epoch_*"))
    candidates = epoch_ckpts + [final_path]

    if len(candidates) <= 1:
        return final_path, []  # only the final model exists; nothing to select

    print(f"\nSelecting best checkpoint by test F1 ({len(candidates)} candidates)...")
    best_f1, best_path = -1.0, final_path
    scores = []
    for ckpt in candidates:
        try:
            model = models.CellposeModel(gpu=use_gpu, pretrained_model=str(ckpt))
            metrics = _evaluate_model_on_images(
                model, test_images, test_labels, normalize=normalize,
                **(eval_kwargs or {})
            )
            del model
            if use_gpu:
                torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001 - skip a bad checkpoint, keep going
            logger.warning("Checkpoint %s failed to evaluate: %s", ckpt.name, exc)
            continue

        tag = 'final' if ckpt == final_path else ckpt.name.split('_epoch_')[-1]
        is_best = metrics['f1'] > best_f1
        if is_best:
            best_f1, best_path = metrics['f1'], ckpt
        scores.append({'checkpoint': tag, 'path': ckpt,
                       **{k: metrics[k] for k in ('precision', 'recall', 'f1', 'mean_iou')}})
        print(f"  {tag:>8}: F1={metrics['f1']:.3f}" + ('  <-- best' if is_best else ''))

    for s in scores:
        s['kept'] = s.pop('path') == best_path
    if best_path != final_path:
        shutil.copyfile(best_path, final_path)
        won = best_path.name.split('_epoch_')[-1]
        print(f"  Kept epoch {won} (F1={best_f1:.3f}) over the later checkpoints")
    else:
        print(f"  Final model was best (F1={best_f1:.3f})")

    for ckpt in epoch_ckpts:
        try:
            ckpt.unlink()
        except OSError:
            pass

    return final_path, scores


def fine_tune_cellpose(
    train_dir: Path,
    test_dir: Optional[Path] = None,
    base_model: str = 'cpsam',
    config: Optional[TrainingConfig] = None,
    output_dir: Optional[Path] = None,
    mask_filter: str = "_masks",
    compare_baseline: bool = True,
    run: Optional['TrainingRun'] = None,
) -> Tuple[Path, List[float], List[float], Optional[Dict[str, Any]]]:
    """
    Fine-tune Cellpose model on corrected annotations.

    Parameters
    ----------
    train_dir : Path
        Directory containing training images and masks
    test_dir : Path, optional
        Directory containing test images and masks
    base_model : str
        Base model to fine-tune ('cpsam' or path to .pt file)
    config : TrainingConfig, optional
        Training configuration (uses defaults if None)
    output_dir : Path, optional
        Where to save trained model (defaults to train_dir parent)
    mask_filter : str
        Suffix for mask files (default: _masks)
    compare_baseline : bool
        If True and test_dir is provided, evaluate both original and
        fine-tuned models on test set for comparison (default: True)
    run : training_record.TrainingRun, optional
        Receives the losses, checkpoint scores and test metrics as soon as
        each exists; the model is saved under the run's name.

    Returns
    -------
    model_path : Path
        Path to saved fine-tuned model (.pt file)
    train_losses : list of float
        Training loss per epoch
    test_losses : list of float
        Validation loss per epoch (empty if no test_dir)
    comparison : dict or None
        If compare_baseline=True and test_dir provided:
        {'baseline': metrics_dict, 'finetuned': metrics_dict, 'improvement': float}
        where metrics_dict contains precision, recall, f1, mean_iou
    """
    from cellpose import io, models, train
    import torch

    if config is None:
        config = TrainingConfig()

    train_dir = Path(train_dir)
    output_dir = Path(output_dir) if output_dir else train_dir.parent

    # Load training data
    print(f"Loading training data from {train_dir}")
    output = io.load_train_test_data(
        str(train_dir),
        test_dir=str(test_dir) if test_dir else None,
        mask_filter=mask_filter
    )

    images = output[0]
    labels = output[1]
    image_names = output[2]

    if test_dir:
        test_images = output[3]
        test_labels = output[4]
        test_image_names = output[5]
    else:
        test_images = None
        test_labels = None

    print(f"  Training images: {len(images)}")
    if test_images is not None:
        print(f"  Test images: {len(test_images)}")

    # Load base model
    print(f"Loading base model: {base_model}")
    model = models.CellposeModel(
        gpu=config.use_gpu,
        pretrained_model=base_model
    )

    # Train
    print(f"\nStarting training:")
    print(f"  Epochs: {config.n_epochs}")
    print(f"  Learning rate: {config.learning_rate:.1e}")
    print(f"  Weight decay: {config.weight_decay}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Normalize: {config.normalize}")
    # None keeps Cellpose's default (every image, once per epoch, no replacement)
    n_train_img = len(images)
    per_epoch = (min(config.nimg_per_epoch, n_train_img)
                 if config.nimg_per_epoch else None)
    n_shown = per_epoch or n_train_img
    print(f"  Images per epoch: {n_shown} of {n_train_img}"
          f"  ({config.n_epochs * n_shown // max(1, config.batch_size):,} steps)")
    print(f"  LR schedule: {describe_lr_schedule(config.n_epochs)}")
    eval_kwargs = dict(flow_threshold=config.eval_flow_threshold,
                       cellprob_threshold=config.eval_cellprob_threshold)

    # Best-checkpoint selection needs a test set to score against. When on, save
    # periodic checkpoints (save_each) so the best epoch can be recovered after
    # training instead of keeping the possibly-overfit final model.
    select_best = (config.save_best and test_images is not None
                   and len(test_images) > 0)
    save_every = config.checkpoint_every if select_best else 100
    save_each = select_best
    if select_best:
        print(f"  Best-checkpoint: on (every {config.checkpoint_every} epochs, by test F1)")

    # Model name: the run's, else prefix + timestamp
    model_name = (run.name if run is not None else
                  f"{config.model_name_prefix}_{datetime.now():%Y%m%d_%H%M}")

    # Cellpose 4 training API
    # Returns: (model_path, train_losses, test_losses)
    # Note: cpsam requires bsize=256 (default) due to fixed positional embeddings
    with _CellposeDefaultsGuard():
        model_path, train_losses, test_losses = train.train_seg(
            model.net,
            train_data=images,
            train_labels=labels,
            test_data=test_images,
            test_labels=test_labels,
            save_path=str(output_dir),
            n_epochs=config.n_epochs,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            batch_size=config.batch_size,
            model_name=model_name,
            min_train_masks=config.min_masks_per_image,
            normalize=_norm_dict(config.normalize),
            nimg_per_epoch=per_epoch,
            save_every=save_every,
            save_each=save_each
        )

    if run is not None:
        run.record_losses(train_losses, test_losses,
                          cellpose_lr_schedule(config.n_epochs, config.learning_rate))

    # Convert model_path to Path if it's a string
    model_path = Path(model_path) if model_path else None

    # Fallback if model_path not returned (exclude periodic epoch checkpoints)
    if model_path is None or not model_path.exists():
        model_files = [f for f in output_dir.glob(f"{model_name}*")
                       if '_epoch_' not in f.name]
        if model_files:
            model_path = max(model_files, key=lambda p: p.stat().st_mtime)

    # Keep the checkpoint with the best held-out F1 (guards against overfitting);
    # copies the winner onto model_path and removes the intermediate checkpoints.
    if select_best and model_path is not None and model_path.exists():
        model_path, checkpoint_scores = _select_best_checkpoint(
            final_path=model_path,
            model_name=model_name,
            test_images=test_images,
            test_labels=test_labels,
            normalize=config.normalize,
            use_gpu=config.use_gpu,
            eval_kwargs=eval_kwargs,
        )
        if run is not None:
            run.update(checkpoints=checkpoint_scores)

    print(f"\nModel saved: {model_path}")
    if run is not None:
        run.update(model_path=model_path)

    # Persist the normalization so inference can reuse the identical range.
    # Fixed-range training is only consistent if the same lowhigh is applied
    # at prediction time (see the norm widget's "load training norm").
    sidecar_norm = config.inference_norm or (
        config.normalize if isinstance(config.normalize, dict) else None)
    if sidecar_norm is not None and model_path is not None:
        norm_sidecar = model_path.with_name(model_path.stem + '_norm.json')
        try:
            with open(norm_sidecar, 'w') as f:
                json.dump(sidecar_norm, f, indent=2)
            print(f"Normalization sidecar: {norm_sidecar.name} ({sidecar_norm})")
        except OSError:
            pass
        if run is not None:
            run.update(inference_norm=sidecar_norm)

    # Cleanup GPU memory
    if config.use_gpu:
        import torch
        torch.cuda.empty_cache()
        gc.collect()

    # Handle test_losses - check if it's None or empty array
    if test_losses is None:
        test_losses = []
    elif hasattr(test_losses, '__len__') and len(test_losses) == 0:
        test_losses = []

    # Compare baseline vs fine-tuned on test set
    comparison = None
    if compare_baseline and test_images is not None and len(test_images) > 0:
        print("\nEvaluating models on test set...")

        # Evaluate baseline model (reload fresh)
        print("  Baseline model...")
        baseline_model = models.CellposeModel(
            gpu=config.use_gpu,
            pretrained_model=base_model
        )
        baseline_metrics = _evaluate_model_on_images(
            baseline_model, test_images, test_labels, normalize=config.normalize,
            names=test_image_names, **eval_kwargs
        )
        del baseline_model
        if config.use_gpu:
            torch.cuda.empty_cache()

        # Evaluate fine-tuned model
        print("  Fine-tuned model...")
        finetuned_model = models.CellposeModel(
            gpu=config.use_gpu,
            pretrained_model=str(model_path)
        )
        finetuned_metrics = _evaluate_model_on_images(
            finetuned_model, test_images, test_labels, normalize=config.normalize,
            names=test_image_names, **eval_kwargs
        )
        del finetuned_model
        if config.use_gpu:
            torch.cuda.empty_cache()
            gc.collect()

        improvement = finetuned_metrics['f1'] - baseline_metrics['f1']

        comparison = {
            'baseline': baseline_metrics,
            'finetuned': finetuned_metrics,
            'improvement': improvement
        }
        if run is not None:
            run.record_test_metrics(comparison)

        # Print summary
        print(f"\n  Baseline:   F1={baseline_metrics['f1']:.3f}, "
              f"Prec={baseline_metrics['precision']:.3f}, "
              f"Recall={baseline_metrics['recall']:.3f}")
        print(f"  Fine-tuned: F1={finetuned_metrics['f1']:.3f}, "
              f"Prec={finetuned_metrics['precision']:.3f}, "
              f"Recall={finetuned_metrics['recall']:.3f}")
        if improvement > 0:
            print(f"  Improvement: +{improvement:.3f} F1")
        elif improvement < 0:
            print(f"  Regression:  {improvement:.3f} F1 (baseline was better)")
        else:
            print(f"  No change in F1")

    return model_path, train_losses, test_losses, comparison


def plot_training_curve(
    train_losses: List[float],
    test_losses: Optional[List[float]] = None,
    title: str = "Cellpose Fine-tuning",
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (10, 6),
    comparison: Optional[Dict[str, Any]] = None
) -> plt.Figure:
    """
    Plot the training loss curve, optionally with a metrics panel.

    Parameters
    ----------
    train_losses : list of float
        Training loss per epoch
    test_losses : list of float, optional
        Validation loss per epoch
    title : str
        Plot title
    save_path : Path, optional
        Path to save figure (PNG)
    figsize : tuple
        Figure size in inches (loss-only; widened when a metrics panel is added)
    comparison : dict, optional
        fine_tune_cellpose's baseline comparison
        {'baseline': {...}, 'finetuned': {...}, 'improvement': float}. When
        given, a second panel shows test-set precision/recall/F1/IoU as grouped
        bars (baseline vs fine-tuned). Cellpose does not compute F1 per epoch,
        so these are the final held-out scores, not a per-epoch curve.

    Returns
    -------
    fig : matplotlib.Figure
        The figure object
    """
    show_metrics = (
        comparison is not None
        and isinstance(comparison.get('baseline'), dict)
        and isinstance(comparison.get('finetuned'), dict)
    )

    if show_metrics:
        fig, (ax, ax_m) = plt.subplots(1, 2, figsize=(figsize[0] + 5, figsize[1]))
    else:
        fig, ax = plt.subplots(figsize=figsize)
        ax_m = None

    epochs = range(1, len(train_losses) + 1)

    # Plot training loss
    ax.plot(epochs, train_losses, 'b-', linewidth=2, label='Training Loss')

    # Plot test loss if available (handle numpy arrays)
    # Cellpose only computes test loss every N epochs, returning 0.0 for others
    # Filter to only show actual test loss values (> 0)
    has_test_losses = test_losses is not None and hasattr(test_losses, '__len__') and len(test_losses) > 0
    if has_test_losses:
        test_epochs = [e for e, loss in zip(epochs, test_losses) if loss > 0]
        test_values = [loss for loss in test_losses if loss > 0]
        if test_values:
            ax.plot(test_epochs, test_values, 'ro-', linewidth=1, markersize=4, label='Test Loss')

    # Styling
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)

    # Add final loss annotation
    final_train = train_losses[-1]
    ax.annotate(
        f'Final: {final_train:.4f}',
        xy=(len(train_losses), final_train),
        xytext=(len(train_losses) * 0.85, final_train * 1.5),
        fontsize=10,
        arrowprops=dict(arrowstyle='->', color='blue', alpha=0.7)
    )

    # Log scale if loss varies significantly
    if max(train_losses) / min(train_losses) > 10:
        ax.set_yscale('log')
        ax.set_ylabel('Loss (log scale)', fontsize=12)

    # --- Metrics panel: baseline vs fine-tuned on the held-out test set ---
    if show_metrics:
        base = comparison['baseline']
        fine = comparison['finetuned']
        keys = ['precision', 'recall', 'f1', 'mean_iou']
        labels = ['Precision', 'Recall', 'F1', 'IoU']
        base_vals = [float(base.get(k, 0.0)) for k in keys]
        fine_vals = [float(fine.get(k, 0.0)) for k in keys]

        x = np.arange(len(keys))
        width = 0.38
        bars_base = ax_m.bar(x - width / 2, base_vals, width,
                             label='Baseline', color='#888888')
        bars_fine = ax_m.bar(x + width / 2, fine_vals, width,
                             label='Fine-tuned', color='#2a7f2a')

        for bars in (bars_base, bars_fine):
            for rect in bars:
                h = rect.get_height()
                ax_m.annotate(f'{h:.2f}',
                              xy=(rect.get_x() + rect.get_width() / 2, h),
                              xytext=(0, 2), textcoords='offset points',
                              ha='center', va='bottom', fontsize=8)

        d_f1 = float(comparison.get(
            'improvement', fine.get('f1', 0.0) - base.get('f1', 0.0)))
        ax_m.set_xticks(x)
        ax_m.set_xticklabels(labels)
        ax_m.set_ylim(0, 1.05)
        ax_m.set_ylabel('Score (test set)', fontsize=12)
        ax_m.set_title(f'Test metrics  (dF1 = {d_f1:+.3f})',
                       fontsize=13, fontweight='bold')
        ax_m.legend(loc='lower right', fontsize=10)
        ax_m.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training curve saved: {save_path}")

    return fig


def save_iteration(
    iteration: TrainingIteration,
    masks: np.ndarray,
    model_path: Path,
    output_dir: Path,
    voxel_spacing: Tuple[float, float, float]
) -> Path:
    """
    Save a complete training iteration for reproducibility.

    Parameters
    ----------
    iteration : TrainingIteration
        Iteration metadata
    masks : np.ndarray
        Corrected 3D masks from this iteration
    model_path : Path
        Path to trained model file
    output_dir : Path
        Base output directory
    voxel_spacing : tuple
        (z, y, x) voxel sizes in microns

    Returns
    -------
    iteration_dir : Path
        Directory containing saved iteration
    """
    output_dir = Path(output_dir)
    iteration_dir = output_dir / f"iteration_{iteration.iteration_id}"
    iteration_dir.mkdir(parents=True, exist_ok=True)

    # Save corrected masks
    masks_path = iteration_dir / "corrected_masks.tif"
    if masks.max() < 65535:
        tifffile.imwrite(
            masks_path,
            masks.astype(np.uint16),
            imagej=True,
            resolution=(1/voxel_spacing[1], 1/voxel_spacing[2]),
            metadata={'spacing': voxel_spacing[0], 'unit': 'um'}
        )
    else:
        tifffile.imwrite(masks_path, masks.astype(np.uint32))

    # Update iteration with saved path
    iteration.masks_path = masks_path

    # Save metadata
    metadata_path = iteration_dir / "iteration_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(iteration.to_dict(), f, indent=2)

    print(f"Iteration {iteration.iteration_id} saved to {iteration_dir}")
    return iteration_dir


def load_iteration_history(output_dir: Path) -> List[TrainingIteration]:
    """
    Load all previous training iterations from output directory.

    Parameters
    ----------
    output_dir : Path
        Directory containing iteration subdirectories

    Returns
    -------
    iterations : list of TrainingIteration
        All previous iterations, sorted by timestamp
    """
    output_dir = Path(output_dir)
    iterations = []

    if not output_dir.exists():
        return iterations

    # Find all iteration directories
    for iteration_dir in sorted(output_dir.glob("iteration_*")):
        metadata_path = iteration_dir / "iteration_metadata.json"
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                data = json.load(f)
                iterations.append(TrainingIteration.from_dict(data))

    # Sort by timestamp
    iterations.sort(key=lambda x: x.timestamp)
    return iterations


def get_latest_model(output_dir: Path) -> Optional[Path]:
    """
    Get path to most recently trained model.

    Parameters
    ----------
    output_dir : Path
        Directory containing iteration subdirectories

    Returns
    -------
    model_path : Path or None
        Path to latest .pt model file, or None if no iterations exist
    """
    iterations = load_iteration_history(output_dir)
    if not iterations:
        return None

    latest = iterations[-1]
    model_path = Path(latest.model_path)

    if model_path.exists():
        return model_path

    # Try to find model in iteration directory
    iteration_dir = Path(output_dir) / f"iteration_{latest.iteration_id}"
    model_files = list(iteration_dir.glob("*.pt"))
    if model_files:
        return max(model_files, key=lambda p: p.stat().st_mtime)

    return None


def count_corrections(
    original_masks: np.ndarray,
    corrected_masks: np.ndarray
) -> Dict[str, int]:
    """
    Quantify differences between original and corrected masks.

    Parameters
    ----------
    original_masks : np.ndarray
        Original segmentation masks
    corrected_masks : np.ndarray
        User-corrected masks

    Returns
    -------
    stats : dict
        'added': Number of new labels in corrected
        'removed': Number of labels removed
        'modified': Number of labels with changed pixels
        'unchanged': Number of identical labels
    """
    original_labels = set(np.unique(original_masks)) - {0}
    corrected_labels = set(np.unique(corrected_masks)) - {0}

    added = len(corrected_labels - original_labels)
    removed = len(original_labels - corrected_labels)

    # Check modifications in shared labels
    shared_labels = original_labels & corrected_labels
    modified = 0
    unchanged = 0

    for label in shared_labels:
        orig_mask = original_masks == label
        corr_mask = corrected_masks == label

        if not np.array_equal(orig_mask, corr_mask):
            modified += 1
        else:
            unchanged += 1

    return {
        'added': added,
        'removed': removed,
        'modified': modified,
        'unchanged': unchanged
    }


def validate_training_data(train_dir: Path) -> Dict[str, Any]:
    """
    Validate training data before fine-tuning.

    Parameters
    ----------
    train_dir : Path
        Directory containing training images and masks

    Returns
    -------
    report : dict
        'valid': bool
        'n_images': int
        'n_masks_total': int
        'errors': list of str
        'warnings': list of str
    """
    train_dir = Path(train_dir)
    errors = []
    warnings = []

    # Find mask files first, then derive image names
    # Cellpose format: image.tif + image_masks.tif
    mask_files = list(train_dir.glob("*_masks.tif")) + list(train_dir.glob("*_masks.png"))

    if not mask_files:
        errors.append("No mask files found (*_masks.tif or *_masks.png)")

    # Get image stems from mask names (remove _masks suffix)
    mask_stems = {f.stem.replace('_masks', '') for f in mask_files}

    # Find corresponding image files
    image_files = []
    for stem in mask_stems:
        for ext in ['.tif', '.tiff', '.png']:
            img_path = train_dir / f"{stem}{ext}"
            if img_path.exists():
                image_files.append(img_path)
                break

    if not image_files:
        errors.append("No image files found matching mask files")

    # Check pairing
    image_stems = {f.stem for f in image_files}

    unpaired_images = image_stems - mask_stems
    unpaired_masks = mask_stems - image_stems

    if unpaired_images:
        warnings.append(f"Images without masks: {unpaired_images}")
    if unpaired_masks:
        warnings.append(f"Masks without images: {unpaired_masks}")

    # Count total masks
    n_masks_total = 0
    for mask_file in mask_files:
        mask = tifffile.imread(mask_file)
        n_masks_total += len(np.unique(mask)) - 1  # Exclude background

    n_paired = len(image_stems & mask_stems)

    if n_paired < 5:
        warnings.append(f"Only {n_paired} paired images, recommend at least 5")

    return {
        'valid': len(errors) == 0,
        'n_images': n_paired,
        'n_masks_total': n_masks_total,
        'errors': errors,
        'warnings': warnings
    }


def evaluate_segmentation(
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    iou_threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Evaluate segmentation quality by matching objects between ground truth and prediction.

    Uses IoU-based matching to compute precision, recall, and F1 score.

    Parameters
    ----------
    ground_truth : np.ndarray
        Ground truth label image
    prediction : np.ndarray
        Predicted label image
    iou_threshold : float
        Minimum IoU for a match (default: 0.5)

    Returns
    -------
    metrics : dict
        'n_gt': number of ground truth objects
        'n_pred': number of predicted objects
        'true_positives': correctly detected objects
        'false_positives': spurious detections
        'false_negatives': missed objects
        'precision': TP / (TP + FP)
        'recall': TP / (TP + FN)
        'f1': harmonic mean of precision and recall
        'mean_iou': average IoU of matched objects
    """
    from scipy.ndimage import find_objects
    from scipy.optimize import linear_sum_assignment

    gt_labels = set(np.unique(ground_truth)) - {0}
    pred_labels = set(np.unique(prediction)) - {0}

    n_gt = len(gt_labels)
    n_pred = len(pred_labels)

    if n_gt == 0 and n_pred == 0:
        return {
            'n_gt': 0, 'n_pred': 0,
            'true_positives': 0, 'false_positives': 0, 'false_negatives': 0,
            'precision': 1.0, 'recall': 1.0, 'f1': 1.0, 'mean_iou': 1.0
        }

    if n_gt == 0:
        return {
            'n_gt': 0, 'n_pred': n_pred,
            'true_positives': 0, 'false_positives': n_pred, 'false_negatives': 0,
            'precision': 0.0, 'recall': 1.0, 'f1': 0.0, 'mean_iou': 0.0
        }

    if n_pred == 0:
        return {
            'n_gt': n_gt, 'n_pred': 0,
            'true_positives': 0, 'false_positives': 0, 'false_negatives': n_gt,
            'precision': 1.0, 'recall': 0.0, 'f1': 0.0, 'mean_iou': 0.0
        }

    # Compute IoU matrix
    gt_list = sorted(gt_labels)
    pred_list = sorted(pred_labels)

    iou_matrix = np.zeros((len(gt_list), len(pred_list)))

    for i, gt_label in enumerate(gt_list):
        gt_mask = ground_truth == gt_label
        for j, pred_label in enumerate(pred_list):
            pred_mask = prediction == pred_label
            intersection = np.logical_and(gt_mask, pred_mask).sum()
            union = np.logical_or(gt_mask, pred_mask).sum()
            if union > 0:
                iou_matrix[i, j] = intersection / union

    # Hungarian algorithm for optimal matching
    cost_matrix = 1 - iou_matrix
    gt_indices, pred_indices = linear_sum_assignment(cost_matrix)

    # Count matches above threshold
    true_positives = 0
    matched_ious = []

    for gt_idx, pred_idx in zip(gt_indices, pred_indices):
        if iou_matrix[gt_idx, pred_idx] >= iou_threshold:
            true_positives += 1
            matched_ious.append(iou_matrix[gt_idx, pred_idx])

    false_positives = n_pred - true_positives
    false_negatives = n_gt - true_positives

    precision = true_positives / n_pred if n_pred > 0 else 0.0
    recall = true_positives / n_gt if n_gt > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    mean_iou = np.mean(matched_ious) if matched_ious else 0.0

    return {
        'n_gt': n_gt,
        'n_pred': n_pred,
        'true_positives': true_positives,
        'false_positives': false_positives,
        'false_negatives': false_negatives,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'mean_iou': mean_iou
    }


def compare_models(
    image: np.ndarray,
    ground_truth: np.ndarray,
    model_a_path: str,
    model_b_path: str,
    segmentation_params: Dict[str, Any],
    iou_threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Compare two models on the same test image.

    Parameters
    ----------
    image : np.ndarray
        Test image (3D)
    ground_truth : np.ndarray
        Ground truth labels
    model_a_path : str
        Path to first model (or 'cpsam' for base)
    model_b_path : str
        Path to second model
    segmentation_params : dict
        Parameters for segment_nuclei()
    iou_threshold : float
        IoU threshold for matching

    Returns
    -------
    comparison : dict
        'model_a': metrics for model A
        'model_b': metrics for model B
        'improvement': difference in F1 score (B - A)
    """
    from nuclei_segmentation import segment_nuclei

    # Segment with model A
    print(f"  Running model A: {Path(model_a_path).name if model_a_path != 'cpsam' else 'cpsam'}...")
    if model_a_path == 'cpsam':
        labels_a, _ = segment_nuclei(image, model_source='cpsam', **segmentation_params)
    else:
        labels_a, _ = segment_nuclei(image, model_source='custom',
                                      custom_model_path=model_a_path, **segmentation_params)

    # Segment with model B
    print(f"  Running model B: {Path(model_b_path).name}...")
    labels_b, _ = segment_nuclei(image, model_source='custom',
                                  custom_model_path=model_b_path, **segmentation_params)

    # Evaluate both
    metrics_a = evaluate_segmentation(ground_truth, labels_a, iou_threshold)
    metrics_b = evaluate_segmentation(ground_truth, labels_b, iou_threshold)

    improvement = metrics_b['f1'] - metrics_a['f1']

    return {
        'model_a': metrics_a,
        'model_b': metrics_b,
        'improvement': improvement,
        'labels_a': labels_a,
        'labels_b': labels_b
    }


def print_evaluation_summary(metrics: Dict[str, Any], model_name: str = "Model") -> None:
    """Print formatted evaluation metrics."""
    print(f"\n{model_name} Evaluation:")
    print(f"  Objects: {metrics['n_pred']} predicted / {metrics['n_gt']} ground truth")
    print(f"  TP: {metrics['true_positives']}, FP: {metrics['false_positives']}, FN: {metrics['false_negatives']}")
    print(f"  Precision: {metrics['precision']:.3f}")
    print(f"  Recall:    {metrics['recall']:.3f}")
    print(f"  F1 Score:  {metrics['f1']:.3f}")
    print(f"  Mean IoU:  {metrics['mean_iou']:.3f}")
