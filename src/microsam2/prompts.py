"""
microsam2/prompts.py
Clicks to objects, and objects through the volume: SAM2's video predictor
segments every clicked object on its slice and follows it, with a memory of
the slices before, up and down through Z.

Every positive click starts its own object; a negative click (background)
corrects the object whose positive click is nearest in micrometres.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from microsam2.segment import Progress, cached_model, compute_embeddings
from microsam2.volume import Volume


@dataclass
class ObjectPrompt:
    """The clicks of one object.

    Attributes
    ----------
    object_id : int
        Label of the object in the result, 1..n in the order of the
        positive clicks.
    frames : np.ndarray
        Slice (z) of every click.
    points_yx : np.ndarray
        ``(n, 2)`` in voxels.
    labels : np.ndarray
        1 positive, 0 negative.
    """

    object_id: int
    frames: np.ndarray
    points_yx: np.ndarray
    labels: np.ndarray


def group_prompts(
    positive_zyx: Sequence[Sequence[float]],
    negative_zyx: Sequence[Sequence[float]],
    voxel_um: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> List[ObjectPrompt]:
    """
    One object per positive click; each negative click joins the object
    whose positive click is nearest in micrometres.

    Parameters
    ----------
    positive_zyx, negative_zyx : sequence of (z, y, x)
        Clicks in voxels; z is rounded to its slice.
    voxel_um : tuple of float
        ``(dz, dy, dx)``, for the distances.

    Raises
    ------
    ValueError
        No positive click.
    """
    positive = np.asarray(positive_zyx, dtype=float).reshape(-1, 3)
    negative = np.asarray(negative_zyx, dtype=float).reshape(-1, 3)
    if len(positive) == 0:
        raise ValueError("no positive click: place at least one in 'positive clicks'")
    owner = np.zeros(len(negative), dtype=int)
    if len(negative):
        scale = np.asarray(voxel_um, dtype=float)
        dist = np.linalg.norm(
            (negative[:, None, :] - positive[None, :, :]) * scale, axis=2
        )
        owner = dist.argmin(axis=1)
    objects = []
    for i, click in enumerate(positive):
        clicks = np.vstack([click[None], negative[owner == i]])
        labels = np.r_[1, np.zeros(int((owner == i).sum()), dtype=int)]
        objects.append(
            ObjectPrompt(
                object_id=i + 1,
                frames=np.rint(clicks[:, 0]).astype(int),
                points_yx=clicks[:, 1:],
                labels=labels.astype(int),
            )
        )
    return objects


def prompts_from_clicks(
    positive_zyx: Sequence[Sequence[float]],
    negative_zyx: Sequence[Sequence[float]],
    voxel_um: Tuple[float, float, float],
    automatic: Optional[np.ndarray] = None,
) -> Tuple[List[ObjectPrompt], str]:
    """
    The objects of the clicks; without a positive click, one click inside
    the largest automatic object.

    Returns
    -------
    objects : list of ObjectPrompt
    note : str
        Says where the automatic click went; empty for real clicks.

    Raises
    ------
    ValueError
        No positive click and no automatic object to click.
    """
    if len(np.asarray(positive_zyx).reshape(-1, 3)):
        return group_prompts(positive_zyx, negative_zyx, voxel_um), ""
    found = None if automatic is None else auto_prompt(automatic)
    if found is None:
        raise ValueError(
            "no positive click and no automatic object: click an object in "
            "'positive clicks', or run the automatic segmentation first"
        )
    label, zyx = found
    note = f"no click placed: one inside automatic object {label} at (z, y, x) = {zyx}"
    return group_prompts([zyx], [], voxel_um), note


def auto_prompt(labels: np.ndarray) -> Optional[Tuple[int, Tuple[int, int, int]]]:
    """
    A click inside the largest object: on the slice where its cross-section
    is largest, at the point farthest from its outline.

    Returns
    -------
    tuple or None
        ``(label, (z, y, x))``; None without objects.
    """
    from scipy.ndimage import distance_transform_edt

    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    if len(ids) == 0:
        return None
    label = int(ids[np.argmax(counts)])
    mask = labels == label
    z = int(np.argmax(mask.sum(axis=(1, 2))))
    depth = distance_transform_edt(mask[z])
    y, x = (int(v) for v in np.unravel_index(np.argmax(depth), depth.shape))
    return label, (z, y, x)


def propagate(
    vol: Volume,
    model: str,
    embedding_store: Path,
    objects: Sequence[ObjectPrompt],
    progress: Progress = None,
) -> np.ndarray:
    """
    Segment the clicked objects on their slices and follow them through Z.

    Parameters
    ----------
    vol : Volume
    model : str
        A micro-sam 2 model, e.g. 'hvit_b_cells'.
    embedding_store : Path
        zarr store of the embeddings (shared with the automatic segmentation).
    objects : sequence of ObjectPrompt
    progress : callable, optional
        ``progress(done, total)``: encoding, then one step per slice and pass.

    Returns
    -------
    np.ndarray
        ``(z, y, x)`` uint32, object ``i`` labelled ``i``; where objects
        overlap the higher id wins.
    """
    from micro_sam.v2.prompt_based_segmentation import (
        PromptableSegmentation3D,
        TiledPromptableSegmentation3D,
    )

    predictor = _video_predictor(model)
    embeddings = compute_embeddings(vol, predictor, embedding_store, progress)
    try:
        if embeddings.get("input_size") is None:  # tiled store
            segmenter = TiledPromptableSegmentation3D(predictor, vol.data, embeddings)
        else:
            segmenter = PromptableSegmentation3D(predictor, vol.data, embeddings)
        for obj in objects:
            segmenter.add_point_prompts(
                frame_ids=obj.frames.tolist(),
                points=obj.points_yx,
                point_labels=obj.labels,
                object_id=obj.object_id,
            )
        total = max(1, int(segmenter.get_progress_total()))
        state = {"done": 0}

        def update(n: int = 1) -> None:
            state["done"] = min(total, state["done"] + int(n))
            if progress:
                progress(state["done"], total)

        labels = segmenter.predict(update_progress=update)
        if progress:
            progress(total, total)
    finally:
        embeddings.close()
    return np.asarray(labels, dtype=np.uint32)


def match_objects(prompted: np.ndarray, automatic: np.ndarray) -> pd.DataFrame:
    """
    The automatic object each prompted object overlaps most, and their IoU.

    Columns: object, voxels, z_first, z_last, best_label (0 = none), iou.
    """
    rows = []
    for obj in np.unique(prompted[prompted > 0]):
        mask = prompted == obj
        zs = np.flatnonzero(mask.any(axis=(1, 2)))
        hit, counts = np.unique(automatic[mask], return_counts=True)
        keep = hit > 0
        best, iou = 0, 0.0
        if keep.any():
            best = int(hit[keep][np.argmax(counts[keep])])
            other = automatic == best
            iou = float((mask & other).sum() / (mask | other).sum())
        rows.append(
            dict(
                object=int(obj),
                voxels=int(mask.sum()),
                z_first=int(zs.min()),
                z_last=int(zs.max()),
                best_label=best,
                iou=iou,
            )
        )
    return pd.DataFrame(
        rows, columns=["object", "voxels", "z_first", "z_last", "best_label", "iou"]
    )


def _video_predictor(model: str):
    """SAM2's video predictor of a model, loaded once per kernel."""
    from micro_sam.v2.util import get_sam2_model

    return cached_model(
        "video", model, lambda: get_sam2_model(model_type=model, input_type="videos")
    )
