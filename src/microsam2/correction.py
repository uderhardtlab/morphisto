"""
microsam2/correction.py
SAM2 corrections of a segmentation in a local window: the clicks (and the
mask of a label) of a few objects to one boolean (z, y, x) mask per object,
followed through Z by SAM2's video predictor.

The window embeddings are the expensive part. The last few windows are kept
in memory with their video-predictor state, so a further click in the same
window only prompts and propagates again.

Positive clicks, and negative clicks on a slice with a positive click,
condition the first pass. Negative clicks on other slices correct its result
in a second pass: conditioned from the start, a negative-only slice before
the object would start the propagation, and early stopping could end it
before the object is reached. A negative click the first pass already
excludes is left out: SAM2 takes a slice whose only prompt is such a click
for a slice without the object and loses the object from there on. Such a
click on a voxel the second pass added runs one pass more. SAM2 starts the
second pass at the first conditioned slice as well, so it runs without early
stopping when one of these negatives lies below the slices that started the
first. With several objects, micro-sam replays the prompts of each group of
objects that start on the same slice on a fresh state, which turns a
second-pass negative into a slice of its own; a request with such negatives
and several objects runs both passes object by object.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from microsam2.prompts import ObjectPrompt
from microsam2.segment import _empty_cuda_cache, cached_model, embed

MaskPrompts = Dict[int, Tuple[int, np.ndarray]]


def split_negatives(obj: ObjectPrompt) -> Tuple[ObjectPrompt, ObjectPrompt]:
    """
    The clicks of the first pass and the corrections of the second.

    Parameters
    ----------
    obj : ObjectPrompt

    Returns
    -------
    first : ObjectPrompt
        The positive clicks and the negative clicks on slices with a
        positive click.
    second : ObjectPrompt
        The other negative clicks; all of them for an object without a
        positive click.
    """
    frames = np.asarray(obj.frames).reshape(-1)
    points = np.asarray(obj.points_yx).reshape(-1, 2)
    labels = np.asarray(obj.labels).reshape(-1)
    positive = labels == 1
    first = positive | np.isin(frames, frames[positive])
    return (
        ObjectPrompt(obj.object_id, frames[first], points[first], labels[first]),
        ObjectPrompt(obj.object_id, frames[~first], points[~first], labels[~first]),
    )


def window_key(
    window: np.ndarray, norm_bounds: Optional[Tuple[float, float]], model: str
) -> str:
    """
    The cache key of a window: a sha1 of its bytes, shape and dtype, the
    normalization bounds and the model.
    """
    data = np.ascontiguousarray(window)
    bounds = None
    if norm_bounds is not None:
        bounds = np.asarray(norm_bounds, dtype=np.float64).ravel().tolist()
    digest = hashlib.sha1(data.tobytes())
    digest.update(repr((data.shape, data.dtype.str, bounds, model)).encode("utf-8"))
    return digest.hexdigest()


class CorrectionSession:
    """
    SAM2's video predictor of one model and the embeddings of the last
    windows it segmented.

    Parameters
    ----------
    model : str
        A micro-sam 2 model, e.g. 'hvit_b_cells'; loaded here, so the first
        request does not pay for it.
    cache_size : int
        Number of windows whose embeddings are kept.

    Attributes
    ----------
    left_out : int
        Negative clicks of the last request that were left out (see
        `segment`).

    Raises
    ------
    ValueError
        A cache size below 1.
    """

    def __init__(self, model: str, cache_size: int = 4) -> None:
        if cache_size < 1:
            raise ValueError(f"cache_size must be at least 1, got {cache_size}")
        self.model = model
        self.cache_size = int(cache_size)
        self._windows: OrderedDict[str, _Window] = OrderedDict()
        self._predictor = _video_predictor(model)
        self.left_out = 0

    def segment(
        self,
        window: np.ndarray,
        objects: Sequence[ObjectPrompt],
        norm_bounds: Optional[Tuple[float, float]],
        mask_prompts: Optional[MaskPrompts] = None,
        early_stop_patience: int = 2,
    ) -> Tuple[Dict[int, np.ndarray], bool]:
        """
        Segment the prompted objects in a window and follow them through Z.

        Parameters
        ----------
        window : np.ndarray
            ``(z, y, x)`` image.
        objects : sequence of ObjectPrompt
            Clicks in window voxels. Negative clicks on a slice without a
            positive click of their object correct the first pass in a
            second one. Those outside the first pass's mask of their object
            are left out (alone on a slice, such a click makes SAM2 lose the
            object from there on), unless the second pass's mask contains
            them: then they run one pass more. `left_out` counts the rest.
        norm_bounds : tuple of float or None
            ``(lower, upper)`` intensities mapped to 0 and 1, those of the
            whole volume; None takes micro-sam's percentiles of the window.
        mask_prompts : dict, optional
            ``{object_id: (z, (y, x) bool mask)}``, refined on its slice by
            SAM2 before it conditions the propagation.
        early_stop_patience : int
            A propagation direction stops after this many empty slices; not
            in the second pass when one of its negative clicks lies below
            the slices that started the first.

        Returns
        -------
        masks : dict
            ``{object_id: (z, y, x) bool mask}`` for every object of
            *objects* and *mask_prompts*; all False for an object with
            neither a positive click nor a non-empty mask.
        encoded : bool
            Whether the window was encoded (not found in the cache).

        Raises
        ------
        ValueError
            A window that is not 3D, a click outside the window, a mask
            prompt of another plane shape or outside the window's slices.
        """
        window = np.asarray(window)
        mask_prompts = {
            int(k): (int(z), np.asarray(m, dtype=bool))
            for k, (z, m) in (mask_prompts or {}).items()
        }
        _check_prompts(window.shape, objects, mask_prompts)
        ids = sorted({int(o.object_id) for o in objects} | set(mask_prompts))
        entry, encoded = self._entry(window, norm_bounds)
        # With several objects SAM2 replays the prompts on a fresh state
        # once their first slices differ; a second-pass negative then no
        # longer corrects the first pass. Such requests run object by object.
        groups = [(list(objects), mask_prompts)]
        if len(ids) > 1 and any(len(split_negatives(o)[1].frames) for o in objects):
            groups = [
                (
                    [o for o in objects if int(o.object_id) == i],
                    {k: v for k, v in mask_prompts.items() if k == i},
                )
                for i in ids
            ]
        masks: Dict[int, np.ndarray] = {}
        self.left_out = 0
        for group, group_masks in groups:
            try:
                group_result, left_out = _two_passes(
                    entry, group, group_masks, early_stop_patience
                )
            finally:
                entry.reset()  # the next run starts without these prompts
            masks.update(group_result)
            self.left_out += left_out
        for i in ids:
            masks.setdefault(i, np.zeros(window.shape, dtype=bool))
        return {i: masks[i] for i in ids}, encoded

    def release(self) -> None:
        """Drop the cached windows and free their GPU memory; the model stays."""
        while self._windows:
            self._windows.popitem(last=False)[1].close()
        _empty_cuda_cache()

    def _entry(
        self, window: np.ndarray, norm_bounds: Optional[Tuple[float, float]]
    ) -> Tuple[_Window, bool]:
        """The cached window, or a new one (the least recently used goes)."""
        key = window_key(window, norm_bounds, self.model)
        if key in self._windows:
            self._windows.move_to_end(key)
            return self._windows[key], False
        entry = _Window(self._predictor, np.array(window), norm_bounds)
        self._windows[key] = entry
        while len(self._windows) > self.cache_size:
            self._windows.popitem(last=False)[1].close()
        return entry, True


class _Window:
    """
    The embeddings of a window and the video-predictor state on them; a
    tiled state when the window is wide enough to be tiled.
    """

    def __init__(
        self,
        predictor,
        window: np.ndarray,
        norm_bounds: Optional[Tuple[float, float]],
    ) -> None:
        from micro_sam.v2.prompt_based_segmentation import (
            PromptableSegmentation3D,
            TiledPromptableSegmentation3D,
        )

        self.shape = window.shape
        self.embeddings = embed(window, predictor, norm_bounds=norm_bounds)
        self.tiled = self.embeddings.get("input_size") is None
        state = (
            TiledPromptableSegmentation3D if self.tiled else PromptableSegmentation3D
        )
        try:
            self.segmenter = state(predictor, window, self.embeddings)
        except BaseException:
            self.embeddings.close()
            raise

    def propagate(self, early_stop_patience: Optional[int]) -> Dict[int, np.ndarray]:
        """
        Propagate the prompts; one (z, y, x) bool mask per tracked object.
        None propagates through the whole window.
        """
        masks: Dict[int, np.ndarray] = {}
        if not self.tiled:
            segments = self.segmenter.propagate_prompts(
                early_stop_patience=early_stop_patience
            )
            whole = (slice(None), slice(None))
            _paint(masks, segments, self.shape, self.shape[1:], whole, whole)
            return masks
        for tile_id in self.segmenter.active_tiles:
            # micro-sam keeps the state of every tile it was ever asked about;
            # a tile prompted only by an earlier request, or whose crop of a
            # mask prompt was empty, holds no object, and SAM2 refuses to
            # propagate a state without objects.
            tile = self.segmenter._get_segmenter(tile_id)
            if not tile.inference_state["obj_ids"]:
                continue
            segments, outer = self.segmenter.propagate_tile(
                tile_id, early_stop_patience=early_stop_patience
            )
            # The inner blocks are disjoint, as in micro-sam's own stitching.
            local, glob = self.segmenter._inner_slices(tile_id)
            tile_hw = tuple(s.stop - s.start for s in outer)
            _paint(masks, segments, self.shape, tile_hw, local, glob)
        return masks

    def reset(self) -> None:
        """Forget the prompts and the tracking, keep the features."""
        if self.tiled:
            for tile_id in self.segmenter.active_tiles:
                self.segmenter.reset_tile_tracking(tile_id)
        else:
            self.segmenter.reset_tracking()

    def close(self) -> None:
        """Free the state and the embeddings."""
        if self.tiled:
            for tile_id in self.segmenter.active_tiles:
                self.segmenter.release_tile(tile_id)
        else:
            self.segmenter.release()
        self.embeddings.close()


def _two_passes(
    entry: _Window,
    objects: Sequence[ObjectPrompt],
    mask_prompts: MaskPrompts,
    early_stop_patience: int,
) -> Tuple[Dict[int, np.ndarray], int]:
    """
    Prompt and propagate a window.

    Returns
    -------
    masks : dict
        The masks of the last pass; none for an object without a positive
        click or a non-empty mask.
    left_out : int
        Second-pass negative clicks left out: outside pass 1's and pass 2's
        masks of their object (pass 2 runs only when a second-pass negative
        lay inside pass 1's mask).
    """
    seg = entry.segmenter
    parts = [split_negatives(obj) for obj in objects]
    # Masks first: a click on the same slice then corrects the refined mask
    # instead of being replaced by it.
    for obj_id, (z, mask) in mask_prompts.items():
        seg.add_mask_prompts(frame_ids=[z], masks=[mask], object_id=obj_id, refine=True)
    for first, _ in parts:
        _add_points(seg, first)
    # The first slice each object is conditioned on; the propagation of an
    # object starts there.
    start: Dict[int, int] = {}
    for first, _ in parts:
        if len(first.frames):
            i, z = int(first.object_id), int(first.frames.min())
            start[i] = min(start.get(i, z), z)
    for i, (z, mask) in mask_prompts.items():
        if mask.any():
            start[i] = min(start.get(i, z), z)
    if not start:
        return {}, 0
    masks = entry.propagate(early_stop_patience)
    # Negative clicks alone define no object. A negative the masks already
    # exclude is left out: SAM2 takes a slice whose only prompt is a negative
    # click outside the object for a slice without it, and loses the object
    # from there on. The second pass can add voxels the first did not have; a
    # left-out negative on one of them runs one pass more.
    waiting = [s for _, s in parts if len(s.frames) and s.object_id in start]
    moved = False
    for _ in range(2):
        added, rest = [], []
        for obj in waiting:
            inside, outside = _by_mask(obj, masks.get(int(obj.object_id)))
            if len(inside.frames):
                added.append(inside)
            if len(outside.frames):
                rest.append(outside)
        waiting = rest
        if not added:
            break
        for obj in added:
            _add_points(seg, obj)
        # A negative below the first conditioned slice starts the pass there;
        # with early stopping it could end before the object.
        moved = moved or any(int(o.frames.min()) < start[o.object_id] for o in added)
        masks = entry.propagate(None if moved else early_stop_patience)
    return masks, sum(len(o.frames) for o in waiting)


def _by_mask(
    obj: ObjectPrompt, mask: Optional[np.ndarray]
) -> Tuple[ObjectPrompt, ObjectPrompt]:
    """The clicks of an object inside a (z, y, x) mask and those outside it
    (all of them without a mask)."""
    frames = np.asarray(obj.frames).reshape(-1)
    points = np.asarray(obj.points_yx).reshape(-1, 2)
    labels = np.asarray(obj.labels).reshape(-1)
    keep = np.zeros(len(frames), dtype=bool)
    if mask is not None:
        hw = np.array(mask.shape[1:]) - 1
        yx = np.clip(np.floor(points.astype(float)).astype(int), 0, hw)
        keep = mask[frames.astype(int), yx[:, 0], yx[:, 1]]
    return (
        ObjectPrompt(obj.object_id, frames[keep], points[keep], labels[keep]),
        ObjectPrompt(obj.object_id, frames[~keep], points[~keep], labels[~keep]),
    )


def _add_points(segmenter, obj: ObjectPrompt) -> None:
    """
    Push an object's clicks one at a time (the tiled state routes each
    point to its tile but passes the frame ids of all of them on).
    """
    points = np.asarray(obj.points_yx, dtype=np.float32).reshape(-1, 2)
    for z, point, label in zip(obj.frames, points, obj.labels):
        segmenter.add_point_prompts(
            frame_ids=[int(z)],
            points=point[None],
            point_labels=np.array([int(label)], dtype=np.int32),
            object_id=int(obj.object_id),
        )


def _paint(
    masks: Dict[int, np.ndarray],
    segments: Dict[int, Dict[int, np.ndarray]],
    shape: Tuple[int, int, int],
    frame_hw: Tuple[int, int],
    local: Tuple[slice, slice],
    glob: Tuple[slice, slice],
) -> None:
    """
    Add ``{z: {object_id: (1, S, S) mask}}`` of a propagation into *masks*.

    The video predictor pads a frame of *frame_hw* to a square at the
    bottom and right; the crop removes the padding, *local* is the part of
    the frame that goes to *glob* of the window plane.
    """
    height, width = frame_hw
    for z, per_object in segments.items():
        for obj_id, mask in per_object.items():
            plane = np.asarray(mask, dtype=bool)
            plane = plane.reshape(plane.shape[-2:])[:height, :width]
            out = masks.setdefault(int(obj_id), np.zeros(shape, dtype=bool))
            out[(int(z),) + tuple(glob)] |= plane[tuple(local)]


def _check_prompts(
    shape: Tuple[int, ...],
    objects: Sequence[ObjectPrompt],
    mask_prompts: MaskPrompts,
) -> None:
    """Refuse a non-3D window and prompts that do not lie in it."""
    if len(shape) != 3:
        raise ValueError(f"window must be (z, y, x), got shape {shape}")
    for obj in objects:
        frames = np.asarray(obj.frames).reshape(-1)
        points = np.asarray(obj.points_yx, dtype=float).reshape(-1, 2)
        if len(points) != len(frames) or len(obj.labels) != len(frames):
            raise ValueError(
                f"object {obj.object_id}: {len(frames)} frames, {len(points)} "
                f"points and {len(obj.labels)} labels"
            )
        inside = (
            (frames >= 0)
            & (frames < shape[0])
            & (points >= 0).all(axis=1)
            & (points[:, 0] < shape[1])
            & (points[:, 1] < shape[2])
        )
        if not inside.all():
            raise ValueError(
                f"object {obj.object_id}: click outside the window {shape}"
            )
    for obj_id, (z, mask) in mask_prompts.items():
        if mask.shape != tuple(shape[1:]) or not 0 <= z < shape[0]:
            raise ValueError(
                f"mask prompt of object {obj_id}: slice {z}, shape {mask.shape}"
                f" does not fit the window {shape}"
            )


def _video_predictor(model: str):
    """SAM2's video predictor of a model, loaded once per process."""
    from micro_sam.v2.util import get_sam2_model

    return cached_model(
        "video", model, lambda: get_sam2_model(model_type=model, input_type="videos")
    )
