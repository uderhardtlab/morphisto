"""
Controller of the SAM2 prompt correction in the repair widget (Qt-free).

``SamRepair`` turns clicks on a label volume into requests for a SAM2 client
(``sam_bridge.SamWorker`` or a test fake) and writes the answers with the rules
of ``label_repair.apply_sam_object`` and ``apply_sam_split``. Requests go
through a runner: synchronous by default (`run_now`), a Qt thread in the
widget. The job handed to the runner only calls the client; the labels change
only in the done callback.

The last applied operation stays open for negative clicks ("SAM Background"):
a click inside its window restores the window and reruns the operation with
all its negative clicks. An operation and its reruns are one undo step, and
undo restores the window only. A negative click with no open operation, or
outside its window, waits for the next operation.

Other tools may edit the labels without calling `SamRepair.close`. A digest of
the window's labels guards against restoring the window over such an edit: a
rerun starts, and a result is written, only while the window holds the labels
the operation left (or, for a first run, found).

A new operation whose clicks and target lie inside the previous operation's
window, with that window's pad and margin, gets that window again, so SAM2
reuses its embeddings.

Runs in danuser (Python 3.9); imports neither micro_sam nor torch.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from label_repair import (
    Window,
    apply_sam_object,
    apply_sam_split,
    label_bbox,
    sam_window,
)

MODELS = ("hvit_t_cells", "hvit_s_cells", "hvit_b_cells", "hvit_l_cells")
# Shared by every widget of a kernel, not saved.
SETTINGS: Dict[str, Any] = {"model": "hvit_b_cells", "take_neighbours": False}
EARLY_STOP_PATIENCE = 2
# Pad and margins of `label_repair.sam_window`, given to it explicitly; the
# reuse of the previous window applies the same ones.
XY_PAD = 16
Z_MARGIN_UM = 20.0
Z_MARGIN_BG_UM = 30.0

Click = Tuple[int, int, int]
Digest = Tuple[str, Tuple[int, ...], str]
Bbox = Tuple[int, int, int, int, int, int]
Runner = Callable[
    [Callable[[], Any], Callable[[Any], None], Callable[[BaseException], None]],
    None,
]
Applied = Callable[[np.ndarray, dict, str], None]
Failed = Callable[[str], None]

_TITLES = {"object": "SAM Object", "split": "SAM Split", "refine": "SAM Refine"}
_N_CLICKS = {"object": 1, "split": 2, "refine": 1}


def run_now(
    job: Callable[[], Any],
    done: Callable[[Any], None],
    failed: Callable[[BaseException], None],
) -> None:
    """Run a job synchronously.

    Parameters
    ----------
    job : callable
        Work to do; its result goes to ``done``.
    done : callable
        Called with the result of ``job``.
    failed : callable
        Called with the exception if ``job`` raises.
    """
    try:
        result = job()
    except Exception as exc:
        failed(exc)
        return
    done(result)


def refine_prompt(
    block: np.ndarray, target: int, avoid_z: Sequence[int]
) -> Tuple[int, np.ndarray]:
    """The widest slice of a label in a block, skipping some slices.

    Parameters
    ----------
    block : np.ndarray
        (z, y, x) labels.
    target : int
        Label id.
    avoid_z : sequence of int
        Slices of ``block`` not to use (those with a negative click).

    Returns
    -------
    z : int
        Slice with the most voxels of ``target`` (the lowest z on a tie).
    mask : np.ndarray
        (y, x) bool mask of ``target`` on that slice.

    Raises
    ------
    ValueError
        If ``target`` has no voxel on any slice outside ``avoid_z``.
    """
    plane = np.asarray(block) == int(target)
    area = plane.reshape(plane.shape[0], -1).sum(axis=1)
    for z in avoid_z:
        if 0 <= int(z) < area.shape[0]:
            area[int(z)] = 0
    if area.size == 0 or int(area.max()) == 0:
        raise ValueError(
            "label %d has no slice in the window without a negative click" % int(target)
        )
    z = int(np.argmax(area))
    return z, plane[z].copy()


@dataclass
class SamOperation:
    """A SAM operation; it stays open for reruns while it is the last edit.

    Attributes
    ----------
    mode : str
        ``"object"``, ``"split"`` or ``"refine"``.
    target : int
        Label the clicks lie in, 0 for an object on background.
    positives : np.ndarray
        (n, 3) int clicks of the operation, volume voxels (z, y, x).
    negatives : list of tuple of int
        Negative clicks, volume voxels, in the order they were placed.
    window : Window
        Slices of the volume SAM2 works in.
    before : np.ndarray
        ``labels[window]`` before the operation; reruns and undo restore it.
    model : str
        Model, read from `SETTINGS` when the operation was submitted.
    take_neighbours : bool
        "SAM takes voxels from neighbours", read from `SETTINGS` likewise.
    new_id : int, optional
        Id of the new object (Object on background, B of a Split), fixed at
        the first run; None otherwise.
    info : dict
        ``info`` of the last applied run.
    applied : tuple, optional
        `_digest` of ``labels[window]`` after the last applied run; a rerun
        starts only while the window still matches it.
    """

    mode: str
    target: int
    positives: np.ndarray
    negatives: List[Click]
    window: Window
    before: np.ndarray
    model: str
    take_neighbours: bool
    new_id: Optional[int]
    info: dict = field(default_factory=dict)
    applied: Optional[Digest] = None


@dataclass
class _Run:
    """One request in flight: an operation with the negatives of this run.

    ``expect`` is the `_digest` the window must still have when the result
    arrives; set at launch.
    """

    op: SamOperation
    negatives: List[Click]
    labels: np.ndarray
    rerun: bool
    note: str
    on_applied: Applied
    on_failed: Failed
    cancelled: bool = False
    expect: Optional[Digest] = None

    @property
    def title(self) -> str:
        text = _TITLES[self.op.mode] + (" rerun" if self.rerun else "")
        n = len(self.negatives)
        if n:
            text += ", %d negative%s" % (n, "" if n == 1 else "s")
        return text

    @property
    def kept(self) -> str:
        if self.rerun:
            return "; labels as after the previous run, negative click not kept"
        return ""


def _points(clicks_zyx: Any, shape: Sequence[int], count: int) -> np.ndarray:
    """Clicks rounded to (n, 3) ints; ValueError unless ``count`` lie inside."""
    arr = np.asarray(clicks_zyx, dtype=float)
    if arr.size == 0 or arr.size % 3 or not np.isfinite(arr).all():
        raise ValueError("clicks must be finite (z, y, x) points")
    points = np.rint(arr.reshape(-1, 3)).astype(int)
    if len(points) != count:
        raise ValueError(
            "needs %d click%s, got %d" % (count, "" if count == 1 else "s", len(points))
        )
    limit = np.asarray(tuple(shape)[:3], dtype=int)
    for point in points:
        if (point < 0).any() or (point >= limit).any():
            raise ValueError(
                "click %s outside the image %s"
                % (tuple(int(v) for v in point), tuple(int(v) for v in limit))
            )
    return points


def _inside(click: Sequence[int], window: Window) -> bool:
    """Whether a (z, y, x) click lies in a window."""
    return all(s.start <= int(c) < s.stop for c, s in zip(click, window))


def _digest(block: np.ndarray) -> Digest:
    """sha1 of a labels block's bytes, with its shape and dtype."""
    block = np.asarray(block)
    return (
        hashlib.sha1(block.tobytes()).hexdigest(),
        tuple(int(n) for n in block.shape),
        block.dtype.str,
    )


def _reach(
    shape: Sequence[int],
    points: np.ndarray,
    voxel_um: Sequence[float],
    bbox: Optional[Bbox],
) -> Window:
    """What a window must contain, clipped to the image.

    The clicks and the target bbox with `XY_PAD` in XY; in Z the target's
    range +- `Z_MARGIN_UM` (with the clicks), or without a target the clicks'
    range +- `Z_MARGIN_BG_UM`, as `label_repair.sam_window` widens them.
    """
    lo = [int(v) for v in points.min(axis=0)]
    hi = [int(v) + 1 for v in points.max(axis=0)]
    dz = float(voxel_um[0])
    if bbox is None:
        margin = int(round(Z_MARGIN_BG_UM / dz))
        lo[0], hi[0] = lo[0] - margin, hi[0] + margin
    else:
        margin = int(round(Z_MARGIN_UM / dz))
        lo[0], hi[0] = min(lo[0], bbox[0] - margin), max(hi[0], bbox[1] + margin)
        lo[1], hi[1] = min(lo[1], bbox[2]), max(hi[1], bbox[3])
        lo[2], hi[2] = min(lo[2], bbox[4]), max(hi[2], bbox[5])
    for a in (1, 2):
        lo[a], hi[a] = lo[a] - XY_PAD, hi[a] + XY_PAD
    z, y, x = (slice(max(lo[a], 0), min(hi[a], int(shape[a]))) for a in range(3))
    return (z, y, x)


def _contains(outer: Window, inner: Window) -> bool:
    """Whether a window contains another."""
    return all(o.start <= i.start and i.stop <= o.stop for o, i in zip(outer, inner))


def _object(obj_id: int, positives: np.ndarray, negatives: np.ndarray) -> dict:
    """Request object with plain ints: positives first, then negatives."""
    points = [[int(v) for v in p] for p in positives]
    points += [[int(v) for v in p] for p in negatives]
    return {
        "id": int(obj_id),
        "zyx": points,
        "labels": [1] * len(positives) + [0] * len(negatives),
    }


def _nearest(
    negatives: np.ndarray, positives: np.ndarray, voxel_um: Sequence[float]
) -> np.ndarray:
    """Index of the nearest positive (in um) of each negative; ties to the first."""
    if len(negatives) == 0:
        return np.zeros(0, dtype=int)
    diff = (negatives[:, None, :] - positives[None, :, :]) * np.asarray(voxel_um)
    return np.argmin((diff**2).sum(axis=2), axis=1)


class SamRepair:
    """SAM2 operations on a label volume, their reruns and their undo.

    Parameters
    ----------
    image : np.ndarray
        (z, y, x) image the labels belong to.
    voxel_um : tuple of float
        Voxel size (z, y, x) in um.
    norm_bounds : callable
        Returns the intensity bounds SAM2 normalises with; called on the
        caller's thread for every request.
    client : object
        Has ``segment(window, objects, norm_bounds, model, mask_prompts,
        early_stop_patience) -> (masks, encoded, seconds)`` like
        ``sam_bridge.SamWorker``.
    run : Runner
        ``run(job, done, failed)``; ``job`` may run on another thread, ``done``
        and ``failed`` must be called on the caller's thread.
    """

    def __init__(
        self,
        image: np.ndarray,
        voxel_um: Tuple[float, float, float],
        norm_bounds: Callable[[], Tuple[float, float]],
        client: Any,
        run: Runner = run_now,
    ) -> None:
        self._image = image
        self._voxel_um = tuple(float(v) for v in voxel_um)
        self._norm_bounds = norm_bounds
        self._client = client
        self._run = run
        self._op: Optional[SamOperation] = None
        self._undo: Optional[Tuple[Window, np.ndarray]] = None
        self._pending: List[Click] = []
        self._current: Optional[_Run] = None
        # window of the last operation sent, and the image it was cut from
        self._last_window: Optional[Tuple[Window, np.ndarray]] = None

    @property
    def busy(self) -> bool:
        """True from handing a job to the runner until its done/failed ran."""
        return self._current is not None

    @property
    def open(self) -> Optional[SamOperation]:
        """The operation background clicks rerun, or None."""
        return self._op

    @property
    def pending(self) -> List[Click]:
        """Background clicks kept for the next operation."""
        return list(self._pending)

    def submit(
        self,
        mode: str,
        clicks_zyx: np.ndarray,
        labels: np.ndarray,
        on_applied: Applied,
        on_failed: Failed,
    ) -> Optional[str]:
        """Start a SAM operation; it replaces the open one once it applies.

        Parameters
        ----------
        mode : str
            ``"object"`` (1 click), ``"split"`` (2 clicks in one label) or
            ``"refine"`` (1 click on a label).
        clicks_zyx : np.ndarray
            (n, 3) clicks in volume voxels, rounded here.
        labels : np.ndarray
            (z, y, x) labels, changed in place when the result is applied.
        on_applied : callable
            ``on_applied(labels, info, message)`` after the result is written.
        on_failed : callable
            ``on_failed(message)`` when nothing was written.

        Returns
        -------
        str or None
            A refusal message, or None once the job has started.
        """
        title = _TITLES.get(mode)
        if title is None:
            return "SAM refused: unknown mode %r" % (mode,)
        try:
            points = _points(clicks_zyx, labels.shape, _N_CLICKS[mode])
        except ValueError as exc:
            return "%s refused: %s" % (title, exc)
        if self.busy:
            return "%s refused: busy" % title
        try:
            op, note = self._new_operation(mode, points, labels)
            run = _Run(
                op, list(op.negatives), labels, False, note, on_applied, on_failed
            )
            job = self._job(run)
        except ValueError as exc:
            return "%s refused: %s" % (title, exc)
        self._op = None  # a new operation closes the open one
        self._launch(run, job)
        self._last_window = (op.window, self._image)
        return None

    def background(
        self,
        click_zyx: Sequence[float],
        labels: np.ndarray,
        on_applied: Applied,
        on_failed: Failed,
    ) -> str:
        """Add a negative click: rerun the open operation or keep it for later.

        Parameters
        ----------
        click_zyx : sequence of float
            (z, y, x) click in volume voxels, rounded here.
        labels : np.ndarray
            Labels of the open operation.
        on_applied, on_failed : callable
            As in `submit`, for the rerun.

        Returns
        -------
        str
            ``"rerun"`` (job started), ``"pending"`` (kept for the next
            operation), ``"pending: <reason>"`` (kept, and the open operation
            closed: the labels in its window changed since it was applied) or
            ``"refused: <reason>"``.
        """
        try:
            point = _points(click_zyx, labels.shape, 1)[0]
        except ValueError as exc:
            return "refused: %s" % exc
        if self.busy:
            return "refused: busy"
        click: Click = (int(point[0]), int(point[1]), int(point[2]))
        op = self._op
        if op is None or not _inside(click, op.window):
            self._pending.append(click)
            return "pending"
        if _digest(labels[op.window]) != op.applied:
            # edited without close(): a rerun would restore W over that edit
            self.close()
            self._pending.append(click)
            return (
                "pending: labels in the window changed since the SAM operation, "
                "which is closed"
            )
        run = _Run(op, op.negatives + [click], labels, True, "", on_applied, on_failed)
        try:
            job = self._job(run)
        except ValueError as exc:
            return "refused: %s" % exc
        self._launch(run, job)
        return "rerun"

    def close(self) -> None:
        """Close the open operation; undo keeps working.

        A result still in flight is discarded: the labels were edited.
        """
        self._op = None
        if self._current is not None:
            self._current.cancelled = True

    def forget(self) -> None:
        """Close the operation and drop the undo block and the pending clicks."""
        self.close()
        self._undo = None
        self._pending = []

    def drop_pending(self) -> None:
        """Drop the background clicks kept for the next operation."""
        self._pending = []

    def undo(self, labels: np.ndarray) -> Optional[Window]:
        """Restore the window of the last applied operation as before it ran.

        Parameters
        ----------
        labels : np.ndarray
            Labels to restore, in place.

        Returns
        -------
        Window or None
            The restored window, or None if there is nothing to undo or a job
            is in flight.
        """
        if self.busy or self._undo is None:
            return None
        window, before = self._undo
        labels[window] = before
        self._undo = None
        self._op = None
        return window

    # --- internals ---------------------------------------------------------------

    def _new_operation(
        self, mode: str, points: np.ndarray, labels: np.ndarray
    ) -> Tuple[SamOperation, str]:
        """Target, window and stored state of a new operation; ValueError refuses."""
        if tuple(self._image.shape) != tuple(labels.shape):
            raise ValueError(
                "labels shape %s differs from image shape %s"
                % (tuple(labels.shape), tuple(self._image.shape))
            )
        values = [int(labels[tuple(p)]) for p in points]
        if mode == "split" and (values[0] == 0 or values[0] != values[1]):
            raise ValueError(
                "both clicks must lie in the same label (got %d and %d)" % tuple(values)
            )
        if mode == "refine" and values[0] == 0:
            raise ValueError("the click must lie on a label")
        target = values[0]
        bbox = label_bbox(labels, target) if target else None
        last = self._last_window
        if (
            last is not None
            and last[1] is self._image
            and _contains(last[0], _reach(labels.shape, points, self._voxel_um, bbox))
        ):
            window = last[0]  # SAM2 reuses the embeddings of that window
        else:
            window = sam_window(
                labels.shape,
                points.tolist(),
                self._voxel_um,
                target_bbox=bbox,
                xy_pad=XY_PAD,
                z_margin_um=Z_MARGIN_UM,
                z_margin_bg_um=Z_MARGIN_BG_UM,
            )
        joined = [c for c in self._pending if _inside(c, window)]
        dropped = len(self._pending) - len(joined)
        new_id = int(labels.max()) + 1 if mode == "split" or target == 0 else None
        op = SamOperation(
            mode=mode,
            target=target,
            positives=points,
            negatives=joined,
            window=window,
            before=labels[window].copy(),
            model=str(SETTINGS["model"]),
            take_neighbours=bool(SETTINGS["take_neighbours"]),
            new_id=new_id,
        )
        note = ""
        if dropped:
            note = "; %d pending negative click%s outside the window dropped" % (
                dropped,
                "" if dropped == 1 else "s",
            )
        return op, note

    def _job(self, run: _Run) -> Callable[[], Any]:
        """Build the request of a run; the job only calls the client."""
        op = run.op
        start = np.array([s.start for s in op.window], dtype=int)
        positives = np.asarray(op.positives, dtype=int).reshape(-1, 3) - start
        negatives = np.asarray(run.negatives, dtype=int).reshape(-1, 3) - start
        prompts: Optional[List[dict]] = None
        if op.mode == "refine":
            z, mask = refine_prompt(op.before, op.target, negatives[:, 0].tolist())
            objects = [_object(1, positives[:0], negatives)]
            prompts = [{"id": 1, "z": z, "mask": mask}]
        else:
            owner = _nearest(negatives, positives, self._voxel_um)
            objects = [
                _object(i + 1, positives[i : i + 1], negatives[owner == i])
                for i in range(len(positives))
            ]
        # a copy: the job never shares memory with the GUI's image
        window = np.array(self._image[op.window], order="C")
        bounds = self._norm_bounds()
        client, model = self._client, op.model

        def job() -> Any:
            return client.segment(
                window=window,
                objects=objects,
                norm_bounds=bounds,
                model=model,
                mask_prompts=prompts,
                early_stop_patience=EARLY_STOP_PATIENCE,
            )

        return job

    def _launch(self, run: _Run, job: Callable[[], Any]) -> None:
        """Hand the job to the runner; busy until done/failed ran."""
        # the window the result may be written over: as found or as applied
        run.expect = run.op.applied if run.rerun else _digest(run.op.before)
        self._current = run
        try:
            self._run(
                job,
                lambda result: self._done(run, result),
                lambda exc: self._failed(run, exc),
            )
        except BaseException:
            if self._current is run:
                self._current = None
            raise

    def _failed(self, run: _Run, exc: BaseException) -> None:
        """The client raised: report it, the labels stay as they are."""
        self._current = None
        reason = str(exc) or type(exc).__name__
        run.on_failed(
            "%s failed: %s%s" % (run.title, reason, run.kept or "; no change")
        )

    def _done(self, run: _Run, result: Any) -> None:
        """Write a result: restore the window, apply the rule, or put it back."""
        self._current = None
        op = run.op
        if run.cancelled:
            run.on_failed(
                "%s: result discarded, the labels were edited while SAM2 worked"
                % run.title
            )
            return
        if _digest(run.labels[op.window]) != run.expect:
            # edited without close() while SAM2 worked
            if self._op is op:
                self._op = None
            run.on_failed(
                "%s: result discarded, the labels in the window changed while "
                "SAM2 worked" % run.title
            )
            return
        masks, _encoded, seconds = result
        shape = op.before.shape
        ids = (1, 2) if op.mode == "split" else (1,)
        parts = [
            (
                np.zeros(shape, bool)
                if masks.get(i) is None
                else np.asarray(masks[i], bool)
            )
            for i in ids
        ]
        if not any(part.any() for part in parts):
            run.on_failed(
                "%s: SAM2 result is empty, no change%s" % (run.title, run.kept)
            )
            return
        labels, window = run.labels, op.window
        previous = labels[window].copy()
        labels[window] = op.before
        try:
            if op.mode == "split":
                _, ok, msg, info = apply_sam_split(
                    labels,
                    window,
                    parts[0],
                    parts[1],
                    op.target,
                    self._voxel_um,
                    op.new_id,
                )
            else:
                _, ok, msg, info = apply_sam_object(
                    labels, window, parts[0], op.target, op.take_neighbours, op.new_id
                )
        except BaseException:
            labels[window] = previous
            raise
        if not ok:
            labels[window] = previous
            run.on_failed("%s: %s%s" % (run.title, msg, run.kept))
            return

        info = dict(info)
        info.update(
            window=window,
            mode=op.mode,
            model=op.model,
            seconds=float(seconds),
            negatives=len(run.negatives),
        )
        op.negatives = list(run.negatives)
        op.info = info
        op.applied = _digest(labels[window])
        self._op = op
        self._undo = (window, op.before)
        if not run.rerun:
            self._pending = []
        if op.mode == "split":
            ids_text = "label %d split, new label %d" % (op.target, info["label"])
        else:
            ids_text = "label %d" % info["label"]
        size = "x".join(str(s.stop - s.start) for s in window)
        run.on_applied(
            labels,
            info,
            "%s: %s, window %s, %.2f s; %s%s"
            % (run.title, ids_text, size, float(seconds), msg, run.note),
        )
