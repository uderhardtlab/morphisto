"""Fakes of the SAM2 client and of the widget's thread runner, for tests.

``FakeClient`` has the methods of ``sam_bridge.SamWorker`` that the repair code
uses (``available``, ``segment``, ``load_model``, ``state``) and records every
``segment`` call. ``DeferredRunner`` keeps the jobs it is given until
``finish()``, so a test can look at the state while a request is in flight.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

Answer = Tuple[Dict[int, np.ndarray], bool, float]


def box_answer(call: dict, half: int = 2, seconds: float = 0.01) -> Answer:
    """Default answer of `FakeClient`.

    Parameters
    ----------
    call : dict
        Keyword arguments of a ``segment`` call.
    half : int
        Half side of the box: the box has ``2 * half + 1`` voxels per axis.
    seconds : float
        Seconds reported.

    Returns
    -------
    masks : dict of int to np.ndarray
        A box around each object's first positive click, clipped to the window;
        for an object without a positive click, its mask prompt's 2D mask on every
        slice (empty without a mask prompt). One mask per object id.
    encoded : bool
        Always True.
    seconds : float
        ``seconds``.
    """
    shape = tuple(call["window"].shape[:3])
    prompts = {int(p["id"]): p for p in (call.get("mask_prompts") or [])}
    masks: Dict[int, np.ndarray] = {}
    for obj in call["objects"]:
        obj_id = int(obj["id"])
        mask = np.zeros(shape, dtype=bool)
        positives = [p for p, lab in zip(obj["zyx"], obj["labels"]) if int(lab) == 1]
        if positives:
            box = tuple(
                slice(max(int(c) - half, 0), int(c) + half + 1) for c in positives[0]
            )
            mask[box] = True
        elif obj_id in prompts:
            mask[:] = np.asarray(prompts[obj_id]["mask"], dtype=bool)[None]
        masks[obj_id] = mask
    for obj_id, prompt in prompts.items():
        if obj_id not in masks:
            masks[obj_id] = np.broadcast_to(
                np.asarray(prompt["mask"], dtype=bool), shape
            ).copy()
    return masks, True, float(seconds)


class FakeClient:
    """Stand-in for `sam_bridge.SamWorker`.

    Parameters
    ----------
    respond : callable, optional
        ``respond(call) -> (masks, encoded, seconds)``, or raises; ``call`` is
        the dict of the keyword arguments of the ``segment`` call. Default
        `box_answer`.
    available : tuple of (bool, str)
        What `available` returns.
    state : str
        Initial value of the ``state`` attribute.

    Attributes
    ----------
    calls : list of dict
        Keyword arguments of every ``segment`` call, the window as given.
    loaded : list of str
        Models passed to `load_model`.
    state : str
        Worker state shown by the widget.
    """

    def __init__(
        self,
        respond: Optional[Callable[[dict], Answer]] = None,
        available: Tuple[bool, str] = (True, "ok"),
        state: str = "ready",
    ) -> None:
        self._respond = respond if respond is not None else box_answer
        self._available = (bool(available[0]), str(available[1]))
        self.state = state
        self.calls: List[dict] = []
        self.loaded: List[str] = []

    def available(self) -> Tuple[bool, str]:
        """Return the availability given at construction."""
        return self._available

    def load_model(self, model: str) -> float:
        """Record the model and return the seconds of a fake load."""
        self.loaded.append(model)
        return 0.25

    def segment(
        self,
        window: np.ndarray,
        objects: List[dict],
        norm_bounds: Optional[Tuple[float, float]],
        model: str,
        mask_prompts: Optional[List[dict]] = None,
        early_stop_patience: int = 2,
    ) -> Answer:
        """Record the call and answer it with ``respond``."""
        call = {
            "window": window,
            "objects": objects,
            "norm_bounds": norm_bounds,
            "model": model,
            "mask_prompts": mask_prompts,
            "early_stop_patience": early_stop_patience,
        }
        self.calls.append(call)
        return self._respond(call)


class DeferredRunner:
    """Runner that keeps jobs until `finish` (first in, first out)."""

    def __init__(self) -> None:
        self._jobs: List[
            Tuple[
                Callable[[], Any],
                Callable[[Any], None],
                Callable[[BaseException], None],
            ]
        ] = []

    @property
    def pending(self) -> bool:
        """Whether a job is waiting."""
        return bool(self._jobs)

    def __call__(
        self,
        job: Callable[[], Any],
        done: Callable[[Any], None],
        failed: Callable[[BaseException], None],
    ) -> None:
        self._jobs.append((job, done, failed))

    def finish(self) -> None:
        """Run the oldest job, then call ``done(result)`` or ``failed(exc)``."""
        job, done, failed = self._jobs.pop(0)
        try:
            result = job()
        except Exception as exc:
            failed(exc)
            return
        done(result)
