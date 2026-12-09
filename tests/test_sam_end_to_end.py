"""
SAM2 correction end to end with the real worker (danuser -> micro-sam2 env).

``sam_bridge.SamWorker`` starts ``python -m microsam2.worker`` in the
micro-sam2 environment; the requests run on its GPU. The tests are skipped
when that environment's python is missing, and the worker is shut down when
the module's tests have run.

- a click segments a blob, and a second click in the same window reuses its
  embeddings;
- ``SamRepair`` adds a nucleus missing from the labels and leaves the other
  label as it was.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _path in (str(ROOT / "src"), str(ROOT / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import sam_bridge as sb  # noqa: E402
import sam_repair as sr  # noqa: E402
from microsam2_synth import VOXEL_UM, blob_image, blob_labels  # noqa: E402

AVAILABLE, REASON = sb.SamWorker().available()
pytestmark = pytest.mark.skipif(not AVAILABLE, reason=REASON or "SAM2 unavailable")

BOUNDS = (200.0, 2000.0)
MODEL = "hvit_b_cells"

# one blob of radius 3 um at the centre of a 96 px window (as test_microsam2)
truth = blob_labels((24, 96, 96), [(12, 48, 48)], [3.0])
image = blob_image(truth, seed=7)

# two nuclei of radius 4 um; the window of a click is the whole 256 px volume
TWO_SHAPE = (24, 256, 256)
two_truth = blob_labels(TWO_SHAPE, [(12, 100, 100), (12, 160, 160)], [4.0, 4.0])
two_image = blob_image(two_truth, seed=8)


def obj_click(object_id: int, zyx: Tuple[int, int, int]) -> dict:
    """Request object with one positive click, in window voxels.

    Parameters
    ----------
    object_id : int
        Object id of the request.
    zyx : tuple of int
        The click.

    Returns
    -------
    dict
        ``{"id", "zyx", "labels"}`` as `sam_bridge.SamWorker.segment` takes it.
    """
    return {"id": int(object_id), "zyx": [[int(v) for v in zyx]], "labels": [1]}


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two boolean masks (0 when both are empty)."""
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


@pytest.fixture(scope="module")
def worker() -> Iterator[sb.SamWorker]:
    """One real worker for the module, shut down at the end."""
    w = sb.SamWorker()
    try:
        yield w
    finally:
        w.shutdown()


@pytest.mark.slow
def test_real_worker_segments_blob(worker: sb.SamWorker) -> None:
    w = worker
    masks, encoded, _ = w.segment(image, [obj_click(1, (12, 48, 48))], BOUNDS, MODEL)
    assert encoded and iou(masks[1], truth == 1) > 0.6
    assert w.segment(image, [obj_click(1, (12, 44, 48))], BOUNDS, MODEL)[1] is False
    assert w.state == "ready" and w.restarts == 0


@pytest.mark.slow
def test_controller_with_real_worker_adds_missed_nucleus(
    worker: sb.SamWorker,
) -> None:
    labels = two_truth.copy()
    labels[labels == 2] = 0  # the segmentation missed nucleus 2
    applied, failed = [], []
    repair = sr.SamRepair(two_image, VOXEL_UM, lambda: BOUNDS, worker, run=sr.run_now)
    refusal = repair.submit(
        "object",
        np.array([[12, 160, 160]]),
        labels,
        lambda lab, info, msg: applied.append((info, msg)),
        failed.append,
    )
    assert refusal is None and failed == [] and len(applied) == 1
    info, _ = applied[0]
    new_id = info["label"]
    assert new_id == 2 and info["window"] == (
        slice(0, 24),
        slice(0, 256),
        slice(0, 256),
    )
    assert iou(labels == new_id, two_truth == 2) > 0.6
    np.testing.assert_array_equal(labels == 1, two_truth == 1)
    assert set(np.unique(labels)) == {0, 1, 2}
