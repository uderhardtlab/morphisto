"""
SAM2 worker process (env micro-sam2).

``python -m microsam2.worker --port P --authkey-file F`` serves the requests
of the repair widget (see ``microsam2.protocol``):

- ``{"op": "ping"}``
- ``{"op": "load_model", "model": str}``
- ``{"op": "segment", "model", "window", "norm_bounds", "objects",
  "mask_prompts", "early_stop_patience"}``
- ``{"op": "shutdown"}`` (handled by ``protocol.serve``)

Every reply holds only exact built-in types and ``.npy`` bytes.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from microsam2 import protocol
from microsam2.correction import CorrectionSession
from microsam2.prompts import ObjectPrompt

LOG_NAME = "morphisto_sam2_worker.log"

logger = logging.getLogger("morphisto_sam2_worker")


class SessionPool:
    """Holds one session; a different model releases the previous one.

    Parameters
    ----------
    factory : Callable[[str], object]
        Builds a session for a model name.
    """

    def __init__(self, factory: Callable[[str], object] = CorrectionSession) -> None:
        self._factory = factory
        self._model: Optional[str] = None
        self._session: Optional[object] = None

    def get(self, model: str) -> object:
        """Return the session for ``model``, loading it if needed.

        Parameters
        ----------
        model : str
            Model name.

        Returns
        -------
        object
            The session.
        """
        if self._session is not None and self._model == model:
            return self._session
        if self._session is not None:
            session, self._session, self._model = self._session, None, None
            session.release()
        self._session = self._factory(model)
        self._model = model
        return self._session


def _decode_object(item: dict) -> ObjectPrompt:
    zyx = np.asarray(item["zyx"], dtype=np.int64).reshape(-1, 3)
    return ObjectPrompt(
        object_id=int(item["id"]),
        frames=zyx[:, 0].copy(),
        points_yx=zyx[:, 1:].copy(),
        labels=np.asarray(item["labels"], dtype=np.int64).reshape(-1),
    )


def _decode_mask_prompts(items: Optional[list]) -> Optional[Dict[int, tuple]]:
    if not items:
        return None
    return {
        int(item["id"]): (
            int(item["z"]),
            protocol.unpack_array(item["mask"]).astype(bool),
        )
        for item in items
    }


def _segment(request: dict, pool: SessionPool) -> dict:
    started = time.perf_counter()
    window = protocol.unpack_array(request["window"])
    bounds = request.get("norm_bounds")
    norm_bounds: Optional[Tuple[float, float]] = (
        None if bounds is None else (float(bounds[0]), float(bounds[1]))
    )
    objects = [_decode_object(item) for item in request["objects"]]
    session = pool.get(request["model"])
    masks, encoded = session.segment(
        window,
        objects,
        norm_bounds,
        mask_prompts=_decode_mask_prompts(request.get("mask_prompts")),
        early_stop_patience=int(request.get("early_stop_patience", 2)),
    )
    seconds = time.perf_counter() - started
    # negative clicks the masks already excluded (see CorrectionSession)
    left_out = int(getattr(session, "left_out", 0))
    logger.info(
        "segment model=%s window=%s objects=%d left_out=%d encoded=%s seconds=%.2f",
        request["model"],
        tuple(int(n) for n in window.shape),
        len(objects),
        left_out,
        bool(encoded),
        seconds,
    )
    return {
        "ok": True,
        "masks": {
            int(key): protocol.pack_array(np.asarray(mask, dtype=bool))
            for key, mask in masks.items()
        },
        "encoded": bool(encoded),
        "seconds": float(seconds),
    }


def handle(request: dict, pool: SessionPool) -> dict:
    """Answer one request.

    Parameters
    ----------
    request : dict
        Request with an ``"op"`` key.
    pool : SessionPool
        Session holder.

    Returns
    -------
    dict
        Reply of plain built-in types.
    """
    op = request.get("op")
    if op == "ping":
        return {"ok": True, "pid": int(os.getpid()), "python": str(sys.executable)}
    if op == "load_model":
        started = time.perf_counter()
        pool.get(request["model"])
        seconds = time.perf_counter() - started
        logger.info("load_model model=%s seconds=%.2f", request["model"], seconds)
        return {"ok": True, "seconds": float(seconds)}
    if op == "segment":
        return _segment(request, pool)
    return {"ok": False, "error": "unknown op: %s" % (op,)}


def _setup_logging() -> Path:
    path = Path(tempfile.gettempdir()) / LOG_NAME
    handler = logging.FileHandler(path, mode="a", encoding="ascii", errors="replace")
    handler.setFormatter(logging.Formatter("%(asctime)s pid=%(process)d %(message)s"))
    logger.handlers[:] = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return path


def main(argv: Optional[List[str]] = None) -> int:
    """Run the worker until the client shuts it down or disconnects.

    Parameters
    ----------
    argv : list of str, optional
        Arguments; ``sys.argv[1:]`` if None.

    Returns
    -------
    int
        Exit code, 0 after a normal end.
    """
    parser = argparse.ArgumentParser(prog="microsam2.worker")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--authkey-file", required=True)
    args = parser.parse_args(argv)

    key_file = Path(args.authkey_file)
    authkey = key_file.read_bytes()
    key_file.unlink()

    _setup_logging()
    logger.info("start port=%d python=%s", args.port, sys.executable)
    pool = SessionPool()
    protocol.serve(
        args.port,
        authkey,
        lambda request: handle(request, pool),
        log=lambda text: logger.info("%s", text.rstrip()),
    )
    logger.info("stop")
    return 0


if __name__ == "__main__":
    sys.exit(main())
