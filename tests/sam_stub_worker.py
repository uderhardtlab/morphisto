"""Stub of the SAM2 worker for tests: same schema, no models, numpy only.

Run as ``python sam_stub_worker.py --port P --authkey-file F [--crash-once FILE]``.
Models: ``stub-sleep`` sleeps 30 s, ``stub-crash`` exits the process,
``stub-error`` replies ``ok: False``. Any other model answers each object with
a ball of radius 3 voxels around its first positive click.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from microsam2 import protocol  # noqa: E402

RADIUS = 3


def _ball(shape, center):
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    z, y, x = center
    return (zz - z) ** 2 + (yy - y) ** 2 + (xx - x) ** 2 <= RADIUS**2


def make_handler(crash_once):
    def handle(request):
        op = request.get("op")
        if op == "ping":
            return {"ok": True, "pid": os.getpid(), "python": sys.executable}
        if op == "load_model":
            return {"ok": True, "seconds": 0.0}
        if op != "segment":
            return {"ok": False, "error": "unknown op: %s" % (op,)}
        if crash_once and not os.path.exists(crash_once):
            Path(crash_once).write_text("crashed")
            os._exit(3)
        model = request["model"]
        if model == "stub-sleep":
            time.sleep(30)
        if model == "stub-crash":
            os._exit(3)
        if model == "stub-error":
            return {"ok": False, "error": "stub error"}
        window = protocol.unpack_array(request["window"])
        masks = {}
        for item in request["objects"]:
            mask = np.zeros(window.shape, bool)
            for point, label in zip(item["zyx"], item["labels"]):
                if label == 1:
                    mask = _ball(window.shape, point)
                    break
            masks[int(item["id"])] = protocol.pack_array(mask)
        return {"ok": True, "masks": masks, "encoded": True, "seconds": 0.01}

    return handle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--authkey-file", required=True)
    parser.add_argument("--crash-once", default=None)
    args = parser.parse_args()
    key_file = Path(args.authkey_file)
    authkey = key_file.read_bytes()
    key_file.unlink()
    protocol.serve(args.port, authkey, make_handler(args.crash_once))
    return 0


if __name__ == "__main__":
    sys.exit(main())
