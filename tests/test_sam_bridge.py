"""Client of the SAM2 worker process (danuser side), tested with a stub worker."""

import sys
import threading
from pathlib import Path

import numpy as np
import pytest

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sam_bridge as sb  # noqa: E402

STUB = [sys.executable, str(Path(__file__).parent / "sam_stub_worker.py")]
WIN = np.zeros((10, 32, 32), np.uint16)
OBJ_AT_5_16_16 = {"id": 1, "zyx": [[5, 16, 16]], "labels": [1]}
OBJ = OBJ_AT_5_16_16


@pytest.fixture
def make(request, tmp_path):
    """Build workers whose processes are shut down when the test ends."""
    workers = []

    def factory(**kwargs):
        kwargs.setdefault("log_path", tmp_path / "console.log")
        worker = sb.SamWorker(**kwargs)
        workers.append(worker)
        return worker

    yield factory
    for worker in workers:
        worker.shutdown()


def test_find_python_sibling_env(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "envs" / "danuser"))
    expected = tmp_path / "envs" / "micro-sam2" / "python.exe"
    assert sb.find_python(tmp_path / "none.json") == expected


def test_find_python_from_defaults_file(tmp_path):
    f = tmp_path / "d.json"
    f.write_text('{"python": "X:/py.exe"}')
    assert sb.find_python(f) == Path("X:/py.exe")


def test_available_reports_missing_python(make, tmp_path):
    ok, reason = make(python=tmp_path / "nope.exe").available()
    assert not ok and "not found" in reason


def test_available_with_command(make):
    assert make(command=STUB).available()[0]


def test_segment_round_trip(make):
    w = make(command=STUB)
    masks, encoded, seconds = w.segment(WIN, [OBJ_AT_5_16_16], (0.0, 1.0), "stub")
    assert masks[1].shape == (10, 32, 32) and masks[1][5, 16, 16]
    assert masks[1].dtype == bool
    assert isinstance(encoded, bool) and isinstance(seconds, float)
    assert w.state == "ready"
    w.shutdown()
    assert w.state == "off"
    w.shutdown()


def test_shutdown_when_never_started(make):
    w = make(command=STUB)
    w.shutdown()
    assert w.state == "off"


def test_load_model(make):
    assert isinstance(make(command=STUB).load_model("stub"), float)


def test_timeout_kills_and_raises(make):
    w = make(command=STUB, request_timeout=1.0)
    with pytest.raises(sb.SamWorkerError, match="timed out"):
        w.segment(WIN, [OBJ], None, "stub-sleep")
    assert w.state == "off"
    assert w.segment(WIN, [OBJ], None, "stub")[0][1].any()  # a fresh worker answers


def test_restart_once_after_crash(make, tmp_path):
    w = make(command=STUB + ["--crash-once", str(tmp_path / "m")])
    assert w.segment(WIN, [OBJ], None, "stub")[0][1].any() and w.restarts == 1


def test_gives_up_after_second_crash(make):
    w = make(command=STUB)
    with pytest.raises(sb.SamWorkerError):
        w.segment(WIN, [OBJ], None, "stub-crash")
    assert w.state == "error"
    # the next request starts a fresh worker
    assert w.segment(WIN, [OBJ], None, "stub")[0][1].any()


def test_error_reply_raises_without_restart(make):
    w = make(command=STUB)
    with pytest.raises(sb.SamWorkerError, match="stub error"):
        w.segment(WIN, [OBJ], None, "stub-error")
    assert w.restarts == 0 and w.state == "ready"


def test_concurrent_requests_serialised(make):
    w = make(command=STUB)
    points = {1: (3, 8, 8), 2: (6, 24, 24)}
    results = {}
    errors = []

    def run(key):
        try:
            obj = {"id": key, "zyx": [list(points[key])], "labels": [1]}
            results[key] = w.segment(WIN, [obj], None, "stub")[0][key]
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(k,)) for k in points]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not any(t.is_alive() for t in threads)
    assert not errors
    for key, (z, y, x) in points.items():
        assert results[key][z, y, x]
        other = points[3 - key]
        assert not results[key][other]


def test_ping_timeout(make):
    w = make(
        command=[sys.executable, "-c", "import time; time.sleep(30)"],
        ping_timeout=1.0,
    )
    with pytest.raises(sb.SamWorkerError, match="did not start"):
        w.start()


def test_process_dying_at_start_fails_fast(make):
    import time

    w = make(command=[sys.executable, "-c", "raise SystemExit(1)"], ping_timeout=30.0)
    t0 = time.monotonic()
    with pytest.raises(sb.SamWorkerError, match="did not start"):
        w.start()
    assert time.monotonic() - t0 < 15


def test_refuses_numpy_scalars_before_sending(make):
    w = make(command=STUB)
    with pytest.raises(TypeError):
        w.request({"op": "ping", "n": np.int64(1)})
    assert w.state == "off"


def test_shared_worker_is_one():
    assert sb.shared_worker() is sb.shared_worker()


class _InterruptOnce:
    """Connection proxy whose first poll raises KeyboardInterrupt."""

    def __init__(self, conn):
        self._conn = conn
        self._armed = True

    def poll(self, timeout=None):
        if self._armed:
            self._armed = False
            raise KeyboardInterrupt
        return self._conn.poll(timeout)

    def __getattr__(self, name):
        return getattr(self._conn, name)


def test_interrupt_mid_request_does_not_desync(make):
    w = make(command=STUB)
    w.start()
    w._conn = _InterruptOnce(w._conn)
    with pytest.raises(KeyboardInterrupt):
        w.segment(WIN, [OBJ], None, "stub")
    assert w.state == "off"
    obj = {"id": 1, "zyx": [[7, 25, 25]], "labels": [1]}
    mask = w.segment(WIN, [obj], None, "stub")[0][1]
    assert mask[7, 25, 25] and not mask[5, 16, 16]


def test_shutdown_during_request_does_not_restart(make):
    import time

    w = make(command=STUB)
    w.start()
    outcome = []

    def run():
        try:
            w.segment(WIN, [OBJ], None, "stub-sleep")
            outcome.append("returned")
        except sb.SamWorkerError as exc:
            outcome.append(exc)

    t = threading.Thread(target=run)
    t.start()
    deadline = time.monotonic() + 10
    while w.state != "busy" and time.monotonic() < deadline:
        time.sleep(0.05)
    w.shutdown()
    t.join(60)
    assert not t.is_alive()
    assert len(outcome) == 1 and isinstance(outcome[0], sb.SamWorkerError)
    assert w.state == "off" and w._proc is None and w.restarts == 0
    # a later request may start a fresh worker
    assert w.segment(WIN, [OBJ], None, "stub")[0][1].any()
