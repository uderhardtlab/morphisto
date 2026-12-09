"""Message protocol between the repair widget (danuser) and the SAM2 worker."""

import sys
import threading
import multiprocessing
from pathlib import Path

import numpy as np
import pytest

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from microsam2 import protocol as p  # noqa: E402

KEY = b"test-key-123"


def _handle(request):
    if request["op"] == "fail":
        raise ValueError("boom")
    return {"ok": True, "echo": request["x"]}


def _start_server(port, log=None):
    thread = threading.Thread(
        target=p.serve, args=(port, KEY, _handle, log), daemon=True
    )
    thread.start()
    return thread


@pytest.mark.parametrize("dtype", [bool, np.uint16, np.uint32, np.float32])
def test_array_round_trip(dtype):
    a = (np.arange(60) % 7).astype(dtype).reshape(3, 4, 5)
    b = p.unpack_array(p.pack_array(a))
    assert b.dtype == a.dtype and np.array_equal(a, b)


def test_pack_refuses_object_arrays():
    with pytest.raises(ValueError):
        p.pack_array(np.array([None], dtype=object))


def test_check_plain_accepts_plain():
    p.check_plain(
        {
            "op": "x",
            "n": 1,
            "f": 1.5,
            "b": b"x",
            "l": [1, [2.0, (3, None)]],
            "t": True,
            "d": {3: "x"},
        }
    )


@pytest.mark.parametrize(
    "bad", [np.int64(1), np.float64(1.0), np.bool_(True), np.zeros(2)]
)
def test_check_plain_rejects_numpy(bad):
    with pytest.raises(TypeError, match=r"message\['objects'\]\[0\]\['id'\]"):
        p.check_plain({"objects": [{"id": bad}]})


def test_check_plain_rejects_numpy_key():
    with pytest.raises(TypeError, match="key"):
        p.check_plain({np.int64(1): "x"})


def test_serve_and_connect():
    port = p.free_port()
    logs = []
    thread = _start_server(port, logs.append)
    conn = p.connect(port, KEY, timeout=5)
    conn.send({"op": "echo", "x": 3})
    assert conn.recv() == {"ok": True, "echo": 3}
    conn.send({"op": "fail"})
    reply = conn.recv()
    assert reply["ok"] is False and reply["error"].startswith("ValueError: boom")
    assert any("Traceback" in m for m in logs)
    conn.send({"op": "shutdown"})
    assert conn.recv() == {"ok": True}
    thread.join(5)
    assert not thread.is_alive()


def test_non_plain_reply_becomes_error():
    port = p.free_port()

    def handle(request):
        return {"ok": True, "n": np.int64(1)}

    thread = threading.Thread(target=p.serve, args=(port, KEY, handle), daemon=True)
    thread.start()
    conn = p.connect(port, KEY, timeout=5)
    conn.send({"op": "x"})
    reply = conn.recv()
    assert reply["ok"] is False and "TypeError" in reply["error"]
    conn.send({"op": "shutdown"})
    conn.recv()
    thread.join(5)
    assert not thread.is_alive()


def test_serve_returns_when_client_disconnects():
    port = p.free_port()
    thread = _start_server(port)
    conn = p.connect(port, KEY, timeout=5)
    conn.close()
    thread.join(5)
    assert not thread.is_alive()


def test_wrong_authkey_then_right_one():
    port = p.free_port()
    thread = _start_server(port)
    with pytest.raises(multiprocessing.AuthenticationError):
        p.connect(port, b"wrong-key", timeout=5)
    conn = p.connect(port, KEY, timeout=5)
    conn.send({"op": "echo", "x": 7})
    assert conn.recv() == {"ok": True, "echo": 7}
    conn.send({"op": "shutdown"})
    assert conn.recv() == {"ok": True}
    thread.join(5)
    assert not thread.is_alive()


def test_connect_times_out():
    with pytest.raises(TimeoutError):
        p.connect(p.free_port(), KEY, timeout=0.5)
