"""Tests for src/kernel_wakeup.py: a Jupyter kernel running napari's Qt event
loop leaves the loop for a waiting request even when the socket notifier that
normally wakes it stays silent."""
import os
import sys
import time
from pathlib import Path
from queue import Empty

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pytest

import kernel_wakeup as kw


class _Stream:
    """Shell stream with *pending* requests; flush handles up to *limit*."""

    def __init__(self, pending: int) -> None:
        self.pending = pending
        self.flushes = 0

    def flush(self, limit: int = None) -> int:
        self.flushes += 1
        handled = min(self.pending, limit or self.pending)
        self.pending -= handled
        return handled


class _App:
    def __init__(self, in_event_loop: bool) -> None:
        self._in_event_loop = in_event_loop
        self.qt_event_loop = object()


def _kernel(pending: int = 1, in_event_loop: bool = True, entered: bool = True):
    """Kernel as ipykernel's Qt loop sees it; ``exits`` records the delays
    passed to the loop's ``_schedule_exit`` (set once the loop has run)."""
    exits = []

    def loop_qt(kernel):
        pass

    if entered:
        loop_qt._schedule_exit = exits.append
    kernel = type("Kernel", (), {})()
    kernel.app = _App(in_event_loop)
    kernel.eventloop = loop_qt
    kernel.shell_stream = _Stream(pending)
    return kernel, exits


# ----------------------------------------------------------------------------
# The check
# ----------------------------------------------------------------------------

def test_a_waiting_request_ends_the_qt_loop():
    kernel, exits = _kernel(pending=1)
    assert kw.wake_if_pending(kernel)
    assert exits == [0]
    assert kernel.shell_stream.pending == 0


def test_no_request_leaves_the_loop_running():
    kernel, exits = _kernel(pending=0)
    assert not kw.wake_if_pending(kernel)
    assert exits == []


def test_requests_are_left_alone_while_a_cell_runs():
    # Qt events processed during a cell must not take the kernel's requests
    kernel, exits = _kernel(pending=2, in_event_loop=False)
    assert not kw.wake_if_pending(kernel)
    assert kernel.shell_stream.flushes == 0
    assert exits == []


def test_nothing_happens_before_the_loop_has_run():
    kernel, exits = _kernel(pending=1, entered=False)
    assert not kw.wake_if_pending(kernel)
    assert kernel.shell_stream.flushes == 0


def test_an_idle_loop_is_released_for_queued_tasks():
    # ipykernel 7: a request already taken off the socket waits as an asyncio
    # task; only leaving the Qt loop lets it run
    kernel, exits = _kernel(pending=0)
    assert kw.release_loop(kernel)
    assert exits == [0]


def test_release_waits_for_the_loop_and_spares_running_cells():
    kernel, exits = _kernel(in_event_loop=False)
    assert not kw.release_loop(kernel)
    kernel, exits = _kernel(entered=False)
    assert not kw.release_loop(kernel)
    assert exits == []


def test_a_tick_wakes_or_releases_once():
    class _Timer:
        def stop(self):
            raise AssertionError("the check must keep running")

    kernel, exits = _kernel(pending=1)
    kw._tick(kernel, _Timer())
    assert exits == [0] and kernel.shell_stream.pending == 0
    kw._tick(kernel, _Timer())             # nothing waits: released anyway
    assert exits == [0, 0]


def test_install_outside_a_kernel_does_nothing():
    assert kw.install() is False


# ----------------------------------------------------------------------------
# A real kernel: the notifier is switched off as if it had missed a request
# ----------------------------------------------------------------------------

_MISS_THE_WAKEUP = """
from IPython.external.qt_for_kernel import QtCore
_kernel = get_ipython().kernel
QtCore.QTimer.singleShot(300, lambda: _kernel._qt_notifier.setEnabled(False))
"""


_GUARD = "import kernel_wakeup\nkernel_wakeup.install()\n"


def _answers_after_a_missed_wakeup(*setup: str) -> bool:
    """Start a kernel, run the *setup* cells (one starts the Qt loop), silence
    its notifier while it idles, then send a cell: True if the kernel runs it."""
    from jupyter_client import KernelManager

    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen",
           "PYTHONPATH": os.pathsep.join([str(_root / "src"),
                                          os.environ.get("PYTHONPATH", "")])}
    manager = KernelManager(kernel_name="python3")
    manager.start_kernel(env=env)
    client = manager.client()
    client.start_channels()
    try:
        client.wait_for_ready(timeout=60)
        for code in (*setup, _MISS_THE_WAKEUP):
            reply = client.execute_interactive(code, timeout=30)
            assert reply["content"]["status"] == "ok", reply["content"]
        time.sleep(1.0)                      # the notifier is off by now
        msg_id = client.execute("1 + 1")
        deadline = time.time() + 3.0
        while time.time() < deadline:
            try:
                reply = client.get_shell_msg(timeout=0.2)
            except Empty:
                continue
            if reply["parent_header"].get("msg_id") == msg_id:
                return reply["content"]["status"] == "ok"
        return False
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)


@pytest.mark.skipif(sys.platform == "darwin", reason="offscreen Qt kernel")
def test_the_guard_answers_a_kernel_whose_wakeup_was_missed():
    pytest.importorskip("jupyter_client")
    pytest.importorskip("PyQt5")
    assert not _answers_after_a_missed_wakeup("%gui qt"), \
        "the simulated miss no longer hangs the kernel: the test proves nothing"
    assert _answers_after_a_missed_wakeup("%gui qt\n" + _GUARD)
    # as in the notebooks: installed by init(), napari starts Qt in a later cell
    assert _answers_after_a_missed_wakeup(_GUARD, "%gui qt")
