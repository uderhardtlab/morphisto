"""Keep a Jupyter kernel responsive while napari's Qt event loop runs.

With a Qt GUI (napari) the IPython kernel spends the time between cells
inside Qt's event loop and leaves it when a socket notifier reports a request
on the shell channel.  Two ways a request gets stranded there, and cells
hang on an idle kernel until some other message arrives:

- the notification is edge-triggered and can be missed (seen on Windows,
  ipykernel 6.30): the request sits unread on the socket;
- ipykernel 7 reads the request off the socket and queues it as an asyncio
  task, then re-enters the blocking Qt loop before that task runs: the
  socket is empty, nothing will wake the loop.

A Qt timer, a few times a second while the kernel idles in the loop, hands
a request waiting on the shell channel to the kernel and leaves the loop --
and leaves it anyway when none waits, so that asyncio runs what it has
queued (ipykernel re-enters the loop 1 ms later; the GUI stays live).

Usage::

    import kernel_wakeup
    kernel_wakeup.install()  # done by morphisto_init.init()
"""

from __future__ import annotations

import logging
from functools import partial
from typing import Any

logger = logging.getLogger(__name__)

POLL_MS = 100


def wake_if_pending(kernel: Any) -> bool:
    """Leave the kernel's Qt event loop if a request waits on its shell channel.

    Does what ipykernel's notifier callback does: hands one waiting request
    to the kernel and ends the loop, so the kernel runs it.  Requests are
    left alone while a cell runs (Qt events processed by the cell).

    Parameters
    ----------
    kernel : ipykernel.kernelbase.Kernel
        The running kernel.

    Returns
    -------
    bool
        True if a request was waiting and the loop was told to end.
    """
    schedule_exit = getattr(kernel.eventloop, "_schedule_exit", None)
    if schedule_exit is None or not getattr(kernel.app, "_in_event_loop", False):
        return False
    if not _shell_stream(kernel).flush(limit=1):
        return False
    schedule_exit(0)
    return True


def release_loop(kernel: Any) -> bool:
    """Leave the kernel's Qt event loop so that asyncio runs what it queued.

    ipykernel re-enters the loop right after.  Nothing happens while a cell
    runs or before the loop has first run.

    Returns
    -------
    bool
        True if the loop was told to end.
    """
    schedule_exit = getattr(kernel.eventloop, "_schedule_exit", None)
    if schedule_exit is None or not getattr(kernel.app, "_in_event_loop", False):
        return False
    schedule_exit(0)
    return True


def _shell_stream(kernel: Any) -> Any:
    """The stream that feeds the kernel's main shell, the one its Qt notifier
    watches: with kernel subshells (ipykernel 7) a socket pair of the subshell
    manager, else the shell channel itself."""
    if getattr(kernel, "_supports_kernel_subshells", False):
        from ipykernel.eventloops import get_shell_stream

        return get_shell_stream(kernel)
    return kernel.shell_stream


def install(poll_ms: int = POLL_MS) -> bool:
    """Start the check in this Jupyter kernel.

    It starts as soon as a Qt application exists; otherwise (napari opens
    one later) after the first cell that creates one.

    Parameters
    ----------
    poll_ms : int
        Interval of the check in milliseconds.

    Returns
    -------
    bool
        False outside a Jupyter kernel, else True.
    """
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    kernel = getattr(shell, "kernel", None)
    if kernel is None:
        return False
    if _start(kernel, poll_ms) or hasattr(kernel, "_morphisto_wakeup_hook"):
        return True

    def start_once_qt_runs(result: Any = None) -> None:
        if _start(kernel, poll_ms):
            shell.events.unregister("post_run_cell", start_once_qt_runs)
            del kernel._morphisto_wakeup_hook

    kernel._morphisto_wakeup_hook = start_once_qt_runs
    shell.events.register("post_run_cell", start_once_qt_runs)
    return True


def _start(kernel: Any, poll_ms: int) -> bool:
    """Start the timer once a Qt application exists; True if running."""
    if getattr(kernel, "_morphisto_wakeup", None) is not None:
        return True
    app = getattr(kernel, "app", None)
    if not hasattr(app, "qt_event_loop"):
        # the kernel's loop has not run yet; a Qt application made in this
        # cell (e.g. right after %gui qt) is enough: its timers fire as soon
        # as the loop runs, which closes the gap at the very next cell
        app = _qt_application()
        if app is None:
            return False
    from IPython.external.qt_for_kernel import QtCore  # the kernel's binding

    timer = QtCore.QTimer(app)
    timer.timeout.connect(partial(_tick, kernel, timer))
    timer.start(poll_ms)
    kernel._morphisto_wakeup = timer
    return True


def _qt_application() -> Any:
    """The Qt application of the kernel's binding, if one exists (no import
    of Qt when none was imported)."""
    import sys

    if not any(name in sys.modules for name in ("PyQt5", "PyQt6", "PySide2", "PySide6")):
        return None
    try:
        from IPython.external.qt_for_kernel import QtCore
    except Exception:  # noqa: BLE001 - no usable binding
        return None
    return QtCore.QCoreApplication.instance()


def _tick(kernel: Any, timer: Any) -> None:
    """Timer slot: an exception must not reach Qt, so it stops the check."""
    try:
        if not wake_if_pending(kernel):
            release_loop(kernel)
    except Exception:  # noqa: BLE001
        timer.stop()
        logger.exception("Kernel wake-up check failed and was stopped")
