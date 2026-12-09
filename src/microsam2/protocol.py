"""
Message protocol between the repair widget and the SAM2 worker process.

Both environments import this module: the widget side (env ``danuser``,
Python 3.9, numpy 1) and the worker side (env ``micro-sam2``, Python 3.12,
numpy 2). It therefore imports only the standard library and numpy.

Messages are dicts of the exact built-in types dict, list, tuple, str, int,
float, bool, bytes and None. Arrays cross the process boundary as ``.npy``
bytes (``pack_array`` / ``unpack_array``). numpy scalars and arrays are
refused by ``check_plain`` because numpy 1 cannot unpickle numpy 2 objects.
"""

from __future__ import annotations

import io
import socket
import time
import traceback
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client, Connection, Listener
from typing import Callable, Optional

import numpy as np

HOST = "127.0.0.1"

_PLAIN_SCALARS = (str, int, float, bool, bytes, type(None))


def pack_array(array: np.ndarray) -> bytes:
    """Serialise an array as ``.npy`` bytes (no pickle).

    Parameters
    ----------
    array : np.ndarray
        Array of any non-object dtype.

    Returns
    -------
    bytes
        The ``.npy`` file content.

    Raises
    ------
    ValueError
        If the array has object dtype.
    """
    array = np.asarray(array)
    if array.dtype.hasobject:
        raise ValueError("object arrays cannot be sent")
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def unpack_array(data: bytes) -> np.ndarray:
    """Inverse of `pack_array`.

    Parameters
    ----------
    data : bytes
        ``.npy`` bytes.

    Returns
    -------
    np.ndarray
        The array.
    """
    return np.load(io.BytesIO(data), allow_pickle=False)


def check_plain(message: object, path: str = "message") -> None:
    """Raise if ``message`` holds anything but exact built-in plain types.

    Dict keys are checked as well as values. Exact types are required, so
    ``np.float64`` (a float subclass) is rejected.

    Parameters
    ----------
    message : object
        The message or part of one.
    path : str
        Name of ``message`` in the error text.

    Raises
    ------
    TypeError
        Naming the path and the type, e.g.
        ``"message['objects'][0]['id'] is numpy.int64"``.
    """
    kind = type(message)
    if kind in _PLAIN_SCALARS:
        return
    if kind is dict:
        for key, value in message.items():
            check_plain(key, "key of %s" % path)
            check_plain(value, "%s[%r]" % (path, key))
        return
    if kind in (list, tuple):
        for index, value in enumerate(message):
            check_plain(value, "%s[%d]" % (path, index))
        return
    raise TypeError("%s is %s.%s" % (path, kind.__module__, kind.__qualname__))


def free_port() -> int:
    """Return a TCP port on `HOST` that is currently free."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((HOST, 0))
        return int(sock.getsockname()[1])


def serve(
    port: int,
    authkey: bytes,
    handle: Callable[[dict], dict],
    log: Optional[Callable[[str], None]] = None,
) -> None:
    """Serve requests on ``(HOST, port)``, one client at a time.

    ``{"op": "shutdown"}`` is answered with ``{"ok": True}`` and ends the
    loop. Other requests are answered with ``handle(request)``; an exception
    becomes ``{"ok": False, "error": "<ExcType>: <msg>"}`` and its traceback
    goes to ``log``. Replies are checked with `check_plain`. A client that
    fails authentication is logged and the next one is accepted. The end of
    a client connection also returns.

    Parameters
    ----------
    port : int
        TCP port to listen on.
    authkey : bytes
        Shared secret.
    handle : Callable[[dict], dict]
        Request handler returning a plain reply dict.
    log : Callable[[str], None], optional
        Receives log lines.
    """

    def say(text: str) -> None:
        if log is not None:
            log(text)

    with Listener((HOST, port), authkey=authkey) as listener:
        while True:
            try:
                conn = listener.accept()
            except (AuthenticationError, EOFError, ConnectionError) as exc:
                say("client rejected: %s: %s" % (type(exc).__name__, exc))
                continue
            with conn:
                while True:
                    try:
                        request = conn.recv()
                    except (EOFError, ConnectionError):
                        return
                    if isinstance(request, dict) and request.get("op") == "shutdown":
                        conn.send({"ok": True})
                        return
                    try:
                        reply = handle(request)
                        check_plain(reply, "reply")
                    except Exception as exc:
                        say(traceback.format_exc())
                        reply = {
                            "ok": False,
                            "error": "%s: %s" % (type(exc).__name__, exc),
                        }
                    try:
                        conn.send(reply)
                    except (BrokenPipeError, ConnectionError):
                        return


def connect(port: int, authkey: bytes, timeout: float) -> Connection:
    """Connect to a worker, retrying every 0.2 s while it starts up.

    Parameters
    ----------
    port : int
        Worker port.
    authkey : bytes
        Shared secret.
    timeout : float
        Seconds to keep retrying.

    Returns
    -------
    multiprocessing.connection.Connection
        The open connection.

    Raises
    ------
    TimeoutError
        If no connection was made within ``timeout`` seconds.
    multiprocessing.AuthenticationError
        If the worker rejects ``authkey``; this is not retried.
    """
    deadline = time.monotonic() + timeout
    while True:
        try:
            return Client((HOST, port), authkey=authkey)
        except AuthenticationError:
            raise
        except OSError as exc:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "no worker on port %d after %.1f s (%s)" % (port, timeout, exc)
                ) from exc
            time.sleep(0.2)
