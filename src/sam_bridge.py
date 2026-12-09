"""
Client of the SAM2 worker process (runs in the danuser kernel).

``SamWorker`` starts ``python -m microsam2.worker`` from the micro-sam2
environment and talks to it over a local authenticated socket (see
``microsam2.protocol``). It never imports ``micro_sam`` or ``torch``. Every
wait has a timeout and every failure ends in `SamWorkerError`, so the kernel
cannot hang when the worker dies.
"""

from __future__ import annotations

import atexit
import json
import os
import secrets
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from microsam2 import protocol  # noqa: E402

CONSOLE_LOG_NAME = "morphisto_sam2_worker_console.log"
_CONNECTION_ERRORS = (EOFError, OSError)


class SamWorkerError(RuntimeError):
    """The SAM2 worker did not start, timed out, crashed or replied an error."""


def find_python(defaults_file: Path = SRC / "sam2_defaults.json") -> Path:
    """Locate the python executable of the micro-sam2 environment.

    Parameters
    ----------
    defaults_file : Path
        JSON file; its key ``python`` wins when present.

    Returns
    -------
    Path
        The sibling env of the running env if it lives in an ``envs`` folder,
        else the default miniconda location.
    """
    try:
        data = json.loads(Path(defaults_file).read_text())
        if isinstance(data, dict) and data.get("python"):
            return Path(data["python"])
    except (OSError, ValueError):
        pass
    prefix = Path(sys.prefix)
    if prefix.parent.name == "envs":
        return prefix.parent / "micro-sam2" / "python.exe"
    return Path.home() / "miniconda3" / "envs" / "micro-sam2" / "python.exe"


def env_path_dirs(env_root: Path) -> List[Path]:
    """Directories a conda env needs on PATH for its DLLs and tools.

    Parameters
    ----------
    env_root : Path
        Root folder of the environment.

    Returns
    -------
    list of Path
        Root, Library/mingw-w64/bin, Library/usr/bin, Library/bin, Scripts, bin.
    """
    env_root = Path(env_root)
    return [
        env_root,
        env_root / "Library" / "mingw-w64" / "bin",
        env_root / "Library" / "usr" / "bin",
        env_root / "Library" / "bin",
        env_root / "Scripts",
        env_root / "bin",
    ]


class SamWorker:
    """Client of one SAM2 worker process.

    Parameters
    ----------
    command : list of str, optional
        Command that starts the worker; ``--port`` and ``--authkey-file`` are
        appended. Default: ``[python, "-m", "microsam2.worker"]``.
    python : Path, optional
        Python of the micro-sam2 env for the default command; `find_python`
        if None.
    ping_timeout : float
        Seconds to wait for the worker to answer a ping after the start.
    request_timeout : float
        Seconds to wait for the reply to one request.
    log_path : Path, optional
        File for the stdout/stderr of the worker; default
        ``<tempdir>/morphisto_sam2_worker_console.log``.
    """

    def __init__(
        self,
        command: Optional[List[str]] = None,
        python: Optional[Path] = None,
        ping_timeout: float = 60.0,
        request_timeout: float = 120.0,
        log_path: Optional[Path] = None,
    ) -> None:
        self._python: Optional[Path] = None
        if command is None:
            self._python = Path(python) if python is not None else find_python()
            command = [str(self._python), "-m", "microsam2.worker"]
        self._command = [str(part) for part in command]
        self.ping_timeout = float(ping_timeout)
        self.request_timeout = float(request_timeout)
        self.log_path = (
            Path(log_path)
            if log_path is not None
            else Path(tempfile.gettempdir()) / CONSOLE_LOG_NAME
        )
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._conn = None
        self._state = "off"
        self._restarts = 0
        self._generation = 0

    @property
    def state(self) -> str:
        """One of ``"off"``, ``"starting"``, ``"ready"``, ``"busy"``, ``"error"``."""
        return self._state

    @property
    def restarts(self) -> int:
        """Number of restarts after a crash since construction."""
        return self._restarts

    def available(self) -> Tuple[bool, str]:
        """Check that the worker command can be started.

        Returns
        -------
        tuple of (bool, str)
            Availability and, if not available, the reason.
        """
        exe = Path(self._command[0])
        if exe.exists():
            return True, ""
        return False, "SAM2 python not found: %s" % exe

    def _child_env(self) -> Dict[str, str]:
        env = dict(os.environ)
        path = env.get("PATH", "")
        if self._python is not None:
            dirs = [str(d) for d in env_path_dirs(self._python.parent)]
            path = os.pathsep.join(dirs + ([path] if path else []))
        env["PATH"] = path
        env["PYTHONPATH"] = str(SRC)
        return env

    def _kill(self) -> None:
        """Close the connection and kill the process (no state change)."""
        conn, proc = self._conn, self._proc
        self._conn = None
        self._proc = None
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass

    def _start_locked(self) -> None:
        self._state = "starting"
        key = secrets.token_bytes(32)
        port = protocol.free_port()
        fd, key_path = tempfile.mkstemp(prefix="morphisto_sam2_", suffix=".key")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(key)
            cmd = self._command + ["--port", str(port), "--authkey-file", key_path]
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                with open(self.log_path, "ab") as log:
                    self._proc = subprocess.Popen(
                        cmd,
                        cwd=str(SRC),
                        env=self._child_env(),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                        creationflags=flags,
                    )
            except OSError as exc:
                raise SamWorkerError(
                    "SAM2 worker did not start: %s (log: %s)" % (exc, self.log_path)
                ) from exc
            self._connect_and_ping(port, key)
        except BaseException:
            self._kill()
            self._state = "off"
            raise
        finally:
            try:
                os.remove(key_path)
            except OSError:
                pass
        self._state = "ready"

    def _connect_and_ping(self, port: int, key: bytes) -> None:
        proc = self._proc
        deadline = time.monotonic() + self.ping_timeout
        reason = "no answer within %g s" % self.ping_timeout
        conn = None
        while True:
            if proc.poll() is not None:
                reason = "process exited with code %s" % proc.returncode
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                conn = protocol.connect(port, key, min(0.5, remaining))
                break
            except TimeoutError:
                continue
            except Exception as exc:
                reason = "%s: %s" % (type(exc).__name__, exc)
                break
        if conn is not None:
            try:
                conn.send({"op": "ping"})
                if conn.poll(max(1.0, deadline - time.monotonic())):
                    reply = conn.recv()
                    if isinstance(reply, dict) and reply.get("ok"):
                        self._conn = conn
                        return
                    reason = "bad ping reply: %r" % (reply,)
                else:
                    reason = "no ping reply within %g s" % self.ping_timeout
            except _CONNECTION_ERRORS as exc:
                reason = "connection lost: %s" % (exc,)
            try:
                conn.close()
            except OSError:
                pass
        self._kill()
        raise SamWorkerError(
            "SAM2 worker did not start: %s (log: %s)" % (reason, self.log_path)
        )

    def start(self) -> None:
        """Start the worker if it is not running.

        Raises
        ------
        SamWorkerError
            If the worker did not answer a ping in time.
        """
        with self._lock:
            if self._conn is None:
                self._start_locked()

    def _exchange(self, message: dict) -> dict:
        if self._conn is None:
            self._start_locked()
        conn = self._conn
        self._state = "busy"
        conn.send(message)
        if not conn.poll(self.request_timeout):
            self._kill()
            self._state = "off"
            raise SamWorkerError(
                "SAM2 worker timed out after %g s" % self.request_timeout
            )
        return conn.recv()

    def request(self, message: dict) -> dict:
        """Send one request and return the reply.

        A lost connection restarts the worker once and resends. A second
        failure sets the state to ``"error"``; the next request starts a
        fresh worker.

        Parameters
        ----------
        message : dict
            Request of plain built-in types and ``.npy`` bytes.

        Returns
        -------
        dict
            The reply, with ``ok`` True.

        Raises
        ------
        TypeError
            If ``message`` holds anything but exact built-in types.
        SamWorkerError
            On start failure, timeout, crash or an ``ok: False`` reply.
        """
        protocol.check_plain(message)
        with self._lock:
            generation = self._generation
            for attempt in (0, 1):
                try:
                    reply = self._exchange(message)
                    break
                except SamWorkerError:
                    raise
                except _CONNECTION_ERRORS as exc:
                    self._kill()
                    if self._generation != generation:
                        self._state = "off"
                        raise SamWorkerError("SAM2 worker was shut down") from exc
                    if attempt == 0:
                        self._restarts += 1
                        continue
                    self._state = "error"
                    raise SamWorkerError(
                        "SAM2 worker crashed twice (%s: %s); see %s"
                        % (type(exc).__name__, exc, self.log_path)
                    ) from exc
                except BaseException:
                    # e.g. KeyboardInterrupt mid-exchange: the pending reply
                    # would desynchronise every later request
                    self._kill()
                    self._state = "off"
                    raise
            self._state = "ready"
        if not (isinstance(reply, dict) and reply.get("ok")):
            error = reply.get("error") if isinstance(reply, dict) else reply
            raise SamWorkerError(str(error))
        return reply

    def load_model(self, model: str) -> float:
        """Load a model in the worker.

        Parameters
        ----------
        model : str
            Model name.

        Returns
        -------
        float
            Seconds the load took.
        """
        reply = self.request({"op": "load_model", "model": str(model)})
        return float(reply["seconds"])

    def segment(
        self,
        window: np.ndarray,
        objects: List[dict],
        norm_bounds: Optional[Tuple[float, float]],
        model: str,
        mask_prompts: Optional[List[dict]] = None,
        early_stop_patience: int = 2,
    ) -> Tuple[Dict[int, np.ndarray], bool, float]:
        """Segment objects in a window.

        Parameters
        ----------
        window : np.ndarray
            ZYX image window.
        objects : list of dict
            ``{"id", "zyx", "labels"}`` with ``zyx`` a list of ``[z, y, x]``
            in window voxels and ``labels`` 1 (positive) or 0 (negative).
        norm_bounds : tuple of float, optional
            Intensity bounds for normalisation, or None.
        model : str
            Model name.
        mask_prompts : list of dict, optional
            ``{"id", "z", "mask"}`` with ``mask`` a 2D bool array.
        early_stop_patience : int
            Slices without mask before propagation stops.

        Returns
        -------
        masks : dict of int to np.ndarray
            Boolean window-shaped mask per object id.
        encoded : bool
            Whether the worker computed a new embedding.
        seconds : float
            Time spent in the worker.
        """
        plain_objects = [
            {
                "id": int(item["id"]),
                "zyx": [[int(v) for v in point] for point in item["zyx"]],
                "labels": [int(v) for v in item["labels"]],
            }
            for item in objects
        ]
        plain_masks = [
            {
                "id": int(item["id"]),
                "z": int(item["z"]),
                "mask": protocol.pack_array(np.asarray(item["mask"], dtype=bool)),
            }
            for item in (mask_prompts or [])
        ]
        bounds = (
            None
            if norm_bounds is None
            else [float(norm_bounds[0]), float(norm_bounds[1])]
        )
        reply = self.request(
            {
                "op": "segment",
                "model": str(model),
                "window": protocol.pack_array(window),
                "norm_bounds": bounds,
                "objects": plain_objects,
                "mask_prompts": plain_masks,
                "early_stop_patience": int(early_stop_patience),
            }
        )
        masks = {
            int(key): protocol.unpack_array(data).astype(bool)
            for key, data in reply["masks"].items()
        }
        return masks, bool(reply["encoded"]), float(reply["seconds"])

    def shutdown(self) -> None:
        """Stop the worker. Safe to call twice and when it never started."""
        self._generation += 1  # tells an in-flight request not to restart
        got = self._lock.acquire(timeout=5)
        try:
            conn, proc = self._conn, self._proc
            if conn is not None:
                try:
                    conn.send({"op": "shutdown"})
                    conn.poll(2)
                except _CONNECTION_ERRORS:
                    pass
            if proc is not None:
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
            self._kill()
            self._state = "off"
        finally:
            if got:
                self._lock.release()


_shared: Optional[SamWorker] = None
_shared_lock = threading.Lock()


def shared_worker() -> SamWorker:
    """Return the one `SamWorker` of this kernel, created on first use."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = SamWorker()
            atexit.register(_shared.shutdown)
        return _shared
