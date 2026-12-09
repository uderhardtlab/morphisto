"""
src/cuda_env.py
Make CuPy usable in a conda environment started without ``conda activate``.

CuPy compiles its kernels with NVRTC.  ``nvrtc64_120_0.dll`` is found, but
NVRTC loads its companion ``nvrtc-builtins64_<ver>.dll`` lazily, on the first
compile, through the classic Windows search -- ``PATH`` -- and both live in
``<env>\\bin``, which only ``conda activate`` puts on ``PATH``.  Notebook
kernels launched by an IDE are not activated, so every kernel compile failed
with ``failed to open nvrtc-builtins64_121.dll``.  ``CUDA_PATH`` is removed as
well: a system toolkit of another version would otherwise win.

Call :func:`prepare_cuda_dlls` (idempotent) before the first CuPy kernel, or
use :func:`import_cupy`, which also verifies that a kernel compiles.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_state = {'prepared': False, 'cupy': None, 'checked': False}


def prepare_cuda_dlls() -> None:
    """Put the environment's DLL folders on ``PATH`` and the DLL search path."""
    if _state['prepared']:
        return
    os.environ.pop('CUDA_PATH', None)
    prefix = Path(sys.executable).parent
    for d in (prefix / 'bin', prefix / 'Library' / 'bin'):
        if not d.is_dir():
            continue
        path = os.environ.get('PATH', '')
        if str(d).lower() not in path.lower().split(os.pathsep):
            os.environ['PATH'] = str(d) + os.pathsep + path
        if hasattr(os, 'add_dll_directory'):
            try:
                os.add_dll_directory(str(d))
            except OSError:
                pass
    _state['prepared'] = True


def import_cupy() -> Optional[object]:
    """CuPy, ready to compile kernels -- or ``None`` when unavailable.

    The result is cached; a failed check is logged once.
    """
    if _state['checked']:
        return _state['cupy']
    _state['checked'] = True
    prepare_cuda_dlls()
    try:
        import cupy
        (cupy.arange(4, dtype=cupy.float32) * 2).get()       # compiles a kernel
        _state['cupy'] = cupy
    except Exception as exc:                                  # no GPU, no CUDA, ...
        logger.warning('CuPy not usable: %s', str(exc).splitlines()[0] if str(exc) else exc)
    return _state['cupy']
