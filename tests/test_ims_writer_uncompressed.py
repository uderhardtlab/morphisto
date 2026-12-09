"""
tests/test_ims_writer_uncompressed.py
write_ims_blocks / make_block_result with compression_opts=None: no filter at
any level, shuffle forced off, chunks written raw; the data equal write_ims at
every level.  The default stays gzip 2 + shuffle.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ims_writer as iw  # noqa: E402
from ims_writer import make_block_result, write_ims, write_ims_blocks  # noqa: E402
from test_ims_writer_blocks import (  # noqa: E402
    assert_same_file,
    block_grid,
    synthetic_uint16,
)

SHAPE = (2, 40, 300, 280)
BLOCK = (32, 256, 256)


def _results(vol, **kw):
    shape = vol.shape[1:]
    for lo, hi in block_grid(shape, BLOCK):
        core = vol[:, lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
        yield make_block_result(core, lo, shape, **kw)


def _datasets(path):
    out = []
    with h5py.File(path, "r") as f:
        for lvl in range(len(f["DataSet"])):
            for c in range(len(f[f"DataSet/ResolutionLevel {lvl}/TimePoint 0"])):
                d = f[f"DataSet/ResolutionLevel {lvl}/TimePoint 0/Channel {c}/Data"]
                out.append((d.compression, d.compression_opts, d.shuffle))
    return out


def _roundtrip(tmp_path, vol, **kw):
    ref = write_ims(tmp_path / "ref.ims", vol, voxel_um=(1, 1, 1), shuffle=True)
    out = write_ims_blocks(
        tmp_path / "blk.ims",
        vol.shape,
        vol.dtype,
        _results(vol, **kw),
        voxel_um=(1, 1, 1),
        block_shape=BLOCK,
        **kw,
    )
    assert_same_file(out, ref)
    return out


def test_blocks_uncompressed_roundtrip(tmp_path):
    vol = synthetic_uint16(SHAPE)
    # shuffle=True is passed on purpose: it must be forced off
    out = _roundtrip(tmp_path, vol, compression_opts=None, shuffle=True)
    dsets = _datasets(out)
    assert len(dsets) > 2
    assert all(d == (None, None, False) for d in dsets)


def test_uncompressed_uint8(tmp_path):
    vol = np.minimum(synthetic_uint16(SHAPE) // 64, 255).astype(np.uint8)
    out = _roundtrip(tmp_path, vol, compression_opts=None)
    assert all(d == (None, None, False) for d in _datasets(out))


def test_default_still_gzip(tmp_path):
    vol = synthetic_uint16(SHAPE)
    out = _roundtrip(tmp_path, vol)
    assert all(d == ("gzip", 2, True) for d in _datasets(out))


def test_uncompressed_chunks_are_raw():
    chunk = np.arange(16 * 256 * 256, dtype=np.uint16).reshape(16, 256, 256)
    assert iw._compress_chunk(chunk, None, True) == chunk.tobytes()


def test_bad_compression_opts_refused(tmp_path):
    core = synthetic_uint16((1, 20, 200, 250))
    for bad in (10, -1, "gzip", 2.5):
        with pytest.raises(ValueError):
            make_block_result(core, (0, 0, 0), core.shape[1:], compression_opts=bad)
