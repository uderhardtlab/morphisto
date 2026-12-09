"""
tests/test_h5_chunks.py
Parallel chunk reads (src/h5_chunks.py): gzip (+ shuffle) chunks decoded on a
thread pool give exactly what h5py's own (single-threaded) read gives, for
any box -- unaligned, edge chunks, unwritten chunks -- and other filters fall
back to h5py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import numpy.testing as npt
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import h5_chunks  # noqa: E402

BOXES = [(slice(None),) * 3,
         (slice(3, 37), slice(5, 44), slice(0, 50)),     # unaligned, edge chunks
         (slice(16, 32), slice(0, 45), slice(0, 50)),    # one chunk row in Z
         (slice(69, 70), slice(44, 45), slice(49, 50))]  # the last voxel


@pytest.mark.parametrize("dtype,shuffle", [(np.uint16, True), (np.uint8, False),
                                           (np.float32, True), (np.uint16, False)])
def test_parallel_read_equals_h5py(tmp_path, dtype, shuffle):
    rng = np.random.default_rng(0)
    data = (rng.random((70, 45, 50)) * 200).astype(dtype)
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f.create_dataset("d", data=data, chunks=(16, 16, 16), compression="gzip",
                         compression_opts=3, shuffle=shuffle)
    with h5py.File(tmp_path / "a.h5", "r") as f:
        d = f["d"]
        assert h5_chunks.parallel_readable(d)
        for box in BOXES:
            npt.assert_array_equal(h5_chunks.read(d, box, n_threads=4), data[box])


def test_unwritten_chunks_read_as_fill_value(tmp_path):
    with h5py.File(tmp_path / "a.h5", "w") as f:
        d = f.create_dataset("d", shape=(40, 40, 40), dtype=np.uint16, chunks=(16, 16, 16),
                             compression="gzip", shuffle=True, fillvalue=7)
        d[0:16, 0:16, 0:16] = 3
    with h5py.File(tmp_path / "a.h5", "r") as f:
        got = h5_chunks.read(f["d"], (slice(0, 40), slice(0, 40), slice(0, 40)), n_threads=4)
        npt.assert_array_equal(got, f["d"][:])
        assert got[0, 0, 0] == 3 and got[39, 39, 39] == 7


def test_other_filters_fall_back_to_h5py(tmp_path):
    data = np.arange(30 * 20 * 20, dtype=np.uint16).reshape(30, 20, 20)
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f.create_dataset("lzf", data=data, chunks=(8, 8, 8), compression="lzf")
        f.create_dataset("plain", data=data)
    with h5py.File(tmp_path / "a.h5", "r") as f:
        for name in ("lzf", "plain"):
            assert not h5_chunks.parallel_readable(f[name])
            npt.assert_array_equal(h5_chunks.read(f[name], BOXES[1]), data[BOXES[1]])


def _gzip_file(path, data, **kw):
    with h5py.File(path, "w", **kw) as f:
        f.create_dataset("d", data=data, chunks=(16, 16, 16), compression="gzip",
                         compression_opts=3, shuffle=True)


def test_file_with_a_user_block(tmp_path):
    data = (np.random.default_rng(3).random((40, 33, 35)) * 900).astype(np.uint16)
    _gzip_file(tmp_path / "u.h5", data, userblock_size=1024)
    with h5py.File(tmp_path / "u.h5", "r") as f:
        npt.assert_array_equal(h5_chunks.read(f["d"], BOXES[1][:3], n_threads=4),
                               data[BOXES[1]])

