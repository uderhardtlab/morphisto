"""
tests/test_ims_writer_blocks.py
The block writer (src/ims_writer.py, write_ims_blocks): level-0 blocks are
compressed, pooled to level 1 and counted elsewhere (make_block_result), then
written with a pyramid cascade in bounded memory.  Read back, the file equals
write_ims of the same volume at every level, whatever the block order.
"""

from __future__ import annotations

import random
import re
import sys
import tracemalloc
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ims_writer as iw  # noqa: E402
from ims_writer import (  # noqa: E402
    BlockResult,
    block_grid,
    check_block_shape,
    make_block_result,
    write_ims,
    write_ims_blocks,
)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------


def synthetic_uint16(shape_czyx, seed=0):
    """Noise on a gradient plus a bright bead, zero outside the ellipsoid
    inscribed in the box (so the corner chunks are empty)."""
    C, Z, Y, X = shape_czyx
    rz = ((np.arange(Z, dtype=np.float32) + 0.5) / Z - 0.5) ** 2
    ry = ((np.arange(Y, dtype=np.float32) + 0.5) / Y - 0.5) ** 2
    rx = ((np.arange(X, dtype=np.float32) + 0.5) / X - 0.5) ** 2
    inside = (rz[:, None, None] + ry[None, :, None] + rx[None, None, :]) <= 0.25
    rng = np.random.default_rng(seed)
    vol = rng.integers(0, 3000, size=shape_czyx, dtype=np.uint16)
    vol += (7 * np.arange(X)[None, :] + 3 * np.arange(Y)[:, None]).astype(np.uint16)
    vol[:, Z // 2, Y // 2 - 3 : Y // 2 + 3, X // 2 - 3 : X // 2 + 3] = 60000
    vol *= inside
    return vol


def results_of(vol, block, order_seed=None, chunk_shape=iw.CHUNK_SHAPE):
    """Block results of *vol* as a worker would make them; all-zero blocks as
    BlockResult.empty.  *order_seed* shuffles the order."""
    shape = vol.shape[1:]
    grid = block_grid(shape, block)
    if order_seed is not None:
        random.Random(order_seed).shuffle(grid)
    for lo, hi in grid:
        core = vol[:, lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
        if core.any():
            yield make_block_result(core, lo, shape, chunk_shape=chunk_shape)
        else:
            yield BlockResult.empty(lo, hi, vol.shape[0])


def levels_and_channels(path):
    with h5py.File(path, "r") as f:
        n_levels = len(f["DataSet"])
        n_ch = len(f["DataSet/ResolutionLevel 0/TimePoint 0"])
    return [(lvl, c) for lvl in range(n_levels) for c in range(n_ch)]


def _group(f, level, c):
    return f[f"DataSet/ResolutionLevel {level}/TimePoint 0/Channel {c}"]


def read(path, level, c):
    with h5py.File(path, "r") as f:
        return _group(f, level, c)["Data"][...]


def hist(path, level, c):
    """Both Imaris histograms of one (level, channel), concatenated."""
    with h5py.File(path, "r") as f:
        g = _group(f, level, c)
        parts = [g["Histogram"][...]]
        if "Histogram1024" in g:
            parts.append(g["Histogram1024"][...])
        return np.concatenate(parts)


def _decoded(attrs):
    return {k: iw._decode_attr(v) for k, v in attrs.items()}


def level_attrs(path, level, c):
    with h5py.File(path, "r") as f:
        return _decoded(_group(f, level, c).attrs)


def attrs(path):
    """Every DataSetInfo attribute (ColorRange included), decoded."""
    with h5py.File(path, "r") as f:
        info = f["DataSetInfo"]
        return {name: _decoded(info[name].attrs) for name in info}


def thumb(path):
    with h5py.File(path, "r") as f:
        return f["Thumbnail/Data"][...]


def assert_same_file(out, ref):
    assert levels_and_channels(out) == levels_and_channels(ref)
    for level, c in levels_and_channels(ref):
        assert np.array_equal(read(out, level, c), read(ref, level, c)), (level, c)
        assert np.array_equal(hist(out, level, c), hist(ref, level, c)), (level, c)
        assert level_attrs(out, level, c) == level_attrs(ref, level, c), (level, c)
    assert attrs(out) == attrs(ref)
    assert np.array_equal(thumb(out), thumb(ref))


# ----------------------------------------------------------------------------
# tests
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape, dtype",
    [
        # odd z, z pooled twice (37 -> 18: an odd last plane dropped)
        ((2, 75, 530, 600), np.uint16),
        # z pooled once, then not (z < 32)
        ((1, 40, 1030, 300), np.uint16),
        # uint8; 1-wide last blocks on every axis (the last row pools to no plane)
        ((1, 33, 1025, 513), np.uint8),
        # no pyramid (XY <= 256): the thumbnail MIP is read back from level 0
        ((1, 20, 200, 250), np.uint16),
    ],
)
def test_blocks_equal_write_ims_every_level(tmp_path, shape, dtype):
    vol = synthetic_uint16(shape)
    if dtype == np.uint8:
        vol = np.minimum(vol // 64, 255).astype(np.uint8)
    ref = write_ims(tmp_path / "ref.ims", vol, voxel_um=(1, 1, 1), shuffle=True)
    out = write_ims_blocks(
        tmp_path / "blk.ims",
        vol.shape,
        vol.dtype,
        results_of(vol, block=(32, 256, 256)),
        voxel_um=(1, 1, 1),
        block_shape=(32, 256, 256),
    )
    assert_same_file(out, ref)


def test_results_in_any_order(tmp_path):
    vol = synthetic_uint16((2, 40, 530, 600), seed=1)
    ref = write_ims(tmp_path / "ref.ims", vol, voxel_um=(2, 1, 1), shuffle=True)
    calls = []
    out = write_ims_blocks(
        tmp_path / "blk.ims",
        vol.shape,
        vol.dtype,
        results_of(vol, block=(16, 256, 256), order_seed=3),
        voxel_um=(2, 1, 1),
        block_shape=(16, 256, 256),
        progress=lambda done, total: calls.append((done, total)),
    )
    assert_same_file(out, ref)
    assert calls == [(i, 27) for i in range(1, 28)]  # one call per block


def test_odd_chunk_height(tmp_path):
    # level 1 (35 planes) writes 15 planes at a time; its z pairs for level 2
    # must carry across the writes
    vol = synthetic_uint16((1, 70, 520, 300), seed=2)
    ref = write_ims(tmp_path / "ref.ims", vol, voxel_um=(1, 1, 1), shuffle=True)
    chunk, block = (15, 128, 128), (30, 256, 256)
    out = write_ims_blocks(
        tmp_path / "blk.ims",
        vol.shape,
        vol.dtype,
        results_of(vol, block, chunk_shape=chunk),
        voxel_um=(1, 1, 1),
        block_shape=block,
        chunk_shape=chunk,
    )
    assert_same_file(out, ref)


def test_empty_chunks_not_written(tmp_path):
    vol = np.zeros((1, 64, 512, 512), np.uint8)
    vol[0, 3, 10, 300] = 7
    out = write_ims_blocks(
        tmp_path / "e.ims",
        vol.shape,
        vol.dtype,
        results_of(vol, block=(32, 256, 256)),
        voxel_um=(1, 1, 1),
        block_shape=(32, 256, 256),
    )
    with h5py.File(out, "r") as f:
        ds = f["DataSet/ResolutionLevel 0/TimePoint 0/Channel 0/Data"]
        assert ds.id.get_num_chunks() == 1
        assert np.array_equal(ds[...], vol[0])
        # the cascade skips empty chunks too: level 1 holds the one pooled voxel
        ds1 = f["DataSet/ResolutionLevel 1/TimePoint 0/Channel 0/Data"]
        assert ds1.id.get_num_chunks() == 1
        assert int(np.count_nonzero(ds1[...])) == 1


def test_refuses_float32_and_bad_blocks(tmp_path):
    vol = synthetic_uint16((1, 32, 300, 300))
    with pytest.raises(ValueError, match="uint8 or uint16"):
        write_ims_blocks(
            tmp_path / "f.ims", vol.shape, np.float32, [], voxel_um=(1, 1, 1)
        )
    with pytest.raises(ValueError, match="uint8 or uint16"):
        make_block_result(vol.astype(np.float32), (0, 0, 0), vol.shape[1:])
    with pytest.raises(ValueError, match="not a multiple"):
        write_ims_blocks(
            tmp_path / "b.ims",
            vol.shape,
            vol.dtype,
            [],
            voxel_um=(1, 1, 1),
            block_shape=(24, 256, 256),
        )
    results = list(results_of(vol, block=(16, 256, 256)))
    missing = results.pop(2)
    with pytest.raises(ValueError, match=re.escape(str(missing.lo))):
        write_ims_blocks(
            tmp_path / "m.ims",
            vol.shape,
            vol.dtype,
            results,
            voxel_um=(1, 1, 1),
            block_shape=(16, 256, 256),
        )


def test_block_grid_and_shape_rules():
    grid = block_grid((40, 300, 520), (16, 256, 256))
    assert grid[:4] == [
        ((0, 0, 0), (16, 256, 256)),
        ((0, 0, 256), (16, 256, 512)),
        ((0, 0, 512), (16, 256, 520)),
        ((0, 256, 0), (16, 300, 256)),
    ]
    assert grid[-1] == ((32, 256, 512), (40, 300, 520))
    assert len(grid) == 3 * 2 * 3
    check_block_shape((128, 256, 256))
    check_block_shape((32, 64, 64), chunk_shape=(16, 64, 64))
    with pytest.raises(ValueError, match="multiple"):
        check_block_shape((24, 256, 256))  # z not a multiple of 16
    with pytest.raises(ValueError, match="multiple"):
        check_block_shape((16, 128, 256))  # y not a multiple of 256
    with pytest.raises(ValueError, match="even"):
        check_block_shape((9, 256, 256), chunk_shape=(3, 256, 256))


def test_level_buffers_bounded(tmp_path):
    # (1, 1024, 2048, 1024) uint8 generated block by block, mostly zero: level 1
    # alone would be 268 MB; one level-1 block row is 32 MB
    shape, block = (1024, 2048, 1024), (128, 256, 256)

    def lazy_results():
        for lo, hi in block_grid(shape, block):
            if lo[1:] == (512, 256):  # one textured block per row
                core = np.zeros((1,) + tuple(b - a for a, b in zip(lo, hi)), np.uint8)
                core[0, ::7, ::5, ::3] = 200
                yield make_block_result(core, lo, shape)
            else:
                yield BlockResult.empty(lo, hi, 1)

    # one-off allocations (numba compile, scipy import) outside the trace
    iw.ValueHistogram(np.uint8).add(np.zeros(8, np.uint8))
    import scipy.ndimage  # noqa: F401

    tracemalloc.start()
    try:
        out = write_ims_blocks(
            tmp_path / "big.ims",
            (1,) + shape,
            np.uint8,
            lazy_results(),
            voxel_um=(1, 1, 1),
            block_shape=block,
        )
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 150 * 2**20, peak / 2**20
    with h5py.File(out, "r") as f:
        level3 = f["DataSet/ResolutionLevel 3/TimePoint 0/Channel 0/Data"]
        assert level3.shape == (128, 256, 128)
        h0 = f["DataSet/ResolutionLevel 0/TimePoint 0/Channel 0/Histogram"][...]
        assert int(h0.sum()) == int(np.prod(shape))  # empty blocks counted as 0
