"""
tests/test_ims_writer_imaris.py
The Imaris extras every written .ims must carry so Imaris opens it without
scanning the data: per-(level, channel) histograms, a MIP thumbnail, the
time tables, a data-derived colour range, and a pyramid that continues to
256 XY.  Checked on all three writer entry points.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import numpy.testing as npt
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ims_writer as iw  # noqa: E402
from ims_writer import read_geometry, write_ims, write_ims_streamed, write_ims_timeseries  # noqa: E402

SHAPE = (6, 600, 600)          # wide enough for three pyramid levels (600/300/150)


def _volume(seed=0, dtype=np.uint16):
    rng = np.random.default_rng(seed)
    vol = rng.integers(100, 3000, size=(2,) + SHAPE).astype(dtype)
    vol[0, 3, 100:200, 100:200] = 60000          # a bright square in channel 0
    return vol


def _decode(v):
    return v.tobytes().decode(errors="replace").strip("\x00")


def _check_extras(path, vol, n_t=1):
    C, Z, Y, X = vol.shape
    with h5py.File(path, "r") as f:
        levels = sorted(f["DataSet"].keys(), key=lambda k: int(k.split()[-1]))
        assert len(levels) == 3, levels                  # 600 -> 300 -> 150
        for lvl in levels:
            for c in range(C):
                g = f[f"DataSet/{lvl}/TimePoint 0/Channel {c}"]
                d = g["Data"]
                n_vox = int(np.prod(d.shape))
                h256, h1024 = g["Histogram"][...], g["Histogram1024"][...]
                assert h256.dtype == np.uint64 and h256.shape == (256,)
                assert h1024.shape == (1024,)
                assert int(h256.sum()) == n_vox == int(h1024.sum())
                hi = float(_decode(g.attrs["HistogramMax"]))
                assert hi == float(d[...].max())
                assert _decode(g.attrs["HistogramMin"]) == _decode(g.attrs["HistogramMin1024"])
        # the bright square lands in the top bin of channel 0, level 0
        g0 = f["DataSet/ResolutionLevel 0/TimePoint 0/Channel 0"]
        assert g0["Histogram"][-1] == 100 * 100
        # colour range from the data, not the dtype bounds
        cr = [float(v) for v in _decode(f["DataSetInfo/Channel 1"].attrs["ColorRange"]).split()]
        assert 100 <= cr[0] < cr[1] <= 3000
        # thumbnail, times, info groups
        t = f["Thumbnail/Data"]
        assert t.shape == (256, 1024) and t.dtype == np.uint8
        rgba = t[...].reshape(256, 256, 4)
        assert rgba[..., 3].min() == 255 and rgba[..., :3].max() > 0
        assert f["DataSetTimes/Time"].shape == (n_t,)
        assert _decode(f["DataSetInfo/Imaris"].attrs["ThumbnailMode"]) == "thumbnailMIP"
        assert "ImarisDataSet" in f["DataSetInfo"]


def test_array_writer(tmp_path):
    vol = _volume()
    path = write_ims(tmp_path / "a.ims", vol, voxel_um=(4, 1, 1),
                     channel_names=["A", "B"])
    _check_extras(path, vol)
    assert read_geometry(path).channel_names == ["A", "B"]


def test_streamed_writer(tmp_path):
    vol = _volume(seed=1)
    C, Z, Y, X = vol.shape
    path = write_ims_streamed(
        tmp_path / "s.ims", (C, Z, Y, X), np.uint16,
        lambda c, z0, z1: vol[c, z0:z1], voxel_um=(4, 1, 1),
        channel_names=["A", "B"], slab_z=2)
    _check_extras(path, vol)
    # streamed and array writers agree on the histograms
    with h5py.File(path, "r") as fs, h5py.File(
            write_ims(tmp_path / "a.ims", vol, voxel_um=(4, 1, 1)), "r") as fa:
        for lvl in range(3):
            key = f"DataSet/ResolutionLevel {lvl}/TimePoint 0/Channel 0/Histogram1024"
            npt.assert_array_equal(fs[key][...], fa[key][...])


def test_timeseries_writer(tmp_path):
    vol = _volume(seed=2)
    path = write_ims_timeseries(tmp_path / "t.ims", [vol, vol], voxel_um=(4, 1, 1),
                                channel_names=["A", "B"])
    _check_extras(path, vol, n_t=2)
    with h5py.File(path, "r") as f:
        assert f["DataSetTimes/Time"].shape == (2,)
        assert f["DataSetTimes/Time"][1]["Birth"] == 1_000_000_000
        g = f["DataSet/ResolutionLevel 0/TimePoint 1/Channel 1"]
        assert int(g["Histogram"][...].sum()) == int(np.prod(SHAPE))


def test_time_tables_follow_the_timestamps_as_imaris_writes_them(tmp_path):
    # Imaris itself: one TimeBegin row (the first stamp), every frame's Birth
    # and Death in ns from it, IDTimeBegin 0.  Imaris reads these, not the
    # TimeInfo strings, and rewrites the file from them.
    vol = _volume(seed=4)[:, :2, :64, :64]
    stamps = ["2026-11-12 11:32:44.000", "2026-11-12 11:32:44.250",
              "2026-11-12 11:32:44.500"]
    path = write_ims_timeseries(tmp_path / "t.ims", [vol] * 3, voxel_um=(4, 1, 1),
                                time_points=stamps, build_pyramid=False)
    with h5py.File(path, "r") as f:
        times = f["DataSetTimes/Time"][...]
        begin = f["DataSetTimes/TimeBegin"][...]
    assert len(begin) == 1
    assert begin[0]["ID"] == 0
    assert begin[0]["ObjectTimeBegin"] == b"2026-11-12 11:32:44.000000000"
    assert list(times["ID"]) == [0, 1, 2]
    assert list(times["Birth"]) == [0, 250_000_000, 500_000_000]
    assert list(times["Death"]) == [250_000_000, 500_000_000, 750_000_000]
    assert list(times["IDTimeBegin"]) == [0, 0, 0]


def test_stamps_without_time_steps_get_one_second_frames(tmp_path):
    vol = _volume(seed=5)[:, :2, :64, :64]
    stamps = ["2026-11-12 11:32:44.000"] * 3          # no time recorded
    path = write_ims_timeseries(tmp_path / "t.ims", [vol] * 3, voxel_um=(4, 1, 1),
                                time_points=stamps, build_pyramid=False)
    with h5py.File(path, "r") as f:
        times = f["DataSetTimes/Time"][...]
    assert list(times["Birth"]) == [0, 1_000_000_000, 2_000_000_000]
    assert list(times["Death"]) == [1_000_000_000, 2_000_000_000, 3_000_000_000]


def test_uint8_and_float(tmp_path):
    v8 = (np.random.default_rng(3).random((2, 4, 300, 300)) * 255).astype(np.uint8)
    p8 = write_ims(tmp_path / "u8.ims", v8, voxel_um=(1, 1, 1))
    with h5py.File(p8, "r") as f:
        g = f["DataSet/ResolutionLevel 0/TimePoint 0/Channel 0"]
        assert int(g["Histogram"][...].sum()) == 4 * 300 * 300
        assert float(_decode(g.attrs["HistogramMax"])) == float(v8[0].max())
        # as Imaris writes them: no 1024-bin histogram for 8-bit (Imaris
        # crashes loading a uint8 file that has one), streamed path included
        assert "Histogram1024" not in g and "HistogramMax1024" not in g.attrs
    ps = write_ims_streamed(tmp_path / "u8s.ims", v8.shape, np.uint8,
                            lambda c, z0, z1: v8[c, z0:z1], voxel_um=(1, 1, 1))
    with h5py.File(ps, "r") as f:
        for lvl in f["DataSet"]:
            assert "Histogram1024" not in f[f"DataSet/{lvl}/TimePoint 0/Channel 0"]
    vf = np.random.default_rng(4).random((1, 4, 300, 300)).astype(np.float32)
    pf = write_ims(tmp_path / "f.ims", vf, voxel_um=(1, 1, 1))
    with h5py.File(pf, "r") as f:
        g = f["DataSet/ResolutionLevel 0/TimePoint 0/Channel 0"]
        assert int(g["Histogram1024"][...].sum()) == 4 * 300 * 300
        assert 0.9 < float(_decode(g.attrs["HistogramMax"])) <= 1.0


def test_pyramid_depth_matches_imaris():
    # a 900 x 2048 x 2048 stack: Imaris writes four levels (down to 256 XY)
    assert len(iw._pyramid_levels((900, 2048, 2048))) == 3
    assert len(iw._pyramid_levels((6, 600, 600))) == 2
    assert iw._pyramid_levels((6, 200, 200)) == []
    # a sliver axis is kept, never halved to zero
    assert all(not red_x for _, _, red_x in iw._pyramid_levels((64, 2048, 1)))
    # no level cap: a 12709 x 9845 light-sheet volume goes on to <= 256 XY, as
    # Imaris does (a cap of six levels left 397 x 307 and the file would not open)
    plan = iw._pyramid_levels((5281, 12709, 9845))
    y, x = 12709, 9845
    for _, ry, rx in plan:
        y, x = (y + 1) // 2 if ry else y, (x + 1) // 2 if rx else x
    assert len(plan) == 6 and max(y, x) <= 256


def test_histogram_rebin_edges():
    vals = np.array([0] * 5 + [1000] * 7, np.uint16)
    h = iw.ValueHistogram(np.uint16).add(vals).imaris_levels()
    assert h["hi"] == 1000.0
    assert h["hist256"][0] == 5 and h["hist256"][-1] == 7
    assert h["hist1024"].sum() == 12
    # constant image: everything in one bin, a non-degenerate colour range
    h = iw.ValueHistogram(np.uint16).add(np.full(10, 42, np.uint16)).imaris_levels()
    assert h["hist256"][-1] == 10 and h["color_range"][1] > h["color_range"][0]


def _float_stack(seed=5):
    """Deconvolution-like float32: ~0 background, signal in the thousands,
    an all-zero first slab (the bin span must grow) and a few negatives."""
    rng = np.random.default_rng(seed)
    vol = rng.gamma(2.0, 300.0, size=(1, 8, 300, 300)).astype(np.float32)
    vol[0, :2] = 0.0
    vol[0, 5, :10, :10] = -4.0
    vol[0, 6, 50:60, 50:60] = 40000.0
    return vol


@pytest.mark.parametrize("streamed", [False, True])
def test_float_display_range_from_data(tmp_path, streamed):
    # Regression: float32 histograms were binned over [0, 1], so data in the
    # thousands got ColorRange "1 2" and opened fully saturated in Imaris.
    vol = _float_stack()
    if streamed:
        path = write_ims_streamed(tmp_path / "f.ims", vol.shape, np.float32,
                                  lambda c, z0, z1: vol[c, z0:z1],
                                  voxel_um=(1, 1, 1), slab_z=2)
    else:
        path = write_ims(tmp_path / "f.ims", vol, voxel_um=(1, 1, 1))
    with h5py.File(path, "r") as f:
        g = f["DataSet/ResolutionLevel 0/TimePoint 0/Channel 0"]
        assert float(_decode(g.attrs["HistogramMin"])) == float(vol.min())
        assert float(_decode(g.attrs["HistogramMax"])) == float(vol.max())
        assert int(g["Histogram1024"][...].sum()) == vol.size
        assert g["Histogram1024"][-1] == 100                # the 40000 square
        lo, hi = (float(v) for v in
                  _decode(f["DataSetInfo/Channel 0"].attrs["ColorRange"]).split())
    p_lo, p_hi = np.percentile(vol, [0.1, 99.9])
    assert abs(lo - p_lo) <= 0.002 * vol.max()
    assert abs(hi - p_hi) <= 0.002 * vol.max()


def test_value_histogram_quantiles_and_growth():
    vol = _float_stack()[0]
    h = iw.ValueHistogram(np.float32)
    for z in range(vol.shape[0]):                          # zeros first
        h.add(vol[z])
    assert h.value_range() == (float(vol.min()), float(vol.max()))
    assert h.total == vol.size
    for q in (0.01, 0.5, 0.99, 0.9999):
        assert abs(h.quantile(q) - np.quantile(vol, q)) <= 2 * h.width
    assert h.quantile(1.0) == float(vol.max())
    # non-finite values are skipped, not counted into the edge bins
    h.add(np.array([np.nan, np.inf, 7.0], np.float32))
    assert h.total == vol.size + 1 and h.value_range()[1] == float(vol.max())


def test_complete_pyramid_adds_the_missing_coarse_levels(tmp_path, monkeypatch):
    vol = (np.random.default_rng(5).random((1, 40, 1100, 900)) * 250).astype(np.uint8)
    full = write_ims(tmp_path / "full.ims", vol, voxel_um=(2, 1, 1))
    real = iw._pyramid_levels
    monkeypatch.setattr(iw, "_pyramid_levels", lambda s, **k: real(s, max_levels=2))
    short = write_ims(tmp_path / "short.ims", vol, voxel_um=(2, 1, 1))   # written capped
    monkeypatch.setattr(iw, "_pyramid_levels", real)
    with h5py.File(short, "r") as f:
        assert len(f["DataSet"]) == 2
    assert iw.complete_pyramid(short) == 2                      # two levels added
    with h5py.File(full, "r") as a, h5py.File(short, "r") as b:
        assert sorted(a["DataSet"]) == sorted(b["DataSet"])
        for lvl in a["DataSet"]:
            ga, gb = (x[f"DataSet/{lvl}/TimePoint 0/Channel 0"] for x in (a, b))
            np.testing.assert_array_equal(ga["Data"][...], gb["Data"][...])
            np.testing.assert_array_equal(ga["Histogram"][...], gb["Histogram"][...])
            assert dict(ga.attrs) .keys() == dict(gb.attrs).keys()
    assert iw.complete_pyramid(short) == 0                      # complete: nothing to do
