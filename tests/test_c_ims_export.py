"""Notebook C's .ims export (src/deconv/io.py): every channel of the image,
the deconvolved one in its place; a second channel goes into the same file."""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import tifffile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from deconv import io as dio                                   # noqa: E402
from ims_writer import read_geometry, write_ims, _str_attr       # noqa: E402

NAMES = ["DAPI", "CD45", "MHCII"]


def _source(path, shape=(6, 40, 48), dtype=np.uint16):
    rng = np.random.default_rng(0)
    vol = rng.integers(0, 4000, size=(3, *shape)).astype(dtype)
    write_ims(path, vol, voxel_um=[2.0, 0.5, 0.5], channel_names=NAMES,
              channel_colors=[(0, 0, 1), (0, 1, 0), (1, 0, 0)])
    with h5py.File(path, "r+") as f:
        f["DataSetInfo/Channel 1"].attrs["LSMEmissionWavelength"] = _str_attr("520")
    return vol


def _channel(path, c, level=0):
    geo = read_geometry(path, level)
    z, y, x = geo.shape_zyx
    with h5py.File(path, "r") as f:
        return f[f"DataSet/ResolutionLevel {level}/TimePoint 0/Channel {c}/Data"][:z, :y, :x]


def test_names_and_paths(tmp_path):
    assert dio.ims_export_name("D:/x/stack.ims") == "stack_deconv"
    assert dio.ims_export_name("D:/x/stack.ims", " mine ") == "mine"
    paths = dio.ims_export_paths(tmp_path, "stack_deconv", "v2")
    assert {k: p.name for k, p in paths.items()} == {
        "image": "stack_deconv_v2.ims", "provenance": "stack_deconv_v2.json"}


def test_one_channel_in_its_place_the_rest_unchanged(tmp_path):
    src = tmp_path / "stack.ims"
    vol = _source(src)
    out = tmp_path / "res" / "stack_deconv.ims"
    out.parent.mkdir()
    result = vol[1].astype(np.float32) * 1.5 + 0.4
    result[0, 0, 0] = 70000.0                                   # above uint16
    assert "Every channel of stack.ims (3), CD45" in dio.ims_export_note(out, src, 1)

    info = dio.write_deconv_ims(out, src, 1, result, provenance={"n_iterations_run": 12,
                                                                 "psf_source": "Theoretical"})
    assert info["clipped"] == 1 and info["deconvolved"] == ["CD45"] and info["dtype"] == "uint16"
    geo = read_geometry(out)
    assert geo.channel_names == NAMES and geo.shape_zyx == (6, 40, 48)
    assert np.allclose(geo.voxel_um, [2.0, 0.5, 0.5])
    np.testing.assert_array_equal(_channel(out, 0), vol[0])
    np.testing.assert_array_equal(_channel(out, 2), vol[2])
    want = np.clip(np.rint(result), 0, 65535).astype(np.uint16)
    np.testing.assert_array_equal(_channel(out, 1), want)
    with h5py.File(out, "r") as f:
        ch1 = f["DataSetInfo/Channel 1"].attrs
        assert b"".join(ch1["LSMEmissionWavelength"]).decode() == "520"
        assert "12 iterations" in b"".join(ch1["Description"]).decode()
    side = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert side["source"] == "stack.ims" and list(side["channels"]) == ["1"]
    assert not list(out.parent.glob("*.part*"))


def test_a_second_channel_goes_into_the_same_file(tmp_path):
    src = tmp_path / "stack.ims"
    vol = _source(src)
    out = tmp_path / "stack_deconv.ims"
    first = vol[1].astype(np.float32) + 7
    dio.write_deconv_ims(out, src, 1, first, provenance={"n_iterations_run": 5})
    note = dio.ims_export_note(out, src, 2)
    assert "earlier export of this image: MHCII goes in -- CD45 deconvolved there stays" in note

    second = vol[2].astype(np.float32) + 3
    info = dio.write_deconv_ims(out, src, 2, second, provenance={"n_iterations_run": 9})
    assert info["base"] == out and info["deconvolved"] == ["CD45", "MHCII"]
    np.testing.assert_array_equal(_channel(out, 0), vol[0])
    np.testing.assert_array_equal(_channel(out, 1), first.astype(np.uint16))
    np.testing.assert_array_equal(_channel(out, 2), second.astype(np.uint16))
    side = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert side["channels"]["1"]["n_iterations_run"] == 5
    assert side["channels"]["2"]["n_iterations_run"] == 9
    with h5py.File(out, "r") as f:                 # metadata survives the second pass
        assert "LSMEmissionWavelength" in f["DataSetInfo/Channel 1"].attrs

    # redoing a channel replaces only that one
    again = vol[1].astype(np.float32) + 100
    dio.write_deconv_ims(out, src, 1, again)
    np.testing.assert_array_equal(_channel(out, 1), again.astype(np.uint16))
    np.testing.assert_array_equal(_channel(out, 2), second.astype(np.uint16))


def test_a_file_of_another_image_is_not_taken(tmp_path):
    src = tmp_path / "stack.ims"
    vol = _source(src)
    other = tmp_path / "other.ims"
    _source(other)
    out = tmp_path / "stack_deconv.ims"
    dio.write_deconv_ims(out, other, 0, vol[0].astype(np.float32) + 1)
    assert "not an export of this image" in dio.ims_export_note(out, src, 0)
    assert dio.ims_base(out, src).path == src
    dio.write_deconv_ims(out, src, 0, vol[0].astype(np.float32))
    assert json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))["source"] == "stack.ims"


def test_a_crop_cannot_go_in(tmp_path):
    src = tmp_path / "stack.ims"
    vol = _source(src)
    with pytest.raises(ValueError, match="crop"):
        dio.write_deconv_ims(tmp_path / "o.ims", src, 0, vol[0, :3].astype(np.float32))
    assert not (tmp_path / "o.ims").exists()


def test_float32_keeps_values(tmp_path):
    src = tmp_path / "stack.ims"
    vol = _source(src)
    out = tmp_path / "f.ims"
    result = vol[0].astype(np.float32) * 0.25
    info = dio.write_deconv_ims(out, src, 0, result, dtype=np.float32)
    assert info["dtype"] == "float32" and info["clipped"] == 0
    np.testing.assert_array_equal(_channel(out, 0), result)
    np.testing.assert_array_equal(_channel(out, 1), vol[1].astype(np.float32))


def test_a_lower_pyramid_level(tmp_path):
    src = tmp_path / "big.ims"
    vol = _source(src, shape=(4, 300, 264))
    lvl1 = _channel(src, 0, level=1)
    assert lvl1.shape == (4, 150, 132)
    out = tmp_path / "big_deconv.ims"
    dio.write_deconv_ims(out, src, 0, lvl1.astype(np.float32) + 2, level=1)
    geo = read_geometry(out)
    assert geo.shape_zyx == (4, 150, 132) and np.allclose(geo.voxel_um, [2.0, 1.0, 1.0])
    np.testing.assert_array_equal(_channel(out, 1), _channel(src, 1, level=1))
    np.testing.assert_array_equal(_channel(out, 0), lvl1 + 2)


def test_a_tiff_input(tmp_path):
    src = tmp_path / "stack.tif"
    rng = np.random.default_rng(1)
    vol = rng.integers(0, 255, size=(2, 5, 32, 40)).astype(np.uint8)
    tifffile.imwrite(src, vol)                                  # (C, Z, Y, X)
    out = tmp_path / "stack_deconv.ims"
    vs = dio.VoxelSize(1.5, 0.3, 0.3)
    result = vol[1].astype(np.float32) * 2
    info = dio.write_deconv_ims(out, src, 1, result, voxel_size=vs)
    assert info["dtype"] == "uint16"
    geo = read_geometry(out)
    assert geo.shape_zyx == (5, 32, 40) and np.allclose(geo.voxel_um, [1.5, 0.3, 0.3])
    np.testing.assert_array_equal(_channel(out, 0), vol[0].astype(np.uint16))
    np.testing.assert_array_equal(_channel(out, 1), result.astype(np.uint16))


def test_an_addition_to_the_name_writes_the_updated_copy(tmp_path):
    src = tmp_path / "stack.ims"
    vol = _source(src)
    out = tmp_path / "stack_deconv.ims"
    first = vol[1].astype(np.float32) + 7
    dio.write_deconv_ims(out, src, 1, first)
    copy = tmp_path / "stack_deconv_v2.ims"
    note = dio.ims_export_note(out, src, 0, out_path=copy)
    assert "DAPI goes into a copy of it, stack_deconv_v2.ims -- CD45" in note
    dio.write_deconv_ims(copy, src, 0, vol[0].astype(np.float32) + 1, earlier=out)
    np.testing.assert_array_equal(_channel(copy, 1), first.astype(np.uint16))
    np.testing.assert_array_equal(_channel(copy, 0), vol[0] + 1)
    np.testing.assert_array_equal(_channel(out, 0), vol[0])          # the earlier one stays
