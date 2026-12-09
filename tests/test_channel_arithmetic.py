"""
tests/test_channel_arithmetic.py
Channel arithmetic of the image restoration notebooks (D_image_restoration):
channels computed from two others (restoration_pipeline.DerivedChannel) are
channels of the file -- read, previewed, restored, written and batched like
the file's own -- and the panel (restoration_widgets.ArithmeticPanel) commits
them only after a preview of exactly what it commits.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import restoration_backend as rb  # noqa: E402
import restoration_ops as ro  # noqa: E402
import restoration_pipeline as rp  # noqa: E402
from ims_writer import write_ims  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu():
    rb.set_device("cpu")
    yield
    rb.set_device("auto")


@pytest.fixture
def ims(tmp_path):
    rng = np.random.default_rng(3)
    a = rng.integers(100, 3000, (24, 40, 48)).astype(np.uint16)
    b = rng.integers(0, 2000, (24, 40, 48)).astype(np.uint16)
    b[0, 0, :5] = 0                                       # divisor zeros
    path = tmp_path / "src.ims"
    write_ims(path, np.stack([a, b]), voxel_um=(2.0, 1.0, 1.0),
              channel_names=["CD44", "Iba1"])
    return path, a.astype(np.float32), b.astype(np.float32)


def test_every_operation(ims):
    _, a, b = ims
    D = rp.DerivedChannel
    cases = [
        (D("s", 0, "subtract", 1, 1.0, 0.4), a - 0.4 * b),
        (D("a", 0, "add", 1), a + b),
        (D("m", 0, "multiply", 1, 0.5, 2.0), (0.5 * a) * (2 * b)),
        (D("x", 0, "max", 1), np.maximum(a, b)),
        (D("n", 0, "min", 1), np.minimum(a, b)),
        (D("e", 0, "mean", 1), (a + b) / 2),
        (D("k", 0, "scale", 1, 3.0), 3 * a),              # B ignored
    ]
    for d, expected in cases:
        got = rp.combine(a, b, d, n_workers=4)
        assert got.dtype == np.float32 and not got.flags.writeable
        npt.assert_allclose(got, expected, rtol=1e-6, err_msg=d.op)
    ratio = rp.combine(a, b, D("r", 0, "divide", 1, 1000.0))
    assert ratio[0, 0, 0] == 0                            # 0 where B is 0
    npt.assert_allclose(ratio[b != 0], (1000 * a / np.where(b == 0, 1, b))[b != 0], rtol=1e-6)
    assert D("k", 0, "scale", 1).b is None
    assert D("s", 0, "subtract", 1, 1.0, 0.4).describe(["CD44", "Iba1"]) == "CD44 - 0.4 x Iba1"
    assert D("x", 0, "max", 1).describe(["CD44", "Iba1"]) == "max(CD44, Iba1)"
    with pytest.raises(ValueError):
        D("bad", 0, "subtract")                           # needs B
    with pytest.raises(ValueError):
        D("bad", 0, "power", 1)


def test_computed_channels_are_channels_of_the_file(ims):
    path, a, b = ims
    src = rp.ImsSource(path)
    c = src.add_derived(rp.DerivedChannel("clean", 0, "subtract", 1, 1.0, 0.5))
    assert c == 2 and src.n_channels == 3 and src.n_base == 2
    assert src.channel_names == ["CD44", "Iba1", "clean"]
    chained = src.add_derived(rp.DerivedChannel("x2", 2, "scale", None, 2.0))
    full = ((0, 24), (0, 40), (0, 48))
    npt.assert_allclose(src.read(0, c, *full), a - 0.5 * b, rtol=1e-6)
    npt.assert_allclose(src.read(0, chained, (3, 9), (5, 30), (2, 40)),
                        2 * (a - 0.5 * b)[3:9, 5:30, 2:40], rtol=1e-6)
    npt.assert_allclose(src.read_level(0, chained), 2 * (a - 0.5 * b), rtol=1e-6)
    assert src.read_level(0, chained) is src.read_level(0, chained)        # cached
    for bad in (rp.DerivedChannel("CD44", 0, "add", 1),           # name taken
                rp.DerivedChannel("  ", 0, "add", 1),             # no name
                rp.DerivedChannel("y", 0, "add", 9)):             # no channel 9
        with pytest.raises(ValueError):
            src.add_derived(bad)
    with pytest.raises(ValueError):
        src.remove_derived(c)                             # x2 uses it
    src.remove_derived(chained)
    assert src.channel_names == ["CD44", "Iba1", "clean"]
    src.set_derived([{"name": "sum", "a": 0, "op": "add", "b": 1}])
    npt.assert_allclose(src.read_level(0, 2), a + b, rtol=1e-6)            # cache renewed
    assert len(src.channel_colors) in (0, 3)


def test_recipes_carry_computed_channels_and_batch_makes_them(ims, tmp_path):
    path, a, b = ims
    d = rp.DerivedChannel("clean", 0, "subtract", 1, 1.0, 0.5).to_dict()
    recipe = rp.Recipe({2: [ro.Step("gamma", {"gamma": 1.0})]}, channels=[2], derived=[d])
    back = rp.Recipe.load(recipe.save(tmp_path / "r.json"))
    assert back.derived == [d] and back.for_channel(2).derived == [d]
    res = rp.batch([path], back, tmp_path / "out", refit=True, log=lambda *_: None)
    out = rp.ImsSource(res[0]["output"])
    assert out.channel_names == ["clean"]
    got = out.read(0, 0, (0, 24), (0, 40), (0, 48)).astype(np.float32)
    expected = rp.cast(a - 0.5 * b, np.dtype(np.uint16)).astype(np.float32)
    assert np.abs(got - expected).max() <= 1                # below 0 written as 0


def test_the_panel_commits_only_what_it_previewed(ims, tmp_path, monkeypatch, capsys):
    rw = pytest.importorskip("restoration_widgets")
    import workspace
    monkeypatch.setattr(workspace, "setup_notebook", lambda *a, **k: None)
    monkeypatch.setattr(workspace, "notebook_output_dir", lambda: tmp_path)
    path, a, b = ims
    s = rw.RestorationSession()
    for name in ("viewer_", "crop_viewer_"):                # no napari window in tests
        monkeypatch.setattr(s, name, lambda: None)
    shown, looks = {}, {}

    def add(v, name, data, *args, **kw):
        shown[name] = (data, kw.get("limits"))
        looks[name] = (kw.get("colormap"), kw.get("visible", True))

    monkeypatch.setattr(s, "_add", add)
    load, arith = rw.LoadPanel(s), rw.ArithmeticPanel(s)
    recipe_panel, run = rw.RecipePanel(s), rw.RunPanel(s)
    load.w_path.value = str(path)
    load._load()
    assert [v for _, v in arith.w_a.options] == [0, 1] and arith.w_b.value == 1
    assert "crop 40 x 48 px x 24 planes" in arith.crop_info.value   # the whole small volume
    arith.w_op.value, arith.w_wb.value = "subtract", 0.5
    assert "CD44 - 0.5 x Iba1" in arith.formula.value
    assert arith.btn_commit.disabled                        # nothing previewed yet
    arith.preview()
    assert "values" in arith.stats.value and "below 0 become 0" in arith.stats.value
    # shown as the file holds it: negatives are 0, and 0 is the dark end
    data, limits = shown[f"{rw.ARITH_LAYER}= new channel"]
    npt.assert_allclose(data, np.clip(a - 0.5 * b, 0, 65535), rtol=1e-6)
    assert data.min() == 0 and limits[0] == 0
    # shown by default: the new channel cyan, B magenta; A hidden
    assert looks[f"{rw.ARITH_LAYER}= new channel"] == ("cyan", True)
    assert looks[f"{rw.ARITH_LAYER}B Iba1"] == ("magenta", True)
    assert looks[f"{rw.ARITH_LAYER}A CD44"][1] is False
    arith.w_wb.value = 0.6                                  # changed after the preview
    assert arith.btn_commit.disabled
    arith.w_wb.value = 0.5
    assert not arith.btn_commit.disabled
    capsys.readouterr()
    arith.commit()
    assert "name" in capsys.readouterr().out and s.source.n_channels == 2   # no name yet
    arith.w_name.value = "CD44 clean"
    arith.commit()
    assert s.source.channel_names == ["CD44", "Iba1", "CD44 clean"]
    assert s.recipe.derived == [s.source.derived[0].to_dict()]
    assert [v for _, v in load.w_channel.options] == [0, 1, 2]
    assert "(computed)" in load.w_channel.options[2][0]
    assert len(run.table.dd) == 3 and len(arith.listing.children) == 2
    # a recipe of its own: choose it in LOAD DATA, add a step, write it with the originals
    load.w_channel.value = 2
    assert s.channel == 2
    recipe_panel.w_op.value = "gamma"
    recipe_panel._add()
    run.table.dd[0].value = "original"
    run._run()
    out_path = tmp_path / "src_restored.ims"
    out = rp.ImsSource(out_path)
    assert out.channel_names == ["CD44", "CD44 clean"]
    sidecar = rp.Recipe.load(out_path.with_suffix(".recipe.json"))
    assert sidecar.derived == s.recipe.derived
    # the next file: the saved recipe brings the computed channel back
    load._load()
    assert s.source.n_channels == 2
    s.set_recipe(sidecar)
    assert s.source.channel_names[-1] == "CD44 clean" and len(load.w_channel.options) == 3
    # removing it: the recipe's channel goes back to 0
    load.w_channel.value = 2
    arith.remove(2)
    assert s.source.n_channels == 2 and s.channel == 0 and s.recipe.derived == []
    assert arith.listing.children == ()


def test_set_crop_shows_channel_a_to_place_the_crop(ims, tmp_path, monkeypatch):
    rw = pytest.importorskip("restoration_widgets")
    import types

    import workspace
    monkeypatch.setattr(workspace, "setup_notebook", lambda *a, **k: None)
    monkeypatch.setattr(workspace, "notebook_output_dir", lambda: tmp_path)
    path, _, _ = ims
    s = rw.RestorationSession()
    load, arith = rw.LoadPanel(s), rw.ArithmeticPanel(s)
    load.w_path.value = str(path)
    load._load()
    shown = []
    monkeypatch.setattr(s, "show_overview", lambda channel=None, crop=None, on_move=None:
                        shown.append((channel, crop, on_move)))    # napari stands in
    arith.w_a.value = 1
    arith.set_crop()
    channel, crop, on_move = shown[0]
    assert channel == 1 and on_move == arith._show_crop     # channel A; info follows the point
    assert crop is arith.crop and crop.layer == rw.ARITH_CROP_LAYER != rw.CROP_LAYER
    # its own crop size, apart from the recipe preview's
    arith.w_xy.value, arith.w_z.value = 32, 8
    assert (arith.crop.xy, arith.crop.z) == (32, 8) and (s.crop_xy, s.crop_z) != (32, 8)
    assert "crop 32 x 32 px x 8 planes" in arith.crop_info.value
    (z0, z1), (y0, y1), (x0, x1) = s.crop_ranges(arith.crop)
    assert (z1 - z0, y1 - y0, x1 - x0) == (8, 32, 32)
    arith.w_where.value = "level"
    assert arith.btn_crop.disabled and arith.w_xy.disabled and arith.crop_info.value == ""


def test_panels_made_after_the_load_know_the_file(ims, tmp_path, monkeypatch):
    # the recipe cell run after Load: no "load a file first"; the channel and
    # the recipe preview's settings shown where the recipe part starts
    rw = pytest.importorskip("restoration_widgets")
    import workspace
    monkeypatch.setattr(workspace, "setup_notebook", lambda *a, **k: None)
    monkeypatch.setattr(workspace, "notebook_output_dir", lambda: tmp_path)
    path, _, _ = ims
    s = rw.RestorationSession(rw.C_IMAGE)
    load = rw.LoadPanel(s, channel_here=False)
    load.w_path.value = str(path)
    load._load()
    arith = rw.ArithmeticPanel(s)                          # made after the load
    assert arith.w_b.value == 1 and "crop" in arith.crop_info.value
    recipe_panel = rw.RecipePanel(s)
    assert "load a file first" not in recipe_panel.channel_info.value
    assert "Channel 0: CD44" in recipe_panel.channel_info.value
    assert "Channel menu above" in recipe_panel.channel_info.value     # not "LOAD DATA"
    assert "LOAD DATA" not in recipe_panel.channel_info.value
    box = load.channel_box()
    assert load.w_channel in box.children[0].children and load.w_mode in box.children
