"""gating: FlowJo-like populations on notebook I's table -- gates on two
(or one) columns in linear, log or arcsinh scale, nested populations,
quadrants, combinations, tissue regions and picked nuclei, saved as JSON."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import class_colors as cc  # noqa: E402
import gating as g  # noqa: E402

ROWS = [  # a, b, y, x, z
    (1.0, 1.0, 0.0, 0.0, 0.0), (2.0, 1.0, 1.0, 1.0, 2.0), (3.0, 5.0, 2.0, 2.0, 4.0),
    (4.0, 5.0, 3.0, 3.0, 6.0), (10.0, 100.0, 4.0, 4.0, 8.0), (np.nan, 1.0, 5.0, 5.0, 10.0),
    (-1.0, 2.0, 6.0, 6.0, 12.0), (0.0, 3.0, 7.0, 7.0, 14.0), (5.0, 30.0, 8.0, 8.0, 16.0)]


def _frame():
    return pd.DataFrame(ROWS, columns=["a", "b", "nuc_y_um", "nuc_x_um", "nuc_z_um"],
                        index=pd.Index(range(11, 11 + len(ROWS)), name="label_id"))


def _in(mask):
    return [i for i, inside in enumerate(mask) if inside]


A, B = g.Axis("a"), g.Axis("b")


def test_polygon_rectangle_ellipse_range_membership():
    frame = _frame()
    polygon = g.PolygonGate(A, B, [(-0.5, 0.5), (3.5, 0.5), (3.5, 6.0), (-0.5, 6.0)])
    assert _in(polygon.inside(frame)) == [0, 1, 2, 7]          # NaN row 5 out
    rect = g.rectangle(A, B, (-0.5, 0.5), (3.5, 6.0))
    assert rect.kind == "rectangle" and _in(rect.inside(frame)) == [0, 1, 2, 7]
    ellipse = g.EllipseGate(A, B, centre=(2.0, 1.0), radii=(1.5, 0.5), angle=0.0)
    assert _in(ellipse.inside(frame)) == [0, 1]
    assert _in(g.RangeGate(A, 2.0, 4.0).inside(frame)) == [1, 2, 3]


def test_log_and_arcsinh_scales():
    frame = _frame()
    triangle = [(0.0, 1.0), (10.0, 1.0), (0.0, 100.0)]
    on_log = g.PolygonGate(A, g.Axis("b", "log", floor=0.1), triangle)
    on_linear = g.PolygonGate(A, B, triangle)
    assert on_linear.inside(frame)[8] and not on_log.inside(frame)[8]   # (5, 30)
    log_a = g.Axis("a", "log", floor=0.1)
    np.testing.assert_allclose(g.transform(np.array([-1.0, 0.0, 1.0, np.nan]), log_a),
                               [-1.0, -1.0, 0.0, np.nan])
    made = g.axis_for("a", frame["a"].to_numpy(), "log")
    assert made.floor == pytest.approx(0.1) and made.scale == "log"
    assert g.axis_for("a", np.array([-1.0, 0.0, np.nan]), "log").floor == 1.0
    asinh = g.Axis("a", "arcsinh", cofactor=5.0)
    assert g.transform(np.array([5.0]), asinh)[0] == pytest.approx(np.arcsinh(1.0))
    nonzero = np.abs(frame["a"].dropna().to_numpy())
    assert g.axis_for("a", frame["a"].to_numpy(), "arcsinh").cofactor == pytest.approx(
        np.percentile(nonzero[nonzero > 0], 10))


def test_nested_populations_and_edits_propagate():
    tree = g.GatingTree(_frame())
    tree.add("A", g.ROOT, g.RangeGate(A, 1.0, 4.0))
    tree.add("B", "A", g.RangeGate(B, 0.0, 2.0))
    assert _in(tree.members("A")) == [0, 1, 2, 3] and _in(tree.members("B")) == [0, 1]
    assert tree.count("B") == 2 and tree.percent_of_parent("B") == pytest.approx(50.0)
    assert tree.children("A") == ["B"]
    tree.update("A", g.RangeGate(A, 2.0, 4.0))
    assert _in(tree.members("B")) == [1]


def test_quadrant_makes_four_children():
    tree = g.GatingTree(_frame())
    made = tree.add_quadrant(g.ROOT, A, B, (2.5, 3.0))
    assert [p.name for p in made] == ["a- b-", "a+ b-", "a- b+", "a+ b+"]
    masks = [tree.members(p.name) for p in made]
    assert sum(m.astype(int) for m in masks).tolist() == [1, 1, 1, 1, 1, 0, 1, 1, 1]
    assert _in(masks[0]) == [0, 1, 6] and _in(masks[3]) == [2, 3, 4, 8]


def test_combine_and_or_not():
    tree = g.GatingTree(_frame())
    tree.add("A", g.ROOT, g.RangeGate(A, 1.0, 4.0))
    tree.add("B", g.ROOT, g.RangeGate(B, 0.0, 2.0))
    assert tree.add("A and B", None, g.CombineGate("and", ["A", "B"])).parent == g.ROOT
    tree.add("A or B", None, g.CombineGate("or", ["A", "B"]))
    tree.add("not A", None, g.CombineGate("not", ["A"]))
    assert _in(tree.members("A and B")) == [0, 1]
    assert _in(tree.members("A or B")) == [0, 1, 2, 3, 5, 6]
    assert _in(tree.members("not A")) == [4, 5, 6, 7, 8]
    tree.add("A1", "A", g.RangeGate(B, 0.0, 2.0))
    tree.add("A2", "A", g.RangeGate(A, 1.5, 4.0))
    assert tree.add("A1 and A2", None, g.CombineGate("and", ["A1", "A2"])).parent == "A"
    assert tree.add("not A1", None, g.CombineGate("not", ["A1"])).parent == "A"
    assert _in(tree.members("not A1")) == [2, 3]


def test_remove_takes_descendants_and_dependent_combines():
    tree = g.GatingTree(_frame())
    tree.add("A", g.ROOT, g.RangeGate(A, 1.0, 4.0))
    tree.add("A1", "A", g.RangeGate(B, 0.0, 2.0))
    tree.add("B", g.ROOT, g.RangeGate(B, 0.0, 2.0))
    tree.add("A1 or B", None, g.CombineGate("or", ["A1", "B"]))
    tree.add("under combine", "A1 or B", g.RangeGate(A, 0.0, 9.0))
    assert sorted(tree.remove("A")) == ["A", "A1", "A1 or B", "under combine"]
    assert list(tree.populations) == [g.ROOT, "B"]
    with pytest.raises(ValueError):
        tree.remove(g.ROOT)


def test_rename_follows_children_and_combines():
    tree = g.GatingTree(_frame())
    tree.add("A", g.ROOT, g.RangeGate(A, 1.0, 4.0))
    tree.add("A1", "A", g.RangeGate(B, 0.0, 2.0))
    tree.add("not A", None, g.CombineGate("not", ["A"]))
    before = tree.members("A1").copy()
    tree.rename("A", "small a")
    assert tree.populations["A1"].parent == "small a"
    assert tree.populations["not A"].condition.names == ["small a"]
    np.testing.assert_array_equal(tree.members("A1"), before)
    with pytest.raises(ValueError):
        tree.rename("A1", "not A")                              # taken


def test_tissue_region_and_picked():
    frame = _frame()
    square = [(-0.5, -0.5), (-0.5, 3.5), (3.5, 3.5), (3.5, -0.5)]
    assert _in(g.TissueRegionGate(square).inside(frame)) == [0, 1, 2, 3]
    assert _in(g.TissueRegionGate(square, (1.0, 5.0)).inside(frame)) == [1, 2]
    assert _in(g.PickedGate([11, 13, 99]).inside(frame)) == [0, 2]


def test_display_index_takes_the_deepest_visible():
    tree = g.GatingTree(_frame())
    tree.add("A", g.ROOT, g.RangeGate(A, 1.0, 4.0))
    tree.add("B", "A", g.RangeGate(B, 0.0, 2.0))
    order = list(tree.populations)
    index = tree.display_index()
    assert index.tolist() == [order.index("B")] * 2 + [order.index("A")] * 2 + [-1] * 5
    tree.populations["B"].visible = False
    assert tree.display_index().tolist()[:2] == [order.index("A")] * 2
    tree.populations["A"].visible = False
    assert tree.display_index().tolist() == [-1] * 9


def _full_tree(frame):
    tree = g.GatingTree(frame)
    tree.add("poly", g.ROOT, g.PolygonGate(A, g.Axis("b", "log", floor=0.1),
                                           [(0.0, 1.0), (10.0, 1.0), (0.0, 100.0)]))
    tree.add("ell", "poly", g.EllipseGate(A, B, (2.0, 1.0), (1.5, 0.5), 30.0))
    tree.add("range", g.ROOT, g.RangeGate(g.Axis("a", "arcsinh", cofactor=2.0), 1.0, 4.0))
    tree.add_quadrant("range", A, B, (2.5, 3.0))
    tree.add("both", None, g.CombineGate("and", ["poly", "range"]))
    tree.add("region", g.ROOT, g.TissueRegionGate([(0, 0), (0, 4), (4, 4), (4, 0)]))
    tree.add("picked", g.ROOT, g.PickedGate([12, 14]))
    return tree


def test_json_round_trip_and_missing_columns():
    import json

    frame = _frame()
    tree = _full_tree(frame)
    tree.populations["ell"].visible = False
    data = json.loads(json.dumps(tree.to_json()))
    again, missing = g.GatingTree.from_json(data, frame)
    assert missing == [] and list(again.populations) == list(tree.populations)
    for name in tree.populations:
        np.testing.assert_array_equal(again.members(name), tree.members(name))
        assert again.populations[name].colour == tree.populations[name].colour
    assert again.populations["ell"].visible is False
    partial, missing = g.GatingTree.from_json(data, frame.drop(columns="b"))
    assert missing == ["b"]
    assert {"poly", "ell", "both", "a- b-"}.isdisjoint(partial.populations)
    assert {"range", "region", "picked"} <= set(partial.populations)


def test_palette_avoids_class_and_highlight_colours():
    from napari.utils.colormaps.standardize_color import transform_color

    avoid = [cc.POSITIVE_RGBA, cc.NEGATIVE_RGBA, transform_color(cc.NO_CLASS_HEX)[0],
             (1.0, 1.0, 0.0, 1.0), (1.0, 0.3, 1.0, 1.0)]
    colours = [transform_color(c)[0][:3] for c in g.PALETTE]
    assert len(set(g.PALETTE)) == len(g.PALETTE) == 10
    for colour in colours:
        for other in avoid:
            assert np.linalg.norm(colour - np.asarray(other[:3])) > 0.25
    tree = g.GatingTree(_frame())
    first = tree.add("A", g.ROOT, g.RangeGate(A, 1.0, 4.0))
    second = tree.add("B", g.ROOT, g.RangeGate(A, 1.0, 4.0))
    assert [first.colour, second.colour] == list(g.PALETTE[:2])
    with pytest.raises(ValueError):
        tree.add("A", g.ROOT, g.RangeGate(A, 0.0, 1.0))         # names are unique


def test_untransform_inverts_every_scale():
    values = np.array([0.5, 2.0, 30.0])
    for axis in (A, g.Axis("a", "log", floor=0.1), g.Axis("a", "arcsinh", cofactor=3.0)):
        np.testing.assert_allclose(g.untransform(g.transform(values, axis), axis), values)
    assert g.untransform(np.array([-1.0]), g.Axis("a", "log", floor=0.1))[0] == pytest.approx(0.1)


# -- final review fixes -----------------------------------------------------------

def test_gates_from_below_the_log_floor_hold_the_floor_dots():
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [0.0, 0.0, 0.0, 5.0, 50.0]})
    ylog = g.axis_for("b", frame["b"].to_numpy(), "log")
    low = g.untransform(np.array([np.log10(ylog.floor) - 2.0]), ylog)[0]  # dragged below
    assert low < ylog.floor
    assert g.rectangle(A, ylog, (0.0, low), (10.0, 100.0)).inside(frame).all()
    xlog = g.axis_for("b", frame["b"].to_numpy(), "log")
    assert g.rectangle(xlog, A, (low, 0.0), (100.0, 10.0)).inside(frame).all()
    assert g.RangeGate(ylog, low, 100.0).inside(frame).all()


def test_display_index_within_a_population_ignores_other_branches():
    tree = g.GatingTree(_frame())
    tree.add("A", g.ROOT, g.RangeGate(A, 1.0, 4.0))
    tree.add("A1", "A", g.RangeGate(B, 0.0, 2.0))
    tree.add("B", g.ROOT, g.RangeGate(B, 0.0, 200.0))
    tree.add("B1", "B", g.RangeGate(B, 0.0, 6.0))           # later, same depth as A1
    order = list(tree.populations)
    index = tree.display_index(within="A")
    assert index.tolist()[:4] == [order.index("A1")] * 2 + [-1] * 2
    assert (index[4:] == -1).all()
