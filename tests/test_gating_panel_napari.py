"""gating_panel: notebook I's gating box docked in napari -- a population
tree and two plots (pyqtgraph) whose gates make named, nested populations;
the populations colour the tissue (napari), and the tissue answers back."""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

napari = pytest.importorskip("napari")

import gating as g  # noqa: E402
import gating_panel as gp  # noqa: E402
import object_measures as om  # noqa: E402
import population_table as pt  # noqa: E402

SPACING = (2.0, 0.5, 0.5)
N = 36


def _sample():
    """36 nuclei on a grid (ch0 = 10 x id, ch1 = 3 x (37 - id)); the even
    ones have a cell."""
    nuclei = np.zeros((5, 62, 62), np.uint16)
    cells = np.zeros(nuclei.shape, np.uint16)
    for k in range(1, N + 1):
        y, x = 2 + 10 * ((k - 1) // 6), 2 + 10 * ((k - 1) % 6)
        nuclei[2, y:y + 4, x:x + 4] = k
        if k % 2 == 0:
            cells[1:4, y - 1:y + 7, x - 1:x + 7] = k
    lut0 = np.r_[5, 10 * np.arange(1, N + 1)].astype(np.float32)
    lut1 = np.r_[5, 3 * (N + 1 - np.arange(1, N + 1))].astype(np.float32)
    channels = {"ch0": lut0[nuclei], "ch1": lut1[nuclei]}
    measures = om.measure_objects(nuclei, cells, nuclei > 0, channels, SPACING, workers=4)
    classification = pd.DataFrame({"label_id": np.arange(1, N + 1),
                                   "class": ["positive" if k % 2 == 0 else "negative"
                                             for k in range(1, N + 1)]})
    table = pt.build_table(measures, classification, "S1", list(channels))
    return table, nuclei, cells


@pytest.fixture
def panel(tmp_path):
    table, nuclei, cells = _sample()
    viewer = napari.Viewer(show=False)
    box = gp.GatingPanel(viewer, table, nuclei, cells, SPACING, tmp_path, "S1")
    names = iter(["big", "small", "third", "fourth"])
    box.name_prompt = lambda default: next(names)
    box.colour_prompt = lambda current: "#2ca02c"
    yield box
    viewer.close()


def _axes(plot, x="ch0_nuc_mean", y="ch1_nuc_mean"):
    plot.x.column, plot.y.column = x, y


def _rectangle(panel, name_rect=((5.0, 0.0), (105.0, 200.0)), plot=0):
    view = panel.plots[plot]
    view.population.setCurrentText(g.ROOT)                 # every nucleus
    _axes(view)
    name = view.add_gate("rectangle")
    roi = view.rois[name]
    (x0, y0), (x1, y1) = name_rect
    roi.setPos((x0, y0), finish=False)
    roi.setSize((x1 - x0, y1 - y0))                          # finishes: the gate follows
    return name


def _items(panel):
    found, stack = {}, [panel.tree_view.topLevelItem(i)
                        for i in range(panel.tree_view.topLevelItemCount())]
    while stack:
        item = stack.pop()
        found[item.text(0)] = item
        stack += [item.child(i) for i in range(item.childCount())]
    return found


# -- tree and plots -----------------------------------------------------------------

def test_tree_lists_populations_with_counts(panel):
    root = panel.tree_view.topLevelItem(0)
    assert root.text(0) == g.ROOT and root.text(1) == str(N) and root.text(2) == "100.0 %"
    assert len(panel.plots) == 2


def test_plots_open_on_the_nuclei_with_a_cell(panel):
    has_cell = panel.tree.populations[gp.HAS_CELL]
    assert has_cell.parent == g.ROOT and list(panel.tree.populations)[:2] == [g.ROOT, gp.HAS_CELL]
    assert panel.tree.count(gp.HAS_CELL) == N // 2                       # the even ids
    assert [view.population.currentText() for view in panel.plots] == [gp.HAS_CELL] * 2
    assert len(panel.plots[0].scatter.data) == N // 2
    assert not has_cell.visible                                           # tissue uncoloured
    assert panel.viewer.layers[gp.CELLS_LAYER].colormap.map(4)[3] == 0
    assert has_cell.colour not in g.PALETTE                               # gates keep theirs


def test_axis_chooser_drills_down_to_intensity_columns(panel):
    chooser = panel.plots[0].x
    chooser.group.setCurrentText("Intensity")
    chooser.channel.setCurrentText("ch0")
    chooser.compartment.setCurrentText("cyto")
    chooser.measure.setCurrentText("p90")
    assert chooser.column == "ch0_cyto_p90"
    assert not chooser.channel.isHidden() and chooser.column_box.isHidden()
    chooser.group.setCurrentText("Nucleus shape")
    assert chooser.channel.isHidden() and not chooser.column_box.isHidden()
    chooser.column = "nuc_volume_um3"
    assert chooser.group.currentText() == "Nucleus shape" and chooser.column == "nuc_volume_um3"
    assert "class" not in [chooser.group.itemText(i) for i in range(chooser.group.count())]


def test_adding_a_gate_names_it_and_counts_it(panel):
    name = _rectangle(panel)
    assert name == "big" and panel.tree.populations["big"].parent == g.ROOT
    assert panel.tree.count("big") == 10                     # ch0 mean <= 105: ids 1-10
    assert _items(panel)["big"].text(1) == "10"
    panel.plots[0].rois["big"].setPos((1e6, 1e6))              # dragged away
    assert panel.tree.count("big") == 0 and _items(panel)["big"].text(1) == "0"


def test_dots_in_population_colours_and_density(panel):
    _rectangle(panel)
    view = panel.plots[0]
    colour = panel.tree.populations["big"].colour
    brushes = [b.color().name() for b in view.scatter.data["brush"]]
    assert brushes.count(colour) == 10
    view.density.setChecked(True)
    brushes = {b.color().name() for b in view.scatter.data["brush"]}
    assert len(brushes) > 1 and colour not in brushes
    assert view.rois["big"] in view.plot.getPlotItem().items          # outline kept


def test_dot_size_and_opacity_sliders(panel):
    view = panel.plots[0]
    view.size.setValue(9)
    view.opacity.setValue(40)
    assert view.scatter.opts["size"] == 9 and view.scatter.opacity() == pytest.approx(0.4)


def test_same_axis_twice_is_a_histogram_with_range_gates(panel):
    view = panel.plots[0]
    view.population.setCurrentText(g.ROOT)
    _axes(view, "ch0_nuc_mean", "ch0_nuc_mean")
    assert view.axes()[1] is None and view.histogram.isVisible()
    assert view.add_gate("rectangle") is None and "dot plot" in view.note.text()
    name = view.add_gate("range")
    region = view.rois[name]
    region.setRegion((5.0, 55.0))
    region.sigRegionChangeFinished.emit(region)
    assert isinstance(panel.tree.populations[name].condition, g.RangeGate)
    assert panel.tree.count(name) == 5


def test_empty_axis_shows_a_note(panel):
    panel.tree.add("no cells", g.ROOT, g.PickedGate(list(range(1, N + 1, 2))))
    panel.refresh()
    view = panel.plots[0]
    view.population.setCurrentText("no cells")
    _axes(view, "cell_volume_um3", "ch0_cyto_mean")
    assert "No values" in view.note.text() and len(view.scatter.data) == 0
    name = view.add_gate("rectangle")
    assert panel.tree.count(name) == 0


def test_clicking_a_population_sends_it_to_the_last_used_plot(panel):
    _rectangle(panel)
    panel.plots[1].x.column = "ch1_nuc_mean"                   # the plot used last
    panel.on_item_clicked(_items(panel)["big"])
    assert panel.plots[1].population.currentText() == "big"
    assert panel.plots[0].population.currentText() == g.ROOT


def test_tree_buttons_rename_colour_delete_combine(panel):
    _rectangle(panel)                                          # 'big'
    panel.tree.add("child", "big", g.RangeGate(g.Axis("ch1_nuc_mean"), 0.0, 1000.0))
    panel.tree.add("other", g.ROOT, g.RangeGate(g.Axis("ch0_nuc_mean"), 50.0, 200.0))
    panel.refresh()
    panel.tree_view.setCurrentItem(_items(panel)["big"])
    panel.name_prompt = lambda default: "huge"
    panel.rename_btn.click()
    assert "huge" in panel.tree.populations and panel.tree.populations["child"].parent == "huge"
    panel.colour_btn.click()
    assert panel.tree.populations["huge"].colour == "#2ca02c"
    items = _items(panel)
    items["huge"].setSelected(True)
    items["other"].setSelected(True)
    panel.combine_op.setCurrentText("and")
    panel.name_prompt = lambda default: "both"
    panel.combine_btn.click()
    assert panel.tree.count("both") == int((panel.tree.members("huge")
                                            & panel.tree.members("other")).sum())
    _items(panel)["other"].setCheckState(0, 0)                 # unticked
    assert panel.tree.populations["other"].visible is False
    panel.tree_view.clearSelection()
    panel.tree_view.setCurrentItem(_items(panel)["huge"])
    panel.delete_btn.click()
    assert set(panel.tree.populations) == {g.ROOT, gp.HAS_CELL, "other"}


def test_polygon_from_clicked_corners(panel):
    view = panel.plots[0]
    view.population.setCurrentText(g.ROOT)
    _axes(view)
    assert view.add_gate("polygon") is None and "corners" in view.note.text()
    for corner in [(0.0, 0.0), (105.0, 0.0), (105.0, 200.0), (0.0, 200.0)]:
        view.add_corner(*corner)
    name = view.finish_polygon()
    assert name == "big" and isinstance(panel.tree.populations[name].condition, g.PolygonGate)
    assert panel.tree.count(name) == 10 and name in view.rois


# -- tissue -----------------------------------------------------------------------

def _centre_world(panel, label_id):
    row = panel.table.data.loc[label_id]
    return np.array([row["nuc_z_um"], row["nuc_y_um"], row["nuc_x_um"]])


def _rgba(hex_colour):
    from napari.utils.colormaps.standardize_color import transform_color

    return transform_color(hex_colour)[0]


def test_populations_colour_the_tissue_through_the_colour_table(panel):
    cells_layer = panel.viewer.layers[gp.CELLS_LAYER]
    nuclei_layer = panel.viewer.layers[gp.NUCLEI_LAYER]
    data_before = cells_layer.data
    _rectangle(panel)                                          # ids 1-10
    colour = _rgba(panel.tree.populations["big"].colour)
    np.testing.assert_allclose(cells_layer.colormap.map(4), colour, atol=0.01)   # a cell
    np.testing.assert_allclose(nuclei_layer.colormap.map(3), colour, atol=0.01)  # no cell
    assert cells_layer.colormap.map(12)[3] == 0                # outside the gate
    assert nuclei_layer.colormap.map(4)[3] == 0                # its cell shows it
    assert cells_layer.data is data_before                     # nothing repainted
    panel.tree.populations["big"].visible = False
    panel.update_tissue()
    assert cells_layer.colormap.map(4)[3] == 0


def test_ids_above_65535_still_colour(tmp_path):
    table, nuclei, cells = _sample()
    big = 70000
    table.data.index = table.data.index + big
    nuclei = np.where(nuclei > 0, nuclei.astype(np.uint32) + big, 0).astype(np.uint32)
    cells = np.where(cells > 0, cells.astype(np.uint32) + big, 0).astype(np.uint32)
    viewer = napari.Viewer(show=False)
    try:
        box = gp.GatingPanel(viewer, table, nuclei, cells, SPACING, tmp_path, "S1")
        box.tree.add("all cells", g.ROOT, g.PickedGate([big + 4]))
        box.refresh()
        layer = viewer.layers[gp.CELLS_LAYER]
        assert layer.data.dtype == np.uint16
        shown = box.display_id(big + 4)
        assert layer.data[2, 4, 33] == shown                   # a voxel of cell 70004
        np.testing.assert_allclose(layer.colormap.map(shown),
                                   _rgba(box.tree.populations["all cells"].colour), atol=0.01)
    finally:
        viewer.close()


def test_tissue_click_marks_the_dot(panel):
    for view in panel.plots:
        view.population.setCurrentText(g.ROOT)                  # nucleus 3 has no cell
    panel.on_tissue_click(_centre_world(panel, 3))
    assert panel.marked == 3 and "3" in panel.info.text()
    marks = panel.plots[0].marks.getData()
    np.testing.assert_allclose([marks[0][0], marks[1][0]], [30.0, 102.0])
    assert len(panel.plots[1].marks.getData()[0]) == 1
    panel.on_tissue_click(np.array([4.0, 30.0, 0.2]))          # background
    assert "No nucleus" in panel.info.text()


def test_dot_click_centres_and_outlines(panel):
    import review_highlight as rh

    view = panel.plots[0]
    spot = next(p for p in view.scatter.points() if p.data() == 4)
    view.scatter.sigClicked.emit(view.scatter, [spot], None)
    assert panel.marked == 4
    outline = panel.viewer.layers[rh.HIGHLIGHT_LAYER]
    assert int((outline.data == 1).sum()) == int((panel.cells == 4).sum())    # its cell
    centre = _centre_world(panel, 4)
    np.testing.assert_allclose(panel.viewer.camera.center[1:], centre[1:])
    panel.show_object(3)                                       # no cell: the nucleus
    assert int((outline.data == 1).sum()) == int((panel.nuclei == 3).sum())


def test_tissue_click_outlines_where_it_is(panel):
    import review_highlight as rh

    centre = tuple(panel.viewer.camera.center)
    panel.on_tissue_click(_centre_world(panel, 4))
    outline = panel.viewer.layers[rh.HIGHLIGHT_LAYER]
    assert panel.marked == 4 and outline.visible
    assert int((outline.data == 1).sum()) == int((panel.cells == 4).sum())    # its cell
    assert tuple(panel.viewer.camera.center) == centre        # napari stays put


def test_unselect_drops_the_rings_and_the_outline(panel):
    import review_highlight as rh

    panel.show_object(4)
    panel.plots[1].unselect_btn.click()                        # either plot's button
    assert panel.marked is None
    assert all(len(view.marks.getData()[0]) == 0 for view in panel.plots)
    assert not panel.viewer.layers[rh.HIGHLIGHT_LAYER].visible
    assert not panel.viewer.layers[rh.RING_LAYER].visible
    panel.show_object(4)
    panel.on_tissue_click(np.array([4.0, 30.0, 0.2]))          # background: unselects too
    assert panel.marked is None and not panel.viewer.layers[rh.HIGHLIGHT_LAYER].visible


def test_napari_label_picker_selects(panel):
    layer = panel.viewer.layers[gp.CELLS_LAYER]
    layer.selected_label = panel.display_id(4)
    assert panel.marked == 4 and len(panel.plots[0].marks.getData()[0]) == 1
    panel.viewer.layers[gp.NUCLEI_LAYER].selected_label = panel.display_id(3)
    assert panel.marked == 3
    layer.selected_label = 0                                   # background
    assert panel.marked is None


def test_reset_view_shows_every_dot(panel):
    view = panel.plots[0]
    view.population.setCurrentText(g.ROOT)
    _axes(view)
    box = view.plot.getPlotItem().getViewBox()
    box.setRange(xRange=(100.0, 120.0), yRange=(50.0, 60.0), padding=0)   # zoomed in
    view.reset_btn.click()
    box.updateAutoRange()
    (x0, x1), (y0, y1) = box.viewRange()
    assert x0 <= 10.0 and x1 >= 360.0 and y0 <= 3.0 and y1 >= 108.0
    box.setRange(xRange=(100.0, 120.0), yRange=(50.0, 60.0), padding=0)
    view.y.column = "ch0_nuc_max"                              # new axes: the whole plot
    box.updateAutoRange()
    (x0, x1), (y0, y1) = box.viewRange()
    assert x0 <= 10.0 and x1 >= 360.0 and y0 <= 10.0 and y1 >= 360.0


def test_region_and_pick_make_populations(panel):
    panel.region_btn.click()
    shapes = panel.viewer.layers[gp.REGION_LAYER]
    shapes.add(np.array([[4.0, 0.0, 0.0], [4.0, 0.0, 7.5], [4.0, 7.5, 7.5],
                         [4.0, 7.5, 0.0]]), shape_type="polygon")
    panel.make_region_btn.click()                              # named 'big'
    assert isinstance(panel.tree.populations["big"].condition, g.TissueRegionGate)
    assert list(panel.table.data.index[panel.tree.members("big")]) == [1, 2, 7, 8]
    panel.tree_view.clearSelection()
    panel.pick_btn.setChecked(True)                            # named 'small'
    panel.on_tissue_click(_centre_world(panel, 3))
    assert list(panel.table.data.index[panel.tree.members("small")]) == [3]
    panel.on_tissue_click(_centre_world(panel, 3))
    assert panel.tree.count("small") == 0
    panel.pick_btn.setChecked(False)


def test_gates_save_and_load(panel, tmp_path):
    _rectangle(panel)
    path = tmp_path / "gates.json"
    panel.save_gates(path)
    assert path.is_file()
    viewer = napari.Viewer(show=False)
    try:
        table, nuclei, cells = _sample()
        again = gp.GatingPanel(viewer, table, nuclei, cells, SPACING, tmp_path, "S1")
        assert again.load_gates(path) == []
        assert again.tree.count("big") == panel.tree.count("big") == 10
    finally:
        viewer.close()


def test_images_written(panel, tmp_path, monkeypatch):
    _rectangle(panel)
    for name in ("plot.png", "plot.svg"):
        panel.save_plot_image(0, tmp_path / name, width=800)
        assert (tmp_path / name).stat().st_size > 0
    # offscreen napari renders no canvas: the call to its screenshot is checked
    calls = []
    monkeypatch.setattr(type(panel.viewer), "screenshot",
                        lambda self, *args, **kwargs: calls.append((args, kwargs)))
    panel.save_tissue_image(tmp_path / "tissue.png", scale=3)
    assert calls == [((str(tmp_path / "tissue.png"),),
                      {"canvas_only": True, "scale": 3, "flash": False})]


# -- final review fixes -----------------------------------------------------------

class _Click:
    """A napari mouse event, enough for the box's click callback."""

    def __init__(self, position):
        self.type, self.pos, self.position = "mouse_press", (10, 10), tuple(position)


def _click(panel, position):
    event = _Click(position)
    steps = panel._clicked(panel.viewer, event)
    try:
        next(steps)
        event.type = "mouse_release"
        next(steps)
    except StopIteration:
        pass


def test_a_renamed_gate_still_follows_its_drag(panel):
    _rectangle(panel)
    panel.tree_view.setCurrentItem(_items(panel)["big"])
    panel.name_prompt = lambda default: "renamed"
    panel.rename_btn.click()
    panel.plots[0].rois["renamed"].setPos((1e6, 1e6))
    assert panel.tree.count("renamed") == 0


def test_the_quadrant_target_moves_the_remaining_quadrants(panel):
    view = panel.plots[0]
    _axes(view)
    view.add_gate("quadrant")
    names = panel.tree.children(view.current())
    panel.tree_view.setCurrentItem(_items(panel)[names[0]])
    panel.delete_btn.click()
    target = view.rois[names[1]]
    target.setPos((200.0, 50.0))
    target.sigPositionChangeFinished.emit(target)
    for name in names[1:]:
        assert panel.tree.populations[name].condition.point == pytest.approx((200.0, 50.0))


def test_sub_populations_keep_their_colour_beside_other_branches(panel):
    a = g.Axis("ch0_nuc_mean")
    panel.tree.add("A", g.ROOT, g.RangeGate(a, 0.0, 100.0))           # ids 1-10
    panel.tree.add("A1", "A", g.RangeGate(a, 0.0, 50.0))              # ids 1-5
    panel.tree.add("B", g.ROOT, g.RangeGate(a, 0.0, 1000.0))
    panel.tree.add("B1", "B", g.RangeGate(a, 0.0, 200.0))             # later, same depth
    panel.refresh()
    view = panel.plots[0]
    view.population.setCurrentText("A")
    brushes = [b.color().name() for b in view.scatter.data["brush"]]
    assert brushes.count(panel.tree.populations["A1"].colour) == 5


def test_tissue_clicks_work_whatever_layer_is_active(panel):
    panel.viewer.add_image(np.zeros((5, 62, 62), np.float32), name="signal", scale=SPACING)
    panel.viewer.layers.selection.active = panel.viewer.layers["signal"]
    _click(panel, _centre_world(panel, 3))
    assert panel.marked == 3
    panel.region_btn.click()                                   # drawing: clicks draw
    _click(panel, _centre_world(panel, 5))
    assert panel.marked == 3
    shapes = panel.viewer.layers[gp.REGION_LAYER]
    shapes.add(np.array([[4.0, 0.0, 0.0], [4.0, 0.0, 7.5], [4.0, 7.5, 7.5]]),
               shape_type="polygon")
    panel.make_region_btn.click()
    assert shapes.mode == "pan_zoom"
    _click(panel, _centre_world(panel, 5))
    assert panel.marked == 5


def test_a_click_on_a_nucleus_inside_another_cell_is_that_nucleus(panel):
    panel.cells[2, 4, 4] = 2                                   # cell 2 spreads over nucleus 1
    panel.on_tissue_click(_centre_world(panel, 1))
    assert panel.marked == 1


def test_histogram_instead_of_a_dot_plot(panel):
    view = panel.plots[0]
    view.population.setCurrentText(g.ROOT)
    _axes(view)
    assert view.range_btn.isEnabled() is False and view.rectangle_btn.isEnabled()
    view.kind.setCurrentText("Histogram")
    assert view.axes()[1] is None and view.histogram.isVisible()
    assert not view.scatter.isVisible() and not view.y.isEnabled()
    assert not view.rectangle_btn.isEnabled() and view.range_btn.isEnabled()
    name = view.add_gate("range")
    region = view.rois[name]
    region.setRegion((5.0, 55.0))
    region.sigRegionChangeFinished.emit(region)
    assert panel.tree.count(name) == 5                          # ch0 10..50
    colour = panel.tree.populations[name].colour
    assert [c.opts["pen"].color().name() for c in view.overlays] == [colour]
    assert view.overlays[0].getData()[1].sum() == 5             # its dots, in its colour
    view.kind.setCurrentText("Dot plot")
    assert view.scatter.isVisible() and view.y.isEnabled() and not view.histogram.isVisible()
    assert view.overlays == []


def test_a_square_frame_keeps_the_axes_the_same_length():
    import pyqtgraph as pg
    from qtpy.QtWidgets import QApplication

    pg.mkQApp()                                                  # Qt before any widget
    frame = gp.PlotFrame(gp.make_plot())
    frame.show()
    for width, height in ((500, 300), (320, 600)):
        frame.resize(width, height)
        for _ in range(5):
            QApplication.processEvents()
        box = frame.plot.getPlotItem().getViewBox().sceneBoundingRect()
        assert frame.plot.width() == frame.plot.height() == min(width, height)
        assert abs(box.width() - box.height()) <= 3, (width, height, box)
    frame.square = False                                         # size follows the space
    frame.place()
    assert (frame.plot.width(), frame.plot.height()) == (320, 600)
    frame.close()


def test_dot_plots_are_square_unless_unticked_histograms_fill(panel):
    view = panel.plots[0]
    assert view.square.isChecked() and view.frame.square
    view.square.setChecked(False)
    assert not view.frame.square
    view.square.setChecked(True)
    view.kind.setCurrentText("Histogram")
    assert not view.frame.square and not view.square.isEnabled()
    view.kind.setCurrentText("Dot plot")
    assert view.frame.square and view.square.isEnabled()


# -- spheres in the tissue ------------------------------------------------------------

def test_spheres_show_the_populations_in_their_colours(panel):
    panel.tissue_view.setCurrentText("spheres")
    spheres = panel.viewer.layers[gp.SPHERES_LAYER]
    assert spheres.visible and spheres.shading == "spherical"
    assert not panel.viewer.layers[gp.CELLS_LAYER].visible
    assert not panel.viewer.layers[gp.NUCLEI_LAYER].visible
    data = panel.table.data
    np.testing.assert_allclose(spheres.data,
                               data[["nuc_z_um", "nuc_y_um", "nuc_x_um"]].to_numpy())
    _rectangle(panel)                                          # 'big': ids 1-10
    colour = _rgba(panel.tree.populations["big"].colour)
    big = panel.tree.members("big")
    np.testing.assert_allclose(spheres.face_color[big], np.tile(colour, (10, 1)), atol=0.01)
    assert (spheres.face_color[~big][:, 3] == 0).all()          # outside every population
    panel.sphere_radius.setValue(4.0)
    assert np.allclose(spheres.size, 8.0)
    panel.tissue_view.setCurrentText("labels")
    assert not spheres.visible and panel.viewer.layers[gp.CELLS_LAYER].visible


def test_a_click_near_a_sphere_marks_its_nucleus(panel):
    beside = _centre_world(panel, 3) + np.array([0.0, 0.0, 1.5])  # off the nucleus voxels
    panel.on_tissue_click(beside)
    assert "No nucleus" in panel.info.text()                     # labels: background
    panel.tissue_view.setCurrentText("spheres")
    panel.on_tissue_click(beside)
    assert panel.marked == 3


# -- population counts and background -----------------------------------------------

def test_each_plot_says_what_it_shows(panel):
    view = panel.plots[0]
    _axes(view, "ch0_cell_mean", "ch1_cell_mean")              # cell columns
    view.population.setCurrentText(gp.HAS_CELL)
    assert view.note.text().startswith(f"{gp.HAS_CELL}: {N // 2} nuclei")
    view.population.setCurrentText(g.ROOT)                     # same dots: says why
    text = view.note.text()
    assert f"{N // 2} of {N} nuclei" in text and "no value" in text
    view.kind.setCurrentText("Histogram")
    assert f"{N // 2} of {N} nuclei" in view.note.text()


def test_plot_background_white_black_or_napari_grey(panel):
    for name, background, foreground in (("white", "#ffffff", "#000000"),
                                         ("napari grey", gp.NAPARI_GREY, "#ffffff"),
                                         ("black", "#000000", "#ffffff")):
        panel.background.setCurrentText(name)
        for view in panel.plots:
            assert view.plot.backgroundBrush().color().name() == background
            axis = view.plot.getPlotItem().getAxis("bottom")
            assert axis.pen().color().name() == foreground
            assert axis.textPen().color().name() == foreground
            assert view.marks.opts["pen"].color().name() == foreground


# -- sessions ---------------------------------------------------------------------------

def _settings(panel):
    """Every setting of the box away from its start."""
    _rectangle(panel)                                          # 'big' under All nuclei
    first, second = panel.plots
    second.population.setCurrentText("big")
    second.kind.setCurrentText("Histogram")
    second.x.column = "ch1_nuc_mean"
    second.x_scale.setCurrentText("log")
    first.size.setValue(9)
    first.opacity.setValue(40)
    first.density.setChecked(True)
    first.square.setChecked(False)
    first.y_scale.setCurrentText("arcsinh")
    first.y_cofactor.setValue(7.5)
    first.y_cofactor.editingFinished.emit()
    panel.background.setCurrentText("white")
    panel.tissue_view.setCurrentText("spheres")
    panel.sphere_radius.setValue(4.5)
    panel.region_btn.click()
    panel.viewer.layers[gp.REGION_LAYER].add(
        np.array([[4.0, 0.0, 0.0], [4.0, 0.0, 7.5], [4.0, 7.5, 7.5]]), shape_type="polygon")
    panel.region_z[0].setValue(2.0)
    return panel.state()


def _json(value):
    import json

    import cytometry_session as cs

    return json.loads(json.dumps(value, default=cs.plain))


def test_the_box_comes_back_from_its_state(panel, tmp_path):
    state = _json(_settings(panel))
    viewer = napari.Viewer(show=False)
    try:
        table, nuclei, cells = _sample()
        again = gp.GatingPanel(viewer, table, nuclei, cells, SPACING, tmp_path, "S1")
        assert again.restore(state) == []
        assert _json(again.state()) == state
        assert again.tree.count("big") == 10
        assert viewer.layers[gp.SPHERES_LAYER].visible
        assert len(viewer.layers[gp.REGION_LAYER].data) == 1
        assert viewer.layers[gp.REGION_LAYER].mode == "pan_zoom"
    finally:
        viewer.close()


def test_restore_reports_what_the_table_lacks(panel):
    state = _json(panel.state())
    state["plots"][0]["x"] = "no_such_column"
    state["plots"][1]["population"] = "no such population"
    problems = panel.restore(state)
    assert any("no_such_column" in p for p in problems)
    assert any("no such population" in p for p in problems)
    assert panel.plots[0].x.column != "no_such_column"


def test_save_session_writes_inputs_mask_box_and_viewer(panel, tmp_path):
    import cytometry_session as cs

    panel.context = {"inputs": {"ims": "x.ims"}, "mask": {"method": "otsu"}}
    data = cs.read_session(panel.save_session(tmp_path / "S1_session.json"))
    assert data["inputs"] == {"ims": "x.ims"} and data["mask"] == {"method": "otsu"}
    assert {"gates", "plots", "tissue_view", "regions"} <= set(data["panel"])
    assert gp.CELLS_LAYER in data["viewer"]["layers"]
    assert panel.save_session_btn.text() == "Save session"
