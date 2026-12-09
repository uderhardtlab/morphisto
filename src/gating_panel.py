"""Notebook I's gating box, docked in napari: a population tree and two
plots (pyqtgraph) with FlowJo-like gates.

- **Tree**: every population with a tick box (shown in the tissue), its
  colour, count and share of its parent; Rename, Colour, Delete and Combine
  (AND / OR / NOT of the selected populations).  Clicking a population shows
  it in the plot used last.  It starts with *All nuclei* and, below, *Has
  cell* (the nuclei with a cell), where both plots start.
- **Plots**: a population, an X and a Y column (group, then channel /
  compartment / measure for intensities), linear / log / arcsinh scales,
  dot size and opacity, density colouring.  A plot is a dot plot or a
  histogram of X (also: the same column on X and Y), its sub-populations
  drawn over it in their colours.  A dot plot's axes are the same length
  (*square*, untick to fill the space).  Gates: rectangle, ellipse, quadrant and range appear
  at the middle of the plot and are dragged into place; a polygon is
  clicked corner by corner, a double click closes it.  Every gate asks for
  a name and stays editable: counts, sub-populations and the tissue follow
  when a drag ends.
- **Dots**: grey, sub-populations of the plotted population in their
  colours; density: each dot coloured by the dots around it.
- **Tissue**: the populations colour the cells (nuclei without a cell:
  the nucleus) -- or a sphere per nucleus at its centre (*spheres*, radius
  in um); clicks find the nucleus either way.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyqtgraph as pg
from qtpy.QtCore import Qt, QTimer, Signal
from qtpy.QtGui import QColor, QIcon, QPixmap
from qtpy.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel,
                            QPushButton, QSlider, QTreeWidget, QTreeWidgetItem,
                            QVBoxLayout, QWidget)

import gating as g
import object_measures as om
import population_table as pt

log = logging.getLogger(__name__)

INTENSITY = 'Intensity'
DOT_GREY = '#b0b0b0'
DENSITY_MAP = 'viridis'                  # dark to yellow; no class red
DENSITY_BINS = 64
CELLS_LAYER = 'populations: cells'
NUCLEI_LAYER = 'populations: nuclei'      # nuclei without a cell
REGION_LAYER = 'gate region'
# Where the plots start: the nuclei with a cell (unticked: the tissue is
# not coloured; white: the gates keep the palette's colours)
HAS_CELL, HAS_CELL_COLOUR = 'Has cell', '#ffffff'
# The tissue as labels (cells, nuclei without a cell) or as a sphere per
# nucleus at its centre -- the same populations and colours
SPHERES_LAYER = 'populations: spheres'
TISSUE_VIEWS = ('labels', 'spheres')
SPHERE_RADIUS_UM = 3.0
GATE_KINDS = ('polygon', 'rectangle', 'ellipse', 'quadrant', 'range')
DOT_PLOT, HISTOGRAM = 'Dot plot', 'Histogram'
PLOT_KINDS = (DOT_PLOT, HISTOGRAM)
HISTOGRAM_BINS = 64
# Plot backgrounds: (background, axes and text)
NAPARI_GREY = '#262930'                 # napari's dark canvas
BACKGROUNDS = {'black': ('#000000', '#ffffff'), 'white': ('#ffffff', '#000000'),
               'napari grey': (NAPARI_GREY, '#ffffff')}
AXIS_PX = 56                             # both axes: a square plot has a square area
PLOT_MIN_PX = 240


def _ask_name(default: str) -> Optional[str]:
    from qtpy.QtWidgets import QInputDialog

    text, ok = QInputDialog.getText(None, 'Population', 'Name:', text=default)
    return text.strip() or None if ok else None


def _ask_colour(current: str) -> Optional[str]:
    from qtpy.QtWidgets import QColorDialog

    colour = QColorDialog.getColor(QColor(current))
    return colour.name() if colour.isValid() else None


def _swatch(colour: str) -> QIcon:
    pixmap = QPixmap(12, 12)
    pixmap.fill(QColor(colour))
    return QIcon(pixmap)


class AxisChooser(QWidget):
    """A column of the table: its group, then channel / compartment /
    measure (intensities) or the column (other groups)."""

    changed = Signal()

    def __init__(self, table: pt.PopulationTable, label: str):
        super().__init__()
        self.table = table
        numeric = set(table.numeric())
        groups = {name: [c for c in table.columns(name) if c in numeric]
                  for name in pt.GROUPS}
        self._groups = {name: columns for name, columns in groups.items() if columns}
        intensity = table.catalogue[table.catalogue['group'] == INTENSITY]
        self._quiet = False
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel(label))
        self.group = QComboBox()
        self.group.addItems(list(self._groups))
        self.channel = QComboBox()
        self.channel.addItems(list(dict.fromkeys(intensity['channel'])))
        self.compartment = QComboBox()
        self.compartment.addItems(list(om.COMPARTMENTS))
        self.measure = QComboBox()
        self.measure.addItems(list(om.INTENSITY_MEASURES))
        self.column_box = QComboBox()
        for widget in (self.group, self.channel, self.compartment, self.measure,
                       self.column_box):
            layout.addWidget(widget)
        self.group.currentTextChanged.connect(self._group_changed)
        for combo in (self.channel, self.compartment, self.measure, self.column_box):
            combo.currentTextChanged.connect(self._emit)
        self._group_changed()

    def _intensity(self) -> bool:
        return self.group.currentText() == INTENSITY

    def _group_changed(self, *_: Any) -> None:
        intensity = self._intensity()
        for combo in (self.channel, self.compartment, self.measure):
            combo.setHidden(not intensity)
        self.column_box.setHidden(intensity)
        if not intensity:
            quiet, self._quiet = self._quiet, True
            self.column_box.clear()
            self.column_box.addItems(self._groups.get(self.group.currentText(), []))
            self._quiet = quiet
        self._emit()

    def _emit(self, *_: Any) -> None:
        if not self._quiet:
            self.changed.emit()

    @property
    def column(self) -> str:
        if self._intensity():
            return om.intensity_column(self.channel.currentText(),
                                       self.compartment.currentText(),
                                       self.measure.currentText())
        return self.column_box.currentText()

    @column.setter
    def column(self, value: str) -> None:
        rows = self.table.catalogue[self.table.catalogue['column'] == value]
        if rows.empty:
            raise ValueError(f"No column '{value}' in the table")
        row = rows.iloc[0]
        self._quiet = True
        self.group.setCurrentText(row['group'])
        self._group_changed()
        if row['group'] == INTENSITY:
            self.channel.setCurrentText(row['channel'])
            self.compartment.setCurrentText(row['compartment'])
            self.measure.setCurrentText(row['measure'])
        else:
            self.column_box.setCurrentText(value)
        self._quiet = False
        self.changed.emit()


def _same_axis(a: g.Axis, b: g.Axis) -> bool:
    if a.column != b.column or a.scale != b.scale:
        return False
    return a.scale != 'arcsinh' or np.isclose(a.cofactor or 1.0, b.cofactor or 1.0)


def _scaled(axis: g.Axis, value: float) -> float:
    """A gate's corner in the plot (below the log floor too)."""
    return float(g.transform(np.array([value]), axis, clamp=False)[0])


def _data(axis: g.Axis, value: float) -> float:
    return float(g.untransform(np.array([value]), axis)[0])


def make_plot() -> Any:
    """A plot whose two axes take the same room: a square widget has a
    square plot area."""
    plot = pg.PlotWidget()
    item = plot.getPlotItem()
    item.getAxis('left').setWidth(AXIS_PX)
    item.getAxis('bottom').setHeight(AXIS_PX)
    return plot


class PlotFrame(QWidget):
    """Holds a plot: square -- its axes the same length, whatever the space
    -- or filling the space."""

    def __init__(self, plot: Any):
        super().__init__()
        self.plot, self.square = plot, True
        plot.setParent(self)
        plot.show()                       # a widget given a parent is hidden
        self.setMinimumHeight(PLOT_MIN_PX)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self.place()

    def place(self) -> None:
        width, height = self.width(), self.height()
        if self.square:
            side = min(width, height)
            self.plot.setGeometry((width - side) // 2, (height - side) // 2, side, side)
        else:
            self.plot.setGeometry(0, 0, width, height)


class PlotView(QWidget):
    """One plot of the gating box (see the module)."""

    def __init__(self, panel: 'GatingPanel', index: int, x: str, y: str):
        super().__init__()
        self.panel, self.index = panel, index
        self.rois: Dict[str, Any] = {}
        self._corners: List[Tuple[float, float]] = []
        self._drawing = False
        self._ids, self._xy = np.empty(0, int), (np.empty(0), np.empty(0))
        self.overlays: List[Any] = []            # sub-populations on a histogram
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 4)
        top = QHBoxLayout()
        top.addWidget(QLabel(f'<b>Plot {index + 1}</b>  population:'))
        self.population = QComboBox()
        top.addWidget(self.population, 1)
        self.kind = QComboBox()
        self.kind.addItems(list(PLOT_KINDS))
        top.addWidget(self.kind)
        layout.addLayout(top)
        table = panel.table
        self.x, self.y = AxisChooser(table, 'X'), AxisChooser(table, 'Y')
        self.x_scale, self.y_scale = QComboBox(), QComboBox()
        self.x_cofactor, self.y_cofactor = QDoubleSpinBox(), QDoubleSpinBox()
        for chooser, scale, cofactor in ((self.x, self.x_scale, self.x_cofactor),
                                         (self.y, self.y_scale, self.y_cofactor)):
            scale.addItems(list(g.SCALES))
            cofactor.setRange(1e-6, 1e9)
            cofactor.setDecimals(3)
            cofactor.setPrefix('cofactor ')
            cofactor.setHidden(True)
            row = QHBoxLayout()
            row.addWidget(chooser, 1)
            row.addWidget(scale)
            row.addWidget(cofactor)
            layout.addLayout(row)
        style = QHBoxLayout()
        style.addWidget(QLabel('dot'))
        self.size = QSlider(Qt.Horizontal)
        self.size.setRange(1, 20)
        self.size.setValue(5)
        style.addWidget(self.size)
        style.addWidget(QLabel('opacity'))
        self.opacity = QSlider(Qt.Horizontal)
        self.opacity.setRange(5, 100)
        self.opacity.setValue(80)
        style.addWidget(self.opacity)
        self.density = QCheckBox('density')
        style.addWidget(self.density)
        self.square = QCheckBox('square')
        self.square.setChecked(True)
        self.square.setToolTip('X and Y axes the same length; untick: the plot fills '
                               'the space')
        style.addWidget(self.square)
        layout.addLayout(style)
        tools = QHBoxLayout()
        for kind in GATE_KINDS:
            button = QPushButton(kind.capitalize())
            button.clicked.connect(lambda _=False, k=kind: self._tool(k))
            setattr(self, f'{kind}_btn', button)
            tools.addWidget(button)
        self.save_btn = QPushButton('Save image')
        self.reset_btn = QPushButton('Reset view')
        self.reset_btn.setToolTip('Zoom and pan undone: every dot in view')
        self.unselect_btn = QPushButton('Unselect')
        self.unselect_btn.setToolTip('No nucleus selected: no ring, no outline in the tissue')
        for button in (self.save_btn, self.reset_btn, self.unselect_btn):
            tools.addWidget(button)
        layout.addLayout(tools)
        self.note = QLabel('')
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.plot = make_plot()
        self.scatter = pg.ScatterPlotItem(pen=None)
        self.histogram = pg.PlotCurveItem([0.0, 1.0], [0], stepMode='center',
                                          pen=pg.mkPen(DOT_GREY))
        self.marks = pg.ScatterPlotItem(symbol='o', size=18, brush=None,
                                        pen=pg.mkPen('#ffffff', width=2))
        self._sketch = pg.PlotCurveItem(pen=pg.mkPen('#ffffff', width=1,
                                                     style=Qt.DashLine))
        for item in (self.scatter, self.histogram, self.marks, self._sketch):
            self.plot.addItem(item)
        self.frame = PlotFrame(self.plot)
        layout.addWidget(self.frame, 1)

        self.foreground = BACKGROUNDS['black'][1]
        self.x.column, self.y.column = x, y
        self.population.currentTextChanged.connect(self._population_changed)
        self.kind.currentTextChanged.connect(self._axes_changed)
        for widget in (self.x, self.y):
            widget.changed.connect(self._axes_changed)
        for scale in (self.x_scale, self.y_scale):
            scale.currentTextChanged.connect(self._scale_changed)
        for cofactor in (self.x_cofactor, self.y_cofactor):
            cofactor.editingFinished.connect(self._axes_changed)
        self.size.valueChanged.connect(self._style)
        self.opacity.valueChanged.connect(self._style)
        self.density.toggled.connect(lambda _: self.redraw())
        self.square.toggled.connect(lambda _: self._shape())
        self.plot.scene().sigMouseClicked.connect(self._scene_clicked)
        self.scatter.sigClicked.connect(self._dot_clicked)
        self.reset_btn.clicked.connect(self.reset_view)
        self.unselect_btn.clicked.connect(lambda _=False: self.panel.unselect())

    def _dot_clicked(self, item: Any, points: Sequence[Any], event: Any = None) -> None:
        """A clicked dot: napari shows its nucleus (or cell)."""
        if len(points) and not self._drawing:
            self.panel.show_object(int(points[0].data()))

    def reset_view(self) -> None:
        """Zoom and pan undone: every dot (the whole histogram) in view."""
        self.plot.getPlotItem().enableAutoRange()

    def mark(self, label_id: Optional[int]) -> None:
        """Ring the dot of *label_id* (none: no ring)."""
        hit = np.flatnonzero(self._ids == label_id) if label_id is not None else []
        if len(hit):
            self.marks.setData([self._xy[0][hit[0]]], [self._xy[1][hit[0]]])
        else:
            self.marks.setData([], [])

    # -- what is plotted --------------------------------------------------
    def used(self) -> None:
        """This plot was the last one worked in."""
        self.panel.last_plot = self.index

    def set_populations(self, names: Sequence[str]) -> None:
        current = self.population.currentText()
        self.population.blockSignals(True)
        self.population.clear()
        self.population.addItems(list(names))
        self.population.setCurrentText(current if current in names else g.ROOT)
        self.population.blockSignals(False)

    def _population_changed(self, *_: Any) -> None:
        self.used()
        self.redraw()

    def _axes_changed(self, *_: Any) -> None:
        self.used()
        self.reset_view()                    # a zoom of other axes shows nothing
        self.redraw()

    def _scale_changed(self, *_: Any) -> None:
        for scale, cofactor, chooser in ((self.x_scale, self.x_cofactor, self.x),
                                         (self.y_scale, self.y_cofactor, self.y)):
            arcsinh = scale.currentText() == 'arcsinh'
            if arcsinh and cofactor.isHidden():
                cofactor.blockSignals(True)
                cofactor.setValue(g.axis_for(chooser.column, self._values(chooser.column),
                                             'arcsinh').cofactor)
                cofactor.blockSignals(False)
            cofactor.setHidden(not arcsinh)
        self._axes_changed()

    def _values(self, column: str) -> np.ndarray:
        return self.panel.table.data[column].to_numpy(dtype=float)

    def _axis(self, column: str, scale: QComboBox, cofactor: QDoubleSpinBox) -> g.Axis:
        kind = scale.currentText()
        if kind == 'arcsinh':
            return g.Axis(column, 'arcsinh', cofactor=float(cofactor.value()))
        return g.axis_for(column, self._values(column), kind)

    def axes(self) -> Tuple[g.Axis, Optional[g.Axis]]:
        """The X axis and the Y axis -- None when X = Y (a histogram)."""
        x = self._axis(self.x.column, self.x_scale, self.x_cofactor)
        if self.kind.currentText() == HISTOGRAM or self.y.column == self.x.column:
            return x, None
        return x, self._axis(self.y.column, self.y_scale, self.y_cofactor)

    def current(self) -> str:
        name = self.population.currentText()
        return name if name in self.panel.tree.populations else g.ROOT

    # -- drawing ------------------------------------------------------------
    def _style(self, *_: Any) -> None:
        self.scatter.setSize(self.size.value())
        self.scatter.setOpacity(self.opacity.value() / 100)

    def _colours(self, rows: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> List[Any]:
        if self.density.isChecked() and len(xs) > 1:
            from scipy import ndimage

            # dots around each dot: a histogram smoothed over ~2 bins
            counts, xe, ye = np.histogram2d(xs, ys, bins=DENSITY_BINS)
            counts = ndimage.gaussian_filter(counts, 1.5, mode='constant')
            ix = np.clip(np.searchsorted(xe, xs, side='right') - 1, 0, DENSITY_BINS - 1)
            iy = np.clip(np.searchsorted(ye, ys, side='right') - 1, 0, DENSITY_BINS - 1)
            crowd = counts[ix, iy]
            crowd = crowd / crowd.max() if crowd.max() > 0 else crowd
            colours = pg.colormap.get(DENSITY_MAP).map(crowd, mode='qcolor')
            return [pg.mkBrush(c) for c in colours]
        tree, shown = self.panel.tree, self.current()
        names = list(tree.populations)
        index = tree.display_index(within=shown)[rows]       # its sub-populations only
        brushes = {i: pg.mkBrush(tree.populations[names[i]].colour)
                   for i in set(index[index >= 0].tolist())}
        grey = pg.mkBrush(DOT_GREY)
        return [brushes[i] if i >= 0 else grey for i in index]

    def redraw(self) -> None:
        """Dots (or the histogram), gates and marks of the current choice."""
        tree, data = self.panel.tree, self.panel.table.data
        shown = self.current()
        members = tree.members(shown)
        x_axis, y_axis = self.axes()
        tx = g.transform(data[x_axis.column].to_numpy(dtype=float), x_axis)
        self.plot.setLabel('bottom', f'{x_axis.column} ({x_axis.scale})',
                           color=self.foreground)
        self.note.setText('')
        self._tools(histogram=y_axis is None)
        for overlay in self.overlays:
            self.plot.removeItem(overlay)
        self.overlays = []
        if y_axis is None:
            self.scatter.setData([])
            self.scatter.hide()
            self.histogram.show()
            rows = np.flatnonzero(members & np.isfinite(tx))
            if rows.size:
                counts, edges = np.histogram(tx[rows], bins=HISTOGRAM_BINS)
                self.histogram.setData(edges, counts)
                self._overlay(rows, tx[rows], edges)
            else:
                self.histogram.setData([0.0, 1.0], [0])
            self._say_counts(shown, members, rows.size, [x_axis.column])
            self.plot.setLabel('left', 'count', color=self.foreground)
            self._ids, self._xy = np.empty(0, int), (np.empty(0), np.empty(0))
        else:
            self.histogram.hide()
            self.scatter.show()
            ty = g.transform(data[y_axis.column].to_numpy(dtype=float), y_axis)
            rows = np.flatnonzero(members & np.isfinite(tx) & np.isfinite(ty))
            self._ids, self._xy = data.index.to_numpy()[rows], (tx[rows], ty[rows])
            if rows.size:
                self.scatter.setData(x=tx[rows], y=ty[rows], data=self._ids,
                                     brush=self._colours(rows, tx[rows], ty[rows]),
                                     size=self.size.value(), pen=None)
            else:
                self.scatter.setData([])
            self._say_counts(shown, members, rows.size, [x_axis.column, y_axis.column])
            self.scatter.setOpacity(self.opacity.value() / 100)
            self.plot.setLabel('left', f'{y_axis.column} ({y_axis.scale})',
                               color=self.foreground)
        self._sync_gates(shown, x_axis, y_axis)
        self.panel.show_marks(self)

    def state(self) -> Dict[str, Any]:
        """The plot's settings (a session)."""
        return {'population': self.population.currentText(), 'kind': self.kind.currentText(),
                'x': self.x.column, 'y': self.y.column,
                'x_scale': self.x_scale.currentText(), 'y_scale': self.y_scale.currentText(),
                'x_cofactor': float(self.x_cofactor.value()),
                'y_cofactor': float(self.y_cofactor.value()),
                'size': int(self.size.value()), 'opacity': int(self.opacity.value()),
                'density': bool(self.density.isChecked()),
                'square': bool(self.square.isChecked())}

    def restore(self, state: Dict[str, Any]) -> List[str]:
        """The settings of :meth:`state`; what this table or tree lacks."""
        problems: List[str] = []
        plotted = set(self.panel.table.numeric())
        for key, chooser in (('x', self.x), ('y', self.y)):
            column = state.get(key)
            if column in plotted:
                chooser.column = column
            elif column is not None:
                problems.append(f'plot {self.index + 1}: no column {column}')
        for key, combo, choices in (('x_scale', self.x_scale, g.SCALES),
                                    ('y_scale', self.y_scale, g.SCALES),
                                    ('kind', self.kind, PLOT_KINDS)):
            if state.get(key) in choices:
                combo.setCurrentText(state[key])
        for key, spin in (('x_cofactor', self.x_cofactor), ('y_cofactor', self.y_cofactor)):
            if state.get(key) is not None:
                spin.setValue(float(state[key]))
        for key, slider in (('size', self.size), ('opacity', self.opacity)):
            if state.get(key) is not None:
                slider.setValue(int(state[key]))
        for key, box in (('density', self.density), ('square', self.square)):
            if state.get(key) is not None:
                box.setChecked(bool(state[key]))
        population = state.get('population')
        if population in self.panel.tree.populations:
            self.population.setCurrentText(population)
        elif population is not None:
            problems.append(f'plot {self.index + 1}: no population {population}')
        self.redraw()
        return problems

    def _say_counts(self, shown: str, members: np.ndarray, plotted: int,
                    columns: Sequence[str]) -> None:
        """How many of the population's nuclei the plot shows, and why the
        others are missing (no value on these columns)."""
        total = int(members.sum())
        if plotted == total:
            text = f'{shown}: {total} nuclei'
        elif plotted == 0:
            text = f'No values of {" / ".join(columns)} in {shown} ({total} nuclei)'
        else:
            cell = any(c.startswith(('cell_', 'G_')) or '_cell_' in c or '_cyto_' in c
                       or c == 'nc_ratio' for c in columns)
            text = (f'{shown}: {plotted} of {total} nuclei plotted; the others have no '
                    'value here' + (' (cell columns need a cell)' if cell else ''))
        self.note.setText(text)

    def set_background(self, name: str) -> None:
        """Black, white or napari grey; axes, text and marks in contrast."""
        background, self.foreground = BACKGROUNDS[name]
        self.plot.setBackground(background)
        item = self.plot.getPlotItem()
        for side in ('left', 'bottom'):
            item.getAxis(side).setPen(self.foreground)
            item.getAxis(side).setTextPen(self.foreground)
        self.marks.setPen(pg.mkPen(self.foreground, width=2))
        self._sketch.setPen(pg.mkPen(self.foreground, width=1, style=Qt.DashLine))
        self.redraw()

    def _tools(self, histogram: bool) -> None:
        """A histogram: its range gate and no Y; a dot plot: the others."""
        for widget in (self.y, self.y_scale, self.y_cofactor):
            widget.setEnabled(not histogram)
        for kind in GATE_KINDS:
            getattr(self, f'{kind}_btn').setEnabled((kind == 'range') == histogram)
        self.square.setEnabled(not histogram)
        self._shape()

    def _shape(self) -> None:
        """A dot plot square (if ticked); a histogram fills the space."""
        self.frame.square = self.square.isChecked() and self.square.isEnabled()
        self.frame.place()

    def _overlay(self, rows: np.ndarray, values: np.ndarray, edges: np.ndarray) -> None:
        """The plotted population's sub-populations on its histogram, each
        in its colour (the deepest visible one, as the dots)."""
        tree = self.panel.tree
        names = list(tree.populations)
        index = tree.display_index(within=self.current())[rows]
        for i in sorted(set(index[index >= 0].tolist())):
            counts, _ = np.histogram(values[index == i], bins=edges)
            curve = pg.PlotCurveItem(edges, counts, stepMode='center',
                                     pen=pg.mkPen(tree.populations[names[i]].colour, width=2))
            self.plot.addItem(curve)
            self.overlays.append(curve)

    # -- gates on this plot ---------------------------------------------------
    def drop_gate(self, name: str) -> None:
        """Forget the drawn gate *name* (made again from its condition)."""
        roi = self.rois.pop(name, None)
        if roi is not None and not any(r is roi for r in self.rois.values()):
            for item in getattr(roi, '_parts', [roi]):
                self.plot.removeItem(item)

    def _applies(self, condition: Any, x: g.Axis, y: Optional[g.Axis]) -> bool:
        if y is None:
            return isinstance(condition, g.RangeGate) and _same_axis(condition.x, x)
        two = (g.PolygonGate, g.EllipseGate, g.QuadrantGate)
        return (isinstance(condition, two) and _same_axis(condition.x, x)
                and _same_axis(condition.y, y))

    def _sync_gates(self, shown: str, x: g.Axis, y: Optional[g.Axis]) -> None:
        tree = self.panel.tree
        wanted = [n for n in tree.children(shown)
                  if self._applies(tree.populations[n].condition, x, y)]
        for name in [n for n in self.rois if n not in wanted]:
            self.drop_gate(name)
        for name in wanted:
            if name not in self.rois:
                self._draw_gate(name, x, y)

    def _draw_gate(self, name: str, x: g.Axis, y: Optional[g.Axis]) -> None:
        population = self.panel.tree.populations[name]
        condition, pen = population.condition, pg.mkPen(population.colour, width=2)
        if isinstance(condition, g.RangeGate):
            colour = QColor(population.colour)
            colour.setAlpha(50)
            roi = pg.LinearRegionItem(values=(_scaled(x, condition.low),
                                              _scaled(x, condition.high)), brush=colour)
        elif isinstance(condition, g.QuadrantGate):
            twin = next((r for n, r in self.rois.items()
                         if isinstance(self.panel.tree.populations[n].condition, g.QuadrantGate)
                         and self.panel.tree.populations[n].condition.point == condition.point),
                        None)
            if twin is not None:
                self.rois[name] = twin
                return
            point = (_scaled(x, condition.point[0]), _scaled(y, condition.point[1]))
            roi = pg.TargetItem(pos=point, pen=pen)
            lines = [pg.InfiniteLine(pos=point[0], angle=90, pen=pen),
                     pg.InfiniteLine(pos=point[1], angle=0, pen=pen)]
            roi._parts = [roi] + lines
            roi.sigPositionChanged.connect(
                lambda t, lines=lines: (lines[0].setPos(t.pos().x()),
                                        lines[1].setPos(t.pos().y())))
            for line in lines:
                self.plot.addItem(line)
        elif isinstance(condition, g.EllipseGate):
            centre = np.array([_scaled(x, condition.centre[0]), _scaled(y, condition.centre[1])])
            turn = np.radians(condition.angle)
            half = np.array(condition.radii, float)
            offset = np.array([[np.cos(turn), -np.sin(turn)],
                               [np.sin(turn), np.cos(turn)]]) @ half
            roi = pg.EllipseROI(centre - offset, 2 * half, angle=condition.angle, pen=pen)
        elif condition.kind == 'rectangle':
            corners = np.array(condition.vertices, float)
            low = (_scaled(x, corners[:, 0].min()), _scaled(y, corners[:, 1].min()))
            high = (_scaled(x, corners[:, 0].max()), _scaled(y, corners[:, 1].max()))
            roi = pg.RectROI(low, (high[0] - low[0], high[1] - low[1]), pen=pen)
        else:
            corners = [(_scaled(x, a), _scaled(y, b)) for a, b in condition.vertices]
            roi = pg.PolyLineROI(corners, closed=True, pen=pen)
        finished = (roi.sigPositionChangeFinished if isinstance(roi, pg.TargetItem)
                    else roi.sigRegionChangeFinished)
        # bound to the shape, not to a name: a rename or a deleted quadrant
        # leaves the shape to the populations it still draws
        finished.connect(lambda *_, roi=roi: self._gate_moved(roi))
        self.plot.addItem(roi)
        self.rois[name] = roi

    def _condition_of(self, name: str) -> Any:
        """The condition the drawn gate *name* shows now."""
        roi, old = self.rois[name], self.panel.tree.populations[name].condition
        if isinstance(old, g.RangeGate):
            low, high = roi.getRegion()
            return g.RangeGate(old.x, _data(old.x, low), _data(old.x, high))
        if isinstance(old, g.QuadrantGate):
            pos = roi.pos()
            return g.QuadrantGate(old.x, old.y, (_data(old.x, pos.x()), _data(old.y, pos.y())),
                                  old.quadrant)
        if isinstance(old, g.EllipseGate):
            size, angle = np.array(roi.size(), float), float(roi.angle())
            turn = np.radians(angle)
            centre = np.array(roi.pos(), float) + np.array(
                [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]) @ (size / 2)
            return g.EllipseGate(old.x, old.y, (_data(old.x, centre[0]), _data(old.y, centre[1])),
                                 tuple(size / 2), angle)
        if old.kind == 'rectangle':
            pos, size = roi.pos(), roi.size()
            low = (_data(old.x, pos.x()), _data(old.y, pos.y()))
            high = (_data(old.x, pos.x() + size.x()), _data(old.y, pos.y() + size.y()))
            return g.rectangle(old.x, old.y, low, high)
        corners = [roi.mapToParent(p) for _, p in roi.getLocalHandlePositions()]
        return g.PolygonGate(old.x, old.y, [(_data(old.x, p.x()), _data(old.y, p.y()))
                                            for p in corners])

    def _gate_moved(self, roi: Any) -> None:
        """A drag ended: the populations the shape draws follow it."""
        names = [n for n, r in self.rois.items()
                 if r is roi and n in self.panel.tree.populations]
        if not names:
            return
        self.used()
        condition = self._condition_of(names[0])
        if isinstance(condition, g.QuadrantGate):
            for name in names:                       # the quadrants sharing the point
                old = self.panel.tree.populations[name].condition
                self.panel.tree.update(name, g.QuadrantGate(old.x, old.y, condition.point,
                                                            old.quadrant))
        else:
            self.panel.tree.update(names[0], condition)
        self.panel.refresh(changed=names, source=self)

    # -- new gates -------------------------------------------------------------
    def _tool(self, kind: str) -> None:
        self.used()
        self.add_gate(kind)

    def add_gate(self, kind: str) -> Optional[str]:
        """A new gate of *kind* on the current population; its name, or
        None (cancelled, wrong plot for the kind, or a polygon to click)."""
        x, y = self.axes()
        if kind == 'range' and y is not None:
            self.note.setText('A range needs a histogram -- the same column on X and Y')
            return None
        if kind != 'range' and y is None:
            self.note.setText(f'A {kind} needs a dot plot -- two different columns')
            return None
        if kind == 'polygon':
            self.start_polygon()
            return None
        (x0, x1), (y0, y1) = self.plot.getPlotItem().getViewBox().viewRange()
        cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, 0.3 * (x1 - x0), 0.3 * (y1 - y0)
        shown = self.current()
        if kind == 'quadrant':
            try:
                made = self.panel.tree.add_quadrant(shown, x, y, (_data(x, cx), _data(y, cy)))
            except ValueError as error:
                self.note.setText(str(error))
                return None
            self.panel.refresh()
            return made[0].name
        if kind == 'range':
            condition = g.RangeGate(x, _data(x, cx - w / 2), _data(x, cx + w / 2))
        elif kind == 'ellipse':
            condition = g.EllipseGate(x, y, (_data(x, cx), _data(y, cy)), (w / 2, h / 2), 0.0)
        else:
            condition = g.rectangle(x, y, (_data(x, cx - w / 2), _data(y, cy - h / 2)),
                                    (_data(x, cx + w / 2), _data(y, cy + h / 2)))
        return self.panel.new_population(shown, condition, self)

    def start_polygon(self) -> None:
        """Click the corners in the plot, double-click to close."""
        self._drawing, self._corners = True, []
        self._sketch.setData([], [])
        self.note.setText('Click the corners of the polygon; double-click to close it')

    def add_corner(self, x: float, y: float) -> None:
        """A corner of the polygon being drawn (scaled units)."""
        self._corners.append((float(x), float(y)))
        xs, ys = zip(*self._corners)
        self._sketch.setData(list(xs), list(ys))

    def finish_polygon(self) -> Optional[str]:
        """The clicked corners as a polygon gate; its name, or None."""
        corners, self._drawing, self._corners = self._corners, False, []
        self._sketch.setData([], [])
        self.note.setText('')
        if len(corners) < 3:
            self.note.setText('A polygon needs three corners or more')
            return None
        x, y = self.axes()
        condition = g.PolygonGate(x, y, [(_data(x, a), _data(y, b)) for a, b in corners])
        return self.panel.new_population(self.current(), condition, self)

    def _scene_clicked(self, event: Any) -> None:
        if not self._drawing:
            return
        point = self.plot.getPlotItem().getViewBox().mapSceneToView(event.scenePos())
        if event.double():
            QTimer.singleShot(0, self.finish_polygon)
        else:
            self.add_corner(point.x(), point.y())


class GatingPanel:
    """The gating box (see the module) on a :class:`population_table.PopulationTable`.

    Parameters
    ----------
    viewer : napari.Viewer
    table : PopulationTable
    nuclei, cells : np.ndarray
        The (repaired) nuclei and the cells; a cell has its nucleus' id.
    spacing : sequence of float
        Voxel size (Z, Y, X) in um.
    out_dir : Path
        Where gates and images are saved.
    stem : str
        The image stem, in file names.
    context : dict, optional
        What a session holds besides the box and napari: the notebook's
        ``inputs`` and ``mask`` (:mod:`cytometry_session`).
    """

    def __init__(self, viewer, table: pt.PopulationTable, nuclei: np.ndarray,
                 cells: np.ndarray, spacing: Sequence[float], out_dir: Path, stem: str,
                 context: Optional[Dict[str, Any]] = None):
        self.viewer, self.table = viewer, table
        self.context = dict(context or {})
        self.nuclei, self.cells = nuclei, cells
        self.spacing = tuple(float(v) for v in spacing)
        self.out_dir, self.stem = Path(out_dir), stem
        self.tree = self._start_tree(table)
        self.name_prompt: Callable[[str], Optional[str]] = _ask_name
        self.colour_prompt: Callable[[str], Optional[str]] = _ask_colour
        self.last_plot = 0
        self.marked: Optional[int] = None

        self.widget = QWidget()
        layout = QVBoxLayout(self.widget)
        title = QLabel('Gating')
        title.setStyleSheet('font-weight: bold; font-size: 14px;')
        layout.addWidget(title)
        self.tree_view = QTreeWidget()
        self.tree_view.setColumnCount(3)
        self.tree_view.setHeaderLabels(['Population', 'Count', '% parent'])
        self.tree_view.setSelectionMode(QTreeWidget.ExtendedSelection)
        self.tree_view.setMinimumHeight(140)
        self.tree_view.itemChanged.connect(self._item_changed)
        self.tree_view.itemClicked.connect(self.on_item_clicked)
        layout.addWidget(self.tree_view)
        buttons = QHBoxLayout()
        self.rename_btn = QPushButton('Rename')
        self.colour_btn = QPushButton('Colour')
        self.delete_btn = QPushButton('Delete')
        self.combine_op = QComboBox()
        self.combine_op.addItems(['and', 'or', 'not'])
        self.combine_btn = QPushButton('Combine')
        for widget in (self.rename_btn, self.colour_btn, self.delete_btn,
                       self.combine_op, self.combine_btn):
            buttons.addWidget(widget)
        layout.addLayout(buttons)
        self.rename_btn.clicked.connect(self._rename)
        self.colour_btn.clicked.connect(self._recolour)
        self.delete_btn.clicked.connect(self._delete)
        self.combine_btn.clicked.connect(self._combine)
        channels = list(dict.fromkeys(
            table.catalogue.loc[table.catalogue['group'] == INTENSITY, 'channel']))
        first = om.intensity_column(channels[0], 'nuc', 'mean') if channels else 'nuc_volume_um3'
        second = (om.intensity_column(channels[1], 'nuc', 'mean') if len(channels) > 1
                  else 'nuc_sphericity')
        self.info = QLabel('Click a cell in the tissue, or a dot in a plot.')
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.plots = [PlotView(self, 0, first, second),
                      PlotView(self, 1, 'nuc_volume_um3', 'nuc_sphericity')]
        for view in self.plots:
            layout.addWidget(view, 1)
            view.save_btn.clicked.connect(lambda _=False, i=view.index: self._save_plot(i))
        layout.addLayout(self._tissue_tools())
        layout.addLayout(self._file_tools())
        self._boxes: Dict[str, List[Any]] = {}
        self._picking: Optional[str] = None
        self._add_layers()
        self.refresh()
        if HAS_CELL in self.tree.populations:
            for view in self.plots:
                view.population.setCurrentText(HAS_CELL)
        self.last_plot = 0

    @staticmethod
    def _start_tree(table: pt.PopulationTable) -> g.GatingTree:
        """All nuclei and, below, the ones with a cell -- where the plots
        start."""
        tree = g.GatingTree(table.data)
        if 'has_cell' in table.data.columns:
            tree.add(HAS_CELL, g.ROOT, g.RangeGate(g.Axis('has_cell'), 0.5, 1.5),
                     colour=HAS_CELL_COLOUR).visible = False
        return tree

    # -- the tissue ----------------------------------------------------------------
    def _tissue_tools(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.tissue_view = QComboBox()
        self.tissue_view.addItems(list(TISSUE_VIEWS))
        self.tissue_view.setToolTip('The populations on the labels, or on a sphere per '
                                    'nucleus')
        self.sphere_radius = QDoubleSpinBox()
        self.sphere_radius.setRange(0.5, 20.0)
        self.sphere_radius.setSingleStep(0.5)
        self.sphere_radius.setValue(SPHERE_RADIUS_UM)
        self.sphere_radius.setPrefix('r ')
        self.sphere_radius.setSuffix(' um')
        self.sphere_radius.setEnabled(False)
        row.addWidget(QLabel('tissue'))
        row.addWidget(self.tissue_view)
        row.addWidget(self.sphere_radius)
        self.tissue_view.currentTextChanged.connect(self._view_changed)
        self.sphere_radius.valueChanged.connect(self._radius_changed)
        depth = self.nuclei.shape[0] * self.spacing[0]
        self.region_btn = QPushButton('Region')
        self.region_btn.setToolTip(f"Draw a polygon in the '{REGION_LAYER}' layer")
        self.region_z = (QDoubleSpinBox(), QDoubleSpinBox())
        for spin, value, prefix in zip(self.region_z, (0.0, depth), ('Z ', 'to ')):
            spin.setRange(0.0, depth)
            spin.setValue(value)
            spin.setPrefix(prefix)
            spin.setSuffix(' um')
        self.make_region_btn = QPushButton('Make region')
        self.pick_btn = QPushButton('Pick')
        self.pick_btn.setCheckable(True)
        self.pick_btn.setToolTip('Clicks in the tissue add / remove cells')
        for widget in (self.region_btn, *self.region_z, self.make_region_btn, self.pick_btn):
            row.addWidget(widget)
        self.region_btn.clicked.connect(self._region_layer)
        self.make_region_btn.clicked.connect(self._make_region)
        self.pick_btn.toggled.connect(self._pick_toggled)
        return row

    def _file_tools(self) -> QHBoxLayout:
        from qtpy.QtWidgets import QSpinBox

        row = QHBoxLayout()
        self.background = QComboBox()
        self.background.addItems(list(BACKGROUNDS))
        self.background.setToolTip('Plot background (and of the saved plot images)')
        row.addWidget(QLabel('plots on'))
        row.addWidget(self.background)
        self.background.currentTextChanged.connect(
            lambda name: [view.set_background(name) for view in self.plots])
        self.save_gates_btn = QPushButton('Save gates')
        self.load_gates_btn = QPushButton('Load gates')
        self.image_width = QSpinBox()
        self.image_width.setRange(400, 8000)
        self.image_width.setValue(1600)
        self.image_width.setPrefix('plots ')
        self.image_width.setSuffix(' px')
        self.tissue_scale = QSpinBox()
        self.tissue_scale.setRange(1, 4)
        self.tissue_scale.setValue(2)
        self.tissue_scale.setPrefix('tissue x')
        self.tissue_image_btn = QPushButton('Save tissue image')
        self.save_session_btn = QPushButton('Save session')
        self.save_session_btn.setToolTip("Inputs, nucleus mask, this box and napari's "
                                         'display -- load it in the notebook to come back')
        for widget in (self.save_gates_btn, self.load_gates_btn, self.image_width,
                       self.tissue_scale, self.tissue_image_btn, self.save_session_btn):
            row.addWidget(widget)
        self.save_session_btn.clicked.connect(self._save_session_dialog)
        self.save_gates_btn.clicked.connect(self._save_gates_dialog)
        self.load_gates_btn.clicked.connect(self._load_gates_dialog)
        self.tissue_image_btn.clicked.connect(self._save_tissue_dialog)
        return row

    def display_id(self, label_id: int) -> int:
        """The id a nucleus or cell has in the population layers."""
        return int(self._lut[label_id]) if self._lut is not None else int(label_id)

    def label_of(self, shown: int) -> int:
        """The nucleus of an id in the population layers; 0 for none."""
        if self._lut is None:
            return int(shown)
        ids = self.table.data.index.to_numpy()
        return int(ids[shown - 1]) if 0 < shown <= len(ids) else 0

    def _add_layers(self) -> None:
        """The population layers: the cells, and the nuclei that have none
        (uint16 for napari's colour table; larger ids renumbered)."""
        from napari.utils import DirectLabelColormap

        top = int(max(self.cells.max(initial=0), self.nuclei.max(initial=0)))
        self._lut = None
        if top > np.iinfo(np.uint16).max:
            ids = self.table.data.index.to_numpy()
            if len(ids) >= np.iinfo(np.uint16).max:
                raise ValueError('More nuclei than a uint16 colour table holds')
            self._lut = np.zeros(top + 1, np.uint16)
            self._lut[ids] = np.arange(1, len(ids) + 1)
        for name, labels in ((NUCLEI_LAYER, self.nuclei), (CELLS_LAYER, self.cells)):
            shown = (self._lut[labels] if self._lut is not None
                     else labels.astype(np.uint16, copy=False))
            if name in self.viewer.layers:
                self.viewer.layers.remove(name)
            layer = self.viewer.add_labels(
                shown, name=name, scale=self.spacing, opacity=0.6,
                colormap=DirectLabelColormap(color_dict={None: 'transparent',
                                                         0: 'transparent'}))
            layer._update_thumbnail = lambda: None            # napari 3D thumbnail bug
            # napari's label picker selects too
            layer.events.selected_label.connect(
                lambda _event, picked=layer: self._label_picked(int(picked.selected_label)))
        if SPHERES_LAYER in self.viewer.layers:
            self.viewer.layers.remove(SPHERES_LAYER)
        self._centres = self.table.data[['nuc_z_um', 'nuc_y_um', 'nuc_x_um']].to_numpy(float)
        self.viewer.add_points(
            self._centres, name=SPHERES_LAYER, symbol='disc', shading='spherical',
            size=2 * self.sphere_radius.value(), border_width=0,
            face_color=np.zeros((len(self._centres), 4)), out_of_slice_display=True,
            visible=False)
        # clicks in the tissue whatever layer is active; a box made again
        # (the cell re-run) replaces the callback of the one before
        callbacks = self.viewer.mouse_drag_callbacks
        for callback in [c for c in callbacks
                         if isinstance(getattr(c, '__self__', None), GatingPanel)]:
            callbacks.remove(callback)
        callbacks.append(self._clicked)

    def update_tissue(self) -> None:
        """Each visible population colours its cells, or the nucleus where
        there is no cell -- the deepest one where they nest."""
        from napari.utils import DirectLabelColormap
        from napari.utils.colormaps.standardize_color import transform_color

        names = list(self.tree.populations)
        index = self.tree.display_index()
        colours = {i: transform_color(self.tree.populations[names[i]].colour)[0]
                   for i in set(index[index >= 0].tolist())}
        data = self.table.data
        ids, has_cell = data.index.to_numpy(), data['has_cell'].to_numpy(bool)
        tables = {CELLS_LAYER: {None: 'transparent', 0: 'transparent'},
                  NUCLEI_LAYER: {None: 'transparent', 0: 'transparent'}}
        for row in np.flatnonzero(index >= 0):
            target = tables[CELLS_LAYER if has_cell[row] else NUCLEI_LAYER]
            target[self.display_id(ids[row])] = colours[index[row]]
        for name, table in tables.items():
            if name in self.viewer.layers:
                self.viewer.layers[name].colormap = DirectLabelColormap(color_dict=table)
        if SPHERES_LAYER in self.viewer.layers:
            faces = np.zeros((len(ids), 4))
            for row in np.flatnonzero(index >= 0):
                faces[row] = colours[index[row]]
            self.viewer.layers[SPHERES_LAYER].face_color = faces

    def _spheres(self) -> bool:
        return self.tissue_view.currentText() == 'spheres'

    def _view_changed(self, *_: Any) -> None:
        """Labels or spheres in the tissue."""
        spheres = self._spheres()
        for name in (CELLS_LAYER, NUCLEI_LAYER):
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = not spheres
        if SPHERES_LAYER in self.viewer.layers:
            self.viewer.layers[SPHERES_LAYER].visible = spheres
        self.sphere_radius.setEnabled(spheres)

    def _radius_changed(self, radius: float) -> None:
        if SPHERES_LAYER in self.viewer.layers:
            self.viewer.layers[SPHERES_LAYER].size = 2 * float(radius)

    def _sphere_at(self, position_um: np.ndarray) -> int:
        """The nucleus whose sphere holds *position_um*, nearest centre; 0."""
        distance = np.linalg.norm(self._centres - position_um, axis=1)
        nearest = int(np.nanargmin(distance)) if np.isfinite(distance).any() else -1
        if nearest < 0 or distance[nearest] > self.sphere_radius.value():
            return 0
        return int(self.table.data.index[nearest])

    def _clicked(self, viewer: Any, event: Any):
        """A click (no drag) in 2D -- unless the active layer is busy with
        clicks of its own (drawing a region, painting, selecting shapes)."""
        active = self.viewer.layers.selection.active
        if self.viewer.dims.ndisplay != 2 or getattr(active, 'mode', 'pan_zoom') != 'pan_zoom':
            return
        start = np.asarray(getattr(event, 'pos', (0, 0)), float)
        yield
        while event.type == 'mouse_move':
            yield
        if np.abs(np.asarray(getattr(event, 'pos', (0, 0)), float) - start).max() > 5:
            return
        self.on_tissue_click(np.asarray(event.position, float))

    def on_tissue_click(self, position_world: Sequence[float]) -> None:
        """What was clicked in the tissue (world coordinates, um): mark it,
        or -- picking -- add it to / remove it from the picked population."""
        position = np.asarray(list(position_world)[-3:], float)
        voxel = tuple(int(round(p / s)) for p, s in zip(position, self.spacing))
        label = 0
        if self._spheres():
            label = self._sphere_at(position)
        elif all(0 <= v < n for v, n in zip(voxel, self.cells.shape)):
            # a nucleus first: cell masks can spread over other nuclei
            label = int(self.nuclei[voxel]) or int(self.cells[voxel])
        picking = self.pick_btn.isChecked() and self._picking in self.tree.populations
        if not label or label not in self.table.data.index:
            if not picking:
                self.unselect()
            self.info.setText('No nucleus there.' if picking
                              else 'No nucleus there; nothing selected.')
            return
        if picking:
            self._toggle_pick(label)
        else:
            self.show_object(label, centre=False)

    def _label_picked(self, shown: int) -> None:
        """napari's label picker on a population layer: select that nucleus."""
        label = self.label_of(shown)
        if label in self.table.data.index:
            self.show_object(label, centre=False)
        else:
            self.unselect()

    def mark(self, label_id: int) -> None:
        """Ring the dot of a nucleus in both plots; say what it is."""
        self.marked = label_id
        for view in self.plots:
            view.mark(label_id)
        data = self.table.data
        row = data.index.get_loc(label_id)
        holding = [n for n in self.tree.populations
                   if n != g.ROOT and self.tree.members(n)[row]]
        values = []
        for view in self.plots:
            for chooser in (view.x, view.y):
                value = data.iloc[row][chooser.column]
                if f'{chooser.column} = ' not in ' '.join(values):
                    values.append(f'{chooser.column} = {value:.4g}')
        self.info.setText(f'Nucleus {label_id} ({data.iloc[row]["class"]}); populations: '
                          f'{", ".join(holding) or "none"}; ' + ', '.join(values))

    def show_marks(self, view: PlotView) -> None:
        view.mark(self.marked)

    def _labels_boxes(self, label_id: int) -> Tuple[np.ndarray, List[Any]]:
        from scipy import ndimage

        kind = 'cells' if self.table.data.at[label_id, 'has_cell'] else 'nuclei'
        if kind not in self._boxes:
            self._boxes[kind] = ndimage.find_objects(getattr(self, kind))
        return getattr(self, kind), self._boxes[kind]

    def show_object(self, label_id: int, centre: bool = True) -> None:
        """Select a nucleus: outline its cell (or itself) in napari, ring its
        dot in both plots; *centre*: napari goes to it (a dot click)."""
        import review_highlight

        row = self.table.data.loc[label_id]
        position = np.array([row['nuc_z_um'], row['nuc_y_um'], row['nuc_x_um']], float)
        if centre:
            self.viewer.dims.set_point(0, position[0])
            self.viewer.camera.center = (0.0, position[1], position[2])
        labels, boxes = self._labels_boxes(label_id)
        review_highlight.show_labels(self.viewer, labels, [label_id], boxes, self.spacing,
                                     centre=position / np.asarray(self.spacing))
        self.mark(label_id)

    def unselect(self) -> None:
        """No nucleus selected: no rings in the plots, no outline in napari."""
        import review_highlight

        self.marked = None
        for view in self.plots:
            view.mark(None)
        review_highlight.hide(self.viewer)
        self.info.setText('Nothing selected.')

    # -- populations from the tissue --------------------------------------------
    def _parent(self) -> str:
        names = self._selected()
        return names[0] if len(names) == 1 else g.ROOT

    def _region_layer(self) -> Any:
        if REGION_LAYER in self.viewer.layers:
            layer = self.viewer.layers[REGION_LAYER]
        else:
            layer = self.viewer.add_shapes(ndim=3, name=REGION_LAYER, edge_color='#ffffff',
                                           face_color=[1.0, 1.0, 1.0, 0.1], edge_width=0.5)
        self.viewer.layers.selection.active = layer
        layer.mode = 'add_polygon'
        self.info.setText('Draw the region (click the corners, double-click to close), '
                          'then Make region.')
        return layer

    def _make_region(self) -> Optional[str]:
        layer = self.viewer.layers[REGION_LAYER] if REGION_LAYER in self.viewer.layers else None
        if layer is None or not len(layer.data):
            self.info.setText(f"Draw a polygon in the '{REGION_LAYER}' layer first.")
            return None
        corners = np.asarray(layer.data[-1], float)
        low, high = (spin.value() for spin in self.region_z)
        whole = low <= 0 and high >= self.region_z[1].maximum()
        condition = g.TissueRegionGate([(float(a), float(b)) for a, b in corners[:, -2:]],
                                       None if whole else (low, high))
        self._tissue_clicks()
        return self._add_named(self._parent(), condition,
                               f'Region {len(self.tree.populations)}')

    def _tissue_clicks(self) -> None:
        """Clicks back to the tissue: the region layer stops drawing."""
        if REGION_LAYER in self.viewer.layers:
            self.viewer.layers[REGION_LAYER].mode = 'pan_zoom'
        self.viewer.layers.selection.active = self.viewer.layers[CELLS_LAYER]

    def _pick_toggled(self, on: bool) -> None:
        if not on:
            self._picking = None
            return
        self._tissue_clicks()
        names = self._selected()
        if (len(names) == 1
                and isinstance(self.tree.populations[names[0]].condition, g.PickedGate)):
            self._picking = names[0]
        else:
            self._picking = self._add_named(g.ROOT, g.PickedGate([]),
                                            f'Picked {len(self.tree.populations)}')
        if self._picking is None:
            self.pick_btn.setChecked(False)
        else:
            self.info.setText(f"Picking into '{self._picking}': click cells in the tissue.")

    def _toggle_pick(self, label_id: int) -> None:
        name = self._picking
        ids = list(self.tree.populations[name].condition.ids)
        ids = [i for i in ids if i != label_id] if label_id in ids else ids + [label_id]
        self.tree.update(name, g.PickedGate(ids))
        self.refresh(keep=[name])
        self.info.setText(f"'{name}': {len(ids)} picked")

    def _add_named(self, parent: str, condition: Any, default: str) -> Optional[str]:
        name = self.name_prompt(default)
        if not name:
            return None
        try:
            self.tree.add(name, parent, condition)
        except ValueError as error:
            self.info.setText(str(error))
            return None
        self.refresh(keep=[name])
        return name

    # -- files ------------------------------------------------------------------------
    def _stamped(self, what: str, suffix: str) -> Path:
        from datetime import datetime

        return self.out_dir / f'{self.stem}_{what}_{datetime.now():%Y%m%d_%H%M%S}{suffix}'

    def save_gates(self, path) -> Path:
        """The populations as JSON (:meth:`gating.GatingTree.to_json`)."""
        import json

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.tree.to_json(), indent=1))
        return path

    def load_gates(self, path) -> List[str]:
        """Populations saved before (this or another sample); the columns
        the table lacks (their gates are left out)."""
        import json

        missing = self._set_gates(json.loads(Path(path).read_text()))
        self.info.setText(f'Gates loaded from {Path(path).name}'
                          + (f'; left out (no column): {", ".join(missing)}' if missing
                             else ''))
        return missing

    def _set_gates(self, data: Dict[str, Any]) -> List[str]:
        """The populations of :meth:`gating.GatingTree.to_json`; the columns
        the table lacks."""
        tree, missing = g.GatingTree.from_json(data, self.table.data)
        for view in self.plots:
            for name in list(view.rois):
                view.drop_gate(name)
        self.tree = tree
        self.refresh(keep=[])
        return missing

    # -- sessions ------------------------------------------------------------------
    def state(self) -> Dict[str, Any]:
        """The box: populations, plots, tissue view, regions (a session)."""
        regions = (self.viewer.layers[REGION_LAYER].data
                   if REGION_LAYER in self.viewer.layers else [])
        return {'gates': self.tree.to_json(), 'plots': [view.state() for view in self.plots],
                'background': self.background.currentText(),
                'tissue_view': self.tissue_view.currentText(),
                'sphere_radius': float(self.sphere_radius.value()),
                'image_width': int(self.image_width.value()),
                'tissue_scale': int(self.tissue_scale.value()),
                'regions': [np.asarray(r, float).tolist() for r in regions],
                'region_z': [float(spin.value()) for spin in self.region_z]}

    def restore(self, state: Dict[str, Any]) -> List[str]:
        """The box of :meth:`state`; what this sample's table lacks."""
        problems = [f'no column {c}: its gates left out'
                    for c in self._set_gates(state.get('gates', {}))]
        for view, entry in zip(self.plots, state.get('plots', [])):
            problems += view.restore(entry)
        for key, combo in (('background', self.background), ('tissue_view', self.tissue_view)):
            if state.get(key) is not None:
                combo.setCurrentText(state[key])
        for key, spin in (('sphere_radius', self.sphere_radius),
                          ('image_width', self.image_width), ('tissue_scale', self.tissue_scale)):
            if state.get(key) is not None:
                spin.setValue(state[key])
        for spin, value in zip(self.region_z, state.get('region_z', [])):
            spin.setValue(float(value))
        if state.get('regions'):
            layer = self._region_layer()
            layer.data = []
            layer.add([np.asarray(r, float) for r in state['regions']], shape_type='polygon')
            self._tissue_clicks()
        self.info.setText('Session restored' + (f' -- {len(problems)} notes' if problems else ''))
        return problems

    def save_session(self, path) -> Path:
        """Inputs and mask (:attr:`context`), the box and napari's display
        as a session file (:mod:`cytometry_session`)."""
        import cytometry_session

        return cytometry_session.write_session(
            path, {**self.context, 'panel': self.state(),
                   'viewer': cytometry_session.viewer_state(self.viewer)})

    def export(self, paths: Dict[str, Path]) -> Dict[str, Path]:
        """Notebook I's export into *paths* (:func:`population_table.export_paths`):
        the table with a column per population, the gates, the summary per
        population and the session."""
        written = pt.export(self.table, self.tree, self.out_dir, self.stem, paths=paths)
        if 'session' in paths:
            written['session'] = self.save_session(paths['session'])
        return written

    def export_settings(self) -> Dict[str, Any]:
        """What the run record keeps of an export: the populations, the
        inputs and the nucleus mask."""
        return {'populations': list(self.tree.populations), **self.context}

    def _save_session_dialog(self) -> None:
        from qtpy.QtWidgets import QFileDialog

        default = self.out_dir / f'{self.stem}_session.json'
        path, _ = QFileDialog.getSaveFileName(None, 'Save session', str(default),
                                              'JSON (*.json)')
        if path:
            self.info.setText(f'Saved {self.save_session(path)}')

    def save_plot_image(self, index: int, path, width: int = 1600) -> Path:
        """A plot as PNG (*width* pixels wide) or SVG, by the suffix."""
        import pyqtgraph.exporters as exporters

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        item = self.plots[index].plot.getPlotItem()
        if path.suffix.lower() == '.svg':
            exporters.SVGExporter(item).export(str(path))
        else:
            exporter = exporters.ImageExporter(item)
            exporter.parameters()['width'] = int(width)
            exporter.export(str(path))
        return path

    def save_tissue_image(self, path, scale: int = 2) -> Path:
        """The napari canvas as it shows now (2D or 3D), *scale* x screen."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.viewer.screenshot(str(path), canvas_only=True, scale=scale, flash=False)
        return path

    def _save_plot(self, index: int) -> None:
        from qtpy.QtWidgets import QFileDialog

        default = self._stamped(f'plot{index + 1}', '.png')
        path, _ = QFileDialog.getSaveFileName(None, 'Save plot', str(default),
                                              'PNG (*.png);;SVG (*.svg)')
        if path:
            self.info.setText(f'Saved {self.save_plot_image(index, path, self.image_width.value())}')

    def _save_tissue_dialog(self) -> None:
        from qtpy.QtWidgets import QFileDialog

        default = self._stamped('tissue', '.png')
        path, _ = QFileDialog.getSaveFileName(None, 'Save tissue image', str(default),
                                              'PNG (*.png)')
        if path:
            self.info.setText(f'Saved {self.save_tissue_image(path, self.tissue_scale.value())}')

    def _save_gates_dialog(self) -> None:
        from qtpy.QtWidgets import QFileDialog

        default = self.out_dir / f'{self.stem}_gates.json'
        path, _ = QFileDialog.getSaveFileName(None, 'Save gates', str(default), 'JSON (*.json)')
        if path:
            self.info.setText(f'Saved {self.save_gates(path)}')

    def _load_gates_dialog(self) -> None:
        from qtpy.QtWidgets import QFileDialog

        path, _ = QFileDialog.getOpenFileName(None, 'Load gates', str(self.out_dir),
                                              'JSON (*.json)')
        if path:
            self.load_gates(path)

    # -- tree ------------------------------------------------------------------
    def _selected(self) -> List[str]:
        names = [item.text(0) for item in self.tree_view.selectedItems()]
        current = self.tree_view.currentItem()
        if not names and current is not None:
            names = [current.text(0)]
        return [n for n in self.tree.populations if n in names]

    def _rebuild(self, keep: Sequence[str]) -> None:
        view = self.tree_view
        view.blockSignals(True)
        view.clear()
        items: Dict[str, QTreeWidgetItem] = {}
        for name, population in self.tree.populations.items():
            item = QTreeWidgetItem([name, str(self.tree.count(name)),
                                    f'{self.tree.percent_of_parent(name):.1f} %'])
            item.setIcon(0, _swatch(population.colour))
            if population.parent is not None:
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(0, Qt.Checked if population.visible else Qt.Unchecked)
                items[population.parent].addChild(item)
            else:
                view.addTopLevelItem(item)
            items[name] = item
        view.expandAll()
        for name in keep:
            if name in items:
                items[name].setSelected(True)
                view.setCurrentItem(items[name])
        view.blockSignals(False)

    def refresh(self, changed: Sequence[str] = (), source: Optional[PlotView] = None,
                keep: Optional[Sequence[str]] = None) -> None:
        """After any change of the populations: tree, plots and tissue.
        *changed*: gates whose drawn shapes other plots make again."""
        self._rebuild(self._selected() if keep is None else keep)
        names = list(self.tree.populations)
        for view in self.plots:
            if view is not source:
                for name in changed:
                    view.drop_gate(name)
            view.set_populations(names)
            view.redraw()
        self.update_tissue()

    def new_population(self, parent: str, condition: Any, view: PlotView) -> Optional[str]:
        """A gate drawn in *view* as a named population."""
        default = f'Gate {len(self.tree.populations)}'
        name = self.name_prompt(default)
        if not name:
            return None
        try:
            self.tree.add(name, parent, condition)
        except ValueError as error:
            view.note.setText(str(error))
            return None
        self.refresh(keep=[name])
        return name

    def on_item_clicked(self, item: QTreeWidgetItem, column: int = 0) -> None:
        """Show the clicked population in the plot used last."""
        view = self.plots[self.last_plot]
        view.population.setCurrentText(item.text(0))
        self.last_plot = view.index

    def _item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        name = item.text(0)
        if column == 0 and name in self.tree.populations and name != g.ROOT:
            visible = item.checkState(0) == Qt.Checked
            if self.tree.populations[name].visible != visible:
                self.tree.populations[name].visible = visible
                for view in self.plots:
                    view.redraw()
                self.update_tissue()

    def _rename(self) -> None:
        names = [n for n in self._selected() if n != g.ROOT]
        if len(names) != 1:
            return
        new = self.name_prompt(names[0])
        if new and new != names[0]:
            try:
                self.tree.rename(names[0], new)
            except ValueError as error:
                log.warning('%s', error)
                return
            for view in self.plots:
                if view.population.currentText() == names[0]:
                    view.population.blockSignals(True)
                    view.population.addItem(new)
                    view.population.setCurrentText(new)
                    view.population.blockSignals(False)
                if names[0] in view.rois:
                    view.rois[new] = view.rois.pop(names[0])
            self.refresh(keep=[new])

    def _recolour(self) -> None:
        names = [n for n in self._selected() if n != g.ROOT]
        if not names:
            return
        colour = self.colour_prompt(self.tree.populations[names[0]].colour)
        if colour:
            for name in names:
                self.tree.populations[name].colour = colour
            self.refresh(changed=names, keep=names)

    def _delete(self) -> None:
        names = [n for n in self._selected() if n != g.ROOT]
        removed: List[str] = []
        for name in names:
            if name in self.tree.populations:
                removed += self.tree.remove(name)
        if removed:
            self.refresh(changed=removed, keep=[])

    def _combine(self) -> None:
        names = [n for n in self._selected() if n != g.ROOT]
        op = self.combine_op.currentText()
        if (op == 'not' and len(names) != 1) or (op != 'not' and len(names) < 2):
            return
        default = f'not {names[0]}' if op == 'not' else f' {op} '.join(names)
        name = self.name_prompt(default)
        if not name:
            return
        try:
            self.tree.add(name, None, g.CombineGate(op, names))
        except ValueError as error:
            log.warning('%s', error)
            return
        self.refresh(keep=[name])

    def add_to_viewer(self, area: str = 'right'):
        """Dock the box in the viewer."""
        self.viewer.window.add_dock_widget(self.widget, name='Gating', area=area)
        return self.widget
