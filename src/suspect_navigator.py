"""SuspectNavigator: walk the labels the ranker finds most suspect.

A napari dock of notebook E+_repair_labels' review: the ranker's suspects
or the labels failing a rule-based check (:mod:`label_checks`).  The list comes from
:func:`label_suspects.ranked_with_random` -- the suspects by score (or by the
probability of one kind), with every tenth place a label drawn at random, so a
window of the list also gives an unbiased error rate.  *Previous* / *Next*
step through it; the label under review is outlined like in every review of
notebooks F and G (:mod:`review_highlight`) and its probabilities stand in the
status line.  *Add to crop selection* hands the label to the crop-repair
widget's selection.  The ``suspects`` points layer shows the first
:data:`POINTS_SHOWN` places of the list, coloured by the value that ordered
it.  The navigator only reads: it never edits the labels.
"""

from __future__ import annotations

import logging
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from qtpy.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget,
)
from scipy import ndimage as ndi

import label_suspects
import review_highlight

logger = logging.getLogger(__name__)

POINTS_LAYER = "suspects"
KIND_ALL = "all"
KIND_CHOICES = (KIND_ALL,) + tuple(label_suspects.KINDS)
POINTS_SHOWN = 500          # places of the list drawn as points
POINT_SIZE_UM = 8.0
WINDOW_UM = 30.0            # look for a label this far around its centroid first
NO_TARGET_TIP = ("Start the crop repair first (4. REPAIR, Mode: Crops); the list "
                 "connects to it.")

Box = Tuple[slice, ...]


class SuspectNavigator(QWidget):
    """Previous / Next through the suspects, with a kind filter.

    Parameters
    ----------
    viewer : napari.Viewer
    labels : np.ndarray
        ``(Z, Y, X)`` labels the suspects were scored on.
    suspects : pd.DataFrame
        :func:`label_suspects.score` or :func:`label_suspects.read_suspects`
        output (``label_id``, ``centroid_z / y / x`` in voxels, ``p_<kind>``,
        ``score``).
    spacing : sequence of float
        Voxel size ``(z, y, x)`` in um; the labels' layer is placed with it.
    add_to_selection : callable, optional
        Called with the current label id by *Add to crop selection*; without
        it the button is disabled.
    """

    def __init__(self, viewer, labels: np.ndarray, suspects: pd.DataFrame,
                 spacing: Sequence[float],
                 add_to_selection: Optional[Callable[[int], None]] = None) -> None:
        super().__init__()
        self.viewer = viewer
        self.labels = labels
        self.suspects = suspects.reset_index(drop=True)
        self.spacing = tuple(float(s) for s in spacing)
        self._add_to_selection = add_to_selection
        self._boxes: Optional[List[Optional[Box]]] = None   # find_objects, if needed
        self._order = self.suspects.iloc[:0]
        self._values = np.zeros(0)
        self.position = 0
        self._build()
        self._reorder()

    # -- widget
    def _build(self) -> None:
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Kind:"))
        self.kind_box = QComboBox()
        self.kind_box.addItems(KIND_CHOICES)
        self.kind_box.setToolTip("Order the labels by the chance of one kind of "
                                 "error instead of the combined score")
        self.kind_box.currentTextChanged.connect(lambda _: self._reorder())
        row.addWidget(self.kind_box)
        layout.addLayout(row)

        row = QHBoxLayout()
        self.previous_button = QPushButton("Previous")
        self.previous_button.clicked.connect(self.previous)
        self.next_button = QPushButton("Next")
        self.next_button.clicked.connect(self.next)
        row.addWidget(self.previous_button)
        row.addWidget(self.next_button)
        layout.addLayout(row)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self.add_button = QPushButton("Add to crop selection")
        self.add_button.clicked.connect(self._add_current)
        layout.addWidget(self.add_button)
        layout.addStretch()
        self._update_add_button()

    def _update_add_button(self) -> None:
        wired = self._add_to_selection is not None
        self.add_button.setEnabled(wired and self.current() > 0)
        self.add_button.setToolTip(
            "Add this label to the crop-repair selection" if wired else NO_TARGET_TIP)

    def set_add_to_selection(self,
                             add_to_selection: Optional[Callable[[int], None]]) -> None:
        """Connect (or disconnect, with None) the crop selection."""
        self._add_to_selection = add_to_selection
        self._update_add_button()

    # -- the list
    @property
    def kind(self) -> Optional[str]:
        """The chosen kind, None for ``all``."""
        text = self.kind_box.currentText()
        return None if text == KIND_ALL else text

    def _reorder(self) -> None:
        """Rebuild the list for the chosen kind and start at its top."""
        kind = self.kind
        if len(self.suspects):
            self._order = label_suspects.ranked_with_random(self.suspects, kind=kind)
        else:
            self._order = self.suspects.assign(role=pd.Series(dtype=object))
        column = "score" if kind is None else f"p_{kind}"
        self._values = (self._order[column].to_numpy(np.float64)
                        if len(self._order) else np.zeros(0))
        self._draw_points()
        self.set_position(0)

    def _draw_points(self) -> None:
        """The first places of the list as points, coloured by the ordering value."""
        shown = self._order.iloc[:POINTS_SHOWN]
        centres = (shown[list(label_suspects.CENTROIDS)].to_numpy(np.float64)
                   * np.asarray(self.spacing))
        values = np.nan_to_num(self._values[:POINTS_SHOWN])
        if not len(values):                   # nothing to colour
            if POINTS_LAYER in self.viewer.layers:
                self.viewer.layers[POINTS_LAYER].data = np.empty((0, 3))
            return
        features = pd.DataFrame({"value": values})
        top = float(values.max()) if len(values) else 1.0
        limits = (0.0, top if top > 0 else 1.0)
        if POINTS_LAYER in self.viewer.layers:
            layer = self.viewer.layers[POINTS_LAYER]
            layer.data = centres
            layer.features = features
            layer.face_color = "value"
            layer.face_contrast_limits = limits
            return
        self.viewer.add_points(
            centres, name=POINTS_LAYER, features=features, face_color="value",
            face_colormap="magma", face_contrast_limits=limits, size=POINT_SIZE_UM,
            border_width=0, out_of_slice_display=True,
            blending="translucent_no_depth")

    # -- walking
    def current(self) -> int:
        """Id of the label under review; 0 when the list is empty."""
        if not len(self._order):
            return 0
        return int(self._order["label_id"].iloc[self.position])

    def set_position(self, position: int) -> None:
        """Go to place *position* (0-based, clipped to the list)."""
        last = max(len(self._order) - 1, 0)
        self.position = min(max(int(position), 0), last)
        empty = not len(self._order)
        self.previous_button.setEnabled(not empty and self.position > 0)
        self.next_button.setEnabled(not empty and self.position < last)
        self._update_add_button()
        if empty:
            self.status.setText("No suspects")
            review_highlight.hide(self.viewer)
            return
        self.status.setText(self._status_text())
        self._highlight()

    def next(self) -> None:
        """The next place of the list."""
        self.set_position(self.position + 1)

    def previous(self) -> None:
        """The previous place of the list."""
        self.set_position(self.position - 1)

    def _status_text(self) -> str:
        row = self._order.iloc[self.position]
        kinds = "  ".join(f"{kind} {row[f'p_{kind}']:.2f}"
                          for kind in label_suspects.KINDS)
        text = (f"{self.position + 1}/{len(self._order)}  id {int(row['label_id'])}"
                f"  score {row['score']:.2f}  {kinds}")
        note = row.get("note")                   # why a rule-based check lists it
        if isinstance(note, str) and note:
            text += f"  -- {note}"
        return text + ("  [random]" if row["role"] == "random" else "")

    def _add_current(self) -> None:
        if self._add_to_selection is not None and self.current() > 0:
            self._add_to_selection(self.current())

    # -- highlight
    def _highlight(self) -> None:
        label_id = self.current()
        row = self._order.iloc[self.position]
        centre = tuple(float(row[name]) for name in label_suspects.CENTROIDS)
        boxes = self._boxes_for(label_id, centre)
        review_highlight.show_labels(self.viewer, self.labels, [label_id], boxes,
                                     self.spacing, centre=None)

    def _boxes_for(self, label_id: int,
                   centre: Tuple[float, float, float]) -> List[Optional[Box]]:
        """Bounding boxes in the form :func:`review_highlight.show_labels` reads
        (label ``i`` at ``i - 1``); only *label_id*'s is filled in unless a
        whole-volume pass was needed."""
        if self._boxes is not None:
            return self._boxes
        box = self._local_box(label_id, centre)
        if box is None:                       # large or off-centre label
            self._boxes = ndi.find_objects(self.labels)
            return self._boxes
        boxes: List[Optional[Box]] = [None] * label_id
        boxes[label_id - 1] = box
        return boxes

    def _local_box(self, label_id: int,
                   centre: Tuple[float, float, float]) -> Optional[Box]:
        """Box of *label_id* from a window around its centroid; None when the
        label is not wholly inside it (or not there at all)."""
        shape = self.labels.shape
        half = [int(np.ceil(WINDOW_UM / s)) for s in self.spacing]
        window = tuple(slice(max(0, int(round(c)) - h),
                             min(n, int(round(c)) + h + 1))
                       for c, h, n in zip(centre, half, shape))
        found = np.nonzero(self.labels[window] == label_id)
        if not found[0].size:
            return None
        box = []
        for axis, (indices, part) in enumerate(zip(found, window)):
            start, stop = int(indices.min()) + part.start, int(indices.max()) + 1 + part.start
            cut_low = part.start > 0 and start == part.start
            cut_high = part.stop < shape[axis] and stop == part.stop
            if cut_low or cut_high:
                return None
            box.append(slice(start, stop))
        return tuple(box)
