"""Placing the centres of a split in napari -- shared by notebook F's review
and notebook G's Seeds box.

The nucleus to split shows yellow; each centre clicked in the viewer (a
points layer) takes the class chosen in the controls, and the preview shows
the pieces the centres make (:func:`label_split.split_mask`: along the neck,
or to the nearest centre) in the class colours.  *Apply split* hands the
centres, their classes and the cut to the owner, which splits; *Cancel*
drops them.
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import class_colors
import label_split

SPLIT_CENTRES_LAYER = 'split_centres'
SPLIT_PREVIEW_LAYER = '_split_preview'
# Centres and pieces in the class colours of the predictions and nuclei
# layers; several pieces of one class in shades of it; the nucleus yellow
# until its centres divide it
SPLIT_COLORS = {True: np.array(class_colors.POSITIVE_RGBA),     # napari points
                False: np.array(class_colors.NEGATIVE_RGBA)}    # take arrays
SPLIT_SHADES = (1.0, 0.65, 0.85, 0.5)
UNDIVIDED = 255


def piece_colormap(positive: List[bool]) -> 'DirectLabelColormap':
    """Preview colours: piece k (1..n) in the class of its centre."""
    from napari.utils import DirectLabelColormap

    colors = {None: 'transparent', 0: 'transparent', UNDIVIDED: 'yellow'}
    count = {True: 0, False: 0}
    for piece, p in enumerate(positive, 1):
        shade = SPLIT_SHADES[count[p] % len(SPLIT_SHADES)]
        count[p] += 1
        r, g, b, _ = SPLIT_COLORS[p]
        colors[piece] = (r * shade, g * shade, b * shade, 1.0)
    return DirectLabelColormap(color_dict=colors)


class SplitControls:
    """The controls of a split and its two layers.

    Parameters
    ----------
    viewer : napari.Viewer
    spacing : sequence of float
        Voxel size (z, y, x) in um.
    on_apply : callable
        ``on_apply(centres, positive, cut)`` with the centres in voxels of
        the volume, the class of each (True positive) and ``'neck'`` or
        ``'nearest'``; returns an error text to show (the split stays open)
        or None (the split ends).
    on_cancel : callable
        Called after *Cancel* ended the split.
    """

    def __init__(self, viewer, spacing: Sequence[float],
                 on_apply: Callable[[np.ndarray, List[bool], str], Optional[str]],
                 on_cancel: Callable[[], None]):
        self.viewer = viewer
        self.spacing = tuple(float(v) for v in spacing)
        self.on_apply, self.on_cancel = on_apply, on_cancel
        self.label_id: Optional[int] = None
        self._region: Optional[Tuple[slice, ...]] = None
        self._mask: Optional[np.ndarray] = None
        self.box = self._panel()

    # -- panel ------------------------------------------------------------
    def _panel(self) -> Any:
        from qtpy.QtWidgets import (QButtonGroup, QHBoxLayout, QLabel, QPushButton,
                                    QVBoxLayout, QWidget)

        box = QWidget()
        column = QVBoxLayout()
        column.setContentsMargins(0, 4, 0, 4)
        hint = QLabel("Click the centre of each nucleus in the viewer, inside the "
                      "coloured cell. Class of the next centre (in select mode: "
                      "of the selected centres):")
        hint.setWordWrap(True)
        column.addWidget(hint)

        def toggles(*names):
            row, group, buttons = QHBoxLayout(), QButtonGroup(box), []
            for name in names:
                button = QPushButton(name)
                button.setCheckable(True)
                group.addButton(button)
                row.addWidget(button)
                buttons.append(button)
            buttons[0].setChecked(True)
            column.addLayout(row)
            return buttons

        self.pos_btn, self.neg_btn = toggles("Positive", "Negative")
        for button, style in ((self.pos_btn, class_colors.POSITIVE_BUTTON),
                              (self.neg_btn, class_colors.NEGATIVE_BUTTON)):
            button.setStyleSheet(f"QPushButton {{ {style} }}"
                                 " QPushButton:checked { border: 3px solid yellow; }")
        self.pos_btn.clicked.connect(lambda: self.set_class(True))
        self.neg_btn.clicked.connect(lambda: self.set_class(False))
        self.neck_btn, self.nearest_btn = toggles("Cut along the neck",
                                                  "Nearest centre")
        self.neck_btn.setToolTip("Pieces part where the merged nuclei narrow")
        self.nearest_btn.setToolTip("Each voxel to the nearest centre: a straight\n"
                                    "cut halfway between the centres")
        for button in (self.neck_btn, self.nearest_btn):
            button.clicked.connect(self.update_preview)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        column.addWidget(self.status)
        row = QHBoxLayout()
        self.apply_btn = QPushButton("Apply split")
        self.apply_btn.clicked.connect(self.apply)
        row.addWidget(self.apply_btn)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.cancel)
        row.addWidget(self.cancel_btn)
        column.addLayout(row)
        box.setLayout(column)
        box.setVisible(False)
        return box

    # -- the split ----------------------------------------------------------
    def start(self, label_id: int, region: Tuple[slice, ...], mask: np.ndarray) -> None:
        """Place centres for nucleus *label_id*: *mask* its voxels in
        *region* (a box of the volume)."""
        viewer = self.viewer
        self.end()
        self.label_id, self._region, self._mask = int(label_id), tuple(region), mask
        translate = tuple(s.start * v for s, v in zip(self._region, self.spacing))
        viewer.add_labels(mask.astype(np.uint8) * UNDIVIDED, name=SPLIT_PREVIEW_LAYER,
                          scale=self.spacing, translate=translate, opacity=0.6,
                          colormap=piece_colormap([]))
        layer = viewer.add_points(
            np.empty((0, 3)), name=SPLIT_CENTRES_LAYER, scale=self.spacing,
            features=pd.DataFrame({'positive': np.zeros(0, bool)}), size=3,
            face_color=SPLIT_COLORS[True], border_color='white', border_width=0.5)
        layer.events.data.connect(self._on_centres)
        self.set_class(True)
        self.neck_btn.setChecked(True)
        layer.mode = 'add'
        viewer.layers.selection.active = layer
        self.box.setVisible(True)
        self.update_preview()

    def _layer(self):
        return self.viewer.layers[SPLIT_CENTRES_LAYER]

    def set_class(self, positive: bool) -> None:
        """Class of the next centres; in select mode also of the selected
        ones (napari selects each centre just added: not those)."""
        self.pos_btn.setChecked(positive)
        self.neg_btn.setChecked(not positive)
        if self.label_id is None:
            return
        layer = self._layer()
        layer.feature_defaults = {'positive': positive}
        selected = sorted(layer.selected_data) if layer.mode == 'select' else []
        if selected:
            features = layer.features.copy()
            features.loc[selected, 'positive'] = positive
            layer.features = features
        layer.current_face_color = SPLIT_COLORS[positive]
        self._color_centres()
        self.update_preview()

    def _color_centres(self) -> None:
        layer = self._layer()
        if len(layer.data):
            layer.face_color = np.array([SPLIT_COLORS[bool(p)]
                                         for p in layer.features['positive']])

    def _on_centres(self, event=None) -> None:
        """A centre added, moved or removed: recolour, show the new pieces."""
        if str(getattr(event, 'action', 'added')) in ('adding', 'changing', 'removing'):
            return
        self._color_centres()
        self.update_preview()

    def cut(self) -> str:
        return 'nearest' if self.nearest_btn.isChecked() else 'neck'

    def update_preview(self) -> None:
        """The pieces the placed centres make, or why they make none."""
        if self.label_id is None:
            return
        layer = self._layer()
        offset = np.array([s.start for s in self._region])
        centres = np.asarray(layer.data, float).reshape(-1, 3) - offset
        preview = self.viewer.layers[SPLIT_PREVIEW_LAYER]
        try:
            pieces = label_split.split_mask(self._mask, centres, self.spacing,
                                            self.cut())
        except ValueError as error:
            preview.data = self._mask.astype(np.uint8) * UNDIVIDED
            self.status.setText(f"Label {self.label_id}: {error}")
            self.apply_btn.setEnabled(False)
            return
        positive = [bool(p) for p in layer.features['positive']]
        preview.colormap = piece_colormap(positive)
        preview.data = pieces.astype(np.uint8)     # a few pieces; napari wants 8 bit
        um3 = float(np.prod(self.spacing))
        sizes = np.bincount(pieces.ravel(), minlength=len(centres) + 1)[1:] * um3
        classes = ['pos' if p else 'neg' for p in layer.features['positive']]
        self.status.setText(
            f"Label {self.label_id} -> {len(centres)} cells: " + ", ".join(
                f"{c} {s:.0f} um^3" for c, s in zip(classes, sizes)))
        self.apply_btn.setEnabled(True)

    def apply(self) -> None:
        """Hand the centres to the owner; the split ends unless it refuses."""
        if self.label_id is None:
            return
        layer = self._layer()
        error = self.on_apply(np.asarray(layer.data, float).reshape(-1, 3),
                              [bool(p) for p in layer.features['positive']],
                              self.cut())
        if error:
            self.status.setText(error)
        elif self.label_id is not None:
            self.end()

    def cancel(self) -> None:
        """Drop the centres."""
        self.end()
        self.on_cancel()

    def end(self) -> None:
        """Remove the split's layers and hide the controls."""
        for name in (SPLIT_CENTRES_LAYER, SPLIT_PREVIEW_LAYER):
            if name in self.viewer.layers:
                self.viewer.layers.remove(name)
        self.label_id, self._region, self._mask = None, None, None
        self.box.setVisible(False)
