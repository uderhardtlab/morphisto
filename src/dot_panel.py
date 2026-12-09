"""Notebook G's Dots box: protrusion dots of the cells, from candidates the
user decides in napari.

*Find candidates* finds the 3-4 um peaks of the chosen channel in the whole
volume (:mod:`dot_candidates`), their cells and features, and the decisions
made before (:class:`dot_classifier.DotLabels`, saved next to G's exports).
*Label this view* steps through the candidates in the current view, every
plane, one at a time (an orange ring on its plane): Dot, Not a dot, Back.
With *blind test* ticked, the decisions of the view only score the
classifier.  *Train* fits it, calls every candidate and shows the called
dots; *Most uncertain* steps through the 20 undecided candidates it is
least sure about.  G's export calls :meth:`DotPanel.export` -- the dots, the
measures per cell and a training pool for later samples.

The decision layers are in (plane, um, um) with scale (z spacing, 1, 1):
napari's slider steps whole planes, and a ring sits on its plane.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QHBoxLayout,
                            QLabel, QPushButton, QVBoxLayout, QWidget)

import dot_candidates as dcand
import dot_classifier as dcl

log = logging.getLogger(__name__)

CANDIDATE_LAYER = 'dot to decide'
DOT_LAYER = 'dot labels: dot'
NOT_LAYER = 'dot labels: not'
CALLED_LAYER = 'dots'
UNCERTAIN_N = 20
_DOT_UM = 3.5


class DotPanel:
    """The Dots box.

    Parameters
    ----------
    viewer : napari.Viewer
    load_channel : callable
        ``load_channel(index) -> volume`` of the image's channels.
    channel_names : sequence of str
        The channels' names, in index order.
    cells : np.ndarray
        G's cell labels.
    spacing : sequence of float
        Voxel size (z, y, x) in um.
    labels_dir : Path
        Where the decisions are saved (``<stem>_dot_labels.csv``).
    stem : str
        The image's stem.
    """

    MAX_VIEW = 150

    def __init__(self, viewer, load_channel: Callable[[int], np.ndarray],
                 channel_names: Sequence[str], cells: np.ndarray, spacing: Sequence[float],
                 labels_dir: Path, stem: str):
        self.viewer, self.load_channel = viewer, load_channel
        self.channel_names = [str(n) for n in channel_names]
        self.cells, self.spacing = cells, tuple(float(s) for s in spacing)
        self.labels_dir, self.stem = Path(labels_dir), stem
        self.candidates: Optional[pd.DataFrame] = None
        self.features: Optional[pd.DataFrame] = None
        self.labels: Optional[dcl.DotLabels] = None
        self.model = None
        self.pools: List[Dict[str, Any]] = []
        self.queue: List[Any] = []
        self.position = 0
        self._queue_blind = False
        self._volumes: Dict[int, np.ndarray] = {}
        self._found_channel = ''
        self.export_note = ''
        self._build()

    # -- the box ---------------------------------------------------------------------
    def _build(self) -> None:
        self.widget = QWidget()
        layout = QVBoxLayout(self.widget)
        top = QHBoxLayout()
        top.addWidget(QLabel('Dots in'))
        self.channel = QComboBox()
        self.channel.addItems(self.channel_names)
        lyve = [n for n in self.channel_names if 'lyve1' in n.lower()]
        if lyve:
            self.channel.setCurrentText(lyve[0])
        top.addWidget(self.channel)
        top.addWidget(QLabel('second'))
        self.second = QComboBox()
        self.second.addItems(['none'] + self.channel_names)
        top.addWidget(self.second)
        self.find_btn = QPushButton('Find candidates')
        top.addWidget(self.find_btn)
        layout.addLayout(top)
        rows = [('view_btn', 'Label this view'), ('uncertain_btn', 'Most uncertain'),
                ('dot_btn', 'Dot'), ('not_btn', 'Not a dot'), ('back_btn', 'Back'),
                ('again_btn', 'Show again'), ('train_btn', 'Train'),
                ('pools_btn', 'Add pools')]
        for name, text in rows:
            setattr(self, name, QPushButton(text))
        self.blind = QCheckBox('blind test')
        self.blind.setToolTip('The decisions of this view score the classifier; they '
                              'never train it')
        for group in ((self.view_btn, self.blind, self.uncertain_btn),
                      (self.dot_btn, self.not_btn, self.back_btn, self.again_btn),
                      (self.train_btn, self.pools_btn)):
            row = QHBoxLayout()
            for widget in group:
                row.addWidget(widget)
            layout.addLayout(row)
        self.status = QLabel('Choose the channel and find the candidates.')
        self.status.setWordWrap(True)
        self.score = QLabel('')
        self.score.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addWidget(self.score)
        self.find_btn.clicked.connect(self.find)
        self.view_btn.clicked.connect(self.start_view)
        self.uncertain_btn.clicked.connect(self.start_uncertain)
        self.dot_btn.clicked.connect(lambda: self.decide('dot'))
        self.not_btn.clicked.connect(lambda: self.decide('not'))
        self.back_btn.clicked.connect(self.back)
        self.again_btn.clicked.connect(self.show_current)
        self.train_btn.clicked.connect(self.train)
        self.pools_btn.clicked.connect(self._pools_dialog)

    def add_to_viewer(self, area: str = 'right') -> QWidget:
        """Dock the box in the viewer, in place of a Dots box docked before
        (two boxes would save over each other's decisions)."""
        from qtpy.QtWidgets import QDockWidget

        for dock in self.viewer.window._qt_window.findChildren(QDockWidget):
            if dock.windowTitle() == 'Dots':
                self.viewer.window.remove_dock_widget(dock)
        self.viewer.window.add_dock_widget(self.widget, name='Dots', area=area)
        return self.widget

    def belongs_to(self, stem: str, shape: Sequence[int]) -> bool:
        """Whether the box is of this image and these cells' shape (G's export
        must not write the dots of a box from another sample)."""
        return self.stem == stem and tuple(self.cells.shape) == tuple(shape)

    # -- candidates ------------------------------------------------------------------
    def _volume(self, name: str) -> np.ndarray:
        index = self.channel_names.index(name)
        if index not in self._volumes:
            self._volumes[index] = self.load_channel(index)
        return self._volumes[index]

    def find(self) -> None:
        """The candidates of the chosen channel, their cells and features, and
        the decisions made before."""
        name = self.channel.currentText()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            signal = self._volume(name)
            candidates = dcand.find_candidates(signal, self.spacing)
            candidates['cell'] = dcand.assign_cells(candidates, self.cells, self.spacing)
            second = (self._volume(self.second.currentText())
                      if self.second.currentText() != 'none' else None)
            self.features = dcand.candidate_features(
                candidates, signal, self.spacing, cell_ids=candidates['cell'].to_numpy(),
                cells=self.cells, second=second)
        finally:
            QApplication.restoreOverrideCursor()
        self.labels = dcl.DotLabels.load(self.labels_dir / f'{self.stem}{dcl.LABELS_SUFFIX}',
                                         name)
        found, blind, unmatched = self.labels.attach(candidates)
        candidates['label'], candidates['blind'] = found, blind
        candidates['probability'] = np.nan
        self.candidates, self.model = candidates, None
        self._found_channel = name
        self.queue, self.position = [], 0
        self._show_decisions()
        self._show_called()
        decided = int((found != '').sum())
        self.status.setText(f'{len(candidates)} candidates in {name}; {decided} decided '
                            'before' + (f'; {unmatched} earlier decisions match no candidate '
                                        '(other channel or settings)' if unmatched else '')
                            + '.  Zoom to a field and press Label this view.')

    # -- layers ----------------------------------------------------------------------
    def _world(self, rows: pd.DataFrame) -> np.ndarray:
        if not len(rows):
            return np.empty((0, 3))
        return np.column_stack([rows['z'].to_numpy(float),
                                rows['y'].to_numpy(float) * self.spacing[1],
                                rows['x'].to_numpy(float) * self.spacing[2]])

    def _points(self, name: str, data: np.ndarray, colour: str, size: float,
                width: float = 0.1, **extra) -> None:
        if name in self.viewer.layers:
            layer = self.viewer.layers[name]
            layer.data = data
            for key, value in extra.items():
                setattr(layer, key, value)
            return
        options = dict(face_color='transparent', border_color=colour)
        options.update(extra)
        self.viewer.add_points(data, ndim=3, name=name, scale=(self.spacing[0], 1.0, 1.0),
                               size=size, border_width=width, border_width_is_relative=True,
                               out_of_slice_display=False, **options)

    def _show_decisions(self) -> None:
        c = self.candidates
        self._points(DOT_LAYER, self._world(c[c['label'] == 'dot']), 'lime', _DOT_UM)
        self._points(NOT_LAYER, self._world(c[c['label'] == 'not']), 'gray', 2.0, 0.2)

    def _show_called(self) -> None:
        c = self.candidates
        called = c[c['probability'] >= 0.5] if c is not None else c
        if called is None or not len(called):
            self._points(CALLED_LAYER, np.empty((0, 3)), 'yellow', _DOT_UM)
            return
        self._points(CALLED_LAYER, self._world(called), 'yellow', _DOT_UM)

    # -- deciding --------------------------------------------------------------------
    def _need_candidates(self) -> bool:
        if self.candidates is None:
            self.status.setText('Find the candidates first.')
            return False
        return True

    def start_view(self) -> None:
        """Step through the candidates of the current view, every plane."""
        if not self._need_candidates():
            return
        cy, cx = (float(v) for v in tuple(self.viewer.camera.center)[-2:])
        height, width = self.viewer._canvas_size
        zoom = float(self.viewer.camera.zoom)
        half_y, half_x = height / zoom / 2, width / zoom / 2
        c = self.candidates
        y_um, x_um = c['y'] * self.spacing[1], c['x'] * self.spacing[2]
        inside = c[(y_um - cy).abs().le(half_y) & (x_um - cx).abs().le(half_x)]
        if len(inside) > self.MAX_VIEW:
            self.queue = []
            self.status.setText(f'{len(inside)} candidates in this view -- zoom in to at '
                                f'most {self.MAX_VIEW}.')
            return
        self.queue = list(inside.sort_values(['z', 'y', 'x']).index)
        self._queue_blind = self.blind.isChecked()
        self.position = next((i for i, row in enumerate(self.queue)
                              if not c.at[row, 'label']), len(self.queue))
        self._kind = 'view' + (' (blind test)' if self._queue_blind else '')
        self.show_current()

    def start_uncertain(self) -> None:
        """Step through the undecided candidates the classifier is least
        sure about (never blind: they are not a fair test)."""
        if not self._need_candidates():
            return
        if self.model is None:
            self.status.setText('Train first.')
            return
        c = self.candidates
        rows = dcl.most_uncertain(c['probability'].to_numpy(), c['label'].astype(bool),
                                  UNCERTAIN_N)
        self.queue = list(c.index[rows])
        self._queue_blind, self.position, self._kind = False, 0, 'uncertain'
        self.show_current()

    def show_current(self) -> None:
        """Centre napari on the candidate to decide."""
        if self.position >= len(self.queue):
            self._points(CANDIDATE_LAYER, np.empty((0, 3)), 'orange', 6.0, 0.08)
            n = len(self.queue)
            self.status.setText(f'All {n} of this {getattr(self, "_kind", "queue")} decided '
                                '-- Train, or label another view.')
            return
        row = self.candidates.loc[self.queue[self.position]]
        point = self._world(row.to_frame().T)
        self._points(CANDIDATE_LAYER, point, 'orange', 6.0, 0.08)
        z_world = float(row['z']) * self.spacing[0]
        self.viewer.dims.set_point(0, z_world)
        self.viewer.camera.center = (z_world, point[0, 1], point[0, 2])
        if self.viewer.camera.zoom < 8:
            self.viewer.camera.zoom = 18.0
        before = row['label']
        self.status.setText(f'{self._kind}: candidate {self.position + 1} of '
                            f'{len(self.queue)}, plane {int(row["z"])}'
                            + (f' (decided: {before})' if before else '')
                            + ' -- is the orange one a dot?')

    def decide(self, label: str) -> None:
        """The current candidate is a dot ('dot') or not ('not')."""
        if self.position >= len(self.queue):
            return
        index = self.queue[self.position]
        key = tuple(int(v) for v in self.candidates.loc[index, ['z', 'y', 'x']])
        self.labels.set(key, label, blind=self._queue_blind)
        self.candidates.at[index, 'label'] = label
        self.candidates.at[index, 'blind'] = self._queue_blind
        self._show_decisions()
        self.position += 1
        self.show_current()

    def back(self) -> None:
        self.position = max(0, self.position - 1)
        self.show_current()

    # -- training --------------------------------------------------------------------
    def _extra(self):
        if not self.pools:
            return None
        return dcl.pooled_rows(self.pools, dcl.feature_spread(self.features))

    def train(self) -> None:
        """Fit the classifier on the decisions (not the blind ones) and the
        pools, call every candidate, score the blind test."""
        if not self._need_candidates():
            return
        c = self.candidates
        rows = dcl.training_rows(c['label'].to_numpy(object), c['blind'].to_numpy(bool))
        try:
            self.model = dcl.train(self.features[rows], c['label'].to_numpy(object)[rows],
                                   self._extra())
        except ValueError as error:
            self.model = None
            self.status.setText(str(error))
            return
        c['probability'] = dcl.predict(self.model, self.features)
        called = c['probability'] >= 0.5
        test = c['blind'].to_numpy(bool) & c['label'].astype(bool).to_numpy()
        if test.any():
            s = dcl.blind_score(c.loc[test, 'label'].eq('dot').to_numpy(), called[test])
            self.score.setText(f"Blind test: F1 {s['f1']:.2f} (precision {s['precision']:.0%},"
                               f" recall {s['recall']:.0%}; {s['n_dots']} dots, "
                               f"{s['n_not']} not)")
        else:
            self.score.setText('No blind test decisions yet -- tick "blind test" for one '
                               'view to score the classifier honestly.')
        self._show_called()
        pooled = len(self._extra()[1]) if self.pools else 0
        self.status.setText(f'Trained on {int(rows.sum())} decisions'
                            + (f' (+{pooled} from pools)' if pooled else '')
                            + f': {int(called.sum())} of {len(c)} candidates called dots.')

    def add_pool(self, path: Path) -> None:
        """An earlier sample's training pool."""
        pool = dcl.load_pool(path)
        if pool.get('sample') == self.stem:
            self.status.setText(f"{Path(path).name} is this sample's own pool: its "
                                'decisions are here already (and its blind test would '
                                'train) -- not added.')
            return
        self.pools.append(pool)
        note = ('' if pool.get('channel') == self._found_channel
                else f" (its channel: {pool.get('channel')})")
        self.status.setText(f"Pool of {pool.get('sample', Path(path).name)} added: "
                            f"{len(pool['labels'])} decisions{note}.  Train again.")

    def _pools_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(None, 'Dot training pools',
                                                str(self.labels_dir),
                                                f'Dot pools (*{dcl.POOL_SUFFIX})')
        for path in paths:
            self.add_pool(Path(path))

    # -- export ----------------------------------------------------------------------
    def export(self, out_dir: Path, prefix: str, cells: np.ndarray, nuclei: np.ndarray,
               record: Optional[Path] = None,
               paths: Optional[Dict[str, Path]] = None) -> Dict[str, Path]:
        """The dots (every candidate with its probability and call), the
        measures per cell of *cells* and the training pool, as
        ``<prefix>_dots.csv``, ``<prefix>_cell_dots.csv`` and
        ``<prefix>_dot_pool.json`` in *out_dir* -- or exactly into *paths*
        (``dots``, ``cell_dots``, ``pool``; see ``dot_classifier.export_paths``).
        The cavity columns need F's tissue-mask *record*."""
        if self.model is None:
            raise RuntimeError('Train the dot classifier before exporting dots')
        paths = {key: Path(path) for key, path in
                 (dcl.export_paths(out_dir, prefix) if paths is None else paths).items()}
        for path in paths.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        channel = self._found_channel                       # what the candidates are of
        self.export_note = ''
        depth = None
        if record is not None:
            try:
                depth = dcl.joint_depth(json.loads(Path(record).read_text()), nuclei,
                                        self.spacing)
            except (OSError, ValueError, KeyError) as error:
                self.export_note = (f'The tissue-mask record {Path(record).name} could not '
                                    f'be used ({error}): the cavity columns are empty.')
                log.warning(self.export_note)
                self.status.setText(self.export_note)
        c = self.candidates.copy()
        c['cell'] = dcand.assign_cells(c, cells, self.spacing)     # the exported cells
        decided = c['label'].isin(['dot', 'not'])
        c['call'] = np.where(decided, c['label'] == 'dot', c['probability'] >= 0.5)
        for axis, size in zip(('z', 'y', 'x'), self.spacing):
            c[f'{axis}_um'] = c[axis] * size
        dots = c[['z', 'y', 'x', 'z_um', 'y_um', 'x_um', 'cell', 'probability', 'call',
                  'label', 'blind']]
        dots.to_csv(paths['dots'], index=False)
        cell_ids = np.unique(cells)
        cell_ids = cell_ids[cell_ids > 0]
        present = np.intersect1d(cell_ids, np.unique(nuclei))
        centres = dcl.nucleus_centres(nuclei, present)
        measures = dcl.cell_measures(c[c['call']], cell_ids, centres, channel, depth)
        measures.to_csv(paths['cell_dots'], index=False)
        decided = decided.to_numpy()
        dcl.save_pool(paths['pool'], self.features[decided], c.loc[decided, 'label'].to_numpy(),
                      dcl.feature_spread(self.features), channel, self.stem,
                      blind=c.loc[decided, 'blind'].to_numpy(bool))
        log.info('Dots exported: %s', ', '.join(str(p) for p in paths.values()))
        return paths
