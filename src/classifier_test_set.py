"""
src/classifier_test_set.py
Blind test set for the interactive nucleus classifier: an honest measure of
its accuracy.

A uniform random sample of all nuclei is set aside.  The classifier never
trains on these cells, even when they carry an annotation, and the user calls
each one without seeing a prediction (:class:`TestSetReviewer`).  Every
training then scores the model on the calls: balanced accuracy, sensitivity
and specificity with 95% intervals, and the cells it gets wrong.  A call is
also the cell's annotation, so the careful call is the one exported.

The state lives on the classifier (``_test_ids``, ``_test_calls``) and is
saved with the session.  Module functions rather than methods: notebook
cells reload modules, and a classifier created before a reload keeps its old
class.

Used by ``notebooks/morphisto/F_nuclear_classification.ipynb``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

import class_colors
from interactive_classifier import (CLASS_NEGATIVE, CLASS_POSITIVE, CLASS_UNASSIGNED,
                                    NUCLEI_CLASSES_LAYER, hide_cell_highlight,
                                    show_cell)

CALLS = {'positive': CLASS_POSITIVE, 'negative': CLASS_NEGATIVE,
         'unsure': CLASS_UNASSIGNED}
_NAMES = {v: k for k, v in CALLS.items()}

# Layers that would give the answer away during blind calls
REVEALING_LAYERS = ('predictions', 'positive_points', 'negative_points', 'uncertain',
                    'positive', 'negative', NUCLEI_CLASSES_LAYER)


def draw(classifier, n: int = 300, seed: Optional[int] = None) -> List[int]:
    """Set aside a new test set: *n* nuclei drawn uniformly from all labels.

    Replaces the previous test set and its calls (calls already made stay as
    annotations).  Returns the ids, in review order.
    """
    labels = np.asarray(classifier._all_labels)
    picks = np.random.default_rng(seed).choice(labels, min(n, labels.size), replace=False)
    classifier._test_ids = [int(i) for i in picks]
    classifier._test_calls = {}
    return list(classifier._test_ids)


def restore(classifier, session: Dict) -> None:
    """Restore the test set of a saved session (``test_ids``, ``test_calls``),
    keeping only labels that still exist; none in sessions saved before."""
    present = set(classifier._all_labels)
    classifier._test_ids = [lid for lid in session.get('test_ids', []) if lid in present]
    classifier._test_calls = {lid: c for lid, c in session.get('test_calls', {}).items()
                              if lid in present}


def record(classifier, label_id: int, call: str) -> None:
    """Record the blind *call* ('positive', 'negative' or 'unsure') of a test
    cell; a positive or negative call also becomes its annotation.

    The predictions layer is not redrawn (a full-volume pass, and hidden
    during blind calls); :class:`TestSetReviewer` redraws it once when it
    shows the layers again.
    """
    if call not in CALLS:
        raise ValueError(f"call must be one of {tuple(CALLS)}, got {call!r}")
    classifier._test_calls[label_id] = CALLS[call]
    if call != 'unsure':
        classifier._annotations[label_id] = CALLS[call]
        classifier._predictions.pop(label_id, None)         # the call takes precedence


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval of the proportion k / n (nan for n = 0)."""
    if n == 0:
        return math.nan, math.nan
    p = k / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)


@dataclass
class TestSetReport:
    """Score of the current model on the blind calls."""

    __test__ = False                    # not a pytest class despite the name
    n_drawn: int
    n_unsure: int
    tp: int
    fp: int
    fn: int
    tn: int
    threshold: float = 0.5
    errors: List[Tuple[int, int, float]] = field(default_factory=list)
    """``(label, call, probability)`` of every misclassified test cell."""

    @property
    def sensitivity(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else math.nan

    @property
    def specificity(self) -> float:
        return self.tn / (self.tn + self.fp) if self.tn + self.fp else math.nan

    @property
    def balanced_accuracy(self) -> float:
        return (self.sensitivity + self.specificity) / 2

    def summary(self) -> str:
        n_pos, n_neg = self.tp + self.fn, self.tn + self.fp
        n_called = n_pos + n_neg

        def rate(k, n, what):
            low, high = wilson(k, n)
            value = k / n if n else math.nan
            return f'{value:.2f} ({k}/{n}, 95% CI {low:.2f}-{high:.2f}) -- {what}'

        return '\n'.join([
            f'Blind test set: {n_called + self.n_unsure} of {self.n_drawn} called '
            f'({n_pos} positive, {n_neg} negative, {self.n_unsure} unsure)',
            f'  balanced accuracy {self.balanced_accuracy:.3f}',
            f'  sensitivity {rate(self.tp, n_pos, "positives found")}',
            f'  specificity {rate(self.tn, n_neg, "negatives kept negative")}',
            f'  errors: {self.fp} false positive, {self.fn} false negative',
            f'  positive fraction: called {self.tp + self.fn} of {n_called}, '
            f'predicted {self.tp + self.fp}'])


def evaluate(classifier, threshold: float = 0.5) -> Optional[TestSetReport]:
    """Score the trained model on the blind calls.

    None before training, without a positive or negative call, or when the
    model was trained before the called cells were set aside -- it may have
    learned them (e.g. a model loaded with an older session): train again.
    """
    model = getattr(classifier, '_classifier', None)
    calls = {lid: c for lid, c in getattr(classifier, '_test_calls', {}).items()
             if c != CLASS_UNASSIGNED}
    unseen = getattr(classifier, '_trained_held_out', set())
    if model is None or not calls or not set(calls) <= unseen:
        return None
    ids = list(calls)
    X, _ = classifier.get_features_for_training(
        ids, feature_mode=classifier._training_feature_mode,
        selected_features=classifier._training_selected_features)
    prob = model.predict_proba(classifier._scaler.transform(X))[:, 1]
    truth = np.array([calls[lid] == CLASS_POSITIVE for lid in ids])
    pred = prob >= threshold
    return TestSetReport(
        n_drawn=len(classifier._test_ids),
        n_unsure=len(classifier._test_calls) - len(calls),
        tp=int((pred & truth).sum()), fp=int((pred & ~truth).sum()),
        fn=int((~pred & truth).sum()), tn=int((~pred & ~truth).sum()),
        threshold=threshold,
        errors=[(lid, calls[lid], float(p)) for lid, p, wrong
                in zip(ids, prob, pred != truth) if wrong])


class TestSetReviewer:
    """Napari dock widget for the blind test set.

    *Draw new* sets aside a random sample.  Blind calls step through the test
    cells with predictions, annotation points and class layers hidden and no
    probability shown, starting at the first cell not yet called; Positive /
    Negative / Unsure record the call and move on.  *Show errors* steps
    through the cells the current model gets wrong instead, with the layers
    back, the call and the predicted probability.  The score under the
    buttons follows every call.
    """

    __test__ = False                    # not a pytest class despite the name

    def __init__(self, classifier, n: int = 300, zoom: float = 2.0):
        from qtpy.QtWidgets import (QHBoxLayout, QLabel, QPushButton, QSpinBox,
                                    QVBoxLayout, QWidget)

        self.classifier, self.viewer, self.zoom = classifier, classifier.viewer, zoom
        self._errors_mode = False
        self._report: Optional[TestSetReport] = None
        self._hidden: List[str] = []    # layers this panel hid

        self.widget = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)
        title = QLabel('Blind test set')
        title.setStyleSheet('font-weight: bold; font-size: 14px;')
        note = QLabel('Random nuclei the classifier never trains on. Call each one '
                      'on the marker alone; every training is scored on these calls.')
        note.setWordWrap(True)
        note.setStyleSheet('font-size: 11px; color: #888;')
        layout.addWidget(title)
        layout.addWidget(note)

        draw_row = QHBoxLayout()
        self._n_spin = QSpinBox()
        self._n_spin.setRange(20, 5000)
        self._n_spin.setValue(n)
        self._n_spin.setSuffix(' cells')
        draw_btn = QPushButton('Draw new')
        draw_btn.setToolTip('Set aside a new uniform random sample of all nuclei.\n'
                            'Calls on the previous set stay as annotations, and its\n'
                            'cells rejoin training.')
        draw_btn.clicked.connect(self._draw)
        draw_row.addWidget(self._n_spin)
        draw_row.addWidget(draw_btn)
        layout.addLayout(draw_row)

        self._status = QLabel('')
        self._info = QLabel('')
        self._info.setStyleSheet('font-size: 12px; color: #666;')
        layout.addWidget(self._status)
        layout.addWidget(self._info)

        nav = QHBoxLayout()
        self._prev_btn = QPushButton('<< Prev')
        self._next_btn = QPushButton('Next >>')
        self._prev_btn.clicked.connect(lambda: self._go(-1))
        self._next_btn.clicked.connect(lambda: self._go(1))
        nav.addWidget(self._prev_btn)
        nav.addWidget(self._next_btn)
        layout.addLayout(nav)

        calls = QHBoxLayout()
        self._call_btns = []
        for call, colour in (('positive', class_colors.POSITIVE_HEX),
                             ('negative', class_colors.NEGATIVE_HEX),
                             ('unsure', class_colors.NO_CLASS_HEX)):
            btn = QPushButton(call.capitalize())
            btn.setStyleSheet(class_colors.button_style(colour))
            btn.clicked.connect(lambda _=False, c=call: self._call(c))
            calls.addWidget(btn)
            self._call_btns.append(btn)
        layout.addLayout(calls)

        self._errors_btn = QPushButton('Show errors')
        self._errors_btn.setCheckable(True)
        self._errors_btn.setToolTip('Step through the test cells the current model gets\n'
                                    'wrong, with predictions shown.')
        self._errors_btn.toggled.connect(self._toggle_errors)
        layout.addWidget(self._errors_btn)

        self._score = QLabel('')
        self._score.setWordWrap(True)
        self._score.setStyleSheet('font-family: monospace; font-size: 11px;')
        layout.addWidget(self._score)
        layout.addStretch()
        self.widget.setLayout(layout)

        self._refresh_score()
        self._idx = self._first_uncalled()
        self._display()

    # --- state -------------------------------------------------------------

    def _cells(self) -> List[int]:
        if self._errors_mode:
            return [lid for lid, _, _ in self._report.errors] if self._report else []
        return list(self.classifier._test_ids)

    @property
    def current(self) -> Optional[int]:
        """Label under review, None when there is none (all called / no errors)."""
        cells = self._cells()
        return cells[self._idx] if 0 <= self._idx < len(cells) else None

    def _first_uncalled(self, start: int = 0) -> int:
        """Index of the first uncalled test cell from *start* on, else from the
        beginning, else past the end."""
        ids, calls = self.classifier._test_ids, self.classifier._test_calls
        order = list(range(start, len(ids))) + list(range(start))
        return next((i for i in order if ids[i] not in calls), len(ids))

    # --- actions -----------------------------------------------------------

    def _draw(self) -> None:
        clf = self.classifier
        if clf._test_calls:
            from qtpy.QtWidgets import QMessageBox
            answer = QMessageBox.question(
                self.widget, 'Blind test set',
                f'Replace the test set? Its {len(clf._test_calls)} calls stay as '
                f'annotations, and its cells rejoin training.')
            if answer != QMessageBox.Yes:
                return
        draw(clf, self._n_spin.value())
        self._errors_btn.blockSignals(True)
        self._errors_btn.setChecked(False)
        self._errors_btn.blockSignals(False)
        self._errors_mode = False
        self._refresh_score()
        self._idx = 0
        self._display()

    def _call(self, call: str) -> None:
        lid = self.current
        if lid is None or self._errors_mode:
            return
        record(self.classifier, lid, call)
        self._idx = self._first_uncalled(self._idx + 1)
        self._refresh_score()
        self._display()

    def _go(self, step: int) -> None:
        cells = self._cells()
        if cells:
            self._idx = int(np.clip(self._idx + step, 0, len(cells) - 1))
            self._display()

    def _toggle_errors(self, on: bool) -> None:
        self._errors_mode = on
        self._errors_btn.setText('Back to blind calls' if on else 'Show errors')
        self._refresh_score()
        self._idx = 0 if on else self._first_uncalled()
        self._display()

    # --- view --------------------------------------------------------------

    def _refresh_score(self) -> None:
        self._report = evaluate(self.classifier)
        if self._report is not None:
            self._score.setText(self._report.summary())
        elif self.classifier._test_calls:
            self._score.setText('Train the classifier (Run classifier or Retrain) to '
                                'score it on these calls -- a model trained before '
                                'they were set aside may have learned them.')
        else:
            self._score.setText('')

    def _hide_revealing_layers(self) -> None:
        for name in REVEALING_LAYERS:
            if name in self.viewer.layers and self.viewer.layers[name].visible:
                self.viewer.layers[name].visible = False
                self._hidden.append(name)

    def _restore_layers(self) -> None:
        if not self._hidden:
            return
        self.classifier._update_predictions_layer()          # with the calls made
        for name in self._hidden:
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = True
        self._hidden = []

    def _display(self) -> None:
        clf, cells, lid = self.classifier, self._cells(), self.current
        calls = list(clf._test_calls.values())
        if self._errors_mode:
            self._status.setText(f'{len(cells)} test cells the current model gets wrong')
        else:
            self._status.setText(
                f'Called {len(calls)} of {len(clf._test_ids)} '
                f'({calls.count(CLASS_POSITIVE)} positive, '
                f'{calls.count(CLASS_NEGATIVE)} negative, '
                f'{calls.count(CLASS_UNASSIGNED)} unsure)')
        blind = not self._errors_mode and lid is not None
        if blind:
            self._hide_revealing_layers()
        else:
            self._restore_layers()

        if lid is None:
            hide_cell_highlight(self.viewer)
            if self._errors_mode:
                self._info.setText('No errors.' if self._report else 'Not trained yet.')
            else:
                self._info.setText('All test cells called.' if cells
                                   else 'Draw a test set to start.')
        elif self._errors_mode:
            _, call, prob = self._report.errors[self._idx]
            self._info.setText(f'Error {self._idx + 1}/{len(cells)} -- label {lid}\n'
                               f'called {_NAMES[call]}, predicted p = {prob:.2f}')
            show_cell(clf, lid, self.zoom)
        else:
            text = f'Cell {self._idx + 1}/{len(cells)} -- label {lid}'
            if lid in clf._test_calls:
                text += f'\ncalled {_NAMES[clf._test_calls[lid]]}'
            self._info.setText(text)
            show_cell(clf, lid, self.zoom)

        self._prev_btn.setEnabled(bool(cells) and self._idx > 0)
        self._next_btn.setEnabled(bool(cells) and self._idx < len(cells) - 1)
        for btn in self._call_btns:
            btn.setEnabled(blind)

    def add_to_viewer(self, area: str = 'right'):
        """Dock the panel in the napari viewer; returns the widget."""
        self.viewer.window.add_dock_widget(self.widget, name='Blind test set', area=area)
        return self.widget
