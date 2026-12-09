"""Notebook G's Seeds box: review the nuclei like in notebook F, and tweak
the watershed seeds.

The ``seeds`` points layer holds a point per nucleus of a
:class:`nucleus_record.NucleusRecord`, in its class colour (red positive,
grey negative, blue unclassified).  Select points -- or click a nucleus or
its cell -- then:

- *Positive* / *Negative*: re-classify them; *Delete* (or napari's delete
  key): remove the nuclei; *Split*: one selected nucleus into pieces at
  centres placed in the viewer (F's controls, :mod:`split_controls`);
  *Undo*: the last of these.  Each edit goes to the record at once, and the
  notebook's nuclei, classification and seed arrays follow (only around the
  edit, :meth:`NucleusRecord.seeds`).

- Seed tweaks: drag a point to move its seed (further than the seed radius:
  a click wobbles), add points for seeds without a nucleus (yellow), then
  *Apply seeds*.  Tweaks are kept and applied again after every nucleus
  edit; *Reset* drops them, not the nucleus edits.

A box made for an earlier record (Load data run again) refuses to edit.

The crop preview uses the new seeds at once; for the full volume re-run its
landscape and watershed cells.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import class_colors
import review_highlight
from centroid_spheres import inside, sphere_distance
from nucleus_record import NucleusRecord, Region, SeedArrays, SeedSettings
from split_controls import SplitControls

LAYER = 'seeds'
RING_LAYER = review_highlight.RING_LAYER   # the picked nucleus: outline and ring
ADDED = 'yellow'
CLASS_COLOURS = {'positive': class_colors.POSITIVE_RGBA,
                 'negative': class_colors.NEGATIVE_RGBA}
NO_CLASS = class_colors.NO_CLASS_HEX
CLICK_PIXELS = 5             # a press and release further apart is a drag


class SeedEditor:
    """The ``seeds`` layer and the *Seeds* box.

    Parameters
    ----------
    viewer : napari.Viewer
    names : dict
        The notebook's namespace (``globals()``): ``nuclei_labels_full``,
        ``classification_df``, ``nuclei_labels``, ``nuclei_labels_negative``,
        ``seed_labels`` and ``all_seed_labels`` are written after every edit.
    record : NucleusRecord
        The nuclei, their classes and the edits.
    settings : SeedSettings
        How Load data made the seeds (class filter, masks / spheres, radius);
        the radius also of moved and added seeds.
    """

    def __init__(self, viewer, names: Dict[str, Any], record: NucleusRecord,
                 settings: SeedSettings):
        self.viewer, self.names = viewer, names
        self.record, self.settings = record, settings
        self.spacing = record.spacing
        self._moved: Dict[int, np.ndarray] = {}            # nucleus id -> position
        self._added: Dict[int, np.ndarray] = {}            # seed id -> position
        self._removing: List[Tuple[int, str]] = []
        self._outlined: Optional[int] = None               # the picked nucleus
        self._busy = False
        self.split = SplitControls(viewer, self.spacing, self._split_applied,
                                   self._split_ended)
        self.widget, self.status = self._panel()
        self._derived: SeedArrays = record.seeds(settings)
        self._publish()
        self._show()
        self._report('')

    # -- the nuclei and the seeds ---------------------------------------
    def _selected_class(self, label_id: int) -> bool:
        """Whether a nucleus seeds a cell (its class is the one selected)."""
        wanted = self.settings.class_filter
        if wanted not in ('positive', 'negative', 'both'):
            return True
        return self.record.class_of(label_id) == ('negative' if wanted == 'negative'
                                                  else 'positive')

    def _reach(self) -> List[int]:
        r = float(self.settings.radius_um)
        axes = (float(self.settings.z_radius_um or r), r, r)
        return [int(a / v + 1e-9) + 1 for a, v in zip(axes, self.spacing)]

    def _paint(self, volume: np.ndarray, position: np.ndarray, seed_id: int) -> int:
        """A sphere of *seed_id* at *position* into the free voxels of
        *volume* (in place); the voxels painted."""
        region, distance = sphere_distance(position, self.spacing,
                                           self.settings.radius_um,
                                           self.settings.z_radius_um, volume.shape)
        free = inside(distance) & (volume[region] == 0)
        volume[region][free] = seed_id
        return int(free.sum())

    def _tweaked(self) -> Tuple[np.ndarray, np.ndarray, int]:
        """The derived seeds with the seed tweaks: moved seeds cleared where
        they were and painted where they are, added seeds painted (free
        voxels only); new arrays when there are tweaks.  Also the tweaks
        that found no free voxel."""
        seeds, all_seeds = self._derived.seeds, self._derived.all_seeds
        self._moved = {i: p for i, p in self._moved.items()
                       if self.record.box(i) is not None}
        if not self._moved and not self._added:
            return seeds, all_seeds, 0
        one = seeds is all_seeds
        seeds = seeds.copy()
        all_seeds = seeds if one else all_seeds.copy()
        shape = seeds.shape
        for label_id in self._moved:
            box = tuple(slice(max(0, s.start - r), min(n, s.stop + r)) for s, r, n
                        in zip(self.record.box(label_id), self._reach(), shape))
            for volume in {id(seeds): seeds, id(all_seeds): all_seeds}.values():
                part = volume[box]
                part[part == label_id] = 0
        empty = 0
        tweaks = [(i, p, self._selected_class(i)) for i, p in self._moved.items()]
        tweaks += [(i, p, True) for i, p in self._added.items()]
        for seed_id, position, selected in tweaks:
            painted = self._paint(all_seeds, position, seed_id)
            if selected and not one:
                self._paint(seeds, position, seed_id)
            empty += painted == 0
        return seeds, all_seeds, empty

    def _publish(self) -> int:
        """The record and the seeds into the notebook and the layers."""
        seeds, all_seeds, empty = self._tweaked()
        derived = self._derived
        self.names.update({
            'nuclei_labels_full': self.record.labels,
            'classification_df': self.record.table,
            'nuclei_labels': derived.nuclei,
            'nuclei_labels_negative': derived.negative,
            'seed_labels': seeds, 'all_seed_labels': all_seeds})
        for name, data in (('labels', derived.nuclei),
                           ('labels_negative', derived.negative)):
            if data is not None and name in self.viewer.layers:
                layer = self.viewer.layers[name]
                if layer.data is not data:
                    layer.data = data
        return empty

    def _edited(self, region: Optional[Region], note: str) -> None:
        """After an edit of the record: the seeds around it, the notebook,
        the points."""
        if region is not None:
            self._derived = self.record.seeds(self.settings, previous=self._derived,
                                              region=region)
        self._publish()
        self._show()
        if self._outlined is not None and self.record.box(self._outlined) is None:
            review_highlight.hide(self.viewer)             # the picked nucleus is gone
            self._outlined = None
        self._report(note)

    # -- the points -------------------------------------------------------
    def _show(self) -> None:
        """A point per nucleus in its class colour (moved ones where they
        were moved to) and per added seed."""
        from napari.utils.colormaps.standardize_color import transform_color

        centres, classes = self.record.centres(), self.record.classes()
        rows = [(i, 'nucleus', self._moved.get(i, c)) for i, c in centres.items()]
        rows += [(i, 'added', p) for i, p in self._added.items()]
        data = np.array([r[2] for r in rows], float).reshape(-1, 3)
        features = {'id': np.array([r[0] for r in rows], int),
                    'kind': np.array([r[1] for r in rows], object)}
        palette = {name: transform_color(colour)[0] for name, colour in
                   list(CLASS_COLOURS.items()) + [(None, NO_CLASS), ('added', ADDED)]}
        colours = np.array([palette['added'] if kind == 'added'
                            else palette.get(classes.get(i), palette[None])
                            for i, kind, _ in rows]).reshape(-1, 4)
        self._busy = True
        try:
            if LAYER in self.viewer.layers and not hasattr(self, 'layer'):
                self.viewer.layers.remove(LAYER)     # e.g. the seeds of Load data
            if not hasattr(self, 'layer') or self.layer not in self.viewer.layers:
                self.layer = self.viewer.add_points(
                    data, name=LAYER, scale=self.spacing, size=3, features=features,
                    face_color=colours)
                self.layer.feature_defaults = {'id': 0, 'kind': 'added'}
                self.layer.events.data.connect(self._points_changed)
            else:
                self.layer.selected_data = set()
                self.layer.data = data
                self.layer.features = features
                self.layer.face_color = colours
            self.layer.current_face_color = ADDED
        finally:
            self._busy = False

    def _points_changed(self, event) -> None:
        """Added points are seeds without a nucleus (napari would give them
        the features of the point selected last); removed nucleus points are
        deleted nuclei."""
        if self._busy:
            return
        action = str(getattr(event, 'action', ''))
        indices = [int(i) for i in getattr(event, 'data_indices', ())]
        if action == 'removing':
            features = self.layer.features
            self._removing = [(int(features['id'].iloc[i]), features['kind'].iloc[i])
                              for i in indices if 0 <= i < len(features)]
        elif action == 'removed':
            removed, self._removing = self._removing, []
            nuclei = [i for i, kind in removed if kind == 'nucleus']
            for i, kind in removed:
                if kind == 'added':
                    self._added.pop(i, None)
            if nuclei:
                self.delete(nuclei)
        elif action == 'added':
            from napari.utils.colormaps.standardize_color import transform_color

            n = len(self.layer.data)
            new = [i % n for i in indices]
            features = self.layer.features.copy()
            features.loc[new, 'id'] = 0
            features.loc[new, 'kind'] = 'added'
            colours = self.layer.face_color.copy()
            colours[new] = transform_color(ADDED)[0]
            self._busy = True
            try:
                self.layer.features = features
                self.layer.face_color = colours
            finally:
                self._busy = False

    def _capture(self) -> None:
        """The tweaks as the points show them now: moved nucleus points,
        added points (new ones get ids no nucleus will take)."""
        ids = np.asarray(self.layer.features['id'], int)
        kinds = list(self.layer.features['kind'])
        positions = np.asarray(self.layer.data, float).reshape(-1, 3)
        centres = self.record.centres()
        moved, added, fresh = {}, {}, []
        for label_id, kind, position in zip(ids, kinds, positions):
            if kind == 'nucleus' and label_id in centres:
                offset_um = (position - centres[label_id]) * np.asarray(self.spacing)
                if np.sqrt((offset_um ** 2).sum()) > float(self.settings.radius_um):
                    moved[int(label_id)] = position.copy()
            elif kind == 'added':
                if label_id > 0:
                    added[int(label_id)] = position.copy()
                else:
                    fresh.append(position.copy())
        for seed_id, position in zip(self.record.reserve_ids(len(fresh)), fresh):
            added[seed_id] = position
        self._moved, self._added = moved, added

    # -- picking ----------------------------------------------------------
    def _selected_ids(self) -> List[int]:
        features = self.layer.features
        return [int(features['id'].iloc[k]) for k in sorted(self.layer.selected_data)
                if features['kind'].iloc[k] == 'nucleus']

    def pick(self, position: Sequence[float]) -> Optional[int]:
        """Select the nucleus at *position* (world coordinates, um): the one
        there, else the one of the cell there (``cell_labels`` layer)."""
        voxel = tuple(int(round(p / v)) for p, v in zip(position, self.spacing))
        labels = self.record.labels
        if not all(0 <= c < n for c, n in zip(voxel, labels.shape)):
            self._report('No nucleus there.')
            return None
        label_id = int(labels[voxel])
        if label_id == 0 and 'cell_labels' in self.viewer.layers:
            cells = self.viewer.layers['cell_labels'].data
            if cells.shape == labels.shape:
                label_id = int(cells[voxel])
        if label_id == 0 or self.record.box(label_id) is None:
            self._report('No nucleus there.')
            return None
        self.select(label_id)
        return label_id

    def select(self, label_id: int) -> None:
        """Select the point of a nucleus and outline the nucleus, the ring
        at its point (as every review: :mod:`review_highlight`)."""
        features = self.layer.features
        matches = [k for k in range(len(features))
                   if features['id'].iloc[k] == label_id
                   and features['kind'].iloc[k] == 'nucleus']
        if not matches:
            return
        self.layer.mode = 'select'
        self.layer.selected_data = set(matches)
        box = self.record.box(label_id)
        review_highlight.show_mask(self.viewer, box, self.record.labels[box] == label_id,
                                   self.spacing, centre=self.layer.data[matches[0]])
        self._outlined = label_id
        self._report(f'Nucleus {label_id}: {self.record.class_of(label_id) or "no class"}.')

    def _on_click(self, viewer, event):
        """A click (no drag) beside every point, in 2D, with the seeds layer
        active in select or pan / zoom mode: pick there."""
        if viewer.dims.ndisplay != 2 or viewer.layers.selection.active is not self.layer \
                or self.layer.mode not in ('select', 'pan_zoom') \
                or self.split.label_id is not None:
            return
        start = np.asarray(getattr(event, 'pos', (0, 0)), float)
        yield
        while event.type == 'mouse_move':
            yield
        moved = np.abs(np.asarray(getattr(event, 'pos', (0, 0)), float) - start).max()
        if moved > CLICK_PIXELS:
            return
        hit = self.layer.get_value(event.position, view_direction=event.view_direction,
                                   dims_displayed=event.dims_displayed, world=True)
        if hit is None:
            position = tuple(event.position)
            if self.layer.mode == 'select' and moved > 0:
                # napari's drag box replaces the selection on this release
                from qtpy.QtCore import QTimer

                QTimer.singleShot(0, lambda: self.pick(position))
            else:
                self.pick(position)
        elif self.layer.mode == 'pan_zoom':                # napari selects in select mode
            features = self.layer.features
            if features['kind'].iloc[hit] == 'nucleus':
                self.select(int(features['id'].iloc[hit]))

    # -- edits ------------------------------------------------------------
    def _stale(self) -> bool:
        """Whether Load data made a new record since this box was made."""
        if self.names.get('nuclei_record', self.record) is self.record:
            return False
        self._report('Load data made a new nucleus record -- run the Seeds cell again.')
        return True

    def _act(self, edit, note: str) -> Optional[int]:
        """Run an edit of the record (tweaks kept first); its number, None
        when refused (the reason in the status)."""
        if self._stale():
            return None
        self._capture()
        try:
            region = edit()
        except ValueError as error:
            self._report(str(error))
            return None
        self._edited(region, note)
        return self.record.last_edit

    def set_class(self, ids: Sequence[int], cls: str) -> Optional[int]:
        """Re-classify the nuclei *ids*; the edit's number, None if refused."""
        ids = list(ids)
        return self._act(lambda: self.record.set_class(ids, cls),
                         f'{len(ids)} nuclei {cls}.' if len(ids) > 1 else
                         f'Nucleus {ids[0] if ids else ""} {cls}.')

    def delete(self, ids: Sequence[int]) -> Optional[int]:
        """Remove the nuclei *ids*; the edit's number, None if refused."""
        ids = list(ids)
        return self._act(lambda: self.record.delete(ids), f'Deleted {len(ids)} nuclei.')

    def add_nucleus(self, region: Region, mask: np.ndarray, cls: str) -> Optional[int]:
        """A new nucleus from *mask* over *region* (an outline drawn in G);
        its id, None if refused."""
        made: List[int] = []

        def edit():
            new_id, box = self.record.add(region, mask, cls)
            made.append(new_id)
            return box

        self._act(edit, 'Added a nucleus.')
        return made[0] if made else None

    def undo(self) -> None:
        """Take back the last nucleus edit."""
        if not self.record.can_undo or self._stale():
            return
        action = self.record.log.iloc[-1]['action']
        self._act(self.record.undo, f'Undid {action}.')

    def start_split(self) -> None:
        """Place centres in the one selected nucleus."""
        ids = self._selected_ids()
        if self._stale():
            return
        if len(ids) != 1:
            self._report('Select one nucleus to split.')
            return
        self._capture()
        label_id = ids[0]
        box = self.record.box(label_id)
        self.split.start(label_id, box, self.record.labels[box] == label_id)
        self._buttons()

    def _split_applied(self, centres: np.ndarray, positive: List[bool],
                       cut: str) -> Optional[str]:
        label_id = self.split.label_id
        classes = ['positive' if p else 'negative' for p in positive]
        try:
            new_ids, region = self.record.split(label_id, centres, classes, cut)
        except ValueError as error:
            return str(error)
        self.split.end()
        self._edited(region, f'Nucleus {label_id} split into '
                             f'{", ".join(map(str, new_ids))}.')
        self.viewer.layers.selection.active = self.layer
        return None

    def _split_ended(self) -> None:
        self._buttons()
        self.viewer.layers.selection.active = self.layer

    # -- seed tweaks --------------------------------------------------------
    def apply(self) -> None:
        """The moved and added points as the seeds."""
        if self._stale():
            return
        self._capture()
        empty = self._publish()
        self._show()
        self._report(f'Seeds applied: {len(self._moved)} moved, {len(self._added)} '
                     'added' + (f' ({empty} on voxels of other seeds: no seed)'
                                if empty else '') + '.')

    def reset(self) -> None:
        """Drop the seed tweaks (the nucleus edits stay)."""
        if self._stale():
            return
        self._moved, self._added = {}, {}
        self._publish()
        self._show()
        self._report('Seed tweaks dropped.')

    # -- box --------------------------------------------------------------
    def _report(self, line: str) -> None:
        table = self.record.table
        column = self.record.class_column
        present = table['label_id'].isin(self.record.ids())
        counts = table.loc[present, column].value_counts()
        unclassified = len(self.record.ids()) - int(present.sum()) + int(
            table.loc[present, column].isna().sum())
        text = (f"{int(counts.get('positive', 0))} positive, "
                f"{int(counts.get('negative', 0))} negative, {unclassified} "
                f"unclassified nuclei; {len(self.record.log)} edits")
        if self._moved or self._added:
            text += f'; {len(self._moved)} moved, {len(self._added)} added seeds'
        text += '.'
        if line:
            text += f' {line}'
        if len(self.record.log):
            text += ' Full volume: re-run its landscape and watershed cells.'
        self.status.setText(text)
        self._buttons()

    def _buttons(self) -> None:
        free = self.split.label_id is None
        for button in (self.positive_btn, self.negative_btn, self.delete_btn,
                       self.split_btn, self.apply_btn, self.reset_btn):
            button.setEnabled(free)
        self.undo_btn.setEnabled(free and self.record.can_undo)

    def _panel(self) -> Tuple[Any, Any]:
        from qtpy.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

        widget = QWidget()
        layout = QVBoxLayout(widget)
        title = QLabel('Seeds')
        title.setStyleSheet('font-weight: bold; font-size: 14px;')
        layout.addWidget(title)
        help_text = QLabel(
            "A point per nucleus in the 'seeds' layer. Select points, or click a "
            'nucleus or its cell, then re-classify, delete or split them. Drag points '
            'to move seeds, add points for seeds without a nucleus, then Apply seeds.')
        help_text.setWordWrap(True)
        layout.addWidget(help_text)

        def button(row, text, slot, style=None, tip=None):
            b = QPushButton(text)
            if style:
                b.setStyleSheet(f'QPushButton {{ {style} }}')
            if tip:
                b.setToolTip(tip)
            b.clicked.connect(slot)
            row.addWidget(b)
            return b

        row = QHBoxLayout()
        self.positive_btn = button(row, 'Positive',
                                   lambda: self.set_class(self._selected_ids(),
                                                          'positive'),
                                   class_colors.POSITIVE_BUTTON)
        self.negative_btn = button(row, 'Negative',
                                   lambda: self.set_class(self._selected_ids(),
                                                          'negative'),
                                   class_colors.NEGATIVE_BUTTON)
        self.delete_btn = button(row, 'Delete', lambda: self.delete(self._selected_ids()),
                                 tip='Remove the selected nuclei')
        layout.addLayout(row)
        row = QHBoxLayout()
        self.split_btn = button(row, 'Split', self.start_split,
                                tip='One selected nucleus into pieces at centres '
                                    'you place')
        self.undo_btn = button(row, 'Undo', self.undo, tip='Take back the last '
                                                          'nucleus edit')
        layout.addLayout(row)
        layout.addWidget(self.split.box)
        row = QHBoxLayout()
        self.apply_btn = button(row, 'Apply seeds', self.apply,
                                tip='Moved and added points as the seeds')
        self.reset_btn = button(row, 'Reset', self.reset,
                                tip='Drop moved and added seeds (nucleus edits stay)')
        layout.addLayout(row)
        status = QLabel('')
        status.setWordWrap(True)
        layout.addWidget(status)
        layout.addStretch()
        callbacks = self.viewer.mouse_drag_callbacks
        for callback in list(callbacks):                 # a box made before: replaced
            owner = getattr(callback, '__self__', None)
            if type(owner).__name__ == 'SeedEditor' and owner is not self:
                callbacks.remove(callback)
        callbacks.append(self._on_click)
        return widget, status

    def add_to_viewer(self, area: str = 'right'):
        """Dock the box in the viewer (in place of a box docked before)."""
        docks = getattr(self.viewer.window, '_dock_widgets', {})
        if 'Seeds' in docks:
            self.viewer.window.remove_dock_widget(docks['Seeds'])
        self.viewer.window.add_dock_widget(self.widget, name='Seeds', area=area)
        return self.widget
