"""Notebook G's nuclei, their classes and every edit made to them in G.

A :class:`NucleusRecord` holds every nucleus (all classes), F's
classification table and a log of the edits made in G -- re-classify,
delete, split, add -- each undoable.  G's seeds are derived from it
(:meth:`NucleusRecord.seeds`) exactly as Load data derives them from the
files, and :meth:`NucleusRecord.export` writes the nuclei, the table and the
log in F's format, so a later session loads them like F's.

Edits never write into an array or a table in place: each makes new ones,
so whatever holds the old ones (napari layers, cached crop signals) sees the
change.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage

import label_lineage
import label_split
from centroid_spheres import inside, paint_spheres, sphere_distance

logger = logging.getLogger(__name__)

Region = Tuple[slice, slice, slice]

CLASSES = ('positive', 'negative')
CLASS_COLUMNS = ('class', 'Class', 'classification', 'cell_type', 'type')
REVIEW_SOURCE = 'F review'
CENTRE_COLUMNS = ['centroid_z', 'centroid_y', 'centroid_x']
LOG_COLUMNS = ['edit', 'time', 'action', 'ids', 'before', 'after', 'new_ids', 'centres']


@dataclass(frozen=True)
class SeedSettings:
    """How Load data makes G's seeds.

    Parameters
    ----------
    class_filter : str
        ``positive``, ``negative``, ``both`` (positive seeds, the negatives
        apart) or ``all``.
    mode : str
        ``masks`` (the nuclei) or ``spheres`` (at their centres).
    radius_um, z_radius_um : float
        Sphere radius; along Z apart if given.
    """

    class_filter: str
    mode: str
    radius_um: float = 2.5
    z_radius_um: Optional[float] = None


@dataclass
class SeedArrays:
    """G's seed arrays: ``nuclei_labels`` (the selected class),
    ``nuclei_labels_negative`` (filter ``both`` only), ``seed_labels`` and
    ``all_seed_labels`` (the seeds and every other nucleus as its mask)."""

    nuclei: np.ndarray
    negative: Optional[np.ndarray]
    seeds: np.ndarray
    all_seeds: np.ndarray


EXPORT_SUFFIXES = {'nuclei': '_repaired_nuclei.tif', 'classification': '_classification.csv',
                   'log': '_review_log.csv'}


def export_paths(folder: Path, prefix: str) -> Dict[str, Path]:
    """The files :meth:`NucleusRecord.export` writes into *folder*:
    ``<prefix>_repaired_nuclei.tif``, ``<prefix>_classification.csv`` and
    ``<prefix>_review_log.csv`` (under ``nuclei``, ``classification``,
    ``log``) -- the endings notebooks G and I find them by."""
    folder = Path(folder)
    return {key: folder / f'{prefix}{suffix}' for key, suffix in EXPORT_SUFFIXES.items()}


def _patched(previous: np.ndarray, region: Region, content: np.ndarray) -> np.ndarray:
    """*previous* with *content* in *region*: a new array, or *previous*
    itself when nothing changes there."""
    if np.array_equal(previous[region], content):
        return previous
    patched = previous.copy()
    patched[region] = content
    return patched


def _union(boxes: Sequence[Region]) -> Region:
    """The smallest box holding every box of *boxes*."""
    return tuple(slice(min(b[d].start for b in boxes), max(b[d].stop for b in boxes))
                 for d in range(len(boxes[0])))


def _centre_of_mass(mask: np.ndarray, box: Region) -> np.ndarray:
    """Voxel centre of *mask* (shaped like *box*) in the volume -- the
    arithmetic of ``centroid_spheres.label_centroids``, so the same floats."""
    coords = np.nonzero(mask)
    return np.array([c.mean() + s.start for c, s in zip(coords, box)])


class NucleusRecord:
    """Every nucleus of notebook G, its class and the edits made in G.

    Parameters
    ----------
    labels : np.ndarray
        Nucleus labels, every class (F's ``_repaired_nuclei.tif``).
    table : pandas.DataFrame or None
        F's classification (``label_id``, ``class``, ``split_from``,
        ``centroid_z/y/x``, ...); None for none.
    spacing : sequence of float
        Voxel size (z, y, x) in um.
    class_column : str
        The table's class column.
    id_floor : int
        Largest id used anywhere in the chain so far (``label_lineage``);
        new ids start above it, so none is ever reused.
    source_path : Path, optional
        The nuclei file the record was read from; :meth:`export` records it
        as the input of the exported file's lineage.
    """

    def __init__(self, labels: np.ndarray, table: Optional[pd.DataFrame],
                 spacing: Sequence[float], class_column: str = 'class', *,
                 id_floor: int = 0, source_path: Optional[Path] = None):
        self.labels = np.asarray(labels).astype(np.int32)
        self.spacing = tuple(float(v) for v in spacing)
        self.class_column = class_column
        self.table = self._with_columns(table)
        self._boxes: Dict[int, Region] = {}
        self._mass: Dict[int, np.ndarray] = {}
        for label_id, box in enumerate(ndimage.find_objects(self.labels), start=1):
            if box is not None:
                self._boxes[label_id] = box
                self._mass[label_id] = _centre_of_mass(self.labels[box] == label_id,
                                                       box)
        known = self.table['label_id'].max() if len(self.table) else 0
        self.source_path = None if source_path is None else Path(source_path)
        self._next_id = int(max(int(self.labels.max(initial=0)), int(known),
                                int(id_floor), 0)) + 1
        self._undo: List[dict] = []
        self._log: List[dict] = []
        self._edits = 0                           # numbers edits; never goes down

    def _with_columns(self, table: Optional[pd.DataFrame]) -> pd.DataFrame:
        """A copy of *table* with F's columns (empty ones where missing)."""
        table = pd.DataFrame(columns=['label_id']) if table is None else table.copy()
        defaults = {'split_from': 0, 'source': '', self.class_column: None,
                    'probability': np.nan, **{c: np.nan for c in CENTRE_COLUMNS}}
        for column, value in defaults.items():
            if column not in table.columns:
                table[column] = value
        table['label_id'] = table['label_id'].astype(np.int64)
        table['split_from'] = table['split_from'].fillna(0).astype(np.int64)
        return table.reset_index(drop=True)

    # -- reading ----------------------------------------------------------
    @property
    def log(self) -> pd.DataFrame:
        """One row per edit in effect: ``edit`` (its number), ``time,
        action, ids, before, after, new_ids, centres``."""
        return pd.DataFrame(self._log, columns=LOG_COLUMNS)

    @property
    def last_edit(self) -> Optional[int]:
        """Number of the last edit in effect; None without one."""
        return self._log[-1]['edit'] if self._log else None

    def has_edit(self, number: int) -> bool:
        """Whether edit *number* is in effect (not undone)."""
        return any(row['edit'] == number for row in self._log)

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    def ids(self) -> np.ndarray:
        """The nuclei: ids with voxels, ascending."""
        return np.array(sorted(self._boxes), np.int64)

    def box(self, label_id: int) -> Optional[Region]:
        """Bounding box of a nucleus; None for no nucleus."""
        return self._boxes.get(int(label_id))

    def class_of(self, label_id: int) -> Optional[str]:
        """Class of a nucleus in the table; None without one."""
        rows = self.table.loc[self.table['label_id'] == int(label_id),
                              self.class_column]
        if rows.empty or pd.isna(rows.iloc[0]):
            return None
        return str(rows.iloc[0])

    def centre(self, label_id: int) -> np.ndarray:
        """Where a nucleus's seed sphere goes: the centre placed when it was
        split (in F or G), else its centre of mass (voxels)."""
        label_id = int(label_id)
        rows = self.table.loc[(self.table['label_id'] == label_id)
                              & (self.table['split_from'] > 0), CENTRE_COLUMNS]
        rows = rows.dropna()
        if not rows.empty:
            return rows.iloc[0].to_numpy(float)
        return self._mass[label_id]

    def classes(self) -> Dict[int, Optional[str]]:
        """Class of every nucleus (None without one) -- one pass over the
        table, not one lookup per nucleus."""
        known = {int(i): (None if pd.isna(c) else str(c)) for i, c in
                 self.table[['label_id', self.class_column]].to_numpy()}
        return {i: known.get(i) for i in self._boxes}

    def centres(self) -> Dict[int, np.ndarray]:
        """:meth:`centre` of every nucleus, ascending ids."""
        placed = self.placed_centres()
        return {i: placed.get(i, self._mass[i]) for i in sorted(self._boxes)}

    def placed_centres(self) -> Dict[int, np.ndarray]:
        """``{id: centre}`` of the nuclei with a placed centre."""
        rows = self.table.loc[self.table['split_from'] > 0,
                              ['label_id'] + CENTRE_COLUMNS].dropna()
        return {int(r[0]): np.asarray(r[1:], float) for r in rows.to_numpy()
                if int(r[0]) in self._boxes}

    # -- editing ----------------------------------------------------------
    def _check(self, ids: Sequence[int]) -> List[int]:
        ids = sorted({int(i) for i in ids})
        missing = [i for i in ids if i not in self._boxes]
        if not ids or missing:
            raise ValueError(f'No nucleus {missing or ids} in the labels')
        return ids

    def _begin(self, action: str, region: Region, touched: Sequence[int],
               ids: Sequence[int], before: Sequence, after: Sequence,
               new_ids: Sequence[int] = (), centres: Sequence = ()) -> None:
        """Keep what an edit will change (for undo) and log it."""
        self._undo.append({
            'region': region, 'labels': self.labels[region].copy(),
            'table': self.table,
            'boxes': {i: self._boxes.get(i) for i in touched},
            'mass': {i: self._mass.get(i) for i in touched}})
        self._edits += 1
        self._log.append({
            'edit': self._edits,
            'time': datetime.now().isoformat(timespec='seconds'), 'action': action,
            'ids': list(ids), 'before': list(before), 'after': list(after),
            'new_ids': list(new_ids),
            'centres': [np.round(np.asarray(c, float), 3).tolist() for c in centres]})

    def _rows(self, ids: Sequence[int], cls: str, centres: Sequence[np.ndarray],
              split_from: Sequence[int]) -> pd.DataFrame:
        return pd.DataFrame({
            'label_id': np.asarray(ids, np.int64), 'split_from': list(split_from),
            'source': REVIEW_SOURCE, self.class_column: cls,
            'probability': [1.0 if c == 'positive' else 0.0 for c in
                            ([cls] * len(ids) if isinstance(cls, str) else cls)],
            **{col: [float(c[k]) for c in centres]
               for k, col in enumerate(CENTRE_COLUMNS)}})

    def set_class(self, ids: Sequence[int], cls: str) -> Region:
        """Give the nuclei *ids* the class *cls* (``positive`` /
        ``negative``); a nucleus without a row gets one."""
        if cls not in CLASSES:
            raise ValueError(f"Unknown class '{cls}' -- use one of {CLASSES}")
        ids = self._check(ids)
        region = _union([self._boxes[i] for i in ids])
        self._begin('set_class', region, [], ids, [self.class_of(i) for i in ids],
                    [cls] * len(ids))
        table = self.table.copy()
        known = table['label_id'].isin(ids)
        table.loc[known, self.class_column] = cls
        table.loc[known, 'source'] = REVIEW_SOURCE
        table.loc[known, 'probability'] = 1.0 if cls == 'positive' else 0.0
        new = [i for i in ids if i not in set(table.loc[known, 'label_id'])]
        if new:
            table = pd.concat([table, self._rows(new, cls, [self._mass[i] for i in new],
                                                 [0] * len(new))], ignore_index=True)
        self.table = table
        return region

    def delete(self, ids: Sequence[int]) -> Region:
        """Remove the nuclei *ids*: voxels and rows."""
        ids = self._check(ids)
        region = _union([self._boxes[i] for i in ids])
        self._begin('delete', region, ids, ids, [self.class_of(i) for i in ids],
                    [None] * len(ids))
        labels = self.labels.copy()
        box = labels[region]
        box[np.isin(box, ids)] = 0
        self.labels = labels
        self.table = self.table[~self.table['label_id'].isin(ids)].reset_index(
            drop=True)
        for i in ids:
            self._boxes.pop(i)
            self._mass.pop(i)
        return region

    def reserve_ids(self, count: int) -> List[int]:
        """*count* ids no nucleus has or will get -- for seeds without one."""
        return self._new_ids(count)

    def _new_ids(self, count: int) -> List[int]:
        first = self._next_id
        if first + count - 1 > np.iinfo(np.int32).max:
            raise ValueError(f'No free label id for {count} nuclei')
        self._next_id += count
        return list(range(first, first + count))

    def _place(self, labels: np.ndarray, region: Region, pieces: np.ndarray,
               new_ids: Sequence[int]) -> None:
        """Pieces 1..n of *region* as *new_ids* in *labels*; their boxes and
        centres of mass."""
        offset = [s.start for s in region]
        for piece, box in enumerate(ndimage.find_objects(pieces), start=1):
            if box is None or piece > len(new_ids):
                continue
            new_id = new_ids[piece - 1]
            mask = pieces[box] == piece
            labels[region][box][mask] = new_id
            whole = tuple(slice(s.start + o, s.stop + o) for s, o in zip(box, offset))
            self._boxes[new_id] = whole
            self._mass[new_id] = _centre_of_mass(mask, whole)

    def split(self, label_id: int, centres: np.ndarray, classes: Sequence[str],
              cut: str = 'neck') -> Tuple[List[int], Region]:
        """Replace a nucleus by one per placed centre (voxels of the volume),
        cut along the neck or to the nearest centre
        (:func:`label_split.split_mask`), each piece with its class.  A piece
        keeps the id the first split started from (``split_from``)."""
        (label_id,) = self._check([label_id])
        centres = np.asarray(centres, float).reshape(-1, 3)
        classes = list(classes)
        if len(classes) != len(centres) or any(c not in CLASSES for c in classes):
            raise ValueError('Give one class (positive / negative) per centre')
        region = self._boxes[label_id]
        offset = np.array([s.start for s in region])
        pieces = label_split.split_mask(self.labels[region] == label_id,
                                        centres - offset, self.spacing, cut)
        new_ids = self._new_ids(len(centres))
        row = self.table.loc[self.table['label_id'] == label_id, 'split_from']
        original = int(row.iloc[0]) if len(row) and int(row.iloc[0]) > 0 else label_id
        self._begin('split', region, [label_id] + new_ids, [label_id],
                    [self.class_of(label_id)], classes, new_ids, centres)
        labels = self.labels.copy()
        self._boxes.pop(label_id)
        self._mass.pop(label_id)
        self._place(labels, region, pieces, new_ids)
        self.labels = labels
        table = self.table[self.table['label_id'] != label_id]
        self.table = pd.concat(
            [table, self._rows(new_ids, classes, list(centres),
                               [original] * len(new_ids))], ignore_index=True)
        return new_ids, region

    def add(self, region: Region, mask: np.ndarray, cls: str) -> Tuple[int, Region]:
        """A new nucleus from *mask* over *region* where no nucleus is yet
        (e.g. an outline drawn in G), with the class *cls*."""
        if cls not in CLASSES:
            raise ValueError(f"Unknown class '{cls}' -- use one of {CLASSES}")
        region = tuple(region)
        free = np.asarray(mask, bool) & (self.labels[region] == 0)
        if not free.any():
            raise ValueError('The new nucleus has no free voxels')
        (new_id,) = self._new_ids(1)
        self._begin('add', region, [new_id], [], [], [cls], [new_id])
        labels = self.labels.copy()
        self._place(labels, region, free.astype(np.uint8), [new_id])
        self.labels = labels
        self.table = pd.concat(
            [self.table, self._rows([new_id], cls, [self._mass[new_id]], [0])],
            ignore_index=True)
        return new_id, self._boxes[new_id]

    def undo(self) -> Optional[Region]:
        """Take back the last edit; the region it touched, None for none."""
        if not self._undo:
            return None
        last = self._undo.pop()
        self._log.pop()
        region = last['region']
        if not np.array_equal(self.labels[region], last['labels']):
            labels = self.labels.copy()
            labels[region] = last['labels']
            self.labels = labels
        self.table = last['table']
        for store, before in ((self._boxes, last['boxes']), (self._mass, last['mass'])):
            for label_id, value in before.items():
                if value is None:
                    store.pop(label_id, None)
                else:
                    store[label_id] = value
        return region

    # -- files ------------------------------------------------------------
    @classmethod
    def read(cls, nuclei_path: Path, table_path: Optional[Path],
             spacing: Sequence[float]) -> 'NucleusRecord':
        """A record from a nuclei TIFF and its classification CSV (F's or
        :meth:`export`'s); without the CSV every nucleus is unclassified.
        New ids start above the ``id_floor`` of the file's lineage."""
        import tifffile

        labels = tifffile.imread(str(nuclei_path)).astype(np.int32)
        table = None
        if table_path is not None and Path(table_path).is_file():
            table = pd.read_csv(table_path)
        column = next((c for c in CLASS_COLUMNS if table is not None
                       and c in table.columns), 'class')
        return cls(labels, table, spacing, column,
                   id_floor=label_lineage.id_floor_of(nuclei_path, labels),
                   source_path=nuclei_path)

    def export(self, folder: Optional[Path] = None, prefix: str = '',
               paths: Optional[Dict[str, Path]] = None) -> Dict[str, Path]:
        """Write ``<prefix>_repaired_nuclei.tif`` (every nucleus; uint16
        while the ids fit, else uint32), ``<prefix>_classification.csv``
        (the table, by id) and ``<prefix>_review_log.csv`` (the edits) into
        *folder*, made if missing -- or exactly into *paths*
        (``nuclei``, ``classification``, ``log``; see :func:`export_paths`).
        A record read from a file also gets the lineage of the nuclei
        (``label_lineage``); a failure there only logs.

        Returns
        -------
        dict
            Paths under ``nuclei``, ``classification``, ``log``.
        """
        import tifffile
        from cell_segmentation import label_tiff_dtype

        if paths is None:
            if folder is None:
                raise ValueError('export needs a folder (and prefix) or the paths')
            paths = export_paths(folder, prefix)
        paths = {key: Path(paths[key]) for key in EXPORT_SUFFIXES}
        folder = paths['nuclei'].parent
        for path in paths.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(str(paths['nuclei']),
                         self.labels.astype(label_tiff_dtype(self.labels)))
        self.table.sort_values('label_id').to_csv(paths['classification'],
                                                  index=False)
        log = self.log
        for column in ('ids', 'before', 'after', 'new_ids', 'centres'):
            log[column] = [' '.join(str(v) for v in values) for values in log[column]]
        log.to_csv(paths['log'], index=False)
        logger.info('Exported %d nuclei, %d edits to %s', len(self._boxes),
                    len(self._log), folder)
        if self.source_path is not None:
            try:
                label_lineage.write(paths['nuclei'], 'G', self.source_path,
                                    id_floor=self._next_id - 1,
                                    classes=paths['classification'])
            except Exception as error:
                logger.warning('lineage of %s not written: %s', paths['nuclei'], error)
        return paths

    # -- seeds ------------------------------------------------------------
    def _lut(self, ids: Sequence[int]) -> np.ndarray:
        lut = np.zeros(self._next_id + 1, bool)
        lut[np.asarray(list(ids), np.int64)] = True
        return lut

    def _class_ids(self, cls: str) -> List[int]:
        rows = self.table.loc[self.table[self.class_column] == cls, 'label_id']
        return [int(i) for i in rows if int(i) in self._boxes]

    def _selection(self, class_filter: str) -> Tuple[Optional[np.ndarray],
                                                     Optional[np.ndarray]]:
        """Lookup tables of the selected nuclei (None: every one) and, for
        ``both``, of the negatives."""
        if class_filter in ('positive', 'both'):
            negative = self._lut(self._class_ids('negative')) \
                if class_filter == 'both' else None
            return self._lut(self._class_ids('positive')), negative
        if class_filter == 'negative':
            return self._lut(self._class_ids('negative')), None
        return None, None

    def _sphere_centres(self, selected: Optional[np.ndarray]) -> Dict[int, np.ndarray]:
        """Centres of the selected nuclei's spheres, ascending ids (the order
        ``paint_spheres`` breaks ties by)."""
        return {i: c for i, c in self.centres().items()
                if selected is None or selected[i]}

    def _semi_axes(self, settings: SeedSettings) -> Tuple[float, float, float]:
        r = float(settings.radius_um)
        return (float(settings.z_radius_um or r), r, r)

    def _paint_region(self, region: Region, centres: Dict[int, np.ndarray],
                      settings: SeedSettings) -> np.ndarray:
        """``paint_spheres`` of *centres* inside *region* only: each sphere's
        distances as computed for the whole volume, so the same voxels."""
        shape = self.labels.shape
        out = np.zeros(tuple(s.stop - s.start for s in region), np.int32)
        nearest = np.full(out.shape, np.inf, np.float32)
        if not centres:
            return out
        reach = np.array([int(r / v + 1e-9) for r, v in
                          zip(self._semi_axes(settings), self.spacing)])
        ids = np.array(list(centres))
        rounded = np.array([[int(round(c)) for c in centres[i]] for i in ids])
        low = np.array([s.start for s in region]) - reach
        high = np.array([s.stop - 1 for s in region]) + reach
        near = np.all((rounded >= low) & (rounded <= high), axis=1)
        for label_id in ids[near]:
            box, distance = sphere_distance(centres[label_id], self.spacing,
                                            settings.radius_um, settings.z_radius_um,
                                            shape)
            meet = tuple(slice(max(a.start, b.start), min(a.stop, b.stop))
                         for a, b in zip(box, region))
            if any(s.start >= s.stop for s in meet):
                continue
            part = distance[tuple(slice(m.start - a.start, m.stop - a.start)
                                  for m, a in zip(meet, box))]
            local = tuple(slice(m.start - b.start, m.stop - b.start)
                          for m, b in zip(meet, region))
            within = inside(part)
            part = part.astype(np.float32)
            take = within & (part < nearest[local])
            nearest[local][take] = part[take]
            out[local][take] = label_id
        return out

    def seeds(self, settings: SeedSettings, previous: Optional[SeedArrays] = None,
              region: Optional[Region] = None) -> SeedArrays:
        """G's seed arrays, as Load data derives them from the nuclei and
        their classes: the selected class's nuclei, their masks or spheres
        (at the placed centre of a split piece, else the centre of mass), and
        those with every other nucleus as its mask.

        With *previous* (derived before the last edit) and the *region* the
        edit returned, only that region -- with the spheres' reach around it
        -- is derived again; arrays that change there are new copies, the
        others are *previous*'s.

        Parameters
        ----------
        settings : SeedSettings
        previous : SeedArrays, optional
        region : tuple of slice, optional

        Returns
        -------
        SeedArrays
        """
        if settings.mode not in ('masks', 'spheres'):
            raise ValueError(f"Unknown seed mode '{settings.mode}' -- use 'masks' "
                             "or 'spheres'")
        selected, negative = self._selection(settings.class_filter)
        labels = self.labels
        spheres = settings.mode == 'spheres'
        if previous is None or region is None:
            nuclei = labels if selected is None else np.where(selected[labels],
                                                              labels, 0)
            negatives = None if negative is None else np.where(negative[labels],
                                                               labels, 0)
            seeds = nuclei if not spheres else paint_spheres(
                labels.shape, self._sphere_centres(selected), self.spacing,
                settings.radius_um, settings.z_radius_um, dtype=np.int32)
            if selected is None:
                return SeedArrays(nuclei, negatives, seeds, seeds)
            others = np.where(selected[labels], 0, labels)
            return SeedArrays(nuclei, negatives, seeds,
                              np.where(seeds > 0, seeds, others))

        pad = ([int(r / v + 1e-9) + 1 for r, v in
                zip(self._semi_axes(settings), self.spacing)] if spheres else [0] * 3)
        around = tuple(slice(max(0, s.start - p), min(n, s.stop + p))
                       for s, p, n in zip(region, pad, labels.shape))
        part = labels[around]
        if selected is None:
            nuclei = labels
        else:
            nuclei = _patched(previous.nuclei, around,
                              np.where(selected[part], part, 0))
        negatives = None if negative is None or previous.negative is None else \
            _patched(previous.negative, around, np.where(negative[part], part, 0))
        if spheres:
            seeds = _patched(previous.seeds, around, self._paint_region(
                around, self._sphere_centres(selected), settings))
        else:
            seeds = nuclei
        if selected is None:
            return SeedArrays(nuclei, negatives, seeds, seeds)
        seed_part = seeds[around]
        all_seeds = _patched(previous.all_seeds, around, np.where(
            seed_part > 0, seed_part, np.where(selected[part], 0, part)))
        return SeedArrays(nuclei, negatives, seeds, all_seeds)
