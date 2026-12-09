"""Notebook I's table: one row per nucleus of a sample, with its class (F's
classification, G's review), the measures of :mod:`object_measures`, F's
classifier columns and H's results; and a catalogue grouping its columns
(group, channel, compartment, measure) for the axis choosers.

H's table is joined on the cell id (a cell has the id of its nucleus);
nuclei without a cell, or without an H row, have its columns empty.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import object_measures as om

log = logging.getLogger(__name__)

GROUPS = ('Identity', 'Position', 'Nucleus shape', 'Cell shape', 'Intensity', 'Dots',
          'F classifier')
UNCLASSIFIED = 'unclassified'
# Identity columns taken from the classification, when present
_IDENTITY = ('probability', 'source', 'split_from', 'surface_row', 'at_gap')
_NOT_FEATURES = ('label_id', 'class') + _IDENTITY


@dataclass
class PopulationTable:
    """The table and its catalogue.

    Attributes
    ----------
    data : pd.DataFrame
        One row per nucleus (index ``label_id``).
    catalogue : pd.DataFrame
        Per column of *data*: ``column, group, channel, compartment,
        measure`` (empty where they do not apply).
    notes : list of str
        What the join found worth saying.
    """

    data: pd.DataFrame
    catalogue: pd.DataFrame
    notes: List[str] = field(default_factory=list)

    def columns(self, group: str, channel: Optional[str] = None,
                compartment: Optional[str] = None) -> List[str]:
        """The columns of a group, optionally of one channel / compartment,
        in table order."""
        rows = self.catalogue[self.catalogue['group'] == group]
        if channel is not None:
            rows = rows[rows['channel'] == channel]
        if compartment is not None:
            rows = rows[rows['compartment'] == compartment]
        return list(rows['column'])

    def numeric(self) -> List[str]:
        """The columns that can be plotted (True / False as 1 / 0: class
        and cell can be gated)."""
        return [c for c in self.data.columns if pd.api.types.is_numeric_dtype(self.data[c])]


def check_cells(cells: np.ndarray, nuclei: np.ndarray) -> Tuple[List[int], List[int]]:
    """Whether cells and nuclei belong together.

    Returns
    -------
    tuple of list
        Cell ids that are no nucleus id (cells of another export), and cell
        ids whose cell does not overlap their nucleus.
    """
    cell_ids = set(np.unique(cells).tolist()) - {0}
    nucleus_ids = set(np.unique(nuclei).tolist()) - {0}
    on_nucleus = set(np.unique(cells[(cells > 0) & (cells == nuclei)]).tolist())
    return sorted(cell_ids - nucleus_ids), sorted((cell_ids & nucleus_ids) - on_nucleus)


def read_g_table(path: Optional[Path]) -> Optional[pd.DataFrame]:
    """H's results table (``cell_morphology_results.csv``), or None when
    there is none."""
    if path is None or not Path(path).is_file():
        return None
    table = pd.read_csv(path)
    if 'label_id' not in table.columns:
        raise ValueError(f'{Path(path).name}: no label_id column -- not an H results table')
    return table


def read_dots_table(path: Optional[Path]) -> Optional[pd.DataFrame]:
    """G's dots per cell (``<prefix>_cell_dots.csv``), or None when there is
    none."""
    if path is None or not Path(path).is_file():
        return None
    table = pd.read_csv(path)
    if 'label_id' not in table.columns:
        raise ValueError(f'{Path(path).name}: no label_id column -- not a dots table of G')
    return table


def _row(column: str, group: str, channel: str = '', compartment: str = '',
         measure: str = '') -> dict:
    return {'column': column, 'group': group, 'channel': channel,
            'compartment': compartment, 'measure': measure}


def build_table(measures: pd.DataFrame, classification: pd.DataFrame, sample: str,
                channels: Sequence[str], g_table: Optional[pd.DataFrame] = None,
                dots_table: Optional[pd.DataFrame] = None) -> PopulationTable:
    """Join everything known per nucleus.

    Parameters
    ----------
    measures : pd.DataFrame
        :func:`object_measures.measure_objects` (index ``label_id``).
    classification : pd.DataFrame
        F's / G's classification (``label_id``, ``class``, ...); nuclei
        without a row are unclassified.
    sample : str
        The image stem.
    channels : sequence of str
        The channel keys the measures were made with.
    g_table : pd.DataFrame, optional
        H's results (``label_id`` = cell id).
    dots_table : pd.DataFrame, optional
        G's dots per cell (:func:`read_dots_table`; ``label_id`` = cell id).

    Returns
    -------
    PopulationTable
    """
    notes: List[str] = []
    ids = measures.index
    rows = classification.drop_duplicates('label_id').set_index('label_id').reindex(ids)
    identity = pd.DataFrame(index=ids)
    identity['sample'] = sample
    identity['class'] = (rows['class'] if 'class' in rows else pd.Series(index=ids, dtype=object)
                         ).fillna(UNCLASSIFIED)
    identity['positive'] = identity['class'] == 'positive'      # gateable as 1 / 0
    for column in _IDENTITY[:3]:
        if column in rows:
            identity[column] = rows[column]
    identity['has_cell'] = measures['has_cell']
    for column in _IDENTITY[3:]:
        if column in rows:
            identity[column] = rows[column]

    features = [c for c in classification.columns
                if c not in _NOT_FEATURES and not c.startswith('centroid_')
                and pd.api.types.is_numeric_dtype(classification[c])]
    e_columns = rows[features].rename(
        columns={c: f'E_{c}' for c in features if c in measures.columns})

    parts = [identity, measures.drop(columns='has_cell'), e_columns]
    catalogue = [_row(c, 'Identity') for c in identity.columns]
    for part in ('nuc', 'cell'):
        catalogue += [_row(f'{part}_{a}_um', 'Position', compartment=part, measure=a)
                      for a in om.POSITION_AXES]
    for part, group in (('nuc', 'Nucleus shape'), ('cell', 'Cell shape')):
        catalogue += [_row(f'{part}_{m}', group, compartment=part, measure=m)
                      for m in om.SHAPE_MEASURES]
    catalogue.append(_row('nc_ratio', 'Cell shape', measure='nc_ratio'))
    catalogue += [_row(om.intensity_column(ch, comp, m), 'Intensity', ch, comp, m)
                  for ch in channels for comp in om.COMPARTMENTS
                  for m in om.INTENSITY_MEASURES]
    catalogue += [_row(c, 'F classifier') for c in e_columns.columns]

    if g_table is not None:
        # H measured the cells: a row of an id without a cell is another
        # sample's (every sample numbers its nuclei from 1)
        cell_ids = ids[measures['has_cell'].to_numpy(bool)]
        g = g_table.drop_duplicates('label_id').set_index('label_id')
        stray = int((~g.index.isin(cell_ids)).sum())
        if stray:
            notes.append(f'{stray} H rows match no cell (H table of another export?)')
        g = g[g.index.isin(cell_ids)].reindex(ids).add_prefix('G_')
        parts.append(g)
        catalogue += [_row(c, 'Cell shape') for c in g.columns]     # H's morphology

    if dots_table is not None:
        # G's dots per cell, joined as H's rows are
        cell_ids = ids[measures['has_cell'].to_numpy(bool)]
        dots = dots_table.drop_duplicates('label_id').set_index('label_id')
        stray = int((~dots.index.isin(cell_ids)).sum())
        if stray:
            notes.append(f'{stray} dot rows match no cell (dots of another export?)')
        dots = dots[dots.index.isin(cell_ids)].reindex(ids)
        parts.append(dots)
        catalogue += [_row(c, 'Dots') for c in dots.columns]

    data = pd.concat(parts, axis=1)
    data.index.name = 'label_id'
    catalogue = pd.DataFrame(catalogue).set_index('column').reindex(data.columns)
    catalogue = catalogue.reset_index().rename(columns={'index': 'column'})
    for note in notes:
        log.info(note)
    return PopulationTable(data, catalogue, notes)


def export_paths(out_dir: Path, stem: str, addition: str = '', time=None) -> Dict[str, Path]:
    """The files of notebook I's export, prefixed ``<stem>_<YYYYMMDD_HHMM>``
    (*addition* before each extension, see ``morphisto_io.with_addition``):
    ``table`` (``_cytometry.csv``), ``gates`` (``_gates.json``), ``summary``
    (``_populations.csv``) and ``session`` (``_session.json``)."""
    from datetime import datetime

    from morphisto_io import with_addition

    out_dir = Path(out_dir)
    prefix = f'{stem}_{(time or datetime.now()):%Y%m%d_%H%M}'
    names = {'table': '_cytometry.csv', 'gates': '_gates.json',
             'summary': '_populations.csv', 'session': '_session.json'}
    return {k: with_addition(out_dir / f'{prefix}{v}', addition) for k, v in names.items()}


def export(table: PopulationTable, tree, out_dir: Path, stem: str,
           time=None, paths: Optional[Dict[str, Path]] = None) -> Dict[str, Path]:
    """The table with a column per population, the gates and a summary per
    population, prefixed ``<stem>_<YYYYMMDD_HHMM>``.

    Parameters
    ----------
    table : PopulationTable
    tree : gating.GatingTree
    out_dir : Path
    stem : str
        The image stem.
    time : datetime, optional
        The time in the names (now).
    paths : dict, optional
        Where to write instead (:func:`export_paths`; ``table``, ``gates``,
        ``summary`` are used).

    Returns
    -------
    dict
        ``table`` (``_cytometry.csv``: the table plus ``pop_<name>``
        True/False), ``gates`` (``_gates.json``) and ``summary``
        (``_populations.csv``: parent, count, % of parent, % of all, median
        of every measure).
    """
    import json
    import re

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    planned = export_paths(out_dir, stem, time=time) if paths is None else dict(paths)
    paths = {k: Path(planned[k]) for k in ('table', 'gates', 'summary')}
    data = table.data.copy()
    for name in list(tree.populations)[1:]:
        # a marker's + / - (quadrants: 'Iba1+ CD44-') stay readable
        signs = re.sub(r'-(?=\s|$)', '_neg', re.sub(r'\+(?=\s|$)', '_pos', name))
        column = 'pop_' + (re.sub(r'[^0-9A-Za-z]+', '_', signs).strip('_') or 'population')
        while column in data.columns:
            column += '_'
        data[column] = tree.members(name)
    data.to_csv(paths['table'])
    paths['gates'].write_text(json.dumps(tree.to_json(), indent=1))

    numeric = table.numeric()
    rows = []
    for name, population in tree.populations.items():
        members = tree.members(name)
        medians = table.data.loc[members, numeric].median()
        rows.append({'population': name, 'parent': population.parent or '',
                     'count': int(members.sum()),
                     'pct_parent': tree.percent_of_parent(name),
                     'pct_all': 100.0 * members.sum() / max(len(members), 1),
                     **{f'median_{c}': v for c, v in medians.items()}})
    pd.DataFrame(rows).to_csv(paths['summary'], index=False)
    return paths
