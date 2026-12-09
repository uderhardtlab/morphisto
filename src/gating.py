"""FlowJo-like gating on notebook I's table -- no display code.

A population is its parent's rows that meet a condition; the root holds
every nucleus.  Conditions: a polygon, rectangle or ellipse on two columns,
a range on one, a quadrant (four populations from one point), a combination
of populations (AND / OR / NOT), a region of the tissue and picked nuclei.

A gate keeps the columns and scales (linear, log10, arcsinh) it was drawn
on and tests membership in that scaled space: a polygon drawn on log axes
has straight edges in log space.  Coordinates are in data units -- the
ellipse's radii and angle excepted, which only have a meaning in the scaled
axes -- so gates carry over to another sample (:meth:`GatingTree.to_json`).
Empty values (a nucleus without a cell, on a cell column) are never inside.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = 'All nuclei'
SCALES = ('linear', 'log', 'arcsinh')
# Population colours: none of the class colours (red, grey, blue) nor the
# review highlight's yellow and magenta
PALETTE = ('#ff7f0e', '#2ca02c', '#7b2cbf', '#00e5ff', '#bcbd22', '#ff8fab',
           '#8c564b', '#008080', '#7fff00', '#c71585')
QUADRANTS = ('--', '+-', '-+', '++')
JSON_VERSION = 1


@dataclass
class Axis:
    """A column and its scale; *floor* (log) and *cofactor* (arcsinh) fixed
    when the gate was made (:func:`axis_for`)."""

    column: str
    scale: str = 'linear'
    cofactor: Optional[float] = None
    floor: Optional[float] = None


def _floor(values: np.ndarray) -> float:
    positive = values[np.isfinite(values) & (values > 0)]
    return float(positive.min() / 10) if positive.size else 1.0


def _cofactor(values: np.ndarray) -> float:
    magnitude = np.abs(values[np.isfinite(values)])
    magnitude = magnitude[magnitude > 0]
    return float(np.percentile(magnitude, 10)) if magnitude.size else 1.0


def axis_for(column: str, values: np.ndarray, scale: str = 'linear') -> Axis:
    """An axis of *column* in *scale*, its log floor (smallest positive
    value / 10, else 1) or arcsinh cofactor (10th percentile of the non-zero
    magnitudes, else 1) taken from *values*."""
    values = np.asarray(values, float)
    if scale == 'log':
        return Axis(column, scale, floor=_floor(values))
    if scale == 'arcsinh':
        return Axis(column, scale, cofactor=_cofactor(values))
    if scale != 'linear':
        raise ValueError(f"Unknown scale '{scale}' -- one of {SCALES}")
    return Axis(column)


def transform(values: np.ndarray, axis: Axis, clamp: bool = True) -> np.ndarray:
    """*values* in the axis' scale: log10, arcsinh(value / cofactor) or as
    they are; empty stays empty.

    On a log axis, data (*clamp*) below the floor sit at the floor.  Gate
    corners are not clamped -- a corner dragged below the floor line stays
    below it, so the gate holds the dots there; a corner at or below 0 lies a
    decade below the floor.
    """
    values = np.asarray(values, float)
    if axis.scale == 'log':
        floor = axis.floor if axis.floor is not None else _floor(values)
        if clamp:
            return np.log10(np.maximum(values, floor))
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(values > 0, np.log10(np.where(values > 0, values, 1.0)),
                            np.log10(floor) - 1.0)
    if axis.scale == 'arcsinh':
        return np.arcsinh(values / (axis.cofactor or _cofactor(values)))
    return values


def untransform(values: np.ndarray, axis: Axis) -> np.ndarray:
    """Scaled values back in data units (:func:`transform` inverted; below
    the log floor too)."""
    values = np.asarray(values, float)
    if axis.scale == 'log':
        return 10.0 ** values
    if axis.scale == 'arcsinh':
        return np.sinh(values) * (axis.cofactor or 1.0)
    return values


def _scaled(table: pd.DataFrame, axis: Axis) -> np.ndarray:
    return transform(table[axis.column].to_numpy(dtype=float), axis)


def _point(axis: Axis, value: float) -> float:
    """A gate's corner, edge or centre in the scaled axis (not clamped)."""
    return float(transform(np.array([value]), axis, clamp=False)[0])


@dataclass
class PolygonGate:
    """Inside a polygon (vertices in data units) on two axes."""

    x: Axis
    y: Axis
    vertices: List[Tuple[float, float]]
    kind: str = 'polygon'

    def columns(self) -> List[str]:
        return [self.x.column, self.y.column]

    def inside(self, table: pd.DataFrame) -> np.ndarray:
        from matplotlib.path import Path

        tx, ty = _scaled(table, self.x), _scaled(table, self.y)
        corners = np.asarray(self.vertices, float)
        path = Path(np.column_stack([transform(corners[:, 0], self.x, clamp=False),
                                     transform(corners[:, 1], self.y, clamp=False)]))
        known = np.isfinite(tx) & np.isfinite(ty)
        out = np.zeros(len(table), bool)
        if known.any():
            out[known] = path.contains_points(np.column_stack([tx[known], ty[known]]))
        return out


def rectangle(x: Axis, y: Axis, low: Tuple[float, float],
              high: Tuple[float, float]) -> PolygonGate:
    """A rectangle between two corners (data units): a polygon of kind
    'rectangle' (a rectangle in every monotonic scale)."""
    (x0, y0), (x1, y1) = low, high
    return PolygonGate(x, y, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], kind='rectangle')


@dataclass
class EllipseGate:
    """Inside an ellipse: centre in data units, radii and angle (degrees)
    in the scaled axes."""

    x: Axis
    y: Axis
    centre: Tuple[float, float]
    radii: Tuple[float, float]
    angle: float = 0.0
    kind: str = 'ellipse'

    def columns(self) -> List[str]:
        return [self.x.column, self.y.column]

    def inside(self, table: pd.DataFrame) -> np.ndarray:
        u = _scaled(table, self.x) - _point(self.x, self.centre[0])
        v = _scaled(table, self.y) - _point(self.y, self.centre[1])
        turn = np.radians(self.angle)
        a = (u * np.cos(turn) + v * np.sin(turn)) / self.radii[0]
        b = (-u * np.sin(turn) + v * np.cos(turn)) / self.radii[1]
        return np.nan_to_num(a * a + b * b, nan=np.inf) <= 1


@dataclass
class RangeGate:
    """Between *low* and *high* (data units, both included) on one axis."""

    x: Axis
    low: float
    high: float
    kind: str = 'range'

    def columns(self) -> List[str]:
        return [self.x.column]

    def inside(self, table: pd.DataFrame) -> np.ndarray:
        values = _scaled(table, self.x)
        with np.errstate(invalid='ignore'):
            return (values >= _point(self.x, self.low)) & (values <= _point(self.x, self.high))


@dataclass
class QuadrantGate:
    """One quadrant around *point*: ``'+-'`` = at or above on x, below on y."""

    x: Axis
    y: Axis
    point: Tuple[float, float]
    quadrant: str
    kind: str = 'quadrant'

    def columns(self) -> List[str]:
        return [self.x.column, self.y.column]

    def inside(self, table: pd.DataFrame) -> np.ndarray:
        tx, ty = _scaled(table, self.x), _scaled(table, self.y)
        known = np.isfinite(tx) & np.isfinite(ty)
        with np.errstate(invalid='ignore'):
            right = tx >= _point(self.x, self.point[0])
            up = ty >= _point(self.y, self.point[1])
        return known & (right == (self.quadrant[0] == '+')) & (up == (self.quadrant[1] == '+'))


@dataclass
class TissueRegionGate:
    """Nucleus centres inside a polygon drawn in the tissue (y, x in um),
    within *z_range_um* (both included) if given."""

    polygon_yx_um: List[Tuple[float, float]]
    z_range_um: Optional[Tuple[float, float]] = None
    kind: str = 'region'

    def columns(self) -> List[str]:
        return ['nuc_y_um', 'nuc_x_um', 'nuc_z_um']

    def inside(self, table: pd.DataFrame) -> np.ndarray:
        from matplotlib.path import Path

        yx = table[['nuc_y_um', 'nuc_x_um']].to_numpy(dtype=float)
        known = np.isfinite(yx).all(axis=1)
        out = np.zeros(len(table), bool)
        if known.any():
            out[known] = Path(np.asarray(self.polygon_yx_um, float)).contains_points(yx[known])
        if self.z_range_um is not None:
            z = table['nuc_z_um'].to_numpy(dtype=float)
            with np.errstate(invalid='ignore'):
                out &= (z >= self.z_range_um[0]) & (z <= self.z_range_um[1])
        return out


@dataclass
class PickedGate:
    """The nuclei *ids*, picked one by one."""

    ids: List[int]
    kind: str = 'picked'

    def columns(self) -> List[str]:
        return []

    def inside(self, table: pd.DataFrame) -> np.ndarray:
        return np.asarray(table.index.isin(self.ids))


@dataclass
class CombineGate:
    """AND / OR of populations, or NOT of one (its parent's rows outside it)."""

    op: str
    names: List[str]
    kind: str = 'combine'

    def columns(self) -> List[str]:
        return []


CONDITIONS = {'polygon': PolygonGate, 'rectangle': PolygonGate, 'ellipse': EllipseGate,
              'range': RangeGate, 'quadrant': QuadrantGate, 'region': TissueRegionGate,
              'picked': PickedGate, 'combine': CombineGate}


def _condition(data: Dict[str, Any]) -> Any:
    """A condition from its JSON form."""
    data = dict(data)
    for key in ('x', 'y'):
        if isinstance(data.get(key), dict):
            data[key] = Axis(**data[key])
    for key in ('centre', 'radii', 'point', 'z_range_um'):
        if data.get(key) is not None:
            data[key] = tuple(data[key])
    return CONDITIONS[data['kind']](**data)


@dataclass
class Population:
    """A named population: *parent*'s rows that meet *condition*."""

    name: str
    parent: Optional[str]
    condition: Any
    colour: str
    visible: bool = True


class GatingTree:
    """The populations of a table, the root first, in the order made.

    Parameters
    ----------
    table : pd.DataFrame
        One row per nucleus (index ``label_id``).
    """

    def __init__(self, table: pd.DataFrame):
        self.table = table
        self.populations: Dict[str, Population] = {
            ROOT: Population(ROOT, None, None, '#ffffff')}
        self._members: Dict[str, np.ndarray] = {}

    # -- making and changing ----------------------------------------------
    def _colour(self) -> str:
        used = {p.colour for p in self.populations.values()}
        free = [c for c in PALETTE if c not in used]
        return free[0] if free else PALETTE[(len(self.populations) - 1) % len(PALETTE)]

    def _ancestors(self, name: str) -> List[str]:
        chain, parent = [], self.populations[name].parent
        while parent is not None:
            chain.append(parent)
            parent = self.populations[parent].parent
        return chain

    def _combine_parent(self, condition: CombineGate) -> str:
        unknown = [n for n in condition.names if n not in self.populations]
        if unknown or not condition.names:
            raise ValueError(f'No population {unknown or condition.names}')
        if condition.op == 'not':
            if len(condition.names) != 1:
                raise ValueError('NOT takes one population')
            return self.populations[condition.names[0]].parent or ROOT
        if condition.op not in ('and', 'or'):
            raise ValueError(f"Unknown combination '{condition.op}'")
        chains = [self._ancestors(n) for n in condition.names]
        return next(a for a in chains[0] if all(a in chain for chain in chains[1:]))

    def add(self, name: str, parent: Optional[str], condition: Any,
            colour: Optional[str] = None) -> Population:
        """A new population (a combination finds its parent itself)."""
        if name in self.populations:
            raise ValueError(f"There is a population '{name}' already")
        if isinstance(condition, CombineGate):
            parent = self._combine_parent(condition)
        elif parent not in self.populations:
            raise ValueError(f"No population '{parent}'")
        population = Population(name, parent, condition, colour or self._colour())
        self.populations[name] = population
        self._members.clear()
        return population

    def add_quadrant(self, parent: str, x: Axis, y: Axis,
                     point: Tuple[float, float]) -> List[Population]:
        """The four quadrants around *point*, named after the axes."""
        names = [f'{x.column}{q[0]} {y.column}{q[1]}' for q in QUADRANTS]
        taken = [n for n in names if n in self.populations]
        if taken:
            raise ValueError(f'There are populations {taken} already')
        return [self.add(n, parent, QuadrantGate(x, y, tuple(point), q))
                for n, q in zip(names, QUADRANTS)]

    def update(self, name: str, condition: Any) -> None:
        """A population's new condition (an edited gate)."""
        self.populations[name].condition = condition
        self._members.clear()

    def rename(self, old: str, new: str) -> None:
        """Rename a population; children and combinations follow."""
        if new in self.populations:
            raise ValueError(f"There is a population '{new}' already")
        if old == ROOT:
            raise ValueError('The root keeps its name')
        renamed = {}
        for name, population in self.populations.items():
            if population.parent == old:
                population.parent = new
            if isinstance(population.condition, CombineGate):
                population.condition.names = [new if n == old else n
                                              for n in population.condition.names]
            if name == old:
                population.name = new
            renamed[population.name] = population
        self.populations = renamed
        self._members.clear()

    def remove(self, name: str) -> List[str]:
        """Remove a population, everything below it and every combination
        using any of them; the names removed, in tree order."""
        if name == ROOT:
            raise ValueError('The root cannot be removed')
        gone, grew = {name}, True
        while grew:
            grew = False
            for other, population in self.populations.items():
                if other in gone:
                    continue
                uses = (isinstance(population.condition, CombineGate)
                        and gone & set(population.condition.names))
                if population.parent in gone or uses:
                    gone.add(other)
                    grew = True
        removed = [n for n in self.populations if n in gone]
        self.populations = {n: p for n, p in self.populations.items() if n not in gone}
        self._members.clear()
        return removed

    # -- membership ---------------------------------------------------------
    def members(self, name: str) -> np.ndarray:
        """Whether each row belongs to the population (cached)."""
        if name in self._members:
            return self._members[name]
        population = self.populations[name]
        if population.parent is None:
            inside = np.ones(len(self.table), bool)
        elif isinstance(population.condition, CombineGate):
            sets = [self.members(n) for n in population.condition.names]
            op = population.condition.op
            inside = (np.logical_and.reduce(sets) if op == 'and'
                      else np.logical_or.reduce(sets) if op == 'or' else ~sets[0])
            inside = inside & self.members(population.parent)
        else:
            inside = self.members(population.parent) & population.condition.inside(self.table)
        self._members[name] = inside
        return inside

    def count(self, name: str) -> int:
        return int(self.members(name).sum())

    def percent_of_parent(self, name: str) -> float:
        parent = self.populations[name].parent
        if parent is None:
            return 100.0
        total = self.count(parent)
        return 100.0 * self.count(name) / total if total else 0.0

    def children(self, name: str) -> List[str]:
        return [n for n, p in self.populations.items() if p.parent == name]

    def depth(self, name: str) -> int:
        return len(self._ancestors(name))

    def display_index(self, visible_only: bool = True,
                      within: Optional[str] = None) -> np.ndarray:
        """Per row: the index (in :attr:`populations`) of the deepest
        visible population holding it -- the later one of equal depth -- or
        -1.  The root is never shown; with *within*, only the populations
        below that one count (a plot's sub-populations)."""
        names = list(self.populations)
        index = np.full(len(self.table), -1, int)
        shown = sorted((self.depth(n), i) for i, n in enumerate(names)
                       if n != ROOT and (self.populations[n].visible or not visible_only)
                       and (within is None or within in self._ancestors(n)))
        for _, i in shown:
            index[self.members(names[i])] = i
        return index

    # -- JSON ------------------------------------------------------------------
    def to_json(self) -> Dict[str, Any]:
        """The populations below the root, with their conditions."""
        return {'version': JSON_VERSION,
                'populations': [{'name': p.name, 'parent': p.parent, 'colour': p.colour,
                                 'visible': p.visible,
                                 'condition': dataclasses.asdict(p.condition)}
                                for n, p in self.populations.items() if n != ROOT]}

    @classmethod
    def from_json(cls, data: Dict[str, Any], table: pd.DataFrame
                  ) -> Tuple['GatingTree', List[str]]:
        """The populations of :meth:`to_json` on *table*; gates on columns
        *table* lacks are skipped with everything that depends on them.

        Returns
        -------
        tuple
            The tree and the missing columns.
        """
        tree, missing = cls(table), set()
        for entry in data.get('populations', []):
            condition = _condition(entry['condition'])
            lacking = [c for c in condition.columns() if c not in table.columns]
            if lacking:
                missing.update(lacking)
                continue
            if isinstance(condition, CombineGate):
                if any(n not in tree.populations for n in condition.names):
                    continue
            elif entry['parent'] not in tree.populations:
                continue
            population = tree.add(entry['name'], entry['parent'], condition,
                                  entry.get('colour'))
            population.visible = bool(entry.get('visible', True))
        return tree, sorted(missing)
