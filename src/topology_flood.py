"""Watershed whose cells never close a loop.

A cell floods from its seed as :func:`skimage.segmentation.watershed` does
(face neighbours, the lowest landscape first, ties in the order reached),
but takes a voxel only if that keeps the cell free of rings, tunnels and
enclosed cavities: a *simple point* of the cell (Bertrand and Malandain
1994; the cell 6-connected, everything else 26-connected) -- or a voxel
filling a cavity the seed brought along.  Where the
fronts of one cell would meet around an obstacle they stop; the voxels
between them go to a neighbouring cell if that keeps it loop-free too, else
they stay empty.  A voxel turned down is offered again whenever the cell
around it grows, so a front that merely arrived from two sides at once at
a concave corner still fills it.

A 2D landscape floods in its plane (4 neighbours); a 3D one in 3D.  Numba
releases the GIL: planes can flood in threads.

Every rule is optional.  Without the loop rule (``loop_free=False``) it
floods as skimage does.  :class:`CellRules` adds rules per cell: a cell
takes a voxel only where a *signal* (0..1, e.g. the cell probability) is at
least the cell's *floor* -- its own level, or the threshold -- and the
voxels of its own nucleus always; and the further from its nucleus, the
less the signal counts and the later the flood comes: ``exp(-strength x d /
10 um)`` with *d* the XY distance from the nucleus centre, counted
``1 - elongation`` along the nucleus's long axis -- so every cell has its
reach, alike all around for a round nucleus, further along an elongated
one (a round one free of the rule would flood around the others).  And a
cell floods the voxels of other *basins* than its own (Cellpose's cells:
where the flows lead) last: where cells meet, the border falls where
Cellpose parts them.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Sequence, Tuple

import numpy as np
from numba import njit

DIRECTION_UM = 10.0     # the nucleus direction: the signal falls by e per this distance

_OFFSETS = np.array([(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1)
                     for dx in (-1, 0, 1)], np.int64)
_CENTRE = 13
_ORDER = np.abs(_OFFSETS).sum(axis=1)              # 1 face, 2 edge, 3 corner


def _adjacency(face_only: bool) -> np.ndarray:
    """Neighbours of each position of the 3x3x3 cube within it, centre
    left out (-1 pads the rows)."""
    table = np.full((27, 26), -1, np.int64)
    for k in range(27):
        others = [m for m in range(27) if m not in (k, _CENTRE)
                  and np.abs(_OFFSETS[m] - _OFFSETS[k]).max() == 1
                  and (not face_only or np.abs(_OFFSETS[m] - _OFFSETS[k]).sum() == 1)]
        table[k, :len(others)] = others
    return table


_ADJ6, _ADJ26 = _adjacency(True), _adjacency(False)


@njit(nogil=True, cache=True)
def _simple(out, idx, lab, cube, obj, seen, stack):
    """Whether *idx* can join cell *lab* without closing a loop: one
    6-connected piece of the cell among its 18 neighbours touching it
    (T6 = 1) and one 26-connected piece of the rest around it (T26 = 1) --
    or none (a cavity of the cell filled, as in a nucleus-mask seed)."""
    for k in range(27):
        obj[k] = k != _CENTRE and out[idx + cube[k]] == lab
        seen[k] = False
    pieces = 0
    for f in range(27):
        if _ORDER[f] != 1 or not obj[f] or seen[f]:
            continue
        pieces += 1
        if pieces > 1:
            return False
        top, stack[0], seen[f] = 0, f, True
        while top >= 0:
            k = stack[top]
            top -= 1
            for m in _ADJ6[k]:
                if m < 0:
                    break
                if obj[m] and not seen[m] and _ORDER[m] <= 2:
                    seen[m] = True
                    top += 1
                    stack[top] = m
    if pieces != 1:
        return False
    for k in range(27):
        seen[k] = False
    pieces = 0
    for s in range(27):
        if s == _CENTRE or obj[s] or seen[s]:
            continue
        pieces += 1
        if pieces > 1:
            return False
        top, stack[0], seen[s] = 0, s, True
        while top >= 0:
            k = stack[top]
            top -= 1
            for m in _ADJ26[k]:
                if m < 0:
                    break
                if not obj[m] and not seen[m]:
                    seen[m] = True
                    top += 1
                    stack[top] = m
    return pieces <= 1


@njit(nogil=True, cache=True)
def _before(values, ages, a, b):
    return values[a] < values[b] or (values[a] == values[b] and ages[a] < ages[b])


@njit(nogil=True, cache=True)
def _push(values, ages, items, labels, size, value, age, item, label):
    """Add to the heap (lowest value, then oldest, first); grown as needed."""
    if size == values.size:
        values = np.concatenate((values, np.empty_like(values)))
        ages = np.concatenate((ages, np.empty_like(ages)))
        items = np.concatenate((items, np.empty_like(items)))
        labels = np.concatenate((labels, np.empty_like(labels)))
    values[size], ages[size], items[size], labels[size] = value, age, item, label
    child = size
    while child > 0:
        parent = (child - 1) // 2
        if not _before(values, ages, child, parent):
            break
        values[child], values[parent] = values[parent], values[child]
        ages[child], ages[parent] = ages[parent], ages[child]
        items[child], items[parent] = items[parent], items[child]
        labels[child], labels[parent] = labels[parent], labels[child]
        child = parent
    return values, ages, items, labels, size + 1


@njit(nogil=True, cache=True)
def _pop(values, ages, items, labels, size):
    """Remove the heap's first entry: its voxel and label, the new size."""
    item, label = items[0], labels[0]
    size -= 1
    values[0], ages[0], items[0], labels[0] = (values[size], ages[size], items[size],
                                               labels[size])
    parent = 0
    while True:
        first, left = parent, 2 * parent + 1
        if left < size and _before(values, ages, left, first):
            first = left
        if left + 1 < size and _before(values, ages, left + 1, first):
            first = left + 1
        if first == parent:
            break
        values[first], values[parent] = values[parent], values[first]
        ages[first], ages[parent] = ages[parent], ages[first]
        items[first], items[parent] = items[parent], items[first]
        labels[first], labels[parent] = labels[parent], labels[first]
        parent = first
    return item, label, size


@njit(nogil=True, cache=True)
def _sideways(j, lab, plane, width, origin, spacing, centre, axis, elongation,
              strength):
    """The reach penalty of voxel *j* (padded, raveled) for cell *lab*:
    strength x its XY distance from the nucleus centre / 10 um, the part
    along the nucleus's long axis counted (1 - elongation); 0 for a cell
    without a nucleus (elongation < 0)."""
    e = elongation[lab]
    if e < 0.0:
        return 0.0
    rest = j % plane
    y = (rest // width - 1 + origin[0]) * spacing[0] - centre[lab, 0]
    x = (rest % width - 1 + origin[1]) * spacing[1] - centre[lab, 1]
    along = y * axis[lab, 0] + x * axis[lab, 1]
    across2 = max(y * y + x * x - along * along, 0.0)
    along *= 1.0 - e
    return strength * (along * along + across2) ** 0.5 / DIRECTION_UM


@njit(nogil=True, cache=True)
def _basin_cost(j, lab, basins, keys, count, weight):
    """How late cell *lab* floods voxel *j*: *weight* unless the voxel's
    basin is one of the cell's own (*keys*: cell x *count* + basin, sorted);
    0 outside every basin."""
    basin = basins[j]
    if basin == 0:
        return 0.0
    key = lab * count + basin
    at = np.searchsorted(keys, key)
    if at < keys.size and keys[at] == key:
        return 0.0
    return weight


@njit(nogil=True, cache=True)
def _flood(image, out, mask, cube, loop_free, use_signal, signal, floor, use_own, own,
           use_direction, plane, width, origin, spacing, centre, axis, elongation,
           strength, use_flow, basins, keys, count, flow_weight):
    """Flood *out* (raveled, padded by a voxel, the seeds set) over *mask*,
    with the loop rule and the cells' rules (see :class:`CellRules`)."""
    capacity = 1 << 16
    values = np.empty(capacity, np.float64)
    ages = np.empty(capacity, np.int64)
    items = np.empty(capacity, np.int64)
    labels = np.empty(capacity, np.int32)
    size, age = 0, 0
    turned_down = np.zeros(out.size, np.bool_)
    obj, seen = np.zeros(27, np.bool_), np.zeros(27, np.bool_)
    stack = np.empty(27, np.int64)
    faces = np.array([cube[k] for k in range(27) if _ORDER[k] == 1])
    for idx in range(out.size):
        if out[idx] == 0:
            continue
        lab = out[idx]
        for offset in faces:
            j = idx + offset
            if mask[j] and out[j] == 0:
                value = image[j]
                if use_direction:
                    value += _sideways(j, lab, plane, width, origin, spacing, centre,
                                       axis, elongation, strength)
                if use_flow:
                    value += _basin_cost(j, lab, basins, keys, count, flow_weight)
                values, ages, items, labels, size = _push(
                    values, ages, items, labels, size, value, age, j, lab)
                age += 1
    while size > 0:
        idx, lab, size = _pop(values, ages, items, labels, size)
        if out[idx] != 0:
            continue
        if use_signal and not (use_own and own[idx] == lab):
            taken = signal[idx]
            if use_direction:
                taken *= np.exp(-_sideways(idx, lab, plane, width, origin, spacing,
                                           centre, axis, elongation, strength))
            if taken < floor[lab]:               # below the cell's floor: not its
                continue
        if loop_free and not _simple(out, idx, lab, cube, obj, seen, stack):
            turned_down[idx] = True
            continue
        out[idx] = lab
        turned_down[idx] = False
        for offset in faces:
            j = idx + offset
            if mask[j] and out[j] == 0:
                value = image[j]
                if use_direction:
                    value += _sideways(j, lab, plane, width, origin, spacing, centre,
                                       axis, elongation, strength)
                if use_flow:
                    value += _basin_cost(j, lab, basins, keys, count, flow_weight)
                values, ages, items, labels, size = _push(
                    values, ages, items, labels, size, value, age, j, lab)
                age += 1
        if not loop_free:
            continue
        for k in range(27):                      # turned down beside the cell: again
            if _ORDER[k] < 2:
                continue
            j = idx + cube[k]
            if not turned_down[j] or out[j] != 0:
                continue
            for offset in faces:
                if out[j + offset] == lab:
                    value = image[j]
                    if use_direction:
                        value += _sideways(j, lab, plane, width, origin, spacing,
                                           centre, axis, elongation, strength)
                    if use_flow:
                        value += _basin_cost(j, lab, basins, keys, count, flow_weight)
                    values, ages, items, labels, size = _push(
                        values, ages, items, labels, size, value, age, j, lab)
                    age += 1
                    break


@dataclass
class CellRules:
    """Rules per cell for :func:`watershed`; per-cell arrays are indexed by
    the cell's label.

    Attributes
    ----------
    signal : np.ndarray, optional
        0..1, the shape of the landscape: a cell takes a voxel only where it
        (counted down sideways, see *strength*) reaches the cell's *floor*.
    floor : np.ndarray, optional
        Per label: the least signal a cell takes (its own level, or the
        threshold); -inf for none.
    own : np.ndarray, optional
        The cells' own nuclei, labelled as the cells, the shape of the
        landscape: always taken.
    centre, axis : np.ndarray, optional
        Per label ``(y, x)``: the nucleus centre in um, of the stack, and
        its long axis in XY (unit).
    elongation : np.ndarray, optional
        Per label, 0 (round) .. 1; below 0 for a cell without a nucleus (no
        reach).
    strength : float
        Of the nucleus direction; 0 = off.
    basins : np.ndarray, optional
        Flow basins (Cellpose's cells), the shape of the landscape; 0 none.
    basin_keys : np.ndarray, optional
        Sorted ``cell x basin_count + basin`` of each cell's own basins.
    basin_count : int
        Above the largest basin.
    follow_flows : float
        How late a cell floods other basins than its own; 0 = off.
    spacing : sequence of float
        (z, y, x) um.
    origin : sequence of int
        Stack voxel (z, y, x) of the arrays' first voxel (a crop, a plane).
    """

    signal: Optional[np.ndarray] = None
    floor: Optional[np.ndarray] = None
    own: Optional[np.ndarray] = None
    centre: Optional[np.ndarray] = None
    axis: Optional[np.ndarray] = None
    elongation: Optional[np.ndarray] = None
    strength: float = 0.0
    basins: Optional[np.ndarray] = None
    basin_keys: Optional[np.ndarray] = None
    basin_count: int = 0
    follow_flows: float = 0.0
    spacing: Sequence[float] = (1.0, 1.0, 1.0)
    origin: Sequence[int] = (0, 0, 0)

    def crop(self, region: Tuple[slice, ...]) -> 'CellRules':
        """The rules of a box of the stack (the volumes cut, the origin moved)."""
        starts = [s.start or 0 for s in region]
        return replace(
            self, signal=None if self.signal is None else self.signal[region],
            own=None if self.own is None else self.own[region],
            basins=None if self.basins is None else self.basins[region],
            origin=tuple(o + s for o, s in zip(self.origin, starts)))

    def plane(self, z: int) -> 'CellRules':
        """The rules of plane *z* of the arrays."""
        return replace(
            self, signal=None if self.signal is None else self.signal[z],
            own=None if self.own is None else self.own[z],
            basins=None if self.basins is None else self.basins[z],
            origin=(self.origin[0] + z,) + tuple(self.origin[1:]))


def watershed(landscape: np.ndarray, markers: np.ndarray, mask: np.ndarray,
              rules: Optional[CellRules] = None, loop_free: bool = True
              ) -> np.ndarray:
    """Cells flooded from *markers* over *landscape* inside *mask*, none of
    them closing a loop (unless *loop_free* is False), by the cells' *rules*.

    Parameters
    ----------
    landscape : np.ndarray
        (Z, Y, X) or (Y, X); floods from low to high.
    markers : np.ndarray
        Seeds, labelled > 0, same shape; those outside *mask* are dropped.
    mask : np.ndarray
        Where the cells may flood.
    rules : CellRules, optional
        Own level and nucleus direction per cell.
    loop_free : bool
        The loop rule; without it the flood is skimage's.

    Returns
    -------
    np.ndarray
        int32 labels; voxels no cell reached, or where the fronts of one cell
        met with no neighbour to take them, are 0.
    """
    landscape, markers, mask = (np.asarray(a) for a in (landscape, markers, mask))
    plane = landscape.ndim == 2
    if plane:
        landscape, markers, mask = landscape[None], markers[None], mask[None]
    mask = np.pad(mask.astype(bool), 1)
    out = np.pad(markers.astype(np.int32), 1)
    out[~mask] = 0
    image = np.pad(landscape.astype(np.float32), 1)
    strides = np.array([out.shape[1] * out.shape[2], out.shape[2], 1], np.int64)
    cube = _OFFSETS @ strides
    _flood(image.ravel(), out.ravel(), mask.ravel(), cube, loop_free,
           *_rule_arrays(rules, plane, out.shape, int(out.max(initial=0))))
    out = out[1:-1, 1:-1, 1:-1]
    return out[0] if plane else out


def _per_label(values: Optional[np.ndarray], size: int, fill: float,
               columns: int = 0) -> np.ndarray:
    shape = (size, columns) if columns else (size,)
    out = np.full(shape, fill, np.float64)
    if values is not None:
        values = np.asarray(values, np.float64)
        n = min(size, len(values))
        out[:n] = values[:n]
    return out


def _rule_arrays(rules: Optional[CellRules], plane: bool, padded: Tuple[int, ...],
                 top: int) -> tuple:
    """The numba arguments of *rules* for a padded volume of shape *padded*
    whose labels go up to *top*."""
    size = top + 1
    origin = np.zeros(2, np.int64)
    spacing = np.ones(2, np.float64)
    nothing = np.zeros(1, np.float32), np.zeros(1, np.int32)
    if rules is None:
        return (False, nothing[0], np.zeros(1), False, nothing[1], False,
                padded[1] * padded[2], padded[2], origin, spacing,
                np.zeros((1, 2)), np.zeros((1, 2)), np.zeros(1), 0.0,
                False, nothing[1], np.zeros(1, np.int64), 1, 0.0)

    def volume(values, dtype):
        values = np.asarray(values)
        if plane:
            values = values[None]
        return np.pad(values.astype(dtype), 1).ravel()

    use_signal = rules.signal is not None and rules.floor is not None
    use_own = rules.own is not None
    use_direction = (rules.strength > 0 and rules.centre is not None
                     and rules.axis is not None and rules.elongation is not None)
    use_flow = (rules.follow_flows > 0 and rules.basins is not None
                and rules.basin_keys is not None)
    origin[:] = [int(v) for v in rules.origin[1:]]
    spacing[:] = [float(v) for v in rules.spacing[1:]]
    return (use_signal,
            volume(rules.signal, np.float32) if use_signal else nothing[0],
            _per_label(rules.floor, size, -np.inf),
            use_own, volume(rules.own, np.int32) if use_own else nothing[1],
            use_direction, padded[1] * padded[2], padded[2], origin, spacing,
            _per_label(rules.centre, size, 0.0, 2), _per_label(rules.axis, size, 0.0, 2),
            _per_label(rules.elongation, size, -1.0), float(rules.strength),
            use_flow, volume(rules.basins, np.int32) if use_flow else nothing[1],
            np.asarray(rules.basin_keys if use_flow else [0], np.int64),
            max(int(rules.basin_count), 1), float(rules.follow_flows))
