"""The crop and the signals the G notebook's watershed can flood.

The watershed grows the seeds inside the cell mask (seeds forced in) over a
landscape; low values fill first::

    landscape = -(1 - w) * distance - w * signal

``distance`` is the distance transform of the mask, 0..1 -- in 3D over the
volume (um), in 2D per slice.  ``signal`` is high inside cells: the
normalised intensity (cytoplasm), the inverted intensity in the mask
(membrane), one minus the multichannel edge map (edges).  Cellpose instead
gives an energy built from cell probability and flow divergence, blended
with the 3D distance; its network pass is notebook F's
(:mod:`cellpose_network`), whose saved output either notebook reuses.  The watershed floods only where the selected signal
(Cellpose: the cell probability) reaches a threshold (:func:`cell_area`).
The nuclei of the other classes compete for the territory (every nucleus
seeds, the selected class is kept: ``keep`` of :func:`flood`), are left out
so that the watershed goes around them, or are ignored
(:func:`flood_setup`).  The formulas follow the full-volume cells.

In the notebook the crop is dragged in napari (:class:`CropBox`), the signals
are computed for it and compared (:class:`CropSignals`), and the watershed
settings pick one and preview the segmentation on the crop
(:class:`WatershedSettings`) -- as often as needed, before the full volume.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)

SIGNALS = [('Cytoplasm (intensity)', 'cytoplasm'), ('Membrane (inverted)', 'membrane'),
           ('Distance', 'distance'), ('Cellpose flow', 'cellpose'),
           ('Multichannel edges', 'edges')]
MODES = [('2D per slice', '2d'), ('True 3D', '3d')]
LANDSCAPES = [('Cell probability', 'cellprob'), ('Flow divergence', 'divergence'),
              ('Combined', 'combined')]
# the watershed floods where the selected signal reaches the threshold: the
# slider's range per signal (min, max, step) -- at 0 the 0..1 signals set no limit
THRESHOLD_RANGES = {'cellpose': (-6.0, 6.0, 0.25)}
_UNIT_RANGE = (0.0, 1.0, 0.01)
_THRESHOLD_LABELS = {'cellpose': 'Cell probability >=', 'cytoplasm': 'Cytoplasm >=',
                     'membrane': 'Membrane >=', 'edges': 'Edges (inside) >=',
                     'distance': 'Threshold:'}
CELLPOSE_FILLS = [('not filled', 'none'), ('selected class', 'class'),
                  ('all nuclei', 'all')]
# how the nuclei of the other classes take part in the watershed (flood_setup)
OTHER_NUCLEI = [('Compete for territory', 'compete'), ('Watershed around them', 'around'),
                ('Ignore them', 'ignore')]
CELLPOSE_DEFAULT = 'cpsam_v2'          # what CellposeModel loads unless told
_CP4_MIN_BYTES = 100e6                 # Cellpose 4 weights ~0.6-1.2 GB, CP3 ~26 MB
LAYER_PREFIX = 'crop: '
DEFAULT_CROP = (40, 512, 512)          # planes, rows, columns
DEFAULTS_PATH = Path(__file__).with_name('watershed_defaults.json')
_SIGNAL_LAYERS = ('mask', 'distance', 'cytoplasm', 'membrane', 'edges', 'cellprob',
                  'flows')
_COLORMAPS = {'mask': 'magenta', 'distance': 'viridis', 'cytoplasm': 'gray',
              'membrane': 'inferno', 'edges': 'magma', 'cellprob': 'inferno',
              'flows': 'turbo', 'landscape': 'turbo', 'cell area': 'green'}


def load_defaults(path: Union[str, Path] = DEFAULTS_PATH) -> Dict[str, Any]:
    """The saved watershed defaults ('Set as default'); {} without them."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def crop_region(center: Sequence[int], size: Sequence[int],
                shape: Sequence[int]) -> Tuple[slice, ...]:
    """*size* around *center*, cut at the volume edges."""
    return tuple(slice(max(0, c - s // 2), min(n, c + s // 2))
                 for c, s, n in zip(center, size, shape))


def _edt(mask: np.ndarray, spacing: Sequence[float], parallel: int = 0) -> np.ndarray:
    """Euclidean distance transform in um (the edt package's threads, else
    scipy)."""
    try:
        import edt
    except ImportError:
        return ndimage.distance_transform_edt(mask, sampling=spacing).astype(np.float32)
    return edt.edt(np.ascontiguousarray(mask, np.uint8),
                   anisotropy=tuple(float(v) for v in spacing),
                   parallel=parallel).astype(np.float32)


def normalised_distance(mask: np.ndarray, seeds: np.ndarray, mode: str,
                        spacing: Sequence[float]) -> np.ndarray:
    """Distance transform as the watershed uses it, 0..1: '3d' over the mask
    in um, normalised by its maximum; '2d' per slice over the mask with the
    seeds forced in, each slice normalised by its own maximum.  The crop
    cuts it from the full volume's (:class:`CropSignals`)."""
    if mode == '3d':
        distance = _edt(mask, spacing)
        top = distance.max()
        return (distance / top if top > 0 else distance).astype(np.float32)
    flooded = mask | (seeds > 0)
    out = np.zeros(mask.shape, np.float32)

    def plane(z: int) -> None:
        if flooded[z].any():
            distance = _edt(flooded[z], spacing[1:], parallel=1)
            out[z] = distance / distance.max()

    with ThreadPoolExecutor(max_workers=32) as pool:
        list(pool.map(plane, range(mask.shape[0])))
    return out


def surface(distance: np.ndarray, signal: Optional[np.ndarray],
            weight: float) -> np.ndarray:
    """``-(1 - w) * distance - w * signal``; ``-distance`` without a signal."""
    if signal is None:
        return (-distance).astype(np.float32)
    return (-(1 - weight) * distance - weight * signal).astype(np.float32)


def flow_divergence(flows: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Divergence of the Cellpose flows, smoothed by *sigma* voxels: above 0
    where the flows part (the border between two cells), below 0 where they
    meet (a cell's centre).  3D flows (dZ, dY, dX); 2D flows (dY, dX) plane
    by plane."""
    axes = (0, 1, 2) if flows.shape[0] == 3 else (1, 2)
    div = np.zeros(flows.shape[1:], np.float32)
    for component, axis in zip(flows, axes):
        div += np.gradient(component.astype(np.float32, copy=False), axis=axis)
    if sigma:
        div = ndimage.gaussian_filter(div, [sigma if a in axes else 0 for a in range(3)])
    return div


def _unit(values: np.ndarray, area: np.ndarray, max_samples: int = 16_000_000
          ) -> np.ndarray:
    """*values* scaled to 0..1 between their 1st and 99th percentile in
    *area* (an even subsample of it when large)."""
    inside = values[area] if area.any() else values.ravel()
    step = max(1, -(-inside.size // max_samples))
    low, high = np.percentile(inside[::step], (1, 99))
    out = (values - np.float32(low)) * np.float32(1.0 / max(high - low, 1e-6))
    return np.clip(out, 0, 1).astype(np.float32)


def cellpose_landscape(cellprob: np.ndarray, flows: np.ndarray, distance: np.ndarray,
                       landscape_mode: str = 'combined', weight: float = 0.25,
                       dist_weight: float = 0.0) -> np.ndarray:
    """The Cellpose landscape the watershed floods, 0..1 and low inside cells:
    'cellprob' the inverted cell probability, 'divergence' the flow
    divergence (:func:`flow_divergence`), 'combined' *weight* x divergence +
    (1 - *weight*) x cell probability -- each scaled over the cells (cell
    probability > 0).  Blended with the distance as the full-volume cell
    does: power scaling so *dist_weight* shifts the balance (0 = Cellpose
    alone, 1 = distance alone)."""
    if landscape_mode not in ('cellprob', 'divergence', 'combined'):
        raise ValueError(f"Unknown Cellpose landscape '{landscape_mode}'")
    area = cellprob > 0
    landscape = np.zeros(cellprob.shape, np.float32)
    if landscape_mode != 'divergence':
        share = 1.0 if landscape_mode == 'cellprob' else 1.0 - weight
        landscape += np.float32(share) * _unit(-cellprob, area)
    if landscape_mode != 'cellprob':
        share = 1.0 if landscape_mode == 'divergence' else weight
        landscape += np.float32(share) * _unit(flow_divergence(flows), area)
    if dist_weight > 0:
        eps = 1e-7
        cp_scaled = np.power(landscape + eps, 0.3 + 1.4 * dist_weight)
        d_scaled = np.power(1.0 - distance.astype(np.float32) + eps,
                            0.3 + 1.4 * (1.0 - dist_weight))
        landscape = (1 - dist_weight) * cp_scaled + dist_weight * d_scaled
    return landscape.astype(np.float32)


def cell_nuclei(markers: np.ndarray, nuclei: np.ndarray) -> np.ndarray:
    """The nucleus of every cell, labelled as the cell: the nucleus label
    under most of its seed (*markers*), whatever its id -- F's split pieces
    sit on E's unsplit nucleus, a crop may cut a nucleus off.  A nucleus
    under two seeds goes to the one covering more of it; a seed left without
    one stands in for its nucleus.  A seed's own voxels are always its cell's."""
    on = (markers > 0) & (nuclei > 0)
    top = np.int64(nuclei.max(initial=0)) + 1
    pairs, counts = np.unique(markers[on].astype(np.int64) * top + nuclei[on],
                              return_counts=True)
    lut = np.zeros(int(top), np.int32)
    given = set()
    for k in np.argsort(-counts, kind='stable'):           # the largest overlaps first
        seed, nucleus = int(pairs[k] // top), int(pairs[k] % top)
        if lut[nucleus] == 0 and seed not in given:
            lut[nucleus] = seed
            given.add(seed)
    cells = lut[nuclei]
    alone = (markers > 0) & ~np.isin(markers, np.fromiter(given, np.int64, len(given)))
    cells[alone] = markers[alone]
    return cells


def cell_area(mask: np.ndarray, seeds: np.ndarray, signal: Optional[np.ndarray] = None,
              threshold: float = 0.0, nuclei: Optional[np.ndarray] = None) -> np.ndarray:
    """Where the watershed may flood: the cell mask where *signal* (the
    selected signal; Cellpose: its cell probability) reaches *threshold*,
    the seeds, and the nucleus of every seed (*nuclei*, labelled with the
    seeds' ids).  A centroid sphere inside a nucleus that the mask or the
    signal leaves out -- a cytoplasm signal has a hole there -- would
    otherwise be boxed in and stay a sphere; this way every cell holds its
    nucleus, as with nucleus-mask seeds."""
    area = mask & (signal >= threshold) if signal is not None else mask.copy()
    if nuclei is not None:
        area |= cell_nuclei(seeds, nuclei) > 0             # the nucleus under each seed
    area |= seeds > 0
    return area


def flood_setup(other_nuclei: str, mask: np.ndarray, seeds: np.ndarray,
                all_seeds: np.ndarray, signal: Optional[np.ndarray] = None,
                threshold: float = 0.0, nuclei: Optional[np.ndarray] = None,
                tissue: Optional[np.ndarray] = None, hold_nucleus: bool = True
                ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """The watershed's markers, flood area (:func:`cell_area`) and the
    labels to keep (``keep`` of :func:`flood`), by how the other nuclei --
    those of *all_seeds* that are not *seeds* -- take part; cut by the
    *tissue* mask last.

    Parameters
    ----------
    other_nuclei : str
        'compete': every nucleus seeds and claims its territory, the selected
        class is kept.  'around': the selected seeds alone flood, the other
        nuclei's masks are left out of the area -- holes of their shape.
        'ignore': they play no part at all -- the selected seeds flood the
        signal as if they were not there.
    mask, signal, threshold, nuclei
        As for :func:`cell_area`.
    seeds : np.ndarray
        The selected class's seeds.
    all_seeds : np.ndarray
        The seeds of every nucleus (see
        :func:`segmentation_inputs.competing_seeds`).
    tissue : np.ndarray, optional
        The tissue mask (nonzero inside, :class:`tissue_mask.SegmentationMaskPanel`):
        nothing outside it floods, seeds included, so the cells are cut
        sharply where it ends -- the signals are computed without it.
    hold_nucleus : bool
        The rule 'cell holds its nucleus': the nucleus of every seed belongs
        to the area (:func:`cell_area`); without it only the seed itself.
    """
    if other_nuclei == 'compete':
        markers, keep = all_seeds, label_ids(seeds)
    elif other_nuclei in ('around', 'ignore'):
        markers, keep = seeds, None
    else:
        raise ValueError(f"Other nuclei '{other_nuclei}': use "
                         f"{', '.join(name for _, name in OTHER_NUCLEI)}")
    area = cell_area(mask, markers, signal, threshold, nuclei if hold_nucleus else None)
    if other_nuclei == 'around':
        area &= (all_seeds == 0) | (seeds > 0)
    if tissue is not None:
        area &= tissue > 0
    return markers, area, keep


def label_ids(labels: np.ndarray) -> np.ndarray:
    """The labels present in *labels*, without 0 (fast for large volumes)."""
    ids = np.flatnonzero(np.bincount(labels.ravel()))
    return ids[ids > 0]


def keep_only(labels: np.ndarray, keep: Sequence[int]) -> np.ndarray:
    """*labels* with every label not in *keep* set to 0 (in place)."""
    wanted = np.zeros(int(labels.max()) + 1, bool)
    ids = np.asarray(keep, dtype=np.int64)
    wanted[ids[(ids > 0) & (ids < wanted.size)]] = True
    labels[~wanted[labels]] = 0
    return labels


def flood(landscape: np.ndarray, seeds: np.ndarray, mask: np.ndarray, mode: str,
          workers: int = 32, keep: Optional[Sequence[int]] = None,
          rules: Any = None, loop_free: bool = True) -> np.ndarray:
    """Watershed of *landscape* from *seeds* inside *mask*: '3d' at once
    (6-connected), '2d' slice by slice -- a slice without seeds stays empty.
    No cell closes a loop (:func:`topology_flood.watershed`): where its
    fronts meet around an obstacle they stop.  With *keep* (the selected
    class) every seed claims its territory and only the cells of *keep*
    remain.  *rules* (:func:`flood_rules`) are the cells' own level and
    nucleus direction; *loop_free* False floods as skimage does."""
    from topology_flood import watershed

    if mode == '3d':
        labels = watershed(landscape, seeds, mask, rules, loop_free)
    else:
        def plane(z: int) -> np.ndarray:
            if not mask[z].any() or not seeds[z].any():
                return np.zeros(mask.shape[1:], np.int32)
            return watershed(landscape[z], seeds[z], mask[z],
                             None if rules is None else rules.plane(z), loop_free)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            labels = np.stack(list(pool.map(plane, range(mask.shape[0]))))
    return labels if keep is None else keep_only(labels, keep)


OWN_SHELL_UM = 2.0          # a cell's own level: its signal this far around its nucleus
OWN_FRACTION = 0.5          # 'Own level' default: the share of it a voxel must reach
DIRECTION_STRENGTH = 0.5    # 'Nucleus direction' default: 1.0 cut NA13 cells by a third
FLOW_WEIGHT = 1.0           # 'Follow the flows': the delay of a voxel flowing away, in
                            # landscape units (Cellpose's run 0..1)


def nucleus_axes(nuclei: np.ndarray, spacing: Sequence[float]
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centre (y, x, um), long axis (unit, XY) and elongation (0 round .. 1;
    -1 for a label without voxels) of every nucleus, indexed by its label --
    in XY: the labels run long in Z where the segmentation inflated them."""
    size = int(nuclei.max(initial=0)) + 1
    width = nuclei.shape[2]
    vy, vx = float(spacing[1]), float(spacing[2])

    def sums(z: int) -> np.ndarray:
        flat = nuclei[z].ravel()
        where = np.flatnonzero(flat)
        ids = flat[where].astype(np.intp)
        y, x = (where // width) * vy, (where % width) * vx
        return np.stack([np.bincount(ids, minlength=size).astype(float),
                         np.bincount(ids, y, size), np.bincount(ids, x, size),
                         np.bincount(ids, y * y, size), np.bincount(ids, x * x, size),
                         np.bincount(ids, x * y, size)])

    with ThreadPoolExecutor(max_workers=32) as pool:
        total = sum(pool.map(sums, range(nuclei.shape[0])), np.zeros((6, size)))
    count = np.maximum(total[0], 1.0)
    cy, cx = total[1] / count, total[2] / count
    vyy = total[3] / count - cy * cy
    vxx = total[4] / count - cx * cx
    vxy = total[5] / count - cx * cy
    mean, root = (vyy + vxx) / 2, np.hypot((vyy - vxx) / 2, vxy)
    major, minor = mean + root, np.maximum(mean - root, 0.0)
    angle = 0.5 * np.arctan2(2 * vxy, vyy - vxx)
    elongation = np.where(major > 0, 1.0 - np.sqrt(minor / np.where(major > 0, major, 1)),
                          0.0)
    elongation[total[0] == 0] = -1.0
    return (np.stack([cy, cx], axis=1), np.stack([np.cos(angle), np.sin(angle)], axis=1),
            elongation)


def own_levels(signal: np.ndarray, area: np.ndarray, cells: np.ndarray,
               spacing: Sequence[float], shell_um: float = OWN_SHELL_UM,
               nuclei: Optional[np.ndarray] = None) -> np.ndarray:
    """The own level of every cell, indexed by its label (NaN for none): the
    mean *signal* over the voxels of *area* within *shell_um* (a box) of the
    cell's nucleus (*cells*: the nuclei labelled as their cells,
    :func:`cell_nuclei`), outside every nucleus (*nuclei*, else outside
    *cells*) -- Cellpose's cell probability is low inside them."""
    size = int(cells.max(initial=0)) + 1
    reach = [max(0, int(round(shell_um / float(v)))) for v in spacing]
    near = ndimage.maximum_filter(cells, size=[2 * r + 1 for r in reach])
    shell = (near > 0) & (cells == 0) & area
    if nuclei is not None:
        shell &= nuclei == 0
    owner = near[shell].astype(np.intp)
    count = np.bincount(owner, minlength=size)
    total = np.bincount(owner, signal[shell].astype(np.float64), size)
    levels = np.full(size, np.nan)
    levels[count > 0] = total[count > 0] / count[count > 0]
    return levels


MIN_BASIN = 50              # voxels: smaller flow basins are fragments, no cell's


def _cellpose_basins(flows: np.ndarray, cellprob: np.ndarray,
                     threshold: float) -> Optional[np.ndarray]:
    """Cellpose's own cells from its flows and cell probability
    (``dynamics.compute_masks``: every voxel moved along the flows to where
    they end) on the GPU; None without one, or without Cellpose."""
    try:
        import torch
        from cellpose import dynamics
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    try:
        def masks(dp: np.ndarray, prob: np.ndarray, do_3d: bool) -> np.ndarray:
            out = dynamics.compute_masks(dp, prob, niter=200, cellprob_threshold=threshold,
                                         flow_threshold=0.0, do_3D=do_3d,
                                         min_size=MIN_BASIN, max_size_fraction=1.0,
                                         device=torch.device('cuda'))
            return np.asarray(out[0] if isinstance(out, tuple) else out, np.int32)

        if flows.shape[0] == 3:
            return masks(flows.astype(np.float32), cellprob.astype(np.float32), True)
        planes, offset = [], 0                      # 2D flows: plane by plane
        for z in range(cellprob.shape[0]):
            plane = masks(flows[:, z].astype(np.float32), cellprob[z].astype(np.float32),
                          False)
            planes.append(np.where(plane > 0, plane + offset, 0))
            offset = max(offset, int(planes[-1].max()))
        return np.stack(planes).astype(np.int32)
    except Exception:                                # noqa: BLE001 -- the fallback
        logger.exception("Cellpose's flow following failed: steps along the flows instead")
        return None


def flow_basins(flows: np.ndarray, area: np.ndarray,
                cellprob: Optional[np.ndarray] = None,
                threshold: float = 0.0) -> np.ndarray:
    """Cellpose's cells from its flows: every voxel of *area* followed along
    its flow to where the flows end.  With *cellprob* by Cellpose's own
    dynamics on the GPU (:func:`_cellpose_basins`), else a step to the
    neighbour each flow points at, ends that touch merged (the line where an
    elongated cell's flows meet -- a cell's centre never parts it) and
    fragments under :data:`MIN_BASIN` voxels left out.  Labels 1.., 0
    outside *area* and for fragments.

    Parameters
    ----------
    flows : np.ndarray
        ``(3, Z, Y, X)`` (dZ, dY, dX) or ``(2, Z, Y, X)`` (dY, dX) Cellpose flows.
    area : np.ndarray
        Where to follow them.
    cellprob : np.ndarray, optional
        Cellpose's cell probability, for its own dynamics.
    threshold : float
        Its threshold there.
    """
    if cellprob is not None:
        cells = _cellpose_basins(flows, cellprob, threshold)
        if cells is not None:
            cells[~area] = 0
            return cells
    shape = area.shape
    index = np.flatnonzero(area)
    basins = np.zeros(shape, np.int32)
    if index.size == 0:
        return basins
    steps = []
    for axis in range(3):
        k = axis - (3 - flows.shape[0])
        steps.append(flows[k].ravel()[index].astype(np.float32) if k >= 0
                     else np.zeros(index.size, np.float32))
    vector = np.stack(steps)
    norm = np.sqrt((vector * vector).sum(axis=0))
    step = np.where(np.abs(vector) > 0.5 * norm, np.sign(vector), 0).astype(np.int64)
    target = np.stack(np.unravel_index(index, shape)) + step
    inside = np.all((target >= 0) & (target < np.array(shape)[:, None]), axis=0)
    target = np.ravel_multi_index(tuple(np.clip(target, 0, np.array(shape)[:, None] - 1)),
                                  shape)
    at = np.minimum(np.searchsorted(index, target), index.size - 1)
    here = np.arange(index.size)
    parent = np.where(inside & (norm > 0) & (index[at] == target), at, here)
    for _ in range(64):                          # to the ends, doubling the steps
        further = parent[parent]
        if np.array_equal(further, parent):
            break
        parent = further
    ends = np.zeros(shape, bool)
    ends.flat[index[np.unique(parent)]] = True
    try:
        import cc3d
        sinks = cc3d.connected_components(ends, connectivity=26)
    except ImportError:
        sinks = ndimage.label(ends, ndimage.generate_binary_structure(3, 3))[0]
    basins.flat[index] = sinks.flat[index[parent]]
    basins[np.bincount(basins.ravel())[basins] < MIN_BASIN] = 0       # fragments
    return basins


def own_basins(basins: np.ndarray, cells: np.ndarray, spacing: Sequence[float],
               shell_um: float = OWN_SHELL_UM, share: float = 0.5
               ) -> Tuple[np.ndarray, int]:
    """Each cell's own flow basins: those holding at least *share* of its
    nucleus and the *shell_um* around it (*cells*, :func:`cell_nuclei`), its
    largest at least -- a neighbour's touching the shell is not its own.
    Sorted keys ``cell x count + basin`` and *count*."""
    reach = [max(0, int(round(shell_um / float(v)))) for v in spacing]
    near = ndimage.maximum_filter(cells, size=[2 * r + 1 for r in reach])
    owner = np.where(cells > 0, cells, near)
    where = (owner > 0) & (basins > 0)
    count = int(basins.max(initial=0)) + 1
    keys, n = np.unique(owner[where].astype(np.int64) * count + basins[where],
                        return_counts=True)
    if keys.size == 0:
        return keys, count
    cell = keys // count
    total = np.bincount(cell, n)
    best = np.zeros(total.size, np.int64)
    np.maximum.at(best, cell, n)
    keep = (n >= share * total[cell]) | (n == best[cell])
    return keys[keep], count


def flood_rules(signal: Optional[np.ndarray], kind: str, threshold: float,
                area: np.ndarray, markers: np.ndarray, nuclei: Optional[np.ndarray],
                spacing: Sequence[float], own_fraction: float = 0.0,
                direction: float = 0.0, flows: Optional[np.ndarray] = None,
                follow_flows: bool = False) -> Any:
    """The cells' rules of the flood (:class:`topology_flood.CellRules`), or
    None with none on.

    Parameters
    ----------
    signal : np.ndarray or None
        The selected signal the threshold applies to (Cellpose: the cell
        probability, compared as a probability); None for the distance.
    kind : str
        The signal's name ('cellpose', 'cytoplasm', ...).
    threshold : float
        The signal's threshold: the floor of every cell.
    area, markers : np.ndarray
        From :func:`flood_setup`.
    nuclei : np.ndarray, optional
        The nuclei: each cell's -- the one under its seed (:func:`cell_nuclei`)
        -- gives its own level, axis and reach and is always taken by it.
    own_fraction : float
        'Own level': a cell takes a voxel only where the signal reaches this
        share of its own level (:func:`own_levels`); 0 = off.
    direction : float
        'Nucleus direction' strength (:func:`nucleus_axes`): every cell's
        signal counts for less, and its flood comes later, the further from
        its nucleus -- less so along an elongated nucleus's long axis; 0 = off.
    flows : np.ndarray, optional
        Cellpose flows over the arrays (``(2 or 3, ...)``).
    follow_flows : bool
        'Follow the flows': a cell floods other flow basins than its own
        (:func:`flow_basins`, :func:`own_basins`) last (:data:`FLOW_WEIGHT`);
        needs *flows*.
    """
    from topology_flood import CellRules

    measured = signal is not None and (own_fraction > 0 or direction > 0)
    flowing = bool(follow_flows) and flows is not None
    if not measured and not direction > 0 and not flowing:
        return None
    rules = CellRules(spacing=tuple(float(v) for v in spacing))
    # every cell's nucleus -- the one under its seed, else its seed: no cell
    # free of the rules (one would flood around all the others)
    mine = cell_nuclei(markers, nuclei if nuclei is not None
                       else np.zeros_like(markers))
    if measured:
        if kind == 'cellpose':                   # cell probability, as a probability
            values = (1.0 / (1.0 + np.exp(-signal.astype(np.float32)))).astype(np.float32)
            level = 1.0 / (1.0 + np.exp(-float(threshold)))
        else:
            values, level = signal.astype(np.float32, copy=False), float(threshold)
        floor = np.full(int(markers.max(initial=0)) + 1, level)
        if own_fraction > 0:
            own = own_levels(values, area, mine, spacing, nuclei=nuclei)[:floor.size]
            better = np.isfinite(own)
            floor[:own.size][better] = np.maximum(floor[:own.size][better],
                                                   own_fraction * own[better])
        rules.signal, rules.floor, rules.own = values, floor, mine
    if direction > 0:
        rules.centre, rules.axis, rules.elongation = nucleus_axes(mine, spacing)
        rules.strength = float(direction)
    if flowing:
        rules.basins = flow_basins(flows, area, signal if kind == 'cellpose' else None,
                                   threshold)
        rules.basin_keys, rules.basin_count = own_basins(rules.basins, mine, spacing)
        rules.follow_flows = FLOW_WEIGHT
    return rules


def run_cellpose(intensity: np.ndarray, nuclei: np.ndarray, do_3d: bool,
                 fill_holes: bool = True, anisotropy: Optional[float] = None,
                 model: str = CELLPOSE_DEFAULT,
                 reference: Optional[Sequence[Tuple[float, float]]] = None
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Cellpose cell probability and flows of a (Z, Y, X) stack, or of up to
    three such stacks given as a list (Cellpose channels), with the network
    pass notebook F uses (:func:`cellpose_network.run_network`) -- the
    nuclei first filled with the median of their surroundings unless
    *fill_holes* is False.  Nothing is saved: for crops and filled inputs.

    3D runs Cellpose's 3D mode, Z stretched by *anisotropy* (Z step / XY
    pixel) if given; 2D runs plane by plane.  *model* is a name from
    :func:`cellpose_models`.  Each channel is scaled to 0 and 1 at its
    *reference* (low, high) -- the whole image's tissue range for a crop,
    see :meth:`CropSignals.get` -- or at its own; the input is not changed.

    Returns
    -------
    cellprob : np.ndarray
        (Z, Y, X) float32.
    flows : np.ndarray
        (3, Z, Y, X) in 3D, (2, Z, Y, X) in 2D, float32 -- the flow field ``dP``.
    """
    import cellpose_network as cn
    from cell_segmentation import fill_nuclear_holes

    channels = list(intensity) if isinstance(intensity, (list, tuple)) else [intensity]
    ranges = cn.input_ranges(channels) if reference is None else reference
    if fill_holes:
        channels = [fill_nuclear_holes(c, nuclei) for c in channels]
    cellprob, flows = cn.run_network(cn.load_model(model_spec(model)), channels, ranges,
                                     mode='3d' if do_3d else '2d',
                                     anisotropy=anisotropy or 1.0,
                                     tile_overlap=cn.TILE_OVERLAP)
    return cellprob.astype(np.float32), flows.astype(np.float32)


def cellpose_model_dir() -> Path:
    """Cellpose's models folder (as ``cellpose.models.MODEL_DIR`` finds it,
    without importing Cellpose)."""
    return Path(os.environ.get('CELLPOSE_LOCAL_MODELS_PATH')
                or Path.home() / '.cellpose' / 'models')


def cellpose_models(model_dir: Optional[Union[str, Path]] = None,
                    min_bytes: float = _CP4_MIN_BYTES) -> List[str]:
    """Models Cellpose 4 can run: the default first, then the weights in the
    models folder -- Cellpose 3 models (tens of MB) are left out, Cellpose 4
    refuses them."""
    folder = Path(model_dir) if model_dir is not None else cellpose_model_dir()
    found = sorted(p.name for p in folder.glob('*') if folder.is_dir() and p.is_file()
                   and p.suffix not in ('.txt', '.npy') and p.stat().st_size >= min_bytes)
    return [CELLPOSE_DEFAULT] + [name for name in found if name != CELLPOSE_DEFAULT]


def model_spec(name: str) -> str:
    """The model as notebook F names it: a pretrained name as such, other
    weights in the models folder by path -- so both find the same saved
    network output."""
    import nuclei_segmentation as ns

    if name in ns.PRETRAINED_MODELS:
        return name
    path = cellpose_model_dir() / name
    return str(path) if path.is_file() else name


def read_ims_box(ims_path: Union[str, Path], channel: int,
                 region: Tuple[slice, ...]) -> np.ndarray:
    """One channel of an IMS file over *region*, full resolution."""
    from restoration_pipeline import ImsSource

    source = ImsSource(ims_path)
    try:
        return source.read(0, int(channel), *[(r.start, r.stop) for r in region])
    finally:
        source.release()


def _anisotropy(settings: Dict[str, Any], source, spacing: Sequence[float]
                ) -> Optional[float]:
    """The Z anisotropy correction of the 3D pass -- from the voxel size of
    *source*, as F takes it -- or None."""
    import cellpose_network as cn

    if settings['mode'].value == '3d' and settings['cellpose_anisotropy'].value:
        return cn.file_anisotropy(source, spacing)
    return None


def cellpose_options(settings: Dict[str, Any], source, spacing: Sequence[float]
                     ) -> Dict[str, Any]:
    """The network settings of the Cellpose options, as
    :func:`cellpose_network.network_output` takes them: F's diameter (none)
    and tile overlap."""
    import cellpose_network as cn

    return {'mode': settings['mode'].value,
            'model': model_spec(settings['cellpose_model'].value), 'diameter': 0.0,
            'anisotropy': _anisotropy(settings, source, spacing) or 1.0,
            'tile_overlap': cn.TILE_OVERLAP}


def cellpose_input_text(settings: Dict[str, Any], intensity_text: Optional[str]
                        ) -> Optional[str]:
    """The Cellpose input as channel entries: the Cellpose channels, else
    the intensity."""
    return settings['cellpose_channels'].value.strip() or intensity_text or None


def cellpose_volumes(settings: Dict[str, Any], intensity: Optional[np.ndarray],
                     intensity_text: Optional[str], load: Callable[[int], np.ndarray]
                     ) -> Dict[str, np.ndarray]:
    """``{input label: volume}`` of the Cellpose input: the Cellpose channels
    (up to three entries like the intensity field: ``0, 2, 3``,
    ``c0+c2, 5``) read with ``load(channel)``, else the *intensity* as
    loaded, labelled by its entry (*intensity_text*)."""
    from channel_expression import load_specs, parse_channel_specs

    text = settings['cellpose_channels'].value.strip()
    if text:
        specs = parse_channel_specs(text)
        if len(specs) > 3:
            raise ValueError(f"Cellpose channels '{text}': Cellpose takes up to 3")
        return load_specs(specs, load)
    label = parse_channel_specs(intensity_text)[0].label if intensity_text else 'intensity'
    return {label: intensity}


def nuclei_fingerprint(nuclei: np.ndarray) -> str:
    """A digest of a label volume (~1 s for 2 GB): which nuclei had their
    holes filled for a saved Cellpose output."""
    digest = hashlib.sha1(f'{nuclei.dtype.str}{nuclei.shape}'.encode())
    digest.update(np.ascontiguousarray(nuclei).data)
    return digest.hexdigest()


def cellpose_checkpoint(settings: Dict[str, Any], ims_path: Union[str, Path],
                        labels: Sequence[str], ranges: Sequence[Tuple[float, float]],
                        shape: Sequence[int], spacing: Sequence[float],
                        nuclei: Optional[np.ndarray], all_nuclei: Optional[np.ndarray]
                        ) -> Tuple[Path, Dict[str, Any]]:
    """Where the full-volume Cellpose output for the Cellpose options is
    saved, and its signature: :func:`cellpose_network.output_path` and
    :func:`cellpose_network.signature` -- F's -- and with nuclear holes
    filled a file of its own (``..._filled-class.npz``, ``..._filled-all.npz``)
    whose signature holds the filled nuclei (*nuclei*, the selected class,
    or *all_nuclei*) too."""
    import cellpose_network as cn

    options = cellpose_options(settings, ims_path, spacing)
    path = cn.output_path(ims_path, labels, options['mode'])
    signature = cn.signature(ims_path, labels, ranges, shape, **options)
    fill = settings['cellpose_fill'].value
    if fill != 'none':
        filler = all_nuclei if fill == 'all' else nuclei
        path = path.with_name(f'{path.stem}_filled-{fill}{path.suffix}')
        signature = dict(signature, fill=fill, filled_nuclei=nuclei_fingerprint(filler))
    return path, signature


@dataclass(eq=False)
class CellposeOutput:
    """The full-volume Cellpose output, where it is saved and what it was
    made with; unpacks as ``cellprob, flows``.

    Attributes
    ----------
    cellprob, flows : np.ndarray
        float32, as :func:`run_cellpose`.
    path : Path
        Its file (:func:`cellpose_checkpoint`).
    signature : dict
        The settings it was made with -- saved with it.
    saved : bool
        Whether *path* holds it.
    """

    cellprob: np.ndarray
    flows: np.ndarray
    path: Path
    signature: Dict[str, Any]
    saved: bool

    def __iter__(self):
        return iter((self.cellprob, self.flows))

    def save(self, log: Callable[[str], None] = print) -> Path:
        """Save it next to the image (float16, as the network gives it) for
        :func:`full_volume_cellpose` and the crop to reuse; once."""
        import nuclei_segmentation as ns

        if self.saved:
            log(f'Saved: {self.path}')
            return self.path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        ns.save_flows(self.path, self.flows.astype(np.float16),
                      self.cellprob.astype(np.float16), self.signature)
        self.saved = True
        log(f'Saved ({self.path.stat().st_size / 1e9:.1f} GB): {self.path}')
        return self.path


def full_volume_cellpose(settings: Dict[str, Any], ims_path: Union[str, Path],
                         intensity: Optional[np.ndarray], intensity_text: Optional[str],
                         nuclei: np.ndarray, all_nuclei: np.ndarray,
                         spacing: Sequence[float], log: Callable[[str], None] = print
                         ) -> CellposeOutput:
    """Cellpose over the whole image with the pass notebook F uses
    (:func:`cellpose_network.network_output`): the output saved next to the
    image -- by F or an earlier run -- stands in for the network when file,
    inputs, model and settings match, else it is computed and saved.

    Inputs with nuclear holes filled (of *nuclei*, the selected class, or
    of *all_nuclei*) depend on the nuclei: their output is saved only on
    request (:meth:`CellposeOutput.save`) and reused when the filled nuclei
    match too.  Each input is scaled by the tissue range it has before
    filling, as on the crop.
    """
    import cellpose_network as cn
    import nuclei_segmentation as ns
    import segmentation_inputs
    from cell_segmentation import fill_nuclear_holes

    volumes = cellpose_volumes(settings, intensity, intensity_text,
                               segmentation_inputs.ims_loader(ims_path))
    ranges = cn.input_ranges(list(volumes.values()))
    shape = next(iter(volumes.values())).shape
    path, signature = cellpose_checkpoint(settings, ims_path, list(volumes), ranges,
                                          shape, spacing, nuclei, all_nuclei)
    fill = settings['cellpose_fill'].value
    if fill != 'none':
        stored = ns.load_flows(path, signature)
        if stored is not None:
            log(f'Saved output with nuclear holes filled reused: {path.name}')
            return CellposeOutput(stored[1].astype(np.float32),
                                  stored[0].astype(np.float32), path, signature, True)
        if path.is_file():
            changes = ns.signature_changes(ns.stored_signature(path) or {}, signature)
            log(f'Saved output with nuclear holes filled made otherwise -- not used: '
                + '; '.join(changes))
        filler = all_nuclei if fill == 'all' else nuclei
        volumes = {label: fill_nuclear_holes(v, filler) for label, v in volumes.items()}
    cellprob, flows = cn.network_output(volumes, ims_path, ranges=ranges,
                                        reuse=fill == 'none', log=log,
                                        **cellpose_options(settings, ims_path, spacing))
    return CellposeOutput(cellprob.astype(np.float32), flows.astype(np.float32), path,
                          signature, fill == 'none')


def run_cellpose_with(settings: Dict[str, Any], intensity: Optional[np.ndarray],
                      nuclei: np.ndarray, all_nuclei: np.ndarray,
                      spacing: Sequence[float],
                      load: Optional[Callable[[int], np.ndarray]] = None,
                      reference: Optional[Sequence[Tuple[float, float]]] = None,
                      source: Optional[Union[str, Path]] = None
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """:func:`run_cellpose` with the Cellpose options of the signals panel
    (``mode``, ``cellpose_model``, ``cellpose_channels``, ``cellpose_fill``,
    ``cellpose_anisotropy`` widgets), for the crop.

    The input is *intensity*, or -- if Cellpose channels are given -- those
    channels, read with ``load(channel)``.  Holes of no nuclei, of *nuclei*
    (the selected class) or of *all_nuclei*; the Z anisotropy correction in
    3D only, from the voxel size of *source* (else *spacing*).  *reference*:
    the whole image's scaling (:meth:`CropSignals.get` passes it).
    """
    fill = settings['cellpose_fill'].value
    if settings['cellpose_channels'].value.strip():
        if load is None:
            raise ValueError('Cellpose channels need the IMS file')
        intensity = list(cellpose_volumes(settings, None, None, load).values())
    return run_cellpose(intensity, all_nuclei if fill == 'all' else nuclei,
                        settings['mode'].value == '3d', fill_holes=fill != 'none',
                        anisotropy=_anisotropy(settings, source, spacing),
                        model=settings['cellpose_model'].value, reference=reference)


def _ims_channel_names(ims_path) -> List[str]:
    if not ims_path:
        return []
    from restoration_pipeline import ImsSource

    return list(ImsSource(ims_path).channel_names)


def _saved_channels(defaults: Dict[str, Any], channel_names: List[str]) -> tuple:
    """The saved edge channels: by position (``edge_channel_ids``) when the
    file's channel names match the saved ones -- names can repeat, e.g.
    '(name not specified)' -- else by name."""
    names = defaults.get('edge_channels', [])
    ids = defaults.get('edge_channel_ids')
    valid = ids is not None and all(0 <= i < len(channel_names) for i in ids)
    if valid and [channel_names[i] for i in ids] == list(names):
        return tuple(ids)
    return tuple(i for i, n in enumerate(channel_names) if n in names)


def _frame():
    """The layout of a framed group of options."""
    import ipywidgets as widgets

    return widgets.Layout(border='1px solid #9e9e9e', padding='4px 10px 6px 10px',
                          margin='6px 16px 6px 0')


def _show_image(viewer, name: str, data: np.ndarray, spacing, translate,
                visible: bool = True) -> None:
    """Draw *data* as ``crop: <name>``, in place if the layer exists."""
    low, high = float(data.min()), float(data.max())
    limits = (low, high if high > low else low + 1)
    full = LAYER_PREFIX + name
    if full in viewer.layers:
        layer = viewer.layers[full]
        layer.data, layer.translate, layer.contrast_limits = data, translate, limits
        return
    viewer.add_image(data, name=full, colormap=_COLORMAPS[name], scale=spacing,
                     translate=translate, blending='additive',
                     opacity=0.4 if name in ('mask', 'cell area') else 0.8,
                     contrast_limits=limits,
                     visible=visible)


class CropSignals:
    """The signals the watershed can flood, computed for the crop and shown
    in napari as ``crop: <signal>`` layers to compare.

    Tick signals and 'Calculate'.  Results are kept per crop, mode, cell mask
    and edge settings: calculating again computes only what is new or
    changed, and the watershed settings compute a signal they need on demand.
    After the first calculation the edges follow their smoothing slider,
    channels and hole filling at once -- each channel is read once per crop.
    Hole filling (per signal) paints each nucleus with the median of its
    surroundings, so the nucleus border is no step for the edges and no
    blob for Cellpose.
    The mode (2D per slice / true 3D) and the edge channels are set here
    because the distance, Cellpose and the edges depend on them; the
    watershed uses the same widgets.

    Parameters
    ----------
    names : dict
        Where the notebook keeps its data (``globals()``), read at each
        computation: ``binary_mask``, ``seed_labels``, ``nuclei_labels``,
        ``intensity_norm``, ``membrane_channel``, ``voxel_spacing``; for
        Cellpose ``intensity_channel``; for the edges ``ims_path`` and
        ``nuclei_labels_full``; for neighbours competing ``all_seed_labels``
        (the seeds of every nucleus); optionally ``viewer`` and ``crop_box``
        (a :class:`CropBox`, else the volume centre is the crop).
    channel_names : list of str, optional
        Channels offered for the edges; read from ``ims_path`` if not given.
    defaults : dict, optional
        Saved defaults (:func:`load_defaults` if not given).
    model_names : list of str, optional
        Cellpose models offered; :func:`cellpose_models` if not given.
    """

    def __init__(self, names: Dict[str, Any], channel_names: Optional[List[str]] = None,
                 defaults: Optional[Dict[str, Any]] = None,
                 model_names: Optional[List[str]] = None):
        import ipywidgets as widgets
        import morphisto_widgets as mw

        self.names = names
        defaults = load_defaults() if defaults is None else defaults
        if channel_names is None:
            channel_names = _ims_channel_names(names.get('ims_path'))
        self.channel_names = list(channel_names)
        self._cache: Dict[str, Tuple[tuple, tuple, Any]] = {}
        self._saved_key: Optional[str] = None          # full-volume output read
        self._saved: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._shown: List[str] = []
        self._calculated = False
        self._listeners: List[Callable[[], None]] = []

        self.mode = widgets.ToggleButtons(options=MODES, value=defaults.get('mode', '2d'),
                                          description='Mode:', button_style='info',
                                          style={'description_width': '50px'})
        ticked = {'cytoplasm', 'membrane', 'distance', defaults.get('signal')}
        self.checks = {name: widgets.Checkbox(value=name in ticked, description=label,
                                              indent=False,
                                              layout=widgets.Layout(width='190px'))
                       for label, name in SIGNALS}
        self.edge_channels = widgets.SelectMultiple(
            options=[(f'{i}: {n}', i) for i, n in enumerate(self.channel_names)],
            value=_saved_channels(defaults, self.channel_names),
            rows=min(8, max(2, len(self.channel_names))), description='Edge channels:',
            style={'description_width': '110px'}, layout=widgets.Layout(width='380px'))
        self.edge_sigma = widgets.FloatSlider(
            value=defaults.get('edge_sigma', 1.0), min=0.0, max=3.0, step=0.1,
            description='Edge smoothing:', readout_format='.1f',
            continuous_update=False,                  # ~0.5-1.5 s per crop update
            style={'description_width': '110px'}, layout=widgets.Layout(width='380px'))
        self.edge_fill = widgets.Checkbox(value=defaults.get('edge_fill_holes', True),
                                          description='Fill nuclear holes', indent=False,
                                          layout=widgets.Layout(width='300px'))
        # Cellpose: model, input, hole filling, Z anisotropy
        models = list(model_names) if model_names is not None else cellpose_models()
        saved_model = defaults.get('cellpose_model', CELLPOSE_DEFAULT)
        self.cellpose_model = widgets.Dropdown(
            options=models, value=saved_model if saved_model in models else models[0],
            description='Model:', style={'description_width': '110px'},
            layout=widgets.Layout(width='380px'))
        self.cellpose_channels = widgets.Text(
            value=defaults.get('cellpose_channels', ''), continuous_update=False,
            placeholder='empty = the intensity; up to 3, e.g. 0, 2, 3',
            description='Channels:', style={'description_width': '110px'},
            layout=widgets.Layout(width='380px'))
        legacy = 'class' if defaults.get('cellpose_fill_holes', True) else 'none'
        self.cellpose_fill = widgets.Dropdown(
            options=CELLPOSE_FILLS, value=defaults.get('cellpose_fill', legacy),
            description='Nuclear holes:', style={'description_width': '110px'},
            layout=widgets.Layout(width='380px'))
        spacing = names.get('voxel_spacing')
        ratio = (f' ({float(spacing[0]) / float(spacing[1]):.1f}x)'
                 if spacing is not None else '')
        self.cellpose_anisotropy = widgets.Checkbox(
            value=bool(defaults.get('cellpose_anisotropy', False)),
            description=f'Correct Z anisotropy{ratio}, 3D', indent=False,
            layout=widgets.Layout(width='300px'))
        self.cellpose_settings = {'mode': self.mode, 'cellpose_fill': self.cellpose_fill,
                                  'cellpose_anisotropy': self.cellpose_anisotropy,
                                  'cellpose_model': self.cellpose_model,
                                  'cellpose_channels': self.cellpose_channels}
        mw.enable_when(self.checks['edges'], {self.edge_channels: bool,
                                              self.edge_sigma: bool,
                                              self.edge_fill: bool})
        mw.enable_when(self.checks['cellpose'], {self.cellpose_fill: bool,
                                                 self.cellpose_model: bool,
                                                 self.cellpose_channels: bool})
        for widget in (self.checks['cellpose'], self.mode):
            widget.observe(self._grey_anisotropy, names='value')
        self._grey_anisotropy()
        self.calc_btn = widgets.Button(description='Calculate for crop',
                                       button_style='primary',
                                       layout=widgets.Layout(width='170px'))
        self.calc_btn.on_click(lambda _: self.calculate())
        self.status = widgets.HTML('<small>Tick the signals to compute, then '
                                   'calculate.</small>')
        self.mode.observe(self._mode_changed, names='value')
        for widget in (self.edge_sigma, self.edge_channels, self.edge_fill):
            widget.observe(self._edges_changed, names='value')
        for widget in (self.cellpose_fill, self.cellpose_anisotropy, self.cellpose_model,
                       self.cellpose_channels):
            widget.observe(self._cellpose_options_changed, names='value')
        if names.get('crop_box') is not None:
            names['crop_box'].on_change(self._crop_moved)
        # each signal's options in a frame of their own
        self.edge_frame = widgets.VBox([
            widgets.HTML('<b>Multichannel edges</b>'),
            self.edge_channels, self.edge_sigma, self.edge_fill,
            widgets.HTML('<small>Strongest edge across the picked channels '
                         '(Ctrl/Shift-click for several); smoothing in um</small>')],
            layout=_frame())
        self.cellpose_frame = widgets.VBox([
            widgets.HTML('<b>Cellpose</b>'),
            self.cellpose_model, self.cellpose_channels, self.cellpose_fill,
            self.cellpose_anisotropy,
            widgets.HTML('<small>Channels like the intensity field, each entry one '
                         'Cellpose channel (Enter to apply)</small>')],
            layout=_frame())
        self.widget = widgets.VBox([
            widgets.HTML('<b>Signals for the crop</b> <small>-- computed for the crop '
                         "set in napari, shown as 'crop: ...' layers</small>"),
            self.mode,
            widgets.HBox(list(self.checks.values()),
                         layout=widgets.Layout(flex_flow='row wrap')),
            widgets.HBox([self.edge_frame, self.cellpose_frame]),
            widgets.HBox([self.calc_btn, self.status])])

    # -- the crop --------------------------------------------------------
    @property
    def region(self) -> Tuple[slice, ...]:
        """The crop set in napari (``crop_box``), else the volume centre."""
        n = self.names
        if n.get('crop_box') is not None:
            return n['crop_box'].region()
        shape = n['binary_mask'].shape
        return crop_region(tuple(s // 2 for s in shape),
                           tuple(min(d, s) for d, s in zip(DEFAULT_CROP, shape)), shape)

    # -- computing -------------------------------------------------------
    def _data(self, key: str, purpose: str) -> Any:
        try:
            return self.names[key]
        except KeyError:
            raise ValueError(f'{purpose} needs {key} -- run the cells above') from None

    def _inputs(self, name: str) -> Tuple[tuple, tuple]:
        """(parameters, source arrays) a signal depends on."""
        bounds = tuple((r.start, r.stop) for r in self.region)
        mode = self.mode.value
        nuclei = self.names.get('nuclei_labels_full', self.names.get('nuclei_labels'))
        text = self.cellpose_channels.value.strip()
        if name == 'cellpose reference':                   # the whole image's scaling
            if text:
                return (str(self._data('ims_path', 'Cellpose channels')), text), ()
            return ('intensity',), (self._data('intensity_channel', 'Cellpose'),)
        if name == 'cellpose':
            fill = self.cellpose_fill.value
            filled = nuclei if fill == 'all' else self._data('nuclei_labels', 'Cellpose')
            source = () if text else (self._data('intensity_channel', 'Cellpose'),)
            return ((bounds, mode, fill, self.cellpose_anisotropy.value,
                     self.cellpose_model.value, text, self._intensity_text(),
                     str(self.names.get('ims_path'))), source + (filled,))
        if name == 'cytoplasm':
            return (bounds,), (self._data('intensity_norm', 'Cytoplasm'),)
        if name == 'membrane':
            return (bounds,), (self._data('membrane_channel', 'Membrane'),)
        if name.startswith(('channel ', 'full channel ')):
            params = (str(self._data('ims_path', 'The edge map')), self.edge_fill.value)
            return ((bounds,) + params if name.startswith('channel ') else params,
                    (nuclei,))
        cells = (self._data('binary_mask', 'The watershed'),
                 self._data('seed_labels', 'The watershed'))
        if name == 'distance':
            return (bounds, mode), cells
        if name == 'full distance':
            return (mode,), cells
        if name == 'full distance_3d':
            return ('3d',), cells
        edges = (tuple(self.edge_channels.value), self.edge_sigma.value,
                 self.edge_fill.value)
        if name == 'edges':
            return (bounds,) + edges, cells + (nuclei,)
        if name == 'full edges':
            return edges, cells[:1] + (nuclei,)
        if name in ('mask', 'distance_3d'):
            return (bounds,), cells
        raise ValueError(f"Unknown signal '{name}'")

    def _cached(self, name: str, params: tuple, sources: tuple) -> bool:
        entry = self._cache.get(name)
        return (entry is not None and entry[0] == params
                and all(ref() is source for ref, source in zip(entry[1], sources)))

    def ready(self, name: str) -> bool:
        """Whether *name* is computed for the current crop and settings."""
        try:
            return self._cached(name, *self._inputs(name))
        except ValueError:
            return False

    def get(self, name: str) -> Any:
        """A signal of the crop, computed if needed: 'mask' (cell mask with the
        seeds forced in), 'distance', 'cytoplasm', 'membrane', 'edges' (high
        inside cells), 'cellpose' (cell probability, flows)."""
        params, sources = self._inputs(name)
        if not self._cached(name, params, sources):
            value = self._compute(name)
            self._cache[name] = (params, tuple(weakref.ref(s) for s in sources), value)
        return self._cache[name][2]

    def _compute(self, name: str) -> Any:
        n, region = self.names, self.region
        spacing = tuple(float(v) for v in n['voxel_spacing'])
        if name == 'cytoplasm':
            return np.array(n['intensity_norm'][region], np.float32)
        if name == 'membrane':
            return np.array(n['membrane_channel'][region], np.float32)
        if name == 'cellpose':
            saved = self._saved_cellpose()
            if saved is not None:
                self._set_status('Cellpose: cut from the saved full-volume output')
                cellprob, flows = saved
                return (np.array(cellprob[region], np.float32),
                        np.array(flows[(slice(None),) + region], np.float32))
            self._set_status('Running Cellpose on the crop ...')
            every = n.get('nuclei_labels_full', n['nuclei_labels'])
            text = self.cellpose_channels.value.strip()
            return run_cellpose_with(
                self.cellpose_settings, None if text else n['intensity_channel'][region],
                n['nuclei_labels'][region], every[region], spacing,
                load=lambda c: read_ims_box(n['ims_path'], c, region),
                reference=self.get('cellpose reference'), source=n.get('ims_path'))
        if name == 'cellpose reference':                 # tissue ranges, as in F
            import cellpose_network as cn

            text = self.cellpose_channels.value.strip()
            if not text:
                return cn.input_ranges([n['intensity_channel']])
            import segmentation_inputs
            from channel_expression import load_specs, parse_channel_specs

            self._set_status('Reading the Cellpose channels for their scaling ...')
            volumes = load_specs(parse_channel_specs(text),
                                 segmentation_inputs.ims_loader(n['ims_path']))
            return cn.input_ranges(list(volumes.values()))
        if name.startswith('channel '):              # the full channel, over the crop
            return self.get(f'full {name}')[region]
        if name.startswith('full channel '):         # holes filled as the edge map
            from cell_segmentation import fill_nuclear_holes   # fills them

            channel = int(name.split()[2])
            self._set_status(f'Reading channel {channel} ...')
            whole = tuple(slice(0, size) for size in n['binary_mask'].shape)
            volume = read_ims_box(n['ims_path'], channel, whole)
            if not self.edge_fill.value:
                return volume
            return fill_nuclear_holes(volume, n.get('nuclei_labels_full',
                                                    n['nuclei_labels']))
        # distance and edge map: the full volume's, over the crop -- scaled as
        # the full-volume cells scale them
        if name in ('full distance', 'full distance_3d'):
            self._set_status('Distance of the full volume ...')
            return normalised_distance(n['binary_mask'], n['seed_labels'],
                                       '3d' if name.endswith('_3d') else self.mode.value,
                                       spacing)
        if name == 'full edges':
            channels = tuple(self.edge_channels.value)
            if not channels:
                raise ValueError('pick the edge channels first')
            from cell_segmentation import multichannel_edge_map

            self._set_status('Edge map of the full volume ...')
            return multichannel_edge_map([self.get(f'full channel {c}') for c in channels],
                                         n['binary_mask'], spacing,
                                         sigma_um=self.edge_sigma.value)
        crop_mask, crop_seeds = n['binary_mask'][region], n['seed_labels'][region]
        if name == 'mask':
            return crop_mask | (crop_seeds > 0)
        if name == 'distance':
            return np.array(self.get('full distance')[region])
        if name == 'distance_3d':
            return np.array(self.get('full distance_3d')[region])
        return (1.0 - self.get('full edges')[region]).astype(np.float32)   # edges

    def _intensity_text(self) -> Optional[str]:
        """The intensity entry of the notebook's inputs (``inputs``)."""
        inputs = self.names.get('inputs')
        return inputs.get('intensity_channels') if isinstance(inputs, dict) else None

    def _saved_cellpose(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """The full-volume network output saved for the current Cellpose
        options -- by notebook F or the full-volume cell; with nuclear holes
        filled, saved with the same nuclei filled -- or None."""
        import nuclei_segmentation as ns
        from channel_expression import parse_channel_specs

        n = self.names
        text = cellpose_input_text(self.cellpose_settings, self._intensity_text())
        if not text or not n.get('ims_path'):
            return None
        labels = [spec.label for spec in parse_channel_specs(text)]
        spacing = tuple(float(v) for v in n['voxel_spacing'])
        path, signature = cellpose_checkpoint(
            self.cellpose_settings, n['ims_path'], labels, self.get('cellpose reference'),
            n['binary_mask'].shape, spacing, n.get('nuclei_labels'),
            n.get('nuclei_labels_full', n.get('nuclei_labels')))
        key = json.dumps(signature, sort_keys=True)
        if key != self._saved_key:
            stored = ns.load_flows(path, signature)
            self._saved = None if stored is None else (stored[1], stored[0])
            self._saved_key = key
        return self._saved

    def landscape(self, signal: str, weight: float, landscape_mode: str = 'combined',
                  dist_weight: float = 0.3) -> np.ndarray:
        """The landscape the watershed floods on the crop with *signal*
        chosen (computed on demand), as the full-volume cells build it --
        Cellpose blends the 3D distance in either mode."""
        if signal == 'cellpose':
            cellprob, flows = self.get('cellpose')
            return cellpose_landscape(cellprob, flows, self.get('distance_3d'),
                                      landscape_mode, weight, dist_weight)
        return surface(self.get('distance'),
                       None if signal == 'distance' else self.get(signal), weight)

    def calculate(self) -> None:
        """Compute the ticked signals for the crop and draw them."""
        notes, shown = [], []
        for name, box in self.checks.items():
            if not box.value:
                continue
            try:
                self.get(name)
                shown.append(name)
            except ValueError as error:
                notes.append(f'{name}: {error}')
        self._shown, self._calculated = shown, True
        self._draw()
        z, y, x = self.region
        self._set_status(f'Crop [{z.start}:{z.stop}, {y.start}:{y.stop}, '
                         f"{x.start}:{x.stop}]: {', '.join(shown) or 'nothing'} -- "
                         "toggle the 'crop: ...' layers to compare"
                         + ('; ' + '; '.join(notes) if notes else ''))
        self._notify()

    def on_update(self, callback: Callable[[], None]) -> None:
        """Call *callback* after each calculation and live edge update."""
        self._listeners.append(callback)

    def _notify(self) -> None:
        for listener in self._listeners:
            listener()

    # -- display ---------------------------------------------------------
    def _draw(self) -> None:
        viewer = self.names.get('viewer')
        if viewer is None:
            return
        layers = {'mask': self.get('mask').astype(np.float32)}
        for name in self._shown:
            if name == 'cellpose':
                cellprob, flows = self.get('cellpose')
                layers['cellprob'] = cellprob.astype(np.float32)
                layers['flows'] = np.sqrt(flows[-2] ** 2 + flows[-1] ** 2).astype(np.float32)
            else:
                layers[name] = self.get(name).astype(np.float32)
        for name in _SIGNAL_LAYERS:
            if LAYER_PREFIX + name in viewer.layers:
                viewer.layers.remove(LAYER_PREFIX + name)
        spacing = tuple(float(v) for v in self.names['voxel_spacing'])
        translate = tuple(r.start * v for r, v in zip(self.region, spacing))
        first = next((name for name in layers if name != 'mask'), None)
        for name, data in layers.items():
            _show_image(viewer, name, data, spacing, translate,
                        visible=name in ('mask', first))
        z = self.region[0]
        viewer.dims.set_point(0, (z.start + z.stop) / 2 * spacing[0])

    # -- events ----------------------------------------------------------
    def _mode_changed(self, _change) -> None:
        if self._shown:
            self.calculate()                     # the distance and Cellpose change

    def _cellpose_options_changed(self, _change) -> None:
        if 'cellpose' in self._shown:
            self.calculate()                     # Cellpose runs again

    def _grey_anisotropy(self, _change=None) -> None:
        self.cellpose_anisotropy.disabled = not (self.checks['cellpose'].value
                                                 and self.mode.value == '3d')

    def _edges_changed(self, _change) -> None:
        """Redraw the edges at once for the new smoothing or channels."""
        if not (self._calculated and self.checks['edges'].value):
            return
        start = time.time()
        try:
            edges = self.get('edges')
        except ValueError as error:
            self._set_status(f'edges: {error}')
            return
        if 'edges' not in self._shown:
            self._shown.append('edges')
        viewer = self.names.get('viewer')
        if viewer is not None:
            spacing = tuple(float(v) for v in self.names['voxel_spacing'])
            _show_image(viewer, 'edges', edges, spacing,
                        tuple(r.start * v for r, v in zip(self.region, spacing)))
        channels = ', '.join(str(c) for c in self.edge_channels.value)
        filled = 'holes filled' if self.edge_fill.value else 'holes not filled'
        self._set_status(f'Edges: channels {channels}, smoothing '
                         f'{self.edge_sigma.value:.1f} um, {filled} '
                         f'({time.time() - start:.1f} s)')
        self._notify()

    def _crop_moved(self) -> None:
        if self._shown:
            self._set_status("The crop moved -- 'Calculate for crop' to update the "
                             'layers (the preview uses the new crop)')

    def _set_status(self, text: str) -> None:
        self.status.value = f'<small>{text}</small>'


# What each rule of the flood does, shown under its tick box
RULE_NOTES = {
    'no_loops': 'No cell closes a ring or tunnel around something: where its fronts '
                'meet around an obstacle they stop.',
    'hold_nucleus': 'The nucleus of every seed belongs to the flood area even where '
                    'the signal is low there (Cellpose: inside nuclei), so no seed is '
                    'boxed in.',
    'own_level': 'A cell takes only voxels whose signal reaches this share of its own '
                 'level -- the signal in a 2 um shell around its nucleus: it stops '
                 'where its own signal fades.',
    'direction': 'The further from its nucleus, the less a cell\'s signal counts and '
                 'the later it floods: no cell sprawls or wraps around others; it '
                 'reaches further along an elongated nucleus.',
    'follow_flows': 'Cellpose only: every voxel is followed along its flow to where '
                    "the flows end -- Cellpose's cells. A cell floods the Cellpose "
                    'cells around its nucleus first and the others last: borders fall '
                    "where Cellpose parts cells, never at a cell's centre.",
}


class WatershedSettings:
    """What the watershed segments with, tried on the crop.

    'Segment with' picks one of the signals -- computed for the crop on
    demand if it was not calculated with the signals.  The
    ``crop: landscape`` layer follows the settings; 'Preview on crop' floods
    it from the seeds into ``crop: preview`` and lists the result.  Change
    the signal or the weights and preview again as often as needed; the
    full-volume cells read the same widgets (:attr:`settings`).

    The watershed floods only where the selected signal reaches the
    threshold (Cellpose: its cell probability), shown as the
    ``crop: cell area`` layer.  The threshold slider takes the range of the
    selected signal and keeps a value per signal; once a preview was made,
    the preview follows the slider.  'Other nuclei' (:func:`flood_setup`):
    the nuclei of the other classes compete for the territory, so a
    neighbouring cell is not swallowed; the watershed goes around their
    masks; or they are ignored.  No cell closes a loop (:func:`flood`).

    Parameters
    ----------
    crop_signals : CropSignals
    defaults : dict, optional
        Saved defaults (:func:`load_defaults` of *defaults_path* if not given).
    defaults_path : path
        Where 'Set as default' writes.
    """

    HISTORY = 6
    _CHEAP = ('distance', 'cytoplasm', 'membrane')   # computed when chosen

    def __init__(self, crop_signals: CropSignals,
                 defaults: Optional[Dict[str, Any]] = None,
                 defaults_path: Union[str, Path] = DEFAULTS_PATH):
        import ipywidgets as widgets

        self.crop_signals, self.defaults_path = crop_signals, Path(defaults_path)
        defaults = load_defaults(defaults_path) if defaults is None else defaults
        self._previews: List[str] = []
        self._active = False
        self._fitting = False
        self._tissue_panel = None                    # the tissue mask panel followed
        saved = dict(defaults.get('thresholds', {}))
        if 'cellprob_threshold' in defaults:          # saved before one per signal
            saved.setdefault('cellpose', defaults['cellprob_threshold'])
        self._thresholds = {name: float(saved.get(name, 0.0)) for _, name in SIGNALS}
        wide = {'style': {'description_width': '130px'},
                'layout': widgets.Layout(width='400px')}
        self.signal = widgets.ToggleButtons(options=SIGNALS,
                                            value=defaults.get('signal', 'membrane'),
                                            description='Segment with:', button_style='info',
                                            style={'description_width': '95px'})
        self.weight = widgets.FloatSlider(value=defaults.get('weight', 0.7), min=0.0,
                                          max=1.0, step=0.05, readout_format='.2f',
                                          description='Signal weight:', **wide)
        offered = [name for _, name in LANDSCAPES]
        landscape = defaults.get('landscape')
        self.landscape = widgets.ToggleButtons(
            options=LANDSCAPES, value=landscape if landscape in offered else 'combined',
            description='Cellpose:', button_style='info', style={'description_width': '95px'})
        self.dist_weight = widgets.FloatSlider(value=defaults.get('dist_weight', 0.3),
                                               min=0.0, max=1.0, step=0.05,
                                               readout_format='.2f',
                                               description='Distance blend:', **wide)
        self.threshold = widgets.FloatSlider(value=0.0, min=0.0, max=1.0, step=0.01,
                                             readout_format='.2f', continuous_update=False,
                                             description='Threshold:', **wide)
        self._fit_threshold()
        other = defaults.get('other_nuclei')
        if other not in [name for _, name in OTHER_NUCLEI]:     # saved as a checkbox
            other = 'compete' if defaults.get('compete', True) else 'ignore'
        self.other_nuclei = widgets.ToggleButtons(
            options=OTHER_NUCLEI, value=other, description='Other nuclei:',
            button_style='info', style={'description_width': '95px',
                                        'button_width': '170px'},
            tooltips=['They seed too and claim their territory; the selected class '
                      'is kept', 'Their masks are left out: the selected cells flood '
                      'around them', 'They are not considered at all: the selected '
                      'seeds flood the signal as if they were not there'])
        # rules of the flood, each a tick box (ticked unless saved otherwise)
        tick = {'indent': False, 'layout': widgets.Layout(width='190px')}
        self.no_loops = widgets.Checkbox(
            value=defaults.get('rule_no_loops', True), description='No loops',
            tooltip='No cell closes a ring or tunnel: where its fronts meet around an '
                    'obstacle they stop', **tick)
        self.hold_nucleus = widgets.Checkbox(
            value=defaults.get('rule_hold_nucleus', True),
            description='Cell holds its nucleus',
            tooltip="The nucleus of every seed belongs to the flood area, even where "
                    'the signal leaves it out (a sphere seed is not boxed in)', **tick)
        self.own_level = widgets.Checkbox(
            value=defaults.get('rule_own_level', True), description='Own level',
            tooltip="A cell takes only voxels whose signal (cell probability) reaches "
                    "this share of its own level -- the signal around its nucleus", **tick)
        self.own_fraction = widgets.FloatSlider(
            value=defaults.get('own_fraction', OWN_FRACTION), min=0.05, max=1.0,
            step=0.05, readout_format='.2f', description='of its level:',
            style={'description_width': '80px'}, layout=widgets.Layout(width='330px'))
        self.direction = widgets.Checkbox(
            value=defaults.get('rule_direction', True), description='Nucleus direction',
            tooltip="A cell reaches out from its own nucleus: the further from it, "
                    'the less its signal counts and the later it floods -- alike all '
                    'around a round nucleus, further along an elongated one', **tick)
        self.direction_strength = widgets.FloatSlider(
            value=defaults.get('direction_strength', DIRECTION_STRENGTH), min=0.1,
            max=3.0, step=0.1, readout_format='.1f', description='Strength:',
            style={'description_width': '80px'}, layout=widgets.Layout(width='330px'))
        self.follow_flows = widgets.Checkbox(
            value=defaults.get('rule_follow_flows', True), description='Follow the flows',
            tooltip=RULE_NOTES['follow_flows'], **tick)
        self.rule_notes = {name: widgets.HTML(
            f'<small style="color:#666">{text}</small>',
            layout=widgets.Layout(margin='-6px 0 4px 24px'))
            for name, text in RULE_NOTES.items()}
        self.note = widgets.HTML()
        self.mode_note = widgets.HTML()
        self.preview_btn = widgets.Button(description='Preview on crop',
                                          button_style='primary',
                                          layout=widgets.Layout(width='150px'))
        self.preview_btn.on_click(lambda _: self.preview())
        self.save_btn = widgets.Button(description='Set as default',
                                       layout=widgets.Layout(width='130px'))
        self.save_btn.on_click(lambda _: self.save_defaults())
        self.status = widgets.HTML()
        self.history = widgets.HTML()
        self.settings = {'signal': self.signal, 'weight': self.weight,
                         'mode': crop_signals.mode, 'landscape': self.landscape,
                         'dist_weight': self.dist_weight, 'threshold': self.threshold,
                         'other_nuclei': self.other_nuclei,
                         'edge_channels': crop_signals.edge_channels,
                         'edge_sigma': crop_signals.edge_sigma,
                         'edge_fill': crop_signals.edge_fill,
                         'cellpose_fill': crop_signals.cellpose_fill,
                         'cellpose_anisotropy': crop_signals.cellpose_anisotropy,
                         'cellpose_model': crop_signals.cellpose_model,
                         'cellpose_channels': crop_signals.cellpose_channels,
                         'no_loops': self.no_loops, 'hold_nucleus': self.hold_nucleus,
                         'own_level': self.own_level, 'own_fraction': self.own_fraction,
                         'direction': self.direction,
                         'direction_strength': self.direction_strength,
                         'follow_flows': self.follow_flows}
        for widget in (self.no_loops, self.hold_nucleus, self.own_level,
                       self.own_fraction, self.direction, self.direction_strength,
                       self.follow_flows):
            widget.observe(lambda _: self._rules_changed(), names='value')
        self.signal.observe(self._signal_switched, names='value')
        self.landscape.observe(self._signal_changed, names='value')
        for widget in (self.weight, self.dist_weight, self.other_nuclei):
            widget.observe(lambda _: self._refresh(), names='value')
        self.threshold.observe(self._threshold_moved, names='value')
        crop_signals.mode.observe(self._mode_changed, names='value')
        crop_signals.on_update(self._signals_updated)
        self.widget = widgets.VBox([
            widgets.HTML('<b>Watershed settings</b>'), self.mode_note, self.signal,
            self.landscape, self.weight, self.dist_weight, self.threshold,
            self.other_nuclei, self.note,
            widgets.HTML('<b>Rules</b>'),
            self.no_loops, self.rule_notes['no_loops'],
            self.hold_nucleus, self.rule_notes['hold_nucleus'],
            widgets.HBox([self.own_level, self.own_fraction]),
            self.rule_notes['own_level'],
            widgets.HBox([self.direction, self.direction_strength]),
            self.rule_notes['direction'],
            self.follow_flows, self.rule_notes['follow_flows'],
            widgets.HBox([self.preview_btn, self.save_btn, self.status]),
            self.history])
        self._signal_changed()
        self._mode_changed()

    # -- preview ---------------------------------------------------------
    def preview(self) -> Optional[np.ndarray]:
        """Watershed of the crop with the current settings, drawn as
        ``crop: preview``; returns the labels (None if a signal is missing)."""
        self._set_status('Preview ...')
        self._follow_tissue_mask()
        start = time.time()
        try:
            labels, landscape = self.segment()
        except ValueError as error:
            self._set_status(f'{self.signal.value}: {error}', error=True)
            return None
        seconds = time.time() - start
        n_cells = int(np.count_nonzero(np.unique(labels)))
        self._active = True
        self._draw(landscape, labels)
        self._previews.insert(0, f'{self._describe()}: {n_cells} cells')
        del self._previews[self.HISTORY:]
        self.history.value = ('<small><b>Previews</b> (newest first)<br>'
                              + '<br>'.join(self._previews) + '</small>')
        self._set_status(f'{n_cells} cells in {seconds:.1f} s')
        return labels

    def segment(self) -> Tuple[np.ndarray, np.ndarray]:
        """The crop's cells with the current settings, and the landscape
        flooded."""
        cs = self.crop_signals
        landscape = cs.landscape(self.signal.value, self.weight.value,
                                 self.landscape.value, self.dist_weight.value)
        markers, area, keep = self._flood_setup()
        flows = cs.get('cellpose')[1] if self.signal.value == 'cellpose' else None
        rules = self.flood_rules(self._area_values(), markers, area, self._crop_nuclei(),
                                 flows)
        return flood(landscape, markers, area, cs.mode.value, keep=keep, rules=rules,
                     loop_free=self.no_loops.value), landscape

    def flood_rules(self, values: Optional[np.ndarray], markers: np.ndarray,
                    area: np.ndarray, nuclei: Optional[np.ndarray],
                    flows: Optional[np.ndarray] = None) -> Any:
        """The cells' rules of the ticked tick boxes (:func:`flood_rules`)
        for these arrays -- the crop's, or the full volume's in G's
        full-volume cell: *values* the selected signal (Cellpose: the cell
        probability), *markers* and *area* from :func:`flood_setup`,
        *flows* Cellpose's."""
        signal = self.signal.value
        spacing = tuple(float(v) for v in self.crop_signals.names['voxel_spacing'])
        return flood_rules(
            None if signal == 'distance' else values, signal, self.threshold.value,
            area, markers, nuclei, spacing,
            own_fraction=self.own_fraction.value if self.own_level.value else 0.0,
            direction=self.direction_strength.value if self.direction.value else 0.0,
            flows=flows if signal == 'cellpose' else None,
            follow_flows=self.follow_flows.value)

    def _area_values(self) -> Optional[np.ndarray]:
        """The crop's selected signal the threshold applies to (None: distance)."""
        cs, signal = self.crop_signals, self.signal.value
        if signal == 'distance':                     # the mask itself: no threshold
            return None
        return cs.get('cellpose')[0] if signal == 'cellpose' else cs.get(signal)

    def _crop_nuclei(self) -> Optional[np.ndarray]:
        cs = self.crop_signals
        nuclei = cs.names.get('nuclei_labels_full', cs.names.get('nuclei_labels'))
        return None if nuclei is None else nuclei[cs.region]

    def _flood_setup(self) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """The crop's markers, flood area and the labels kept
        (:func:`flood_setup`): the mask where the selected signal reaches the
        threshold and the nucleus of every seed, by the 'Other nuclei'
        choice."""
        cs = self.crop_signals
        seeds = cs._data('seed_labels', 'The watershed')
        all_seeds = cs.names.get('all_seed_labels', seeds)
        tissue = self._tissue()
        return flood_setup(self.other_nuclei.value, cs.names['binary_mask'][cs.region],
                           seeds[cs.region], all_seeds[cs.region], self._area_values(),
                           self.threshold.value, self._crop_nuclei(),
                           None if tissue is None else tissue[cs.region],
                           hold_nucleus=self.hold_nucleus.value)

    def _tissue(self) -> Optional[np.ndarray]:
        """The tissue mask applied in the notebook's tissue mask cell
        (``tissue_panel``), or None."""
        return getattr(self.crop_signals.names.get('tissue_panel'), 'applied_mask', None)

    def _follow_tissue_mask(self) -> None:
        """Preview again whenever the applied tissue mask changes -- of the
        tissue mask cell's panel, the one run last."""
        panel = self.crop_signals.names.get('tissue_panel')
        if panel is not self._tissue_panel and hasattr(panel, 'on_change'):
            panel.on_change(self._tissue_changed)
            self._tissue_panel = panel

    def _tissue_changed(self) -> None:
        if self._previews and self._at_hand():
            self.preview()

    def _describe(self) -> str:
        cs, signal = self.crop_signals, self.signal.value
        text = signal
        if signal == 'cellpose':
            text += f', {self.landscape.value}'
            if self.landscape.value == 'combined':
                text += f', divergence weight {self.weight.value:.2f}'
            text += f', distance blend {self.dist_weight.value:.2f}'
        elif signal != 'distance':
            text += f', weight {self.weight.value:.2f}'
        if signal != 'distance':
            name = 'cell probability' if signal == 'cellpose' else signal
            text += f', {name} >= {self.threshold.value:.2f}'
        text += {'compete': ', other nuclei compete', 'around': ', around other nuclei',
                 'ignore': ', other nuclei ignored'}[self.other_nuclei.value]
        text += ', rules: ' + self.rules_text()
        if self._tissue() is not None:
            text += ', tissue mask'
        z, y, x = cs.region
        return (f'{text}, {cs.mode.value.upper()} -- crop {z.start}-{z.stop}, '
                f'{y.start}-{y.stop}, {x.start}-{x.stop}')

    # -- display ---------------------------------------------------------
    def _place(self) -> Tuple[Any, tuple, tuple]:
        """(viewer or None, spacing, translate) for the crop's layers."""
        cs = self.crop_signals
        spacing = tuple(float(v) for v in cs.names['voxel_spacing'])
        translate = tuple(r.start * v for r, v in zip(cs.region, spacing))
        return cs.names.get('viewer'), spacing, translate

    def _draw(self, landscape: np.ndarray, labels: Optional[np.ndarray] = None) -> None:
        viewer, spacing, translate = self._place()
        if viewer is None:
            return
        _show_image(viewer, 'landscape', landscape, spacing, translate)
        if labels is not None:
            name = LAYER_PREFIX + 'preview'
            if name in viewer.layers:
                viewer.layers.remove(name)
            layer = viewer.add_labels(labels, name=name, scale=spacing,
                                      translate=translate, opacity=0.6)
            layer._update_thumbnail = lambda: None            # napari 3D thumbnail bug

    def _draw_area(self) -> None:
        """The ``crop: cell area`` layer: where the watershed may flood."""
        viewer, spacing, translate = self._place()
        if viewer is not None:
            _show_image(viewer, 'cell area', self._flood_setup()[1].astype(np.float32),
                        spacing, translate)

    def _at_hand(self) -> bool:
        """Whether the selected signal is computed for the crop (or cheap)."""
        signal = self.signal.value
        return signal in self._CHEAP or self.crop_signals.ready(signal)

    def _refresh(self) -> None:
        """Redraw the landscape and the cell area if the signal is at hand."""
        if not self._active:
            return
        signal = self.signal.value
        if not self._at_hand():
            label = dict((name, label) for label, name in SIGNALS)[signal]
            self._set_status(f'{label} is not calculated for this crop -- Preview '
                             'computes it')
            return
        try:
            self._draw_area()
            self._draw(self.crop_signals.landscape(signal, self.weight.value,
                                                   self.landscape.value,
                                                   self.dist_weight.value))
            self._set_status('')
        except ValueError as error:
            self._set_status(f'{signal}: {error}', error=True)

    # -- the threshold ---------------------------------------------------
    def _fit_threshold(self) -> None:
        """The slider takes the selected signal's range, label and value."""
        signal = self.signal.value
        low, high, step = THRESHOLD_RANGES.get(signal, _UNIT_RANGE)
        slider = self.threshold
        self._fitting = True
        try:
            slider.min, slider.max = min(slider.min, low), max(slider.max, high)
            slider.value = min(max(self._thresholds[signal], low), high)
            slider.min, slider.max, slider.step = low, high, step
            slider.description = _THRESHOLD_LABELS[signal]
        finally:
            self._fitting = False

    def _threshold_moved(self, _change) -> None:
        if self._fitting:
            return
        self._thresholds[self.signal.value] = self.threshold.value
        self._refresh()
        if self._previews and self._at_hand():       # the preview follows the slider
            self.preview()

    # -- events ----------------------------------------------------------
    def _signals_updated(self) -> None:
        self._active = True
        self._refresh()

    def rules_text(self) -> str:
        """The ticked rules, e.g. 'no loops, nucleus held, own level 0.50'."""
        rules = [name for name, on in (('no loops', self.no_loops.value),
                                       ('nucleus held', self.hold_nucleus.value)) if on]
        if self.own_level.value and self.signal.value != 'distance':
            rules.append(f'own level {self.own_fraction.value:.2f}')
        if self.direction.value:
            rules.append(f'direction {self.direction_strength.value:.1f}')
        if self.follow_flows.value and self.signal.value == 'cellpose':
            rules.append('follow flows')
        return ', '.join(rules) or 'none'

    def _rules_changed(self) -> None:
        self._grey_rules()
        self._refresh()

    def _grey_rules(self) -> None:
        """Grey out what has no effect: a rule's setting while it is
        unticked, Own level without a signal, Follow the flows without
        Cellpose."""
        self.own_fraction.disabled = not self.own_level.value
        self.own_level.disabled = self.signal.value == 'distance'   # no signal to measure
        self.direction_strength.disabled = not self.direction.value
        self.follow_flows.disabled = self.signal.value != 'cellpose'   # flows to follow

    def _signal_switched(self, change) -> None:
        self._thresholds[change['old']] = self.threshold.value
        self._fit_threshold()
        self._signal_changed()

    def _signal_changed(self, _change=None) -> None:
        signal = self.signal.value
        cellpose = signal == 'cellpose'
        self.landscape.disabled = self.dist_weight.disabled = not cellpose
        self.weight.disabled = (signal == 'distance'
                                or cellpose and self.landscape.value != 'combined')
        self.threshold.disabled = signal == 'distance'
        threshold = ("Threshold: the watershed floods only where the signal reaches it "
                     "('crop: cell area'); at 0 the 0..1 signals set no limit.")
        if cellpose:
            self.weight.description = 'Divergence weight:'
            self.note.value = (
                '<small>The watershed floods the cell probability, the flow divergence '
                '(high where the flows part, at cell borders) or both (divergence '
                'weight: 0 = cell probability, 1 = divergence); distance blend: 0 = '
                f'Cellpose alone, 1 = distance alone. {threshold}</small>')
        else:
            self.weight.description = 'Signal weight:'
            self.note.value = ('<small>Signal weight: 0 = distance alone, 1 = signal '
                               f'alone. {threshold if signal != "distance" else ""}'
                               '</small>')
        self._grey_rules()
        self._refresh()

    def _mode_changed(self, _change=None) -> None:
        label = dict((name, label) for label, name in MODES)[self.crop_signals.mode.value]
        self.mode_note.value = (f'<small>Mode: <b>{label}</b> (set with the signals '
                                'above)</small>')

    def save_defaults(self) -> None:
        """Save the signal and watershed settings as the defaults."""
        cs = self.crop_signals
        self._thresholds[self.signal.value] = self.threshold.value
        defaults = {'mode': cs.mode.value, 'signal': self.signal.value,
                    'weight': self.weight.value, 'landscape': self.landscape.value,
                    'dist_weight': self.dist_weight.value,
                    'thresholds': dict(self._thresholds),
                    'other_nuclei': self.other_nuclei.value,
                    'edge_channels': [cs.channel_names[i] for i in cs.edge_channels.value],
                    'edge_channel_ids': list(cs.edge_channels.value),
                    'edge_sigma': cs.edge_sigma.value,
                    'edge_fill_holes': cs.edge_fill.value,
                    'cellpose_fill': cs.cellpose_fill.value,
                    'cellpose_anisotropy': cs.cellpose_anisotropy.value,
                    'cellpose_model': cs.cellpose_model.value,
                    'cellpose_channels': cs.cellpose_channels.value,
                    'rule_no_loops': self.no_loops.value,
                    'rule_hold_nucleus': self.hold_nucleus.value,
                    'rule_own_level': self.own_level.value,
                    'own_fraction': self.own_fraction.value,
                    'rule_direction': self.direction.value,
                    'direction_strength': self.direction_strength.value,
                    'rule_follow_flows': self.follow_flows.value}
        self.defaults_path.write_text(json.dumps(defaults, indent=2))
        self._set_status('Saved as default.')

    def _set_status(self, text: str, error: bool = False) -> None:
        style = ' style="color:#c62828"' if error else ''
        self.status.value = f'<small{style}>{text}</small>'


class CropBox:
    """The crop, dragged in napari before anything is computed.

    A rectangle (Y, X) in the ``crop`` layer, shown on every slice: drag or
    resize it with the layer's select tool, or draw a new one (it replaces
    the old).  The crop spans ``size[0]`` planes around the plane in view
    when the rectangle is placed -- browse to the plane, then drag.  The
    rectangle is yellow on the crop's planes and grey elsewhere; its label
    gives the crop.  :meth:`bounds` and :meth:`region` give it in voxels.

    Parameters
    ----------
    viewer : napari.Viewer
    shape : tuple of int
        Volume shape (Z, Y, X).
    spacing : tuple of float
        Voxel size (z, y, x) in um.
    size : tuple of int
        Crop depth in planes, then the starting rectangle (rows, columns),
        centred in the volume.
    """

    LAYER = 'crop'
    COLORS = ('yellow', 'gray')                     # on / off the crop's planes

    def __init__(self, viewer, shape: Sequence[int], spacing: Sequence[float],
                 size: Sequence[int] = DEFAULT_CROP):
        self.viewer, self.shape = viewer, tuple(int(s) for s in shape)
        self.spacing = tuple(float(v) for v in spacing)
        nz, ny, nx = self.shape
        self.z_planes = max(1, min(int(size[0]), nz))
        self.z_center = self._plane_in_view()
        self.label = ''
        self._listeners: List[Callable[[], None]] = []
        self._busy, self._inside = False, None
        hy, hx = min(size[1], ny) // 2, min(size[2], nx) // 2
        cy, cx = ny // 2, nx // 2
        if self.LAYER in viewer.layers:
            viewer.layers.remove(self.LAYER)
        self.layer = viewer.add_shapes(
            [self._rectangle(cy - hy, cy + hy, cx - hx, cx + hx)], ndim=2,
            shape_type='rectangle', name=self.LAYER, scale=self.spacing[1:],
            edge_color=self.COLORS[0], face_color='transparent', edge_width=4,
            features={'label': ['']},
            text={'string': '{label}', 'color': self.COLORS[0], 'anchor': 'upper_left',
                  'size': 10})
        self.layer.mode = 'select'
        self.layer.events.data.connect(self._data_changed)
        viewer.dims.events.current_step.connect(self._plane_changed)
        self._update()

    @staticmethod
    def _rectangle(y0, y1, x0, x1) -> np.ndarray:
        return np.array([[y0, x0], [y0, x1], [y1, x1], [y1, x0]], float)

    def _plane_in_view(self) -> int:
        if self.viewer.dims.ndim < 3:
            return self.shape[0] // 2
        plane = int(round(self.viewer.dims.point[-3] / self.spacing[0]))
        return int(np.clip(plane, 0, self.shape[0] - 1))

    def bounds(self) -> Tuple[int, int, int, int, int, int]:
        """(z0, z1, y0, y1, x0, x1) in voxels: the rectangle cut at the
        volume edges; the planes shifted to stay inside."""
        if not len(self.layer.data):
            raise ValueError("Draw a rectangle in the 'crop' layer to set the crop")
        corners = np.asarray(self.layer.data[-1])
        nz, ny, nx = self.shape
        y0, x0 = np.floor(corners.min(axis=0)).astype(int)
        y1, x1 = np.ceil(corners.max(axis=0)).astype(int)
        z0 = int(np.clip(self.z_center - self.z_planes // 2, 0, nz - self.z_planes))
        return (z0, z0 + self.z_planes, max(0, y0), min(ny, y1), max(0, x0), min(nx, x1))

    def region(self) -> Tuple[slice, slice, slice]:
        """The crop as slices (see :meth:`bounds`)."""
        z0, z1, y0, y1, x0, x1 = self.bounds()
        return slice(z0, z1), slice(y0, y1), slice(x0, x1)

    @property
    def z_middle(self) -> int:
        """Plane at the middle of the crop."""
        z0, z1 = self.bounds()[:2]
        return (z0 + z1) // 2

    def on_change(self, callback: Callable[[], None]) -> None:
        """Call *callback* after the rectangle was placed."""
        self._listeners.append(callback)

    # -- events ----------------------------------------------------------
    def _data_changed(self, event) -> None:
        if self._busy or str(getattr(event, 'action', '')) not in ('added', 'changed'):
            return
        if not len(self.layer.data):
            return
        self._busy = True
        try:
            if len(self.layer.data) > 1:                     # a new one replaces the old
                corners = np.asarray(self.layer.data[-1])
                (y0, x0), (y1, x1) = corners.min(axis=0), corners.max(axis=0)
                self.layer.data = [self._rectangle(y0, y1, x0, x1)]
                self.layer.shape_type = ['rectangle']
            self.z_center = self._plane_in_view()
            self._update()
        finally:
            self._busy = False
        for listener in self._listeners:
            listener()

    def _update(self) -> None:
        try:
            z0, z1, y0, y1, x0, x1 = self.bounds()
        except ValueError:
            return
        self.label = f'crop Z {z0}-{z1}  ({z1 - z0} x {y1 - y0} x {x1 - x0})'
        self.layer.features = {'label': [self.label] * len(self.layer.data)}
        self.layer.refresh_text()
        self._inside = None
        self._plane_changed()

    def _plane_changed(self, _event=None) -> None:
        if not len(self.layer.data):
            return
        z0, z1 = self.bounds()[:2]
        inside = z0 <= self._plane_in_view() < z1
        if inside != self._inside:
            self._inside = inside
            color = self.COLORS[0] if inside else self.COLORS[1]
            self.layer.edge_color = color
            self.layer.text.color = color
