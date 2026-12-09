"""
src/label_refinement.py
Refine nuclear labels from Cellpose: connect split labels, fill labels out to
the stained nucleus.

Two defects of 3D Cellpose labels are repaired:

* **Split labels** -- one id, several separate pieces.  Imaris (and most
  object-based tools) turn every piece into its own object.
  :func:`connect_components` joins each piece to the main body along the
  shortest path (in um) that avoids other labels, thickened to a tube.  A
  piece no such path reaches (enclosed by other labels) is removed, so every
  label ends as one object and refining never changes the object count.
* **Under-filled labels** -- the label sits on the nucleus but covers only part
  of it.  :func:`fill_labels` grows every label, step by step, into adjacent
  voxels that look like nucleus -- by Cellpose cell probability, by the nuclear
  stain, or by both -- up to a maximum distance, never into other labels.
  Holes inside a label are filled afterwards.

:func:`refine_labels` runs both, connect first, so the fill also grows out
from the bridges.  Connectivity is face (6-)connectivity throughout: the
strictest definition, so a label that is one piece here is one object
whichever connectivity an importer uses.

Speed: the fill runs on the GPU (CuPy) when one is usable, otherwise on CPU
threads.  Bridges and holes are per-label work in library calls that hold the
GIL, so large volumes spread them over worker processes instead -- by default
only in Jupyter/IPython (see ``processes`` in :func:`refine_labels`).

Used by ``notebooks/morphisto/E_nuclear_segmentation.ipynb`` (via
:mod:`label_refinement_panel`).
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi
from skimage.graph import MCP_Geometric

log = logging.getLogger(__name__)

SIGNALS = ('cellprob', 'intensity', 'both')

# Margin around a split label in which a bridge may detour around other
# nuclei (about one nucleus radius)
ROUTE_MARGIN_UM = 5.0

# Worker processes pay off from about this many labels (start-up ~2 s)
PARALLEL_MIN_LABELS = 3000

# Voxels per GPU slab (~16 bytes of GPU memory each)
GPU_SLAB_VOXELS = 250_000_000

# 4-connectivity within each XY plane, none across planes (slice-wise holes)
_XY_PLANES = np.zeros((3, 3, 3), bool)
_XY_PLANES[1] = ndi.generate_binary_structure(2, 1)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ellipsoid(radius_um: float, spacing: Sequence[float]) -> np.ndarray:
    """Boolean ball of *radius_um* in physical units, sampled on *spacing*."""
    semi = [radius_um / s for s in spacing]
    grids = np.ogrid[tuple(slice(-int(r), int(r) + 1) for r in semi)]
    dist = sum((g / r) ** 2 for g, r in zip(grids, semi) if r > 0)
    return np.asarray(dist <= 1.0, bool).reshape([2 * int(r) + 1 for r in semi])


def _padded(sl: Tuple[slice, ...], pad: Sequence[int],
            shape: Sequence[int]) -> Tuple[slice, ...]:
    return tuple(slice(max(0, s.start - p), min(n, s.stop + p))
                 for s, p, n in zip(sl, pad, shape))


def _relative(sl: Tuple[slice, ...], region: Tuple[slice, ...]) -> Tuple[slice, ...]:
    """*sl* expressed in the coordinates of *region*."""
    return tuple(slice(s.start - r.start, s.stop - r.start) for s, r in zip(sl, region))


def _label_slices(labels: np.ndarray):
    """``(label_id, bounding-box slices)`` for every label present."""
    for i, sl in enumerate(ndi.find_objects(labels)):
        if sl is not None:
            yield i + 1, sl


def find_split_labels(labels: np.ndarray) -> List[int]:
    """Ids of labels made of more than one face-connected piece."""
    return [lid for lid, sl in _label_slices(labels)
            if ndi.label(labels[sl] == lid)[1] > 1]


def _gpu():
    """``(cupy, cupyx.scipy.ndimage)`` when CuPy can run kernels, else Nones."""
    try:
        import cuda_env
    except ImportError:
        return None, None
    cp = cuda_env.import_cupy()
    if cp is None:
        return None, None
    from cupyx.scipy import ndimage as cndi
    return cp, cndi


def gpu_available() -> bool:
    """True when :func:`fill_labels` can run on the GPU."""
    return _gpu()[0] is not None


def _process_pool(processes: int) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(processes, mp_context=multiprocessing.get_context('spawn'))


def _spawn_is_safe() -> bool:
    """True in Jupyter/IPython, where workers do not re-run a main script.

    Spawned workers import the main *file*; a script without an
    ``if __name__ == '__main__':`` guard would run again in every worker.
    """
    import sys
    return getattr(sys.modules.get('__main__'), '__file__', None) is None


# ---------------------------------------------------------------------------
# Connect split labels
# ---------------------------------------------------------------------------

@dataclass
class ConnectResult:
    """Outcome of :func:`connect_components`.

    Attributes
    ----------
    split : list of int
        Labels that were in several pieces.
    unconnected : list of int
        Labels with a piece no path could reach (enclosed by other labels);
        those pieces were removed, the largest piece kept.
    bridges : list of (int, tuple)
        ``(label, (z, y, x))`` -- the midpoint of every bridge.
    voxels : int
        Voxels added by the bridges.
    removed : int
        Voxels of the removed pieces.
    """

    split: List[int] = field(default_factory=list)
    unconnected: List[int] = field(default_factory=list)
    bridges: List[Tuple[int, Tuple[int, int, int]]] = field(default_factory=list)
    voxels: int = 0
    removed: int = 0


def _shortest_path(crop: np.ndarray, lid: int, piece: np.ndarray,
                   joined: np.ndarray, spacing) -> Optional[np.ndarray]:
    """Face-connected path from *piece* to *joined* avoiding other labels.

    Free voxels cost their length in um, the label's own voxels next to
    nothing, other labels are impassable.  Returns ``(n, 3)`` indices or None.
    """
    costs = np.where(crop == 0, 1.0, -1.0)
    costs[crop == lid] = 1e-3
    mcp = MCP_Geometric(costs, fully_connected=False, sampling=tuple(spacing))
    ends = np.argwhere(joined & ~ndi.binary_erosion(joined))
    cumulative, _ = mcp.find_costs(np.argwhere(piece), ends, find_all_ends=False)
    end_costs = cumulative[tuple(ends.T)]
    best = int(np.argmin(end_costs))
    if not np.isfinite(end_costs[best]):
        return None
    return np.asarray(mcp.traceback(tuple(ends[best])))


def _join_pieces(labels: np.ndarray, lid: int, region: Tuple[slice, ...],
                 tube: np.ndarray, spacing, result: ConnectResult) -> bool:
    """Bridge the pieces of *lid* within *region*; True when all are joined."""
    crop = labels[region]                           # view: edits go to labels
    pieces, n = ndi.label(crop == lid)
    order = np.argsort(np.bincount(pieces.ravel())[1:])[::-1] + 1
    joined = pieces == order[0]
    complete = True
    for k in order[1:]:
        piece = pieces == k
        if (ndi.binary_dilation(piece) & joined).any():      # touched by a bridge
            joined |= piece
            continue
        path = _shortest_path(crop, lid, piece, joined, spacing)
        if path is None:
            complete = False
            continue
        line = np.zeros(crop.shape, bool)
        line[tuple(path.T)] = True
        new = ndi.binary_dilation(line, structure=tube) & (crop == 0)
        # only the tube that hangs together with the path: none beyond a thin
        # wall of another label
        reach = ndi.label(new | line)[0]
        new &= reach == reach[tuple(path[0])]
        crop[new] = lid
        result.voxels += int(new.sum())
        joined |= piece | new
        # pieces the bridge passed through are joined as well
        joined |= np.isin(pieces, np.unique(pieces[joined & (pieces > 0)]))
        mid = path[len(path) // 2]
        result.bridges.append((lid, tuple(int(m + r.start) for m, r in zip(mid, region))))
    return complete


def _connect_one(labels, lid, sl, tube, spacing, margins, result) -> bool:
    """Join one label's pieces in place: close by first, detour only if blocked."""
    return any(_join_pieces(labels, lid, _padded(sl, m, labels.shape), tube, spacing,
                            result) for m in margins)


def _keep_largest_piece(crop: np.ndarray, lid: int) -> int:
    """Clear every face-connected piece of *lid* in *crop* but the largest;
    returns the voxels cleared."""
    pieces, n = ndi.label(crop == lid)
    if n < 2:
        return 0
    sizes = np.bincount(pieces.ravel())
    sizes[0] = 0
    stray = (pieces > 0) & (pieces != np.argmax(sizes))
    crop[stray] = 0
    return int(stray.sum())


def _pieces_job(job):
    """Worker: number of face-connected pieces of one label."""
    lid, crop = job
    return lid, ndi.label(crop == lid)[1]


def _bridge_job(job):
    """Worker: bridge one label in its own copy of the surroundings.

    Returns the voxels it set (flat indices into the crop) and the bridges
    (crop coordinates).
    """
    lid, crop, sl, tube, spacing, margins = job
    before = crop == lid
    part = ConnectResult()
    _connect_one(crop, lid, sl, tube, spacing, margins, part)
    return lid, np.flatnonzero((crop == lid) & ~before), part.bridges


def connect_components(labels: np.ndarray, spacing: Sequence[float],
                       bridge_radius_um: float = 0.3,
                       pool: Optional[ProcessPoolExecutor] = None) -> ConnectResult:
    """Join the pieces of every split label, in place; every label ends as one
    piece, so the label count is also the object count.

    Pieces are joined largest first; each one is linked to the part already
    joined by the shortest path (in um) through free voxels, thickened to a
    tube of *bridge_radius_um*.  Other labels are never crossed or changed.
    A piece no path reaches (enclosed by other labels -- in practice a few
    stray voxels) is removed; the largest piece of the label stays.

    Parameters
    ----------
    labels : np.ndarray
        ``(Z, Y, X)`` label volume, modified in place.
    spacing : sequence of float
        Voxel size ``(z, y, x)`` in um.
    bridge_radius_um : float
        Radius of the bridge tube; 0 gives a one-voxel path.
    pool : ProcessPoolExecutor, optional
        Bridge the labels in worker processes.  Each worker bridges a copy of
        its label's surroundings; a bridge that collides with another label's
        bridge is redone here, in place.

    Returns
    -------
    ConnectResult
    """
    result = ConnectResult()
    tube = _ellipsoid(bridge_radius_um, spacing)
    near = [r + 2 for r in np.array(tube.shape) // 2]
    far = [max(n, int(np.ceil(ROUTE_MARGIN_UM / s)) + 1) for n, s in zip(near, spacing)]
    objects = ndi.find_objects(labels)
    present = [(lid, labels[sl]) for lid, sl in enumerate(objects, 1) if sl is not None]
    counted = (pool.map(_pieces_job, present, chunksize=256) if pool is not None
               else map(_pieces_job, present))
    result.split = [lid for lid, n in counted if n > 1]
    # every voxel of a split label, bridges included, lies in its region
    regions = {lid: _padded(objects[lid - 1], far, labels.shape) for lid in result.split}
    if pool is None:
        for lid in result.split:
            _connect_one(labels, lid, objects[lid - 1], tube, spacing, (near, far), result)
    else:
        jobs = [(lid, labels[r].copy(), _relative(objects[lid - 1], r), tube, spacing,
                 (near, far)) for lid, r in regions.items()]
        redo = []
        for lid, added, bridges in pool.map(_bridge_job, jobs, chunksize=16):
            region = regions[lid]
            view = labels[region]
            idx = np.unravel_index(added, view.shape)
            if not (view[idx] == 0).all():      # another label's bridge took a voxel
                redo.append(lid)
                continue
            view[idx] = lid
            result.voxels += added.size
            result.bridges += [(lid, tuple(int(m + r.start) for m, r in zip(mid, region)))
                               for _, mid in bridges]
        for lid in redo:
            _join_pieces(labels, lid, regions[lid], tube, spacing, result)
    for lid in result.split:
        removed = _keep_largest_piece(labels[regions[lid]], lid)
        if removed:
            result.unconnected.append(lid)
            result.removed += removed
    return result


# ---------------------------------------------------------------------------
# Fill labels
# ---------------------------------------------------------------------------

def _schedule(spacing: Sequence[float], max_grow_um: float) -> List[Tuple[bool, bool]]:
    """Per growth step: ``(grow in Z, use in-plane diagonals)``.

    One step is one XY voxel.  Z gets every whole plane within *max_grow_um*,
    counted on its own (so rounding the XY steps never loses a Z plane) and
    spread evenly over the steps.  Steps alternate 4- and 8-neighbourhoods in
    XY, which approximates a circle (an octagon) instead of a diamond.
    """
    n_xy = int(round(max_grow_um / min(spacing[1], spacing[2])))
    n_z = int(max_grow_um / spacing[0] + 1e-6)
    n = max(1, n_xy, n_z)
    return [(i * n_z // n > (i - 1) * n_z // n, i % 2 == 0) for i in range(1, n + 1)]


def _shifted(arr, dz: int, dy: int, dx: int):
    """Views ``(dst, src)`` so that ``dst[p] = arr[p - d]`` for offset d."""
    dst, src = [], []
    for d, n in zip((dz, dy, dx), arr.shape):
        dst.append(slice(max(d, 0), n + min(d, 0)))
        src.append(slice(max(-d, 0), n - max(d, 0)))
    return tuple(dst), tuple(src)


def _grow(lab, allowed, schedule, image, threshold, xp=np) -> None:
    """Grow *lab* in place through *allowed* voxels following *schedule*.

    A free voxel takes the (largest) label among its neighbours; with an
    *image*, only if it is at least ``threshold[label]`` bright.  *xp* is
    numpy or cupy -- the arrays live there.
    """
    xy4 = [(0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    xy8 = xy4 + [(0, 1, 1), (0, 1, -1), (0, -1, 1), (0, -1, -1)]
    zz = [(1, 0, 0), (-1, 0, 0)]
    steps = [(xy8 if diagonal else xy4) + (zz if grow_z else [])
             for grow_z, diagonal in schedule]
    flat = lab.ravel()
    tried = set()                       # offsets tried since the last change
    for i, offsets in enumerate(steps):
        proposal = xp.zeros_like(lab)
        for d in offsets:
            dst, src = _shifted(lab, *d)
            xp.maximum(proposal[dst], lab[src], out=proposal[dst])
        idx = xp.flatnonzero((proposal > 0) & (lab == 0) & allowed)
        values = proposal.ravel()[idx]
        if image is not None:
            keep = image.ravel()[idx] >= threshold[values]
            idx, values = idx[keep], values[keep]
        if idx.size:
            flat[idx] = values
            tried.clear()
            continue
        # nothing grew: later steps only help with offsets not tried yet
        tried.update(offsets)
        if all(set(s) <= tried for s in steps[i + 1:]):
            break


def _label_sizes(labels: np.ndarray, xp=np, minlength: int = 0) -> np.ndarray:
    """Voxels per label id (numpy array), counted in slabs on *xp*'s device."""
    n = max(int(labels.max()) + 1, minlength)
    counts = xp.zeros(n, xp.int64)
    plane = labels.shape[1] * labels.shape[2]
    step = 64 if xp is np else max(1, GPU_SLAB_VOXELS // plane)
    for z0 in range(0, labels.shape[0], step):
        counts += xp.bincount(xp.asarray(labels[z0:z0 + step]).ravel(), minlength=n)
    return counts if xp is np else counts.get()


def _stain_thresholds(labels: np.ndarray, image: np.ndarray, stain_level: float,
                      xp=np) -> Tuple[np.ndarray, float]:
    """Per-label stain threshold ``bg + level * (mean - bg)`` and bg.

    The background is the median of the unlabelled voxels (a sample).  Sums
    are accumulated in slabs (on the GPU with ``xp=cupy``).
    """
    n = int(labels.max()) + 1
    counts, sums = xp.zeros(n), xp.zeros(n)
    plane = labels.shape[1] * labels.shape[2]
    step = 64 if xp is np else max(1, GPU_SLAB_VOXELS // plane)
    for z0 in range(0, labels.shape[0], step):
        lab = xp.asarray(labels[z0:z0 + step]).ravel()
        counts += xp.bincount(lab, minlength=n)
        sums += xp.bincount(lab, weights=xp.asarray(image[z0:z0 + step]).ravel()
                            .astype(xp.float32), minlength=n)
    means = sums / xp.maximum(counts, 1)
    means = means if xp is np else means.get()
    picks = np.random.default_rng(0).integers(0, labels.size, min(labels.size, 4_000_000))
    sample = image.ravel()[picks][labels.ravel()[picks] == 0]
    bg = float(np.median(sample)) if sample.size else 0.0
    threshold = bg + stain_level * (means - bg)
    return np.maximum(threshold, bg).astype(np.float32), bg


def fill_labels(labels: np.ndarray, spacing: Sequence[float], signal: str,
                max_grow_um: float = 1.5, cellprob: Optional[np.ndarray] = None,
                cellprob_threshold: float = -1.0, image: Optional[np.ndarray] = None,
                stain_level: float = 0.5, smooth: float = 1.0, slab: int = 32,
                n_workers: int = 16, gpu: Optional[bool] = None) -> np.ndarray:
    """Grow every label into the adjacent nucleus; returns a new volume.

    Parameters
    ----------
    labels : np.ndarray
        ``(Z, Y, X)`` label volume (not modified).
    spacing : sequence of float
        Voxel size ``(z, y, x)`` in um.
    signal : {'cellprob', 'intensity', 'both'}
        What counts as nucleus: ``cellprob > cellprob_threshold``; a stain at
        least ``stain_level`` of the way from the background to the label's
        own mean stain; or both at once.
    max_grow_um : float
        Largest growth along the axes (diagonally a little less in Z).
    cellprob : np.ndarray, optional
        Cellpose cell probability, shaped like *labels*.
    cellprob_threshold : float
        Cell probability above which a voxel is nucleus.
    image : np.ndarray, optional
        Nuclear stain, shaped like *labels*.
    stain_level : float
        0 = background level, 1 = the label's mean stain.
    smooth : float
        Gaussian sigma (in XY voxels, scaled for Z) applied to the stain
        before the comparison; 0 disables it.
    slab, n_workers : int
        CPU only: Z planes per work unit and threads.
    gpu : bool or None
        None: GPU when usable; True: require it; False: CPU.  The result does
        not depend on slab, threads or device (up to float rounding of the
        smoothed stain).

    Returns
    -------
    np.ndarray
        Grown labels, same dtype.
    """
    if signal not in SIGNALS:
        raise ValueError(f"signal must be one of {SIGNALS}, got {signal!r}")
    use_cp, use_stain = signal in ('cellprob', 'both'), signal in ('intensity', 'both')
    if use_cp and (cellprob is None or cellprob.shape != labels.shape):
        raise ValueError(f"signal '{signal}' needs a cell probability shaped like the labels")
    if use_stain and (image is None or image.shape != labels.shape):
        raise ValueError(f"signal '{signal}' needs a nuclear stain shaped like the labels")
    cp, cndi = _gpu() if gpu is not False else (None, None)
    if gpu and cp is None:
        raise RuntimeError('GPU requested, but CuPy cannot run kernels here')
    xp, filters = (cp, cndi) if cp is not None else (np, ndi)

    schedule = _schedule(spacing, max_grow_um)
    threshold = bg = None
    if use_stain:
        threshold, bg = _stain_thresholds(labels, image, stain_level, xp)
        threshold = xp.asarray(threshold)
    sigma = [smooth * min(spacing[1], spacing[2]) / s for s in spacing]
    halo = sum(z for z, _ in schedule) + 1 + (int(np.ceil(4 * sigma[0])) if use_stain else 0)
    out = np.empty_like(labels)
    nz = labels.shape[0]

    def run(z0: int, z1: int) -> None:
        h0, h1 = max(0, z0 - halo), min(nz, z1 + halo)
        lab = xp.array(labels[h0:h1])
        allowed = xp.ones(lab.shape, bool)
        if use_cp:
            allowed &= xp.asarray(cellprob[h0:h1]) > cellprob_threshold
        stain = None
        if use_stain:
            stain = xp.asarray(image[h0:h1]).astype(xp.float32)
            if smooth > 0:
                stain = filters.gaussian_filter(stain, sigma)
            allowed &= stain > bg
        _grow(lab, allowed, schedule, stain, threshold, xp)
        core = lab[z0 - h0:z1 - h0]
        out[z0:z1] = core if xp is np else core.get()

    if xp is np:
        bounds = [(z, min(z + slab, nz)) for z in range(0, nz, slab)]
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            list(pool.map(lambda b: run(*b), bounds))
    else:
        planes = max(1, GPU_SLAB_VOXELS // (labels.shape[1] * labels.shape[2]))
        for z in range(0, nz, planes):
            run(z, min(z + planes, nz))
        cp.get_default_memory_pool().free_all_blocks()
    return out


# ---------------------------------------------------------------------------
# Tidy: cut-off growth, holes
# ---------------------------------------------------------------------------

def _tidy_job(job):
    """Worker: changes for one label -- voxels to clear, holes to fill.

    One object per label: only the piece holding most of the label's voxels
    from before is kept, so grown pieces cut off from the label (touching it
    only along an edge or corner) are cleared.  Holes are unlabelled voxels
    enclosed by the label within an XY plane; pockets that hold another label
    are left alone.  Returns flat indices into the crop.
    """
    lid, crop, before = job
    crop = crop.copy()
    own = crop == lid
    pieces, n = ndi.label(own)
    cut = np.zeros_like(own)
    if n > 1:
        main = np.argmax(np.bincount(pieces[own & before], minlength=n + 1)[1:]) + 1
        cut = own & (pieces != main)
        crop[cut] = 0
        own &= ~cut
    outside, _ = ndi.label(~own, structure=_XY_PLANES)
    rim = np.concatenate([outside[:, 0].ravel(), outside[:, -1].ravel(),
                          outside[:, :, 0].ravel(), outside[:, :, -1].ravel()])
    other = outside[(crop != 0) & ~own]
    enclosed = (outside > 0) & ~np.isin(outside, np.concatenate([rim, other]))
    return lid, np.flatnonzero(cut), np.flatnonzero(enclosed & (crop == 0))


def _tidy(labels: np.ndarray, reference: np.ndarray,
          pool: Optional[ProcessPoolExecutor] = None) -> Tuple[int, int]:
    """Reduce every label to one piece and fill its holes, in place.

    All changes are computed from the same state and applied afterwards, so
    the result does not depend on label order or on *pool*.

    Returns
    -------
    (holes, dropped) : voxel counts
    """
    objects = ndi.find_objects(labels)
    jobs = [(lid, labels[sl], reference[sl] == lid)
            for lid, sl in enumerate(objects, 1) if sl is not None]
    changes = list(pool.map(_tidy_job, jobs, chunksize=64) if pool is not None
                   else map(_tidy_job, jobs))
    holes = dropped = 0
    for lid, cut, hole in changes:
        view = labels[objects[lid - 1]]
        if cut.size:
            view[np.unravel_index(cut, view.shape)] = 0
            dropped += cut.size
        if hole.size:
            idx = np.unravel_index(hole, view.shape)
            free = view[idx] == 0
            view[tuple(i[free] for i in idx)] = lid
            holes += int(free.sum())
    return holes, dropped


# ---------------------------------------------------------------------------
# Both steps
# ---------------------------------------------------------------------------

@dataclass
class RefineReport:
    """What :func:`refine_labels` changed, and how long it took."""

    n_labels: int
    split: List[int]
    unconnected: List[int]
    bridges: List[Tuple[int, Tuple[int, int, int]]]
    voxels_bridged: int
    voxels_removed: int          # unreachable pieces of the unconnected labels
    voxels_grown: int
    voxels_holes: int
    n_grown: int
    median_gain: float           # median relative volume gain of grown labels
    engine: str = ''
    timings: Dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [f'{self.n_labels} labels',
                 f'  split into pieces: {len(self.split)} -- '
                 f'{len(self.bridges)} bridges, {self.voxels_bridged:,} voxels']
        if self.unconnected:
            shown = ', '.join(map(str, self.unconnected[:20]))
            more = ' ...' if len(self.unconnected) > 20 else ''
            lines.append(f'  pieces enclosed by other labels, removed: '
                         f'{len(self.unconnected)} labels, {self.voxels_removed:,} '
                         f'voxels -- {shown}{more}')
        lines.append(f'  grown: {self.n_grown} labels, {self.voxels_grown:,} voxels '
                     f'(median +{100 * self.median_gain:.0f}% volume)')
        lines.append(f'  holes filled: {self.voxels_holes:,} voxels')
        if self.timings:
            steps = ', '.join(f'{k} {v:.1f} s' for k, v in self.timings.items())
            lines.append(f'  time: {steps} ({self.engine})')
        return '\n'.join(lines)


def refine_labels(labels: np.ndarray, spacing: Sequence[float], signal: str,
                  max_grow_um: float = 1.5, bridge_radius_um: float = 0.3,
                  processes: Optional[int] = None, gpu: Optional[bool] = None,
                  **fill_kwargs) -> Tuple[np.ndarray, RefineReport]:
    """Connect split labels, then fill every label out to its nucleus.

    Parameters
    ----------
    labels : np.ndarray
        ``(Z, Y, X)`` label volume (not modified).
    spacing : sequence of float
        Voxel size ``(z, y, x)`` in um.
    signal : {'cellprob', 'intensity', 'both'}
        See :func:`fill_labels`.
    max_grow_um, bridge_radius_um : float
        See :func:`fill_labels` and :func:`connect_components`.
    processes : int, optional
        Worker processes for bridges and holes.  None: up to 32 from
        :data:`PARALLEL_MIN_LABELS` labels on when running in Jupyter/IPython,
        else 1 (in-process).  Scripts may pass a number, but must then call
        this under ``if __name__ == '__main__':`` (Windows spawns workers by
        re-importing the main file).
    gpu : bool, optional
        See :func:`fill_labels`.
    **fill_kwargs
        ``cellprob``, ``cellprob_threshold``, ``image``, ``stain_level``,
        ``smooth``, ``slab``, ``n_workers`` -- see :func:`fill_labels`.

    Returns
    -------
    refined : np.ndarray
    report : RefineReport
    """
    if processes is None:
        processes = (min(32, os.cpu_count() or 1)
                     if int(labels.max()) >= PARALLEL_MIN_LABELS and _spawn_is_safe()
                     else 1)
    use_gpu = gpu is not False and gpu_available()
    if gpu and not use_gpu:
        raise RuntimeError('GPU requested, but CuPy cannot run kernels here')
    timings = {}
    pool = _process_pool(processes) if processes > 1 else None
    try:
        start = time.time()
        bridged = labels.copy()
        connected = connect_components(bridged, spacing, bridge_radius_um, pool=pool)
        timings['connect'] = time.time() - start
        start = time.time()
        refined = fill_labels(bridged, spacing, signal, max_grow_um, gpu=use_gpu,
                              **fill_kwargs)
        timings['fill'] = time.time() - start
        start = time.time()
        holes, _ = _tidy(refined, bridged, pool=pool)
        timings['holes'] = time.time() - start
    finally:
        if pool is not None:
            pool.shutdown()

    xp = _gpu()[0] if use_gpu else np
    before = _label_sizes(bridged, xp)
    after = _label_sizes(refined, xp, before.size)
    gained = after[1:] - before[1:]
    grown = gained > 0
    engine = (('fill on GPU' if use_gpu else 'fill on CPU') + ', '
              + (f'{processes} processes' if pool is not None else '1 process'))
    report = RefineReport(
        n_labels=int((before[1:] > 0).sum()),
        split=connected.split, unconnected=connected.unconnected,
        bridges=connected.bridges, voxels_bridged=connected.voxels,
        voxels_removed=connected.removed, voxels_grown=int(gained[grown].sum()) - holes, voxels_holes=holes,
        n_grown=int(grown.sum()),
        median_gain=float(np.median(gained[grown] / before[1:][grown])) if grown.any() else 0.0,
        engine=engine, timings=timings)
    log.info('Refined %d labels (%s)', report.n_labels, engine)
    return refined, report
