"""
src/label_suspects.py
Rank E's nucleus labels by how likely a correction will touch them.

A ranker learns, from recorded corrections (split / merge / deleted /
reshaped), which labels of a fresh segmentation are suspect.  This module
holds its pieces:

* **Features** -- :func:`features` measures every label: shape in um,
  neighbourhood, the nuclear stain scaled by the sample's tissue range, and
  agreement with Cellpose's own maps (:func:`flow_error_map`).  Per-label work
  runs on the label's bounding box, in worker processes when that is safe.
* **Cache** -- :func:`cached` keeps a feature table as parquet, keyed by the
  inputs that produced it.
* **Targets** -- :func:`targets` (a sample's ledger, root labels) and
  :func:`crop_targets` (repaired crops) give one 0 / 1 column per kind.
* **Models** -- :func:`train` fits one gradient-boosting classifier per kind
  with enough positives; :class:`SuspectModel` scores labels.
* **Evaluation** -- :func:`evaluate` leaves one group out (a sample, or a
  :func:`spatial_blocks` block of one sample) and pools all held-out
  predictions; :func:`passes_gate` decides on the pooled ranking whether the
  ranker is good enough to steer repairs.
* **Persistence** -- :func:`save_model` / :func:`load_model`: the models plus
  a JSON record of what they were trained on and how they did.
* **Scoring** -- :func:`score` ranks a sample's labels;
  :func:`write_suspects` / :func:`read_suspects` keep the list beside the
  ledger; :func:`ranked_with_random` mixes in a random label at every 10th
  place, so the labels looked at are never only the ranker's choice.
* **Inputs** -- :func:`load_sample_inputs` reads a chain's nuclei image, its
  tissue range and E's Cellpose maps; :func:`sample_features` (cached) and
  :func:`crop_features` give the feature tables of sample root labels and of
  repaired crops.

Used by ``notebooks/X_label_feedback.ipynb``.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import (TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Optional,
                    Sequence, Tuple, Union)

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, QhullError, cKDTree
from skimage.feature import peak_local_max
from skimage.morphology import h_maxima

from label_refinement import _padded, _process_pool, _spawn_is_safe

if TYPE_CHECKING:                     # workers import this module: keep it lean
    from crop_ledger import CropPair
    from label_ledger import Ledger
    from label_lineage import Chain

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature definitions
# ---------------------------------------------------------------------------

SHAPE_FEATURES = (
    "volume_um3", "z_extent_um", "xy_major_um", "xy_minor_um", "elongation",
    "solidity", "n_pieces", "dt_peaks", "max_inscribed_um",
)
NEIGHBOUR_FEATURES = ("nn_dist_um", "contact_share", "n_touching", "n_within_10um")
INTENSITY_FEATURES = (
    "int_mean", "int_p10", "int_p90", "int_cv", "shell_contrast", "int_peaks",
)
CELLPOSE_FEATURES = ("cellprob_mean", "cellprob_neg_share", "flow_error")
FEATURES = SHAPE_FEATURES + NEIGHBOUR_FEATURES + INTENSITY_FEATURES + CELLPOSE_FEATURES
CENTROIDS = ("centroid_z", "centroid_y", "centroid_x")

SHELL_UM = 1.0              # shell outside the label for shell_contrast
DT_PEAK_H_UM = 0.5          # h of the distance-transform h-maxima
PEAK_SEPARATION_UM = 2.0    # maxima closer than this count as one
BLUR_SIGMA_UM = 0.5         # in-plane blur before counting intensity peaks
NEAR_UM = 10.0              # radius of n_within_10um
# dP / FLOW_SCALE ~ unit flows.  Cellpose's 2D networks predict 5 x unit
# flows; 3D dP (``core.run_3D``) sums two orthogonal 2D predictions per
# component, so ~10 x unit (NA13: median |dP| 9.99 inside labels)
FLOW_SCALE = 10.0

# Windows caps a process pool at 61 workers
_MAX_WORKERS = 61 if os.name == "nt" else 1024
_CUBE_CORNERS = np.array(
    [(z, y, x) for z in (0, 1) for y in (0, 1) for x in (0, 1)], np.int64)
_FULL = np.ones((3, 3, 3), bool)
# relative tolerance for spacing round-off: spacing is (extent / size), so
# 2.0000001 um must count as 2 um in footprint radii and linkage distances
_ROUND_OFF = 1e-6
_fallback_logged = False


# ---------------------------------------------------------------------------
# Per-label measures (run in worker processes)
# ---------------------------------------------------------------------------

def _semi_axes(radius_um: float, spacing: Sequence[float]) -> List[int]:
    """Whole voxels within *radius_um* along each axis, tolerant to round-off."""
    return [int(np.floor(radius_um / s + _ROUND_OFF)) for s in spacing]


def _ellipsoid_um(radius_um: float, spacing: Sequence[float]) -> np.ndarray:
    """Boolean ball of *radius_um* in um on *spacing* (any number of axes),
    voxels on its surface included."""
    grids = np.ogrid[tuple(slice(-n, n + 1) for n in _semi_axes(radius_um, spacing))]
    dist = sum((g * s / radius_um) ** 2 for g, s in zip(grids, spacing))
    return dist <= 1 + _ROUND_OFF


def _peak_planes(spacing_z: float) -> int:
    """Planes up and down that an intensity peak must dominate."""
    return max(1, int(np.floor(PEAK_SEPARATION_UM / spacing_z + _ROUND_OFF)))


def _peak_footprint(spacing: Sequence[float]) -> np.ndarray:
    """Cylinder: the 2 um disc in-plane, :func:`_peak_planes` up and down."""
    disc = _ellipsoid_um(PEAK_SEPARATION_UM, spacing[1:])
    return np.repeat(disc[None], 2 * _peak_planes(spacing[0]) + 1, axis=0)


def _n_groups(n: int, pairs) -> int:
    """Connected groups of *n* items joined by *pairs* (union-find)."""
    parent = list(range(n))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        parent[root(a)] = root(b)
    return len({root(i) for i in range(n)})


def _closer_than(points: np.ndarray, distance: float) -> set:
    """Index pairs of *points* closer than *distance* (round-off tolerant)."""
    return cKDTree(points).query_pairs(distance * (1 - _ROUND_OFF))


def _n_clusters(points_um: np.ndarray, distance: float) -> int:
    """Clusters of *points_um* joined by single linkage below *distance*."""
    if len(points_um) < 2:
        return len(points_um)
    return _n_groups(len(points_um), _closer_than(points_um, distance))


def _n_intensity_peaks(peaks: np.ndarray, spacing: np.ndarray) -> int:
    """Peaks (voxel indices) joined when closer than 2 um in XY and at most
    :func:`_peak_planes` planes apart."""
    if len(peaks) < 2:
        return len(peaks)
    planes = _peak_planes(spacing[0])
    pairs = _closer_than(peaks[:, 1:] * spacing[1:], PEAK_SEPARATION_UM)
    return _n_groups(len(peaks), [(a, b) for a, b in pairs
                                  if abs(peaks[a, 0] - peaks[b, 0]) <= planes])


def _shape(mask: np.ndarray, spacing: np.ndarray) -> Dict[str, float]:
    """Size, extents, in-plane axes, pieces, solidity and inscribed sphere."""
    zz, yy, xx = np.nonzero(mask)
    volume = zz.size * float(np.prod(spacing))
    yx = np.stack([yy * spacing[1], xx * spacing[2]])
    yx -= yx.mean(axis=1, keepdims=True)
    covariance = yx @ yx.T / zz.size
    minor, major = 4 * np.sqrt(np.clip(np.linalg.eigvalsh(covariance), 0, None))
    edt = ndi.distance_transform_edt(np.pad(mask, 1), sampling=spacing)
    peaks = h_maxima(edt, DT_PEAK_H_UM)
    maxima, n_max = ndi.label(peaks, structure=_FULL)
    centres = np.array(ndi.center_of_mass(peaks, maxima, range(1, n_max + 1)))
    return {
        "volume_um3": volume,
        "z_extent_um": (zz.max() - zz.min() + 1) * spacing[0],
        "xy_major_um": major,
        "xy_minor_um": minor,
        "elongation": 1 - minor / major if major > 0 else np.nan,
        "solidity": _solidity(mask, spacing, volume),
        "n_pieces": ndi.label(mask)[1],
        "dt_peaks": _n_clusters(centres.reshape(-1, 3) * spacing, PEAK_SEPARATION_UM),
        "max_inscribed_um": float(edt.max()),
    }


def _solidity(mask: np.ndarray, spacing: np.ndarray, volume: float) -> float:
    """Volume over the convex hull of the corners of the boundary voxels."""
    boundary = np.argwhere(mask & ~ndi.binary_erosion(mask))
    corners = (boundary[:, None, :] + _CUBE_CORNERS).reshape(-1, 3)
    dims = np.array(mask.shape) + 1
    corners = np.array(np.unravel_index(
        np.unique(np.ravel_multi_index(corners.T, dims)), dims)).T
    try:
        return volume / ConvexHull(corners * spacing).volume
    except (QhullError, ValueError):
        return np.nan


def _contact(crop: np.ndarray, label_id: int) -> Dict[str, float]:
    """Share of surface voxels face-touching another label, and how many."""
    padded = np.pad(crop, 1)
    inside = crop == label_id
    surface = np.zeros_like(inside)
    contact = np.zeros_like(inside)
    touching = set()
    for axis in range(3):
        for step in (-1, 1):
            shifted = [slice(1, -1)] * 3
            shifted[axis] = slice(1 + step, padded.shape[axis] - 1 + step)
            neighbour = padded[tuple(shifted)]
            outside = inside & (neighbour != label_id)
            other = outside & (neighbour != 0)
            surface |= outside
            contact |= other
            touching.update(np.unique(neighbour[other]).tolist())
    return {"contact_share": contact.sum() / surface.sum(),
            "n_touching": len(touching)}


def _intensity(mask: np.ndarray, crop: np.ndarray, image: np.ndarray,
               spacing: np.ndarray, lowhigh: Tuple[float, float]) -> Dict[str, float]:
    """Scaled stain inside, contrast to the shell, and in-plane peaks."""
    lo, hi = lowhigh
    scaled = (image.astype(np.float32) - np.float32(lo)) / np.float32(hi - lo)
    inside = scaled[mask].astype(np.float64)
    mean = inside.mean()
    p10, p90 = np.percentile(inside, (10, 90))
    shell = ndi.binary_dilation(mask, _ellipsoid_um(SHELL_UM, spacing)) & (crop == 0)
    shell_mean = scaled[shell].mean(dtype=np.float64) if shell.any() else np.nan
    blurred = ndi.gaussian_filter(
        scaled, sigma=(0, BLUR_SIGMA_UM / spacing[1], BLUR_SIGMA_UM / spacing[2]))
    peaks = peak_local_max(blurred, footprint=_peak_footprint(spacing),
                           labels=mask.astype(np.uint8), exclude_border=False)
    return {
        "int_mean": mean,
        "int_p10": p10,
        "int_p90": p90,
        "int_cv": inside.std() / mean if mean > 0 else np.nan,
        "shell_contrast": mean - shell_mean,
        "int_peaks": _n_intensity_peaks(peaks, spacing),
    }


def _cellpose(mask: np.ndarray, cellprob: Optional[np.ndarray],
              flow_error: Optional[np.ndarray]) -> Dict[str, float]:
    out = dict.fromkeys(CELLPOSE_FEATURES, np.nan)
    if cellprob is not None:
        prob = cellprob[mask]
        out["cellprob_mean"] = prob.mean(dtype=np.float64)
        out["cellprob_neg_share"] = (prob < 0).mean()
    if flow_error is not None:
        out["flow_error"] = flow_error[mask].mean(dtype=np.float64)
    return out


def _label_job(job: tuple, spacing: Tuple[float, ...],
               lowhigh: Tuple[float, float]) -> Dict[str, float]:
    """Every per-label feature of one label, from its padded bounding box."""
    label_id, crop, image, cellprob, flow_error = job
    spacing = np.asarray(spacing, float)
    mask = crop == label_id
    return {**_shape(mask, spacing), **_contact(crop, label_id),
            **_intensity(mask, crop, image, spacing, lowhigh),
            **_cellpose(mask, cellprob, flow_error)}


# ---------------------------------------------------------------------------
# Whole-volume measures
# ---------------------------------------------------------------------------

def _centroids(labels: np.ndarray) -> np.ndarray:
    """``(max_id + 1, 3)`` voxel centroids, plane by plane (NaN when absent)."""
    n = int(labels.max()) + 1
    sums = np.zeros((3, n))
    counts = np.zeros(n)
    width = labels.shape[2]
    for z, plane in enumerate(labels):
        flat = np.flatnonzero(plane)
        ids = plane.ravel()[flat]
        per_id = np.bincount(ids, minlength=n)
        counts += per_id
        sums[0] += per_id * z
        sums[1] += np.bincount(ids, flat // width, n)
        sums[2] += np.bincount(ids, flat % width, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (sums / counts).T


def _neighbours(centres_um: np.ndarray, wanted: np.ndarray) -> Dict[str, np.ndarray]:
    """Nearest other centroid and centroids within :data:`NEAR_UM`."""
    tree = cKDTree(centres_um)
    points = centres_um[wanted]
    if len(centres_um) > 1:
        nn_dist = tree.query(points, k=2)[0][:, 1]
    else:
        nn_dist = np.full(len(points), np.nan)
    within = tree.query_ball_point(points, NEAR_UM, return_length=True) - 1
    return {"nn_dist_um": nn_dist, "n_within_10um": within}


def _sequential_ids(masks: np.ndarray) -> np.ndarray:
    """*masks* renumbered 1..n (Cellpose's flow code needs every id present)."""
    present = np.flatnonzero(np.bincount(masks.ravel()))
    present = present[present > 0]
    lut = np.zeros(int(present[-1]) + 1, np.int32)
    lut[present] = np.arange(1, present.size + 1)
    return lut[masks]


def flow_error_map(labels: np.ndarray, dP: np.ndarray, block: int = 512,
                   margin: int = 32) -> np.ndarray:
    """Per-voxel disagreement of Cellpose's predicted flows with the labels.

    Mirrors Cellpose's own 2D mask check (``dynamics.flow_error``), which
    recomputes flows from the masks and compares them with the network's: a
    label whose shape does not follow the predicted flows -- two nuclei
    merged, one cut in two -- disagrees.  Per voxel inside a label::

        error = sum_c (dP[c] / 10 - flows_from_masks[c]) ** 2

    ``flows_from_masks`` are the unit vectors of
    ``cellpose.dynamics.masks_to_flows_gpu_3d`` (heat diffusion from each
    label's centre, ``(dz, dy, dx)``, float64).  Cellpose's 2D check divides
    by 5 (2D networks predict 5 x unit flows); the 3D checkpoint's dP sums
    two orthogonal 2D view predictions per component (``core.run_3D``), so it
    is ~10 x unit and :data:`FLOW_SCALE` is 10.  The error therefore measures
    flow direction, not magnitude.  Flows are recomputed per XY block of
    *block* voxels with *margin* voxels of context on each side (cropped
    after), so labels crossing a block edge are seen whole up to the margin.
    Runs on CUDA when available, else on the CPU.

    Parameters
    ----------
    labels : np.ndarray
        ``(Z, Y, X)`` label volume.
    dP : np.ndarray
        ``(3, Z, Y, X)`` predicted flows (E's ``_flows_checkpoint.npz``).
    block, margin : int
        XY block size and context margin in voxels.

    Returns
    -------
    np.ndarray
        float32 ``(Z, Y, X)``; 0 outside labels.
    """
    import torch
    from cellpose import dynamics

    if dP.shape != (3,) + labels.shape:
        raise ValueError(f"dP shape {dP.shape} does not match labels {labels.shape}")
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    start = time.time()
    out = np.zeros(labels.shape, np.float32)
    height, width = labels.shape[1:]
    n_blocks = 0
    for y0 in range(0, height, block):
        for x0 in range(0, width, block):
            core = (slice(y0, min(y0 + block, height)),
                    slice(x0, min(x0 + block, width)))
            context = tuple(slice(max(0, s.start - margin), min(n, s.stop + margin))
                            for s, n in zip(core, (height, width)))
            inner = (slice(None), slice(None)) + tuple(
                slice(s.start - c.start, s.stop - c.start)
                for s, c in zip(core, context))
            core_labels = labels[(slice(None),) + core]
            if not core_labels.any():
                continue
            masks = _sequential_ids(labels[(slice(None),) + context])
            flows = dynamics.masks_to_flows_gpu_3d(masks, device=device, niter=None)
            error = ((dP[(slice(None), slice(None)) + core] / FLOW_SCALE
                      - flows[inner]) ** 2).sum(axis=0)
            out[(slice(None),) + core] = np.where(core_labels > 0, error, 0)
            n_blocks += 1
    if device.type == "cuda":
        torch.cuda.empty_cache()
    log.info("Flow error map: %d blocks in %.1f s (%s)", n_blocks,
             time.time() - start, device.type)
    return out


# ---------------------------------------------------------------------------
# Feature table
# ---------------------------------------------------------------------------

def _reach(spacing: Sequence[float]) -> List[int]:
    """Box padding in voxels: the 2 um peak reach (covers the 1 um shell and
    the 4-sigma blur) plus one voxel for face neighbours."""
    return [int(np.ceil(PEAK_SEPARATION_UM / s)) + 1 for s in spacing]


def features(labels: np.ndarray, image: np.ndarray, spacing: Sequence[float],
             lowhigh: Tuple[float, float], cellprob: Optional[np.ndarray] = None,
             dP: Optional[np.ndarray] = None, ids: Optional[Sequence[int]] = None,
             processes: int = 0) -> pd.DataFrame:
    """Per-label features for the suspect ranker.

    Lengths are in um from *spacing*; ``(z, y, x)`` voxel coordinates.

    Shape
        ``volume_um3`` voxels x voxel volume; ``z_extent_um`` planes of the
        bounding box x spacing_z; ``xy_major_um`` / ``xy_minor_um`` 4 x sqrt of
        the eigenvalues of the covariance of the voxels' (y, x) in um, all
        planes pooled (regionprops convention); ``elongation`` 1 - minor /
        major; ``solidity`` volume / volume of the 3D convex hull of the
        corners of the boundary voxels (so <= 1; NaN when the hull fails);
        ``n_pieces`` face-connected components; ``max_inscribed_um`` maximum
        of the label's Euclidean distance transform (the volume edge counts
        as outside); ``dt_peaks`` h-maxima of that transform (h 0.5 um), maxima
        closer than 2 um counted once (single linkage of their centroids) --
        0 for labels thinner than h.
    Neighbours
        ``nn_dist_um`` distance to the nearest other centroid (NaN for a
        single label); ``contact_share`` share of the surface voxels (a face
        neighbour outside the label) with an outside face neighbour in
        another label; ``n_touching`` distinct labels face-touching it;
        ``n_within_10um`` other centroids within 10 um.  Neighbours are
        always all labels, also when *ids* selects some.
    Intensity, scaled ``(v - lo) / (hi - lo)`` by *lowhigh*
        ``int_mean``, ``int_p10``, ``int_p90`` inside; ``int_cv`` std / mean
        inside (NaN when mean <= 0); ``shell_contrast`` mean inside - mean of
        the 1 um shell (ellipsoid dilation in um, voxels outside all labels;
        NaN without shell); ``int_peaks`` local maxima inside the label of
        the image blurred in Y and X by a Gaussian of sigma 0.5 um, each the
        maximum within a cylinder of 2 um radius in-plane and ``max(1,
        floor(2 um / spacing_z))`` planes up and down; maxima closer than
        2 um in XY and at most that many planes apart counted once (single
        linkage), so a tilted nucleus is not counted per plane.  Footprint
        radii count whole voxels as ``floor(r / s + 1e-6)``, so spacing
        round-off (2.0000001 um) does not change them.
    Cellpose (NaN without the maps)
        ``cellprob_mean`` mean cell probability inside;
        ``cellprob_neg_share`` share of voxels with cellprob < 0;
        ``flow_error`` mean of :func:`flow_error_map` inside.

    Parameters
    ----------
    labels : np.ndarray
        ``(Z, Y, X)`` non-negative integer labels.
    image : np.ndarray
        ``(Z, Y, X)`` nuclear stain.
    spacing : sequence of float
        Voxel size ``(z, y, x)`` in um.
    lowhigh : (float, float)
        Tissue range of the stain (``normalization.dataset_range``).
    cellprob : np.ndarray, optional
        ``(Z, Y, X)`` Cellpose cell probability (logits).
    dP : np.ndarray, optional
        ``(3, Z, Y, X)`` Cellpose flows.
    ids : sequence of int, optional
        Labels to measure; None measures all.  Ids not in *labels* are
        skipped.
    processes : int
        Worker processes for the per-label work.  Used only where spawning
        is safe (Jupyter/IPython, see ``label_refinement._spawn_is_safe``);
        elsewhere the work runs in this process.

    Returns
    -------
    pd.DataFrame
        Indexed by ``label_id`` (sorted), columns :data:`FEATURES` then
        ``centroid_z``, ``centroid_y``, ``centroid_x`` (voxel coordinates).
    """
    global _fallback_logged
    for name, array, shape in (("image", image, labels.shape),
                               ("cellprob", cellprob, labels.shape),
                               ("dP", dP, (3,) + labels.shape)):
        if array is not None and array.shape != shape:
            raise ValueError(f"{name} shape {array.shape} does not match {shape}")
    lo, hi = (float(v) for v in lowhigh)
    if not hi > lo:
        raise ValueError(f"lowhigh must rise, got {lowhigh}")
    spacing = tuple(float(s) for s in spacing)
    start = time.time()

    objects = ndi.find_objects(labels)
    present = np.array([i for i, sl in enumerate(objects, 1) if sl is not None],
                       np.int64)
    if ids is not None:
        wanted = np.intersect1d(present, np.asarray(ids, np.int64))
    else:
        wanted = present
    columns = list(FEATURES) + list(CENTROIDS)
    index = pd.Index(wanted, name="label_id")
    if not wanted.size:
        return pd.DataFrame(columns=columns, index=index, dtype=float)

    centroids = _centroids(labels)
    flow_error = flow_error_map(labels, dP) if dP is not None else None
    pad = _reach(spacing)
    regions = [_padded(objects[i - 1], pad, labels.shape) for i in wanted]
    jobs = [(int(i), labels[r], image[r],
             None if cellprob is None else cellprob[r],
             None if flow_error is None else flow_error[r])
            for i, r in zip(wanted, regions)]
    work = partial(_label_job, spacing=spacing, lowhigh=(lo, hi))

    use_pool = processes > 0 and _spawn_is_safe()
    if processes > 0 and not use_pool and not _fallback_logged:
        log.debug("Spawning workers is not safe here; features run in-process")
        _fallback_logged = True
    if use_pool:
        workers = min(processes, len(jobs), _MAX_WORKERS)
        pool = _process_pool(workers)
        try:
            rows = list(pool.map(work, jobs,
                                 chunksize=max(1, min(64, len(jobs) // (4 * workers)))))
        finally:
            pool.shutdown()
    else:
        rows = [work(job) for job in jobs]

    table = pd.DataFrame(rows, index=index)
    for name, values in _neighbours(centroids[present] * spacing,
                                    np.searchsorted(present, wanted)).items():
        table[name] = values
    table[list(CENTROIDS)] = centroids[wanted]
    log.info("Features of %d labels in %.1f s (%s)", len(wanted), time.time() - start,
             f"{workers} processes" if use_pool else "1 process")
    return table[columns]


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

_CACHE_KEY = b"label_suspects_key"


def cached(path: Path, key: str, compute: Callable[[], pd.DataFrame]) -> pd.DataFrame:
    """A feature table stored as parquet, recomputed when *key* changes.

    *key* (e.g. the label file plus a hash of the settings) is kept in the
    file's schema metadata.  A missing, unreadable or corrupt file, or one
    with another key, is recomputed with *compute* and rewritten; a failed
    write is logged and the computed table returned.

    Parameters
    ----------
    path : Path
        Parquet file.
    key : str
        Identifies the inputs of the table.
    compute : callable
        Returns the table when the cache does not hold it.

    Returns
    -------
    pd.DataFrame
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    if path.is_file():
        try:
            table = pq.read_table(path)
            if (table.schema.metadata or {}).get(_CACHE_KEY) == key.encode("utf-8"):
                return table.to_pandas()
        except Exception as exc:          # any damage: recompute, never raise
            log.warning("Unreadable feature cache %s (%s); recomputing", path, exc)
    frame = compute()
    table = pa.Table.from_pandas(frame)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), _CACHE_KEY: key.encode("utf-8")})
    temporary = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, temporary)
        os.replace(temporary, path)
    except OSError as exc:
        log.warning("Could not write feature cache %s (%s)", path, exc)
    return frame


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

KINDS = ("split", "merge", "deleted", "reshaped")
MIN_POSITIVES = 30
REVIEWED_REASONS = ("review", "size_filter")   # deletions that corrected E
# change kind -> the target kinds its labels are positives of
_POSITIVE_OF = {"split": ("split",), "merge": ("merge",), "deleted": ("deleted",),
                "reshaped": ("reshaped",), "tangled": ("split", "merge")}


def _id_list(value: object) -> List[int]:
    """Ids of a ledger cell: an int list, space-joined text (the CSV form), a
    lone id read as a number, or nothing (NaN)."""
    if isinstance(value, str):
        return [int(v) for v in value.split()]
    if np.ndim(value) == 0:
        return [] if pd.isna(value) else [int(value)]
    return [int(v) for v in value]


def _target_table(changes: Iterable[Tuple[str, List[Any]]], negatives: Iterable[Any],
                  names: Sequence[str], excluded: Iterable[Any] = ()) -> pd.DataFrame:
    """0 / 1 column per kind for every key of *changes* (``(kind, keys)``)
    and *negatives*, less *excluded*, sorted by key."""
    positives = {kind: set() for kind in KINDS}
    for kind, keys in changes:
        for target in _POSITIVE_OF.get(kind, ()):
            positives[target].update(keys)
    keys = sorted(set(negatives).union(*positives.values()) - set(excluded))
    if len(names) == 1:
        index = pd.Index(keys, dtype=np.int64, name=names[0])
    else:
        index = pd.MultiIndex.from_tuples(keys, names=list(names))
    return pd.DataFrame({kind: np.array([k in positives[kind] for k in keys], np.int64)
                         for kind in KINDS}, index=index)


def targets(ledger: Ledger) -> pd.DataFrame:
    """Training targets of a sample's root labels, one column per kind.

    A root label is a positive of a kind when it is in ``root_ids`` of a
    ledger row of that kind; ``tangled`` rows count for ``split`` and
    ``merge``, ``deleted`` rows only with reason ``review`` or
    ``size_filter``.  ``added`` and ``reclassified`` rows give no positives.
    Rows: every positive plus every root that reached the last file
    unchanged (``Ledger.unchanged_roots``); roots removed in bulk
    (``Ledger.bulk_removed_roots``) are left out entirely, also when an
    earlier step changed them.

    Parameters
    ----------
    ledger : label_ledger.Ledger

    Returns
    -------
    pd.DataFrame
        Indexed by ``label_id`` (root file ids, sorted), int64 columns
        :data:`KINDS`; all 0 for a negative.
    """
    rows = ledger.rows
    rows = rows[(rows["kind"] != "deleted") | rows["reason"].isin(REVIEWED_REASONS)]
    changes = zip(rows["kind"], (_id_list(ids) for ids in rows["root_ids"]))
    return _target_table(changes, ledger.unchanged_roots().tolist(), ("label_id",),
                         excluded=ledger.bulk_removed_roots().tolist())


def crop_targets(rows: pd.DataFrame) -> pd.DataFrame:
    """Training targets of the repaired crops' labels, one column per kind.

    Only ``interior`` rows count (labels touching a crop face were not seen
    whole).  A row's ``before_ids`` are positives of its kind (``tangled``:
    split and merge; every crop deletion was the user's); ``unchanged``
    rows are the negatives; ``added`` rows have no before label.

    Parameters
    ----------
    rows : pd.DataFrame
        ``crop_ledger.crop_rows`` output, or ``crops_ledger.csv`` as read by
        ``pd.read_csv`` (space-joined ids).

    Returns
    -------
    pd.DataFrame
        Indexed by ``(crop, label_id)`` (before-repair ids, sorted), int64
        columns :data:`KINDS`.
    """
    rows = rows[rows["interior"].astype(bool)]
    keyed = [[(crop, i) for i in _id_list(ids)]
             for crop, ids in zip(rows["crop"], rows["before_ids"])]
    negatives = [key for keys, kind in zip(keyed, rows["kind"])
                 if kind == "unchanged" for key in keys]
    return _target_table(zip(rows["kind"], keyed), negatives, ("crop", "label_id"))


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

HGB_PARAMS = {"class_weight": "balanced", "random_state": 0}


def _matrix(table: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    """*columns* of *table* as float64, missing values NaN (HGB bins them)."""
    return table[list(columns)].to_numpy(dtype=np.float64, na_value=np.nan)


@dataclass(eq=False)
class SuspectModel:
    """One classifier per kind that had enough positives to train.

    Attributes
    ----------
    models : dict of str to classifier
        Kind -> fitted ``HistGradientBoostingClassifier`` (classes 0 and 1).
    features : list of str
        Feature columns the classifiers read, in order.
    skipped : dict of str to int
        Kinds not trained -> their positives in the training table.
    name : str
        The model's folder name once saved (:func:`load_model`); empty for a
        model not loaded from disk.
    """

    models: Dict[str, Any]
    features: List[str]
    skipped: Dict[str, int]
    name: str = ""

    def predict(self, table: pd.DataFrame) -> pd.DataFrame:
        """Probabilities per kind and the combined score of every row.

        Parameters
        ----------
        table : pd.DataFrame
            Holds :attr:`features` (NaN allowed); other columns are ignored.

        Returns
        -------
        pd.DataFrame
            Index of *table*; ``p_<kind>`` per kind of :data:`KINDS` (NaN
            for untrained kinds) and ``score = 1 - prod(1 - p)`` over the
            trained kinds -- the chance that any trained kind applies, NaN
            when no kind was trained.
        """
        values = _matrix(table, self.features)
        out = pd.DataFrame(index=table.index)
        for kind in KINDS:
            model = self.models.get(kind)
            out[f"p_{kind}"] = (np.nan if model is None
                                else model.predict_proba(values)[:, 1])
        trained = [f"p_{kind}" for kind in KINDS if kind in self.models]
        out["score"] = (1 - np.prod(1 - out[trained].to_numpy(), axis=1)
                        if trained else np.nan)
        return out


def trainable_kinds(table: pd.DataFrame) -> List[str]:
    """Kinds with at least :data:`MIN_POSITIVES` positives in *table*, in
    :data:`KINDS` order: what :func:`train` fits by default."""
    return [kind for kind in KINDS if int(table[kind].sum()) >= MIN_POSITIVES]


def train(table: pd.DataFrame, kinds: Optional[Sequence[str]] = None) -> SuspectModel:
    """One ``HistGradientBoostingClassifier`` per kind.

    Parameters
    ----------
    table : pd.DataFrame
        :data:`FEATURES` and the 0 / 1 target columns :data:`KINDS`, one row
        per label (e.g. :func:`features` joined with :func:`targets`).
    kinds : sequence of str, optional
        Kinds to fit, each one that has at least one positive and one
        negative in *table*.  :func:`evaluate` passes the kinds of the whole
        table, so every fold fits what the saved model fits.  None:
        :func:`trainable_kinds` (at least :data:`MIN_POSITIVES` positives).

    Returns
    -------
    SuspectModel
        Kinds not fitted are listed in ``skipped`` with their positives.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    wanted = trainable_kinds(table) if kinds is None else list(kinds)
    unknown = sorted(set(wanted) - set(KINDS))
    if unknown:
        raise ValueError(f"unknown kind(s) {unknown}; kinds are {KINDS}")
    values = _matrix(table, FEATURES)
    models: Dict[str, Any] = {}
    skipped: Dict[str, int] = {}
    for kind in KINDS:
        truth = table[kind].to_numpy(dtype=np.int64)
        positives = int(truth.sum())
        if kind not in wanted or not 0 < positives < len(truth):
            skipped[kind] = positives
            continue
        models[kind] = HistGradientBoostingClassifier(**HGB_PARAMS).fit(values, truth)
    log.info("Trained %s on %d labels%s", ", ".join(models) or "no kind", len(table),
             "".join(f"; {k} skipped ({n} positives)" for k, n in skipped.items()))
    return SuspectModel(models, list(FEATURES), skipped)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

SPLIT_MERGE = "split+merge"
POOLED = "pooled"           # report group of all held-out predictions together
TOP_PERCENT = (5, 10, 20)
GATE_TOP10 = 0.5
GATE_MIN_POSITIVES = 20     # pooled split + merge errors the gate needs
METRICS = [f"top{p}" for p in TOP_PERCENT] + ["ap"]
REPORT_COLUMNS = ["group", "kind", "positives"] + METRICS + ["folds_without"]


def spatial_blocks(table: pd.DataFrame, n: int = 4) -> np.ndarray:
    """Groups for a single sample: *n* x *n* blocks in Y and X.

    Block edges are the ``1/n .. (n-1)/n`` quantiles of ``centroid_y`` and
    ``centroid_x``, so every block row and column holds about the same number
    of labels; a value on an edge belongs to the upper block.

    Returns
    -------
    np.ndarray
        int64 block per row, ``row_y * n + column_x`` in ``0 .. n * n - 1``.
    """
    def band(values: pd.Series) -> np.ndarray:
        edges = np.quantile(values, np.arange(1, n) / n)
        return np.searchsorted(edges, values, side="right")

    return (band(table["centroid_y"]) * n + band(table["centroid_x"])).astype(np.int64)


def _ranking_metrics(truth: np.ndarray, value: np.ndarray) -> Dict[str, float]:
    """Share of the positives in the top 5 / 10 / 20 % of rows by *value*, and
    the average precision; NaN without positives or without values.

    The top k % are the first ``ceil(k * n / 100)`` rows; ties rank negatives
    first, so a tie never flatters the ranker.
    """
    from sklearn.metrics import average_precision_score

    truth = np.asarray(truth, dtype=np.int64)
    value = np.asarray(value, dtype=np.float64)
    positives = int(truth.sum())
    metrics: Dict[str, float] = {"positives": positives,
                                 **dict.fromkeys(METRICS, np.nan)}
    if not positives or np.isnan(value).any():
        return metrics
    found = np.cumsum(truth[np.lexsort((truth, -value))])
    for percent in TOP_PERCENT:
        rows = -(-percent * len(truth) // 100)        # integer ceil
        metrics[f"top{percent}"] = float(found[rows - 1] / positives)
    metrics["ap"] = float(average_precision_score(truth, value))
    return metrics


def evaluate(table: pd.DataFrame, groups: np.ndarray) -> pd.DataFrame:
    """Leave-one-group-out report: train on the other groups, rank this one.

    Every fold fits the kinds the whole table trains
    (:func:`trainable_kinds`, the kinds of the saved model), each one that
    has a positive among the fold's training rows -- so the folds judge the
    ranker that is saved, not one with fewer kinds.

    Per held-out group and kind: ``positives`` (the group's), ``top5`` /
    ``top10`` / ``top20`` (share of them among its top 5 / 10 / 20 % of rows;
    random ranking gives 0.05 / 0.10 / 0.20) and ``ap`` (average precision).
    A kind ranks by its ``p_<kind>``; the extra kind ``split+merge``
    (positive: split or merge) ranks by ``score`` and needs split or merge
    fitted in the fold.  Metrics are NaN for a group without positives of
    the kind and for a kind the fold did not fit.  ``folds_without`` is 1
    when the fold's model lacks a kind of the saved model: the kind itself,
    or for ``split+merge`` any of them (``score`` combines them all); kinds
    the saved model does not have count 0.

    The rows of group :data:`POOLED` rank all rows at once by their
    out-of-fold values -- each row scored by the model of the fold that held
    it out -- with the same columns and kinds; ``folds_without`` is the
    number of such folds.  A group holds only a few errors, so its shares
    jump in large steps; the pooled ranking counts them all.  It is NaN for
    a kind that any fold could not rank, since part of the rows would then
    have no value.

    Parameters
    ----------
    table : pd.DataFrame
        As for :func:`train`.
    groups : np.ndarray
        Group per row: the sample (crops: the source volume), or
        :func:`spatial_blocks` blocks of a sample.  No group may be called
        :data:`POOLED`.

    Returns
    -------
    pd.DataFrame
        Columns ``group, kind, positives, top5, top10, top20, ap,
        folds_without``; groups sorted, then :data:`POOLED`; kinds in
        :data:`KINDS` order then ``split+merge``.
    """
    groups = np.asarray(groups)
    if groups.shape != (len(table),):
        raise ValueError(f"groups of shape {groups.shape} for {len(table)} rows")
    if POOLED in set(groups.tolist()):
        raise ValueError(f"no group may be called {POOLED!r}: it names the pooled rows")
    kinds = trainable_kinds(table)
    truth = {kind: table[kind].to_numpy(dtype=np.int64) for kind in KINDS}
    truth[SPLIT_MERGE] = truth["split"] | truth["merge"]
    held_out = {kind: np.full(len(table), np.nan) for kind in truth}
    folds_without = dict.fromkeys(truth, 0)
    records = []
    for group in np.unique(groups):
        held = groups == group
        model = train(table[~held], kinds=kinds)
        scored = model.predict(table[held])
        ranking = {kind: scored[f"p_{kind}"].to_numpy(np.float64) for kind in KINDS}
        knows_split_merge = bool({"split", "merge"} & set(model.models))
        ranking[SPLIT_MERGE] = (scored["score"].to_numpy(np.float64)
                                if knows_split_merge else np.full(held.sum(), np.nan))
        lacking = [kind for kind in kinds if kind not in model.models]
        without = {kind: int(kind in lacking) for kind in KINDS}
        without[SPLIT_MERGE] = int(bool(lacking))
        for kind, value in ranking.items():
            held_out[kind][held] = value
            folds_without[kind] += without[kind]
            records.append({"group": group, "kind": kind,
                            **_ranking_metrics(truth[kind][held], value),
                            "folds_without": without[kind]})
        log.info("Held out %s (%d labels): split+merge top 10 %% holds %.2f%s", group,
                 held.sum(), records[-1]["top10"],
                 f"; no {', '.join(lacking)} model" if lacking else "")
    for kind, value in held_out.items():
        records.append({"group": POOLED, "kind": kind,
                        **_ranking_metrics(truth[kind], value),
                        "folds_without": folds_without[kind]})
    log.info("Pooled (%d labels): split+merge top 10 %% holds %.2f of %d", len(table),
             records[-1]["top10"], records[-1]["positives"])
    report = pd.DataFrame(records, columns=REPORT_COLUMNS)
    report["folds_without"] = report["folds_without"].astype(np.int64)
    return report


def passes_gate(report: pd.DataFrame) -> bool:
    """True when the ranker may steer repairs without the user's word.

    With a :data:`POOLED` ``split+merge`` row (:func:`evaluate`): it needs at
    least :data:`GATE_MIN_POSITIVES` errors, and its top 10 % must hold at
    least half of them (:data:`GATE_TOP10`); a single block with one lucky
    error cannot pass.  Without one (an older report): a held-out group
    whose top 10 % holds at least half of its split and merge errors.
    """
    rows = report[report["kind"] == SPLIT_MERGE]
    pooled = rows[rows["group"].astype(str) == POOLED]
    if len(pooled):
        row = pooled.iloc[0]
        return bool(row["positives"] >= GATE_MIN_POSITIVES
                    and row["top10"] >= GATE_TOP10)
    return bool((rows["top10"] >= GATE_TOP10).any())


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

MODELS_ROOT = (Path(__file__).resolve().parent.parent
               / "results" / "label_suspects" / "models")
MODEL_FILE = "model.joblib"
RECORD_FILE = "record.json"


def save_model(model: SuspectModel, report: pd.DataFrame, name: str,
               training: List[str], root: Path = MODELS_ROOT) -> Path:
    """Write ``<root>/<name>/model.joblib`` and ``record.json``.

    The record holds: ``name``, ``created``, ``training`` (the samples /
    ledgers trained on), ``features``, ``kinds_trained``, ``kinds_skipped``
    (with their positive counts), ``held_out`` (*report* as records, NaN as
    null), ``folds`` (held-out groups) and ``folds_without`` (per kind and
    ``split+merge``: folds whose model lacked a kind of this one, from the
    pooled rows; empty for a report without them), ``passes_gate`` and
    ``settings`` (``MIN_POSITIVES``, the classifier parameters, the
    scikit-learn version).  A model of that name is never replaced.

    Parameters
    ----------
    model : SuspectModel
    report : pd.DataFrame
        :func:`evaluate` output.
    name : str
        Folder name of the model.
    training : list of str
        Samples or ledgers the model was trained on.
    root : Path
        Models folder, created when missing.

    Returns
    -------
    Path
        The model folder.

    Raises
    ------
    FileExistsError
        Naming the folder, when *root* already holds one called *name*.
    """
    import joblib
    import sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier

    folder = Path(root) / name
    if folder.exists():
        raise FileExistsError(f"a model named {name!r} exists already: {folder}; "
                              "choose another name")
    folder.mkdir(parents=True)
    joblib.dump({"models": model.models, "features": list(model.features),
                 "skipped": dict(model.skipped)}, folder / MODEL_FILE)
    fitted = next(iter(model.models.values()), None)
    if fitted is None:
        fitted = HistGradientBoostingClassifier(**HGB_PARAMS)
    is_pooled = report["group"].astype(str) == POOLED
    pooled = report[is_pooled]
    folds_without = ({str(k): int(n) for k, n in
                      zip(pooled["kind"], pooled["folds_without"])}
                     if "folds_without" in report else {})
    record = {
        "name": name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "training": [str(t) for t in training],
        "features": list(model.features),
        "kinds_trained": [kind for kind in KINDS if kind in model.models],
        "kinds_skipped": {kind: int(n) for kind, n in model.skipped.items()},
        "held_out": json.loads(report.to_json(orient="records")),
        "folds": int(report.loc[~is_pooled, "group"].nunique()),
        "folds_without": folds_without,
        "passes_gate": passes_gate(report),
        "settings": {"MIN_POSITIVES": MIN_POSITIVES, "hgb": fitted.get_params(),
                     "sklearn": sklearn.__version__},
    }
    (folder / RECORD_FILE).write_text(json.dumps(record, indent=1), encoding="utf-8")
    log.info("Model %s saved to %s", name, folder)
    return folder


def load_model(folder: Path) -> SuspectModel:
    """The :class:`SuspectModel` written by :func:`save_model` to *folder*,
    named after the folder."""
    import joblib

    folder = Path(folder)
    payload = joblib.load(folder / MODEL_FILE)
    return SuspectModel(dict(payload["models"]), list(payload["features"]),
                        dict(payload["skipped"]), folder.name)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

RANDOM_EVERY = 10
SUSPECTS_FORMAT = 1
SUSPECT_COLUMNS = (["label_id"] + list(CENTROIDS) + [f"p_{kind}" for kind in KINDS]
                   + ["score", "rank", "model"])


def score(model: SuspectModel, features_table: pd.DataFrame) -> pd.DataFrame:
    """Rank the labels of a sample, most suspect first.

    Parameters
    ----------
    model : SuspectModel
    features_table : pd.DataFrame
        :func:`features` output: indexed by ``label_id``, with the model's
        features and ``centroid_z / y / x``.

    Returns
    -------
    pd.DataFrame
        :data:`SUSPECT_COLUMNS`, one row per label in rank order:
        ``p_<kind>`` and ``score`` as :meth:`SuspectModel.predict`
        (``score`` descending, ties by ``label_id``, NaN last), ``rank``
        1 .. n, ``model`` the model's name.
    """
    predicted = model.predict(features_table)
    out = pd.DataFrame({"label_id": features_table.index.to_numpy(np.int64)})
    for name in CENTROIDS:
        out[name] = features_table[name].to_numpy(np.float64)
    for name in predicted.columns:
        out[name] = predicted[name].to_numpy(np.float64)
    out = out.sort_values(["score", "label_id"], ascending=[False, True],
                          na_position="last", kind="mergesort", ignore_index=True)
    out["rank"] = np.arange(1, len(out) + 1, dtype=np.int64)
    out["model"] = model.name
    return out[SUSPECT_COLUMNS]


def _suspects_paths(folder: Path, sample: str) -> Tuple[Path, Path]:
    folder = Path(folder)
    return folder / f"{sample}_suspects.csv", folder / f"{sample}_suspects.json"


def write_suspects(suspects: pd.DataFrame, folder: Path, sample: str,
                   labels_path: Path, sha1: str, model_name: str) -> Tuple[Path, Path]:
    """Write a sample's suspects beside its ledger.

    ``<sample>_suspects.csv`` holds :data:`SUSPECT_COLUMNS` in the order of
    *suspects*; ``<sample>_suspects.json`` the scored label file, the SHA-1
    of its label array (``label_lineage.labels_sha1``), the model name, the
    number of labels and when.  A batch built from the list later checks
    the labels it holds against that SHA-1.

    Parameters
    ----------
    suspects : pd.DataFrame
        :func:`score` output.
    folder : Path
        The workspace's ``label_ledger`` folder (created when missing).
    sample : str
    labels_path : Path
        The label file that was scored.
    sha1 : str
        SHA-1 of its labels.
    model_name : str

    Returns
    -------
    (Path, Path)
        The CSV and the JSON file.
    """
    csv_path, json_path = _suspects_paths(folder, sample)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    suspects[SUSPECT_COLUMNS].to_csv(csv_path, index=False)
    record = {
        "format": SUSPECTS_FORMAT,
        "sample": sample,
        "labels": str(labels_path),
        "sha1": sha1,
        "model": model_name,
        "n_labels": int(len(suspects)),
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    json_path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    log.info("Suspects of %s (%d labels, model %s) -> %s", sample, len(suspects),
             model_name, csv_path)
    return csv_path, json_path


def read_suspects(folder: Path, sample: str) -> Tuple[pd.DataFrame, dict]:
    """The suspects table and record written by :func:`write_suspects`."""
    csv_path, json_path = _suspects_paths(folder, sample)
    frame = pd.read_csv(csv_path, dtype={"model": str})
    frame["model"] = frame["model"].fillna("")
    return frame, json.loads(json_path.read_text(encoding="utf-8"))


def ranked_with_random(suspects: pd.DataFrame, every: int = RANDOM_EVERY,
                       seed: int = 0, kind: Optional[str] = None) -> pd.DataFrame:
    """The suspects in the order to look at them, with a random share.

    Labels follow ``score`` (or ``p_<kind>``) descending, ties by
    ``label_id``; at every *every*-th place (10, 20, ...) stands instead a
    label drawn at random from all labels not listed yet, which is then not
    listed again.  The random places give an unbiased error rate and honest
    negatives, whatever the ranker prefers.

    Parameters
    ----------
    suspects : pd.DataFrame
        :func:`score` or :func:`read_suspects` output.
    every : int
        Spacing of the random places (>= 1; 1 makes every place random).
    seed : int
        Seed of the random draws; the same seed gives the same list.
    kind : str, optional
        One of :data:`KINDS` to order by its probability instead.

    Returns
    -------
    pd.DataFrame
        Every row of *suspects* once, in list order (index 0 .. n - 1),
        plus ``role``: ``suspect`` or ``random``.
    """
    if every < 1:
        raise ValueError(f"every must be at least 1, got {every}")
    if kind is not None and kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    values = suspects["score" if kind is None else f"p_{kind}"].to_numpy(np.float64)
    # row positions by value descending (NaN last), then label id
    positions = np.lexsort((suspects["label_id"].to_numpy(),
                            np.where(np.isnan(values), np.inf, -values)))
    rng = np.random.default_rng(seed)
    listed = np.zeros(len(suspects), bool)
    picked: List[int] = []
    roles: List[str] = []
    next_suspect = 0
    for place in range(1, len(suspects) + 1):
        if place % every == 0:
            row = int(rng.choice(np.flatnonzero(~listed)))
            role = "random"
        else:
            while listed[positions[next_suspect]]:
                next_suspect += 1
            row = int(positions[next_suspect])
            role = "suspect"
        listed[row] = True
        picked.append(row)
        roles.append(role)
    out = suspects.iloc[picked].reset_index(drop=True)
    out["role"] = roles
    return out


# ---------------------------------------------------------------------------
# Inputs: samples and crops
# ---------------------------------------------------------------------------

FEATURES_SUFFIX = "_features.parquet"
FEATURES_VERSION = 1        # raise when :func:`features` measures differently


def _require_inputs(chain: Chain) -> None:
    """ValueError naming *chain* when it lacks the nuclei image or spacing."""
    missing = [name for name in ("image", "spacing") if getattr(chain, name) is None]
    if missing:
        raise ValueError(f"chain {chain.sample} has no {' and no '.join(missing)}; "
                         "set them in part 1 (Ledgers) and build again")


def load_sample_inputs(chain: Chain) -> Tuple[np.ndarray, Tuple[float, float],
                                              Optional[np.ndarray],
                                              Optional[np.ndarray]]:
    """The nuclei image, tissue range and Cellpose maps of a chain.

    Lengths come from ``chain.spacing``, which must be set as well; the
    caller reads it there.

    Parameters
    ----------
    chain : label_lineage.Chain
        With ``image`` (``.ims``: channel ``chain.channel``, default 0; any
        other file: read whole by ``tifffile``), ``spacing`` and optionally
        ``flows`` (E's ``_flows_checkpoint.npz``).

    Returns
    -------
    image : np.ndarray
        ``(Z, Y, X)`` nuclear stain.
    lowhigh : (float, float)
        ``normalization.dataset_range(image, channel)['lowhigh']``.
    cellprob, dP : np.ndarray or None
        The checkpoint's ``cellprob`` and ``dP``; None without ``flows``.

    Raises
    ------
    ValueError
        The chain has no image or no spacing (the message names it).
    """
    import normalization

    _require_inputs(chain)
    path = Path(chain.image)
    channel = int(chain.channel or 0)
    if path.suffix.lower() == ".ims":
        import preprocessing

        image = preprocessing.load_imaris_stack(path, channel)[0]
        stored = normalization.dataset_range(path, channel)
    else:
        import tifffile

        image = tifffile.imread(str(path))
        stored = normalization.dataset_range(path, channel, volume=image)
    lo, hi = stored["lowhigh"]
    cellprob = dP = None
    if chain.flows is not None:
        with np.load(str(chain.flows), allow_pickle=False) as checkpoint:
            cellprob, dP = checkpoint["cellprob"], checkpoint["dP"]
    return image, (float(lo), float(hi)), cellprob, dP


def _file_stat(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    """Path, size and mtime (ns) of a file; None for None."""
    if path is None:
        return None
    info = Path(path).stat()
    return {"path": str(path), "size": info.st_size, "mtime_ns": info.st_mtime_ns}


def feature_key(labels_path: Path, image: Union[Path, str], channel: Optional[int],
                spacing: Sequence[float], lowhigh: Sequence[float],
                flows_path: Optional[Path] = None) -> str:
    """Cache key of a feature table (:func:`cached`).

    The one key of ``<sample>_features.parquet``: training
    (:func:`sample_features`) and scoring
    (``label_feedback_panels.score_sample``) both use it, so a table either
    measured serves the other when the inputs agree.  JSON of
    :data:`FEATURES_VERSION`, the label file and the flows checkpoint
    (path, size, mtime in ns), the nuclei image and its channel, the voxel
    size, the tissue range and the feature settings (:data:`FEATURES`,
    :data:`FLOW_SCALE` and the radii); a change of any recomputes the table.

    Parameters
    ----------
    labels_path : Path
        The label file measured (a sample's root file).
    image : Path or str
        The nuclei image file (or, without one, a name of the image).
    channel : int or None
        Its channel.
    spacing : sequence of float
        Voxel size ``(z, y, x)`` in um.
    lowhigh : sequence of float
        Tissue range the image is scaled by.
    flows_path : Path, optional
        E's flows checkpoint; None when there is none.

    Returns
    -------
    str
    """
    return json.dumps({
        "version": FEATURES_VERSION,
        "labels": _file_stat(labels_path),
        "image": str(Path(image)) if image else "",       # one spelling of a path
        "channel": None if channel is None else int(channel),
        "spacing": [float(s) for s in spacing],
        "lowhigh": [float(v) for v in lowhigh],
        "flows": _file_stat(flows_path),
        "settings": {"features": list(FEATURES), "FLOW_SCALE": FLOW_SCALE,
                     "SHELL_UM": SHELL_UM, "DT_PEAK_H_UM": DT_PEAK_H_UM,
                     "PEAK_SEPARATION_UM": PEAK_SEPARATION_UM,
                     "BLUR_SIGMA_UM": BLUR_SIGMA_UM, "NEAR_UM": NEAR_UM},
    }, sort_keys=True)


def sample_features(ledger: Ledger, folder: Path, processes: int = 0) -> pd.DataFrame:
    """Features of every label of a sample's root file, cached.

    The root file is ``ledger.root_file`` (the labels the ledger's root ids
    belong to); the table is kept as ``<folder>/<sample>_features.parquet``
    under :func:`feature_key` and recomputed only when that changes.  The
    key needs the tissue range first: ``normalization.dataset_range`` of
    the image, stored beside it after its first computation.

    Parameters
    ----------
    ledger : label_ledger.Ledger
        Its chain must name the nuclei image and spacing.
    folder : Path
        The ledger's folder.
    processes : int
        Worker processes for :func:`features`.

    Returns
    -------
    pd.DataFrame
        :func:`features` output for all labels of the root file.
    """
    import tifffile

    import normalization

    chain = ledger.chain
    root = Path(ledger.root_file.path)
    _require_inputs(chain)
    channel = int(chain.channel or 0)
    low, high = normalization.dataset_range(Path(chain.image), channel)["lowhigh"]
    lowhigh = (float(low), float(high))

    def compute() -> pd.DataFrame:
        image, _, cellprob, dP = load_sample_inputs(chain)
        labels = tifffile.imread(str(root))
        return features(labels, image, chain.spacing, lowhigh, cellprob, dP,
                        processes=processes)

    path = Path(folder) / f"{chain.sample}{FEATURES_SUFFIX}"
    key = feature_key(root, chain.image, channel, chain.spacing, lowhigh, chain.flows)
    return cached(path, key, compute)


def crop_features(pairs: Sequence[CropPair],
                  keys: pd.MultiIndex) -> Tuple[pd.DataFrame, int]:
    """Features of the wanted labels of repaired crops, before the repair.

    Each crop is measured on its masks before repair and its image, scaled
    by the source volume's tissue range (meta ``volume_lowhigh``; else
    ``normalization.tissue_range`` of the crop image).  Cellpose features
    are NaN (crops carry no Cellpose maps).

    Parameters
    ----------
    pairs : sequence of crop_ledger.CropPair
    keys : pd.MultiIndex
        ``(crop, label_id)`` of the labels to measure, e.g. the index of
        :func:`crop_targets`.  Pairs with no key are left out.

    Returns
    -------
    table : pd.DataFrame
        Indexed by ``(crop, label_id)``, columns :data:`FEATURES` then the
        centroids (voxels of the crop).
    no_spacing : int
        Pairs with wanted labels but without a voxel size, left out.
    """
    import tifffile

    import normalization

    wanted: Dict[str, List[int]] = {}
    for crop, label in keys:
        wanted.setdefault(str(crop), []).append(int(label))
    frames = []
    no_spacing = 0
    for pair in pairs:
        ids = wanted.get(pair.name)
        if not ids:
            continue
        if pair.spacing is None:
            log.warning("Crop %s has no voxel size; its %d labels are left out",
                        pair.name, len(ids))
            no_spacing += 1
            continue
        image = tifffile.imread(str(pair.img))
        lowhigh = pair.meta.get("volume_lowhigh") or normalization.tissue_range(image)
        try:
            table = features(pair.before, image, pair.spacing, lowhigh, ids=ids)
        except ValueError as error:
            raise ValueError(f"crop {pair.name}: {error}") from error
        table.index = pd.MultiIndex.from_arrays(
            [[pair.name] * len(table), table.index], names=["crop", "label_id"])
        frames.append(table)
    if not frames:
        empty = pd.MultiIndex.from_arrays([[], []], names=["crop", "label_id"])
        return pd.DataFrame(columns=list(FEATURES) + list(CENTROIDS), index=empty,
                            dtype=float), no_spacing
    return pd.concat(frames), no_spacing
