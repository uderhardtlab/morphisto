"""What notebook I measures per nucleus: its shape and position, and the
intensities of every channel in three compartments.

- The **nucleus mask** -- a threshold of the nuclear channel (Hoechst) or
  any labelled nucleus voxel (:func:`nucleus_mask`) -- shows where nuclei
  are even where an instance label has a defect.
- **Repaired nuclei** (:func:`repair_nuclei`) take the mask voxels no
  instance holds: a voxel with the same nucleus directly above and below
  (a dropped plane), then in its plane the voxels within 1 um of a nucleus,
  to the nearest one.  Planes are ~2 um apart, so the reach never grows a
  nucleus into the plane above or below.
- **Compartments** of nucleus *i*: ``nuc`` = repaired nucleus *i*;
  ``cyto`` = cell *i* minus the whole nucleus mask (no nucleus, its own or
  another, counts as cytoplasm); ``cell`` = ``nuc`` + ``cyto`` (a cell holds
  its whole nucleus and never another).  Nuclei without a cell have the
  nucleus only.

Every measure is in um; intensities are the channels' raw values.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage

log = logging.getLogger(__name__)

COMPARTMENTS = ('nuc', 'cyto', 'cell')
INTENSITY_MEASURES = ('mean', 'median', 'max', 'sum', 'std', 'cv', 'p10', 'p25',
                      'p75', 'p90', 'p99', 'skew', 'kurtosis', 'polarity_um',
                      'polarity_rel')
SHAPE_MEASURES = ('volume_um3', 'surface_um2', 'sphericity', 'axis1_um', 'axis2_um',
                  'axis3_um', 'elongation', 'flatness', 'solidity')
POSITION_AXES = ('z', 'y', 'x')
MEASURES_VERSION = 1               # saved measures of another version are made again
REACH_UM = 1.0                     # repaired nuclei: mask voxels this close in-plane
UNNAMED = '(name not specified)'   # Imaris' name of an unnamed channel
_PERCENTILES = (10, 25, 50, 75, 90, 99)

Box = Tuple[slice, ...]


def channel_keys(names: Sequence[str]) -> List[str]:
    """Column-safe channel names: letters, digits and ``_``; ``c<index>``
    for an empty, unnamed or repeated name."""
    safe = [re.sub(r'[^0-9A-Za-z]+', '_', '' if n == UNNAMED else str(n)).strip('_')
            for n in names]
    counts = Counter(safe)
    return [s if s and counts[s] == 1 else f'c{i}' for i, s in enumerate(safe)]


def intensity_column(channel: str, compartment: str, measure: str) -> str:
    """The table column of a channel's measure in a compartment."""
    return f'{channel}_{compartment}_{measure}'


def nucleus_mask(threshold_mask: np.ndarray, nuclei: np.ndarray) -> np.ndarray:
    """Where nuclei are: the nuclear channel above its threshold, or any
    labelled nucleus voxel."""
    return np.asarray(threshold_mask).astype(bool) | (nuclei > 0)


def repair_nuclei(nuclei: np.ndarray, mask: np.ndarray, spacing: Sequence[float],
                  reach_um: float = REACH_UM, workers: int = 32) -> np.ndarray:
    """The nuclei with the mask voxels no instance holds: first a voxel with
    the same nucleus directly above and below (a dropped plane), then, plane
    by plane, a voxel within *reach_um* of a nucleus -- to the nearest.
    Mask voxels further from every nucleus stay 0.

    Parameters
    ----------
    nuclei : np.ndarray
        Instance labels (Z, Y, X).
    mask : np.ndarray
        The nucleus mask (:func:`nucleus_mask`).
    spacing : sequence of float
        Voxel size (Z, Y, X) in um.
    reach_um : float
        In-plane reach.
    workers : int
        Threads over planes.

    Returns
    -------
    np.ndarray
        Repaired labels, the dtype of *nuclei*.
    """
    out = nuclei.copy()
    mask = np.asarray(mask, bool)
    if out.shape[0] >= 3:
        above, below = out[:-2], out[2:]
        gap = mask[1:-1] & (out[1:-1] == 0) & (above > 0) & (above == below)
        out[1:-1][gap] = above[gap]
    step_yx = np.asarray(spacing[1:], float)
    margin = np.ceil(reach_um / step_yx).astype(int) + 1

    def plane(z: int) -> None:
        labels = out[z]
        todo = mask[z] & (labels == 0)
        if not todo.any() or not labels.any():
            return
        rows, cols = np.nonzero(todo.any(axis=1))[0], np.nonzero(todo.any(axis=0))[0]
        y0, y1 = max(0, rows[0] - margin[0]), min(labels.shape[0], rows[-1] + 1 + margin[0])
        x0, x1 = max(0, cols[0] - margin[1]), min(labels.shape[1], cols[-1] + 1 + margin[1])
        part, want = labels[y0:y1, x0:x1], todo[y0:y1, x0:x1]
        if not part.any():
            return
        distance, (iy, ix) = ndimage.distance_transform_edt(
            part == 0, sampling=step_yx, return_indices=True)
        take = want & (distance <= reach_um + 1e-9)
        part[take] = part[iy[take], ix[take]]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(plane, range(out.shape[0])))
    return out


def _union(a: Box, b: Optional[Box]) -> Box:
    if b is None:
        return a
    return tuple(slice(min(p.start, q.start), max(p.stop, q.stop)) for p, q in zip(a, b))


def _coordinates(compartment: np.ndarray, box: Box, spacing: np.ndarray) -> np.ndarray:
    """Voxel centres of a compartment in um (N x 3)."""
    start = np.array([s.start for s in box], float)
    return (np.argwhere(compartment) + start) * spacing


def _shape(compartment: np.ndarray, coords_um: np.ndarray,
           spacing: np.ndarray) -> Dict[str, float]:
    """The shape measures (:data:`SHAPE_MEASURES`) of a compartment."""
    from scipy.spatial import ConvexHull
    from skimage import measure

    volume = len(coords_um) * float(np.prod(spacing))
    verts, faces, _, _ = measure.marching_cubes(
        np.pad(compartment, 1).astype(np.float32), 0.5, spacing=tuple(spacing))
    area = float(measure.mesh_surface_area(verts, faces))
    triangles = verts[faces]
    mesh_volume = abs(float(np.einsum('ij,ij->i', triangles[:, 0],
                                      np.cross(triangles[:, 1], triangles[:, 2])).sum()) / 6)
    try:
        solidity = mesh_volume / ConvexHull(verts).volume
    except Exception:                                        # flat or tiny: no hull
        solidity = np.nan
    centred = coords_um - coords_um.mean(axis=0)
    # the voxels' own extent: a one-plane object keeps a finite third axis
    covariance = centred.T @ centred / len(centred) + np.diag(spacing ** 2 / 12)
    axes = 4 * np.sqrt(np.clip(np.sort(np.linalg.eigvalsh(covariance))[::-1], 0, None))
    return {'volume_um3': volume, 'surface_um2': area,
            'sphericity': np.pi ** (1 / 3) * (6 * volume) ** (2 / 3) / area if area else np.nan,
            'axis1_um': axes[0], 'axis2_um': axes[1], 'axis3_um': axes[2],
            'elongation': axes[0] / axes[1], 'flatness': axes[1] / axes[2],
            'solidity': solidity}


def _intensity(values: np.ndarray, coords_um: np.ndarray, centre_um: np.ndarray,
               volume_um3: float) -> List[float]:
    """The intensity measures (:data:`INTENSITY_MEASURES`) of a
    compartment's voxel values."""
    p10, p25, median, p75, p90, p99 = np.percentile(values, _PERCENTILES)
    mean, total = values.mean(), values.sum()
    deviation = values - mean
    m2 = (deviation ** 2).mean()
    std = np.sqrt(m2)
    skew = (deviation ** 3).mean() / m2 ** 1.5 if m2 > 0 else np.nan
    kurtosis = (deviation ** 4).mean() / m2 ** 2 - 3 if m2 > 0 else np.nan
    if total > 0:
        weighted = (values[:, None] * coords_um).sum(axis=0) / total
        polarity = float(np.linalg.norm(weighted - centre_um))
        radius = (3 * volume_um3 / (4 * np.pi)) ** (1 / 3)
        relative = polarity / radius
    else:
        polarity = relative = np.nan
    return [mean, median, values.max(), total, std, std / mean if mean else np.nan,
            p10, p25, p75, p90, p99, skew, kurtosis, polarity, relative]


def _columns(channels: Sequence[str]) -> List[str]:
    position = [f'{part}_{a}_um' for part in ('nuc', 'cell') for a in POSITION_AXES]
    shape = [f'{part}_{m}' for part in ('nuc', 'cell') for m in SHAPE_MEASURES]
    intensity = [intensity_column(ch, comp, m) for ch in channels
                 for comp in COMPARTMENTS for m in INTENSITY_MEASURES]
    return position + ['has_cell'] + shape + ['nc_ratio'] + intensity


def measure_objects(nuclei: np.ndarray, cells: np.ndarray, mask: np.ndarray,
                    channels: Dict[str, np.ndarray], spacing: Sequence[float],
                    workers: int = 32) -> pd.DataFrame:
    """Shape, position and intensities of every nucleus and its cell.

    Parameters
    ----------
    nuclei : np.ndarray
        The repaired nuclei (:func:`repair_nuclei`).
    cells : np.ndarray
        Cell labels; a cell has the id of its nucleus.
    mask : np.ndarray
        The nucleus mask (:func:`nucleus_mask`).
    channels : dict
        ``{channel key: volume}`` (:func:`channel_keys`), raw values.
    spacing : sequence of float
        Voxel size (Z, Y, X) in um.
    workers : int
        Threads over objects.

    Returns
    -------
    pd.DataFrame
        One row per nucleus id (index ``label_id``); cell and cytoplasm
        columns empty without a cell.
    """
    spacing = np.asarray(spacing, float)
    mask = np.asarray(mask, bool)
    nucleus_boxes = ndimage.find_objects(nuclei)
    cell_boxes = ndimage.find_objects(cells)
    ids = [i + 1 for i, box in enumerate(nucleus_boxes) if box is not None]
    names = list(channels)

    def measure(label_id: int) -> Dict[str, Any]:
        cell_box = (cell_boxes[label_id - 1] if label_id <= len(cell_boxes) else None)
        box = _union(nucleus_boxes[label_id - 1], cell_box)
        parts = {'nuc': nuclei[box] == label_id}
        if cell_box is not None:
            parts['cyto'] = (cells[box] == label_id) & ~mask[box]
            parts['cell'] = parts['nuc'] | parts['cyto']
        row: Dict[str, Any] = {'label_id': label_id, 'has_cell': cell_box is not None}
        for name, part in parts.items():
            if not part.any():
                continue
            coords = _coordinates(part, box, spacing)
            centre = coords.mean(axis=0)
            volume = len(coords) * float(np.prod(spacing))
            if name in ('nuc', 'cell'):
                row.update({f'{name}_{a}_um': c for a, c in zip(POSITION_AXES, centre)})
                row.update({f'{name}_{m}': v
                            for m, v in _shape(part, coords, spacing).items()})
            for channel in names:
                values = np.asarray(channels[channel][box][part], np.float64)
                row.update(zip((intensity_column(channel, name, m)
                                for m in INTENSITY_MEASURES),
                               _intensity(values, coords, centre, volume)))
        if cell_box is not None and row.get('cell_volume_um3'):
            row['nc_ratio'] = row['nuc_volume_um3'] / row['cell_volume_um3']
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(measure, ids))
    table = pd.DataFrame(rows, columns=['label_id'] + _columns(names))
    table['has_cell'] = table['has_cell'].astype(bool)
    return table.set_index('label_id')


# -- saved measures -------------------------------------------------------------

def measures_record(nuclei: np.ndarray, cells: np.ndarray, ims_path, spacing: Sequence[float],
                    mask_settings: Dict[str, Any]) -> Dict[str, Any]:
    """What a set of measures was made from: digests of the nuclei and cell
    labels as loaded, the IMS file (path, size and modification time), the
    voxel size, the nucleus mask (channels, method, levels) and the version.
    """
    import json
    from pathlib import Path

    from watershed_inputs import nuclei_fingerprint

    path = Path(ims_path)
    try:
        stat = path.stat()
        stamp = [int(stat.st_size), int(stat.st_mtime)]
    except OSError:
        stamp = None
    record = {'nuclei': nuclei_fingerprint(nuclei), 'cells': nuclei_fingerprint(cells),
              'ims': str(path), 'ims_stamp': stamp,
              'spacing': [float(v) for v in spacing], 'mask': mask_settings,
              'version': MEASURES_VERSION}
    return json.loads(json.dumps(record, default=str, sort_keys=True))


def save_measures(table: pd.DataFrame, path, record: Dict[str, Any]) -> None:
    """The measures as CSV (*path*) and their record beside it (``.json``)."""
    import json
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path)
    path.with_suffix('.json').write_text(json.dumps(record, indent=1, sort_keys=True))


def load_measures(path, record: Dict[str, Any]
                  ) -> Tuple[Optional[pd.DataFrame], List[str]]:
    """The saved measures when they were made from what *record* says, else
    None and what differs (one line per entry; none when nothing is saved).
    """
    import json
    from pathlib import Path

    path = Path(path)
    if not path.is_file() or not path.with_suffix('.json').is_file():
        return None, []
    stored = json.loads(path.with_suffix('.json').read_text())
    changes = [f'{key}: {stored.get(key)!r:.60} -> {record.get(key)!r:.60}'
               for key in sorted(set(stored) | set(record))
               if stored.get(key) != record.get(key)]
    if changes:
        return None, changes
    table = pd.read_csv(path, index_col='label_id')
    table['has_cell'] = table['has_cell'].astype(bool)
    return table, []


def hoechst_channel(names: Sequence[str]) -> Optional[int]:
    """The first channel named Hoechst or DAPI (any case), or None."""
    return next((i for i, name in enumerate(names)
                 if re.search(r'hoechst|dapi', str(name), re.IGNORECASE)), None)
