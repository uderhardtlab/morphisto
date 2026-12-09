"""
microsam2/export.py
Results to files: labels as ImageJ TIFF (Fiji) and as Imaris .ims at the
position of the source (open it next to the original in Imaris), object
tables as CSV.  File names: ``<source>_<tag>_<result>.<ext>``, the tag naming
channel, pyramid level and crop (see :attr:`Volume.tag`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import tifffile

from ims_writer import write_ims
from microsam2.segment import Progress
from microsam2.volume import Volume

UINT16_MAX = np.iinfo(np.uint16).max


def export_results(
    output_dir: Path,
    vol: Volume,
    results: Dict[str, np.ndarray],
    tables: Optional[Dict[str, pd.DataFrame]] = None,
    tiff: bool = True,
    ims: bool = True,
    csv: bool = True,
    raw: bool = False,
    progress: Progress = None,
) -> List[Path]:
    """
    Write label volumes, their tables and optionally the volume they belong to.

    Parameters
    ----------
    output_dir : Path
    vol : Volume
        The volume the labels were made from; gives voxel size and position.
    results : dict
        ``{name: labels}``, each ``(z, y, x)`` of the shape of ``vol.data``.
    tables : dict, optional
        ``{name: object table}``; written as CSV for the names in *results*.
    tiff, ims, csv : bool
        Formats of the labels and tables.
    raw : bool
        Also write ``vol.data`` as TIFF (useful for a crop or a coarser level).
    progress : callable, optional
        ``progress(done, total)`` while an .ims is written.

    Returns
    -------
    list of Path
        The files written, in this order per result: TIFF, .ims, CSV.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{vol.source.stem}_{vol.tag}"
    written: List[Path] = []
    for name, labels in results.items():
        if labels.shape != vol.data.shape:
            raise ValueError(f"'{name}' is {labels.shape}, the volume {vol.data.shape}")
        data = writable_labels(labels)
        if tiff:
            written.append(write_tiff(output_dir / f"{stem}_{name}.tif", data, vol))
        if ims:
            path = output_dir / f"{stem}_{name}.ims"
            write_ims(
                path,
                data,
                geometry=vol.geometry(name=f"{name} labels"),
                progress=progress,
            )
            written.append(path)
        if csv and tables is not None and name in tables:
            path = output_dir / f"{stem}_{name}.csv"
            tables[name].to_csv(path, index=False)
            written.append(path)
    if raw:
        written.append(write_tiff(output_dir / f"{stem}_raw.tif", vol.data, vol))
    return written


def writable_labels(labels: np.ndarray) -> np.ndarray:
    """Labels as uint16, or float32 (exact to 2^24) beyond 65535 objects."""
    if labels.max(initial=0) <= UINT16_MAX:
        return labels.astype(np.uint16, copy=False)
    return labels.astype(np.float32)


def write_tiff(path: Path, data: np.ndarray, vol: Volume) -> Path:
    """An ImageJ ``ZYX`` stack with the voxel size of *vol*."""
    tifffile.imwrite(
        path,
        data,
        imagej=True,
        resolution=(1.0 / vol.voxel_um[2], 1.0 / vol.voxel_um[1]),
        metadata={"spacing": vol.voxel_um[0], "unit": vol.unit, "axes": "ZYX"},
        compression="zlib",
    )
    return Path(path)
