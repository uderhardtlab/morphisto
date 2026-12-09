"""Label changes of the repaired training crops, as ledger rows.

A repaired crop is the cleanest evidence of which E labels were wrong: the
user looked at every label of it, so a label left unchanged is a true
negative.  :func:`crop_pairs` pairs each crop's masks after repair with the
masks before repair, :func:`crop_rows` diffs them with
:func:`label_diff.diff`, and :func:`write_crops_ledger` writes the table in
the CSV convention of :mod:`label_ledger`.

Where the *before* masks come from, in this order:

1. ``<crops>/before_repair/<name>_masks.tif`` (:func:`crop_merge.before_path`);
2. the exchange batch named by the crop meta (``batch`` and ``window``):
   ``<exchange>/batches/<batch>/crops/<window>_masks.tif`` cut by the meta
   ``bounds_zyx`` (the crop bounds inside the window).

A crop with neither, an unreadable file, an exchange folder that is not
reachable, or before and after volumes of different shape is skipped with a
warning.  :func:`scan_crops` returns ``(pairs, skipped)``; :func:`crop_pairs`
returns the pairs only.

Rows are the diff rows plus one row per unchanged before label
(``kind='unchanged'``; ``iou`` is NaN there, the pair is known only to pass
the diff IoU threshold) with the columns ``crop``, ``sample``,
``stage='E-crop'`` and ``interior``: True when no label of the row's group
(before and after ids) touches any of the six faces of the crop.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage

import crop_merge
import label_diff

logger = logging.getLogger(__name__)

STAGE = "E-crop"
LEDGER_NAME = "crops_ledger.csv"
DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "results" / "label_suspects"
_ID_COLUMNS = ("before_ids", "after_ids")
Spacing = Tuple[float, float, float]


@dataclass(eq=False)
class CropPair:
    """One repaired crop: its masks before and after the repair.

    Attributes
    ----------
    name : str
        Crop name (file stem without ``_img``).
    img : Path
        The crop image file.
    before, after : np.ndarray
        Label volumes (Z, Y, X) of identical shape.
    meta : dict
        The crop meta JSON (empty when it has none).
    spacing : tuple of float or None
        Voxel size (z, y, x) in um: meta ``voxel_um``, else the exchange
        batch's, else None.
    sample : str
        Meta ``source_path``, else ``source``, else ``'unknown'``.
    """

    name: str
    img: Path
    before: np.ndarray
    after: np.ndarray
    meta: dict
    spacing: Optional[Spacing]
    sample: str


def crop_pairs(crops_dir: Path, exchange_dir: Optional[Path] = None) -> List[CropPair]:
    """The usable crops of *crops_dir*; see :func:`scan_crops`."""
    return scan_crops(crops_dir, exchange_dir)[0]


def scan_crops(
    crops_dir: Path, exchange_dir: Optional[Path] = None
) -> Tuple[List[CropPair], int]:
    """Pair every crop of *crops_dir* with its masks before repair.

    Parameters
    ----------
    crops_dir : Path
        Folder with ``<name>_img.tif``, ``<name>_masks.tif`` and
        ``<name>_meta.json``.
    exchange_dir : Path, optional
        Exchange folder holding ``batches/``; default
        ``ipad_batches.EXCHANGE_DIR``.

    Returns
    -------
    pairs : list of CropPair
        In name order.
    skipped : int
        Crops left out (no before masks, unreadable file, unreachable
        exchange, shape mismatch); each logged as a warning.
    """
    crops_dir = Path(crops_dir)
    if exchange_dir is None:
        import ipad_batches

        exchange_dir = ipad_batches.EXCHANGE_DIR
    batch_voxels: Dict[str, Optional[Spacing]] = {}
    pairs: List[CropPair] = []
    skipped = 0
    for img in sorted(crops_dir.glob("*_img.tif")):
        name = img.name[: -len("_img.tif")]
        try:
            pair = _load_pair(crops_dir, name, img, Path(exchange_dir), batch_voxels)
        except (OSError, ValueError, KeyError, TypeError) as error:
            logger.warning("crop %s skipped: %s", name, error)
            pair = None
        if pair is None:
            skipped += 1
        else:
            pairs.append(pair)
    logger.info("crop ledger: %d pairs, %d skipped", len(pairs), skipped)
    return pairs, skipped


def _load_pair(
    crops_dir: Path,
    name: str,
    img: Path,
    exchange_dir: Path,
    batch_voxels: Dict[str, Optional[Spacing]],
) -> Optional[CropPair]:
    meta_path = crops_dir / f"{name}_meta.json"
    meta = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    after = tifffile.imread(str(crops_dir / f"{name}{crop_merge.MASKS}"))
    before_file = crop_merge.before_path(crops_dir, name)
    if before_file.is_file():
        before = tifffile.imread(str(before_file))
    elif meta.get("batch") and meta.get("window"):
        before = _window_cut(exchange_dir, meta)
    else:
        logger.warning("crop %s skipped: no masks before repair", name)
        return None
    if before.shape != after.shape:
        logger.warning(
            "crop %s skipped: before %s and after %s differ in shape",
            name,
            before.shape,
            after.shape,
        )
        return None
    spacing = _as_spacing(meta.get("voxel_um"))
    if spacing is None and meta.get("batch"):
        batch = str(meta["batch"])
        if batch not in batch_voxels:
            batch_voxels[batch] = _batch_spacing(exchange_dir, batch)
        spacing = batch_voxels[batch]
    sample = str(meta.get("source_path") or meta.get("source") or "unknown")
    return CropPair(name, img, before, after, meta, spacing, sample)


def _batch_folder(exchange_dir: Path, batch: str) -> Path:
    import ipad_batches

    return exchange_dir / ipad_batches.BATCHES / batch


def _window_cut(exchange_dir: Path, meta: dict) -> np.ndarray:
    """The original masks of the crop window cut to the crop bounds."""
    folder = _batch_folder(exchange_dir, str(meta["batch"])) / "crops"
    path = folder / f"{meta['window']}{crop_merge.MASKS}"
    if not path.is_file():
        raise OSError(f"window masks not reachable: {path}")
    z0, z1, y0, y1, x0, x1 = (int(v) for v in meta["bounds_zyx"])
    return np.asarray(tifffile.imread(str(path)))[z0:z1, y0:y1, x0:x1]


def _batch_spacing(exchange_dir: Path, batch: str) -> Optional[Spacing]:
    import ipad_batches

    path = _batch_folder(exchange_dir, batch) / ipad_batches.BATCH_FILE
    try:
        return _as_spacing(json.loads(path.read_text(encoding="utf-8"))["voxel_um"])
    except (OSError, ValueError, KeyError):
        return None


def _as_spacing(value: object) -> Optional[Spacing]:
    try:
        z, y, x = (float(v) for v in value)  # type: ignore[union-attr]
    except (TypeError, ValueError):
        return None
    return (z, y, x)


def crop_rows(pairs: Sequence[CropPair]) -> pd.DataFrame:
    """Diff rows of every pair plus one ``unchanged`` row per unchanged label.

    Parameters
    ----------
    pairs : sequence of CropPair

    Returns
    -------
    pd.DataFrame
        Columns ``crop, sample, stage`` + ``label_diff.COLUMNS`` +
        ``interior``; ``before_ids`` / ``after_ids`` are sorted int lists,
        ``bbox`` a tuple (z0, z1, y0, y1, x0, x1).
    """
    columns = ["crop", "sample", "stage"] + label_diff.COLUMNS + ["interior"]
    frames = [_pair_rows(pair) for pair in pairs]
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame(columns=columns)
    return pd.concat(frames, ignore_index=True)[columns]


def _pair_rows(pair: CropPair) -> pd.DataFrame:
    changes, id_map = label_diff.diff(pair.before, pair.after)
    boxes_before = _boxes(pair.before)
    boxes_after = _boxes(pair.after)
    unchanged = _unchanged_rows(pair.before, id_map, boxes_before)
    rows = pd.concat(
        [changes, pd.DataFrame(unchanged, columns=label_diff.COLUMNS)],
        ignore_index=True,
    )
    shape = pair.before.shape
    rows["interior"] = [
        all(_interior(boxes_before.get(i), shape) for i in b)
        and all(_interior(boxes_after.get(i), shape) for i in a)
        for b, a in zip(rows["before_ids"], rows["after_ids"])
    ]
    rows.insert(0, "stage", STAGE)
    rows.insert(0, "sample", pair.sample)
    rows.insert(0, "crop", pair.name)
    return rows


def _boxes(volume: np.ndarray) -> Dict[int, Tuple[slice, ...]]:
    """Label id -> bounding-box slices, one ``find_objects`` pass."""
    found = ndimage.find_objects(volume.astype(np.int64, copy=False))
    return {i + 1: box for i, box in enumerate(found) if box is not None}


def _interior(box: Optional[Tuple[slice, ...]], shape: Tuple[int, ...]) -> bool:
    """True when the box touches none of the six faces of the volume."""
    if box is None:
        return True
    return all(s.start > 0 and s.stop < n for s, n in zip(box, shape))


def _unchanged_rows(
    before: np.ndarray, id_map: Dict[int, int], boxes: Dict[int, Tuple[slice, ...]]
) -> List[dict]:
    rows = []
    for old in sorted(id_map):
        box = boxes[old]
        mask = before[box] == old
        centre = [
            float(c) + s.start for c, s in zip(ndimage.center_of_mass(mask), box)
        ]
        rows.append(
            {
                "kind": "unchanged",
                "before_ids": [int(old)],
                "after_ids": [int(id_map[old])],
                "centre_z": centre[0],
                "centre_y": centre[1],
                "centre_x": centre[2],
                "bbox": tuple(v for s in box for v in (s.start, s.stop)),
                "before_voxels": int(mask.sum()),
                "after_voxels": int(mask.sum()),
                "iou": float("nan"),
                "class_before": None,
                "class_after": None,
            }
        )
    return rows


def write_crops_ledger(rows: pd.DataFrame, root: Path = DEFAULT_ROOT) -> Path:
    """Write *rows* to ``<root>/crops_ledger.csv`` (folder created).

    Id lists and ``bbox`` are space-joined, as in :mod:`label_ledger`.

    Returns
    -------
    Path
        The CSV written.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    table = rows.copy()
    for col in _ID_COLUMNS + ("bbox",):
        table[col] = table[col].map(lambda ids: " ".join(str(int(i)) for i in ids))
    path = root / LEDGER_NAME
    table.to_csv(path, index=False)
    logger.info("crop ledger: %d rows -> %s", len(table), path)
    return path
