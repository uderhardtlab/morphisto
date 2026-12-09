"""
src/ipad_batches.py
Crop batches repaired on the iPad, exchanged through a Google Drive folder.

The workstation selects masks and cuts their crop windows -- as the crop repair
widget does -- into a batch; the iPad app (``ipad_repair/``) repairs them and
writes the committed crops back; the workstation merges those into the
training crops (:mod:`crop_merge`)::

    <exchange>/batches/<batch>/
        batch.json                         source, voxel size, dataset range, windows
        crops/<window>_img.tif             crop windows: intensities ...
        crops/<window>_masks.tif           ... and the segmentation to repair
        repaired/<crop>_img.tif, _masks.tif, _meta.json   committed on the iPad
        status/<window>.json               done / skipped, one file per window

Every file has one writer -- the workstation writes ``batch.json`` and
``crops/``, the iPad ``repaired/`` and ``status/`` -- so the two never edit
the same file.  Used by ``notebooks/morphisto/E+_repair_labels.ipynb``.
"""

from __future__ import annotations

import json
import logging
import platform
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import tifffile

import crop_merge
from crop_merge import merge_repair_crops

logger = logging.getLogger(__name__)

EXCHANGE_DIR = Path('G:/My Drive/MORPHISTO repair')
BATCHES = 'batches'
BATCH_FILE = 'batch.json'
FORMAT_VERSION = 1


def _slug(text: str) -> str:
    return re.sub(r'[^A-Za-z0-9.-]+', '-', text).strip('-')[:40] or 'batch'


def _label_dtype(labels: np.ndarray):
    return np.uint16 if int(labels.max(initial=0)) <= np.iinfo(np.uint16).max else np.uint32


def export_batch(image: np.ndarray, labels: np.ndarray, selected_labels: Sequence[int],
                 provenance: Dict[str, Any], voxel_um: Sequence[float],
                 exchange_dir: Path = EXCHANGE_DIR, crop_size: int = 224,
                 include_connected: bool = True, name: Optional[str] = None,
                 roles: Optional[Mapping[int, str]] = None) -> Path:
    """Cut the crop windows of *selected_labels* into a new batch.

    Parameters
    ----------
    image, labels : np.ndarray
        The whole loaded volume (Z, Y, X) and its segmentation.
    selected_labels : sequence of int
        Masks to repair; one window per mask, sized and placed as the crop
        repair widget does (:func:`crop_repair_session.generate_crop_specs`).
    provenance : dict
        ``source``, ``source_path`` and ``source_range``
        (:func:`label_repair_panel.repair_provenance`), recorded with the
        batch and with every crop committed from it.
    voxel_um : (z, y, x)
        Voxel size, for the iPad's display.
    exchange_dir : Path
        The exchange folder (default: ``G:/My Drive/MORPHISTO repair``).
    roles : mapping of int to str, optional
        Why a mask is in the batch (``suspect``, ``random``, ``fix``, ...);
        each window records ``role`` = ``roles[primary_label]`` (``selected``
        when missing).  Without *roles* the windows carry no ``role``.

    Returns
    -------
    Path
        The batch folder.
    """
    from crop_repair_session import extract_crop, generate_crop_specs

    specs = generate_crop_specs(labels, [int(v) for v in selected_labels], crop_size=crop_size,
                                include_connected=include_connected)
    if not specs:
        raise ValueError('none of the selected masks is in the segmentation')
    stamp = datetime.now().strftime('%Y%m%d_%H%M')
    name = name or f"{stamp}_{_slug(Path(provenance['source_path']).stem)}"
    batches = Path(exchange_dir) / BATCHES
    folder, n = batches / name, 1
    while folder.exists():
        n += 1
        folder = batches / f'{name}_{n}'
    (folder / 'crops').mkdir(parents=True)
    (folder / 'repaired').mkdir()
    (folder / 'status').mkdir()

    windows = []
    for i, spec in enumerate(specs):
        window = f'w{i:03d}_l{spec.primary_label}'
        img, lbl = extract_crop(image, labels, spec)
        tifffile.imwrite(folder / 'crops' / f'{window}_img.tif', img, photometric='minisblack')
        tifffile.imwrite(folder / 'crops' / f'{window}_masks.tif', lbl.astype(_label_dtype(lbl)),
                         photometric='minisblack')
        entry = {'name': window, 'primary_label': spec.primary_label,
                 'connected_labels': spec.connected_labels,
                 'window_zyx': [spec.z_min, spec.z_max, spec.y_min, spec.y_max,
                                spec.x_min, spec.x_max],
                 'shape_zyx': list(img.shape)}
        if roles is not None:
            entry['role'] = roles.get(spec.primary_label, 'selected')
        windows.append(entry)
    batch = {'format': FORMAT_VERSION, 'name': folder.name,
             'created': datetime.now().isoformat(timespec='seconds'), 'host': platform.node(),
             'source': provenance['source'], 'source_path': provenance['source_path'],
             'source_range': [float(v) for v in provenance['source_range']],
             'dtype': str(image.dtype), 'voxel_um': [float(v) for v in voxel_um],
             'crop_size': crop_size, 'crops': windows}
    (folder / BATCH_FILE).write_text(json.dumps(batch, indent=2), encoding='utf-8')
    return folder


def _replaced(repaired: Path) -> Dict[str, str]:
    """``{earlier commit: later commit}`` -- commits of the earlier app, which
    re-committed a crop under a new name (sidecar ``supersedes``); a re-commit
    now replaces the crop in place."""
    out = {}
    for meta_path in Path(repaired).glob('*_meta.json'):
        try:
            old = json.loads(meta_path.read_text(encoding='utf-8')).get('supersedes')
        except (OSError, ValueError):
            continue
        if old:
            out[old] = meta_path.name[:-len('_meta.json')]
    return out


def list_batches(exchange_dir: Path = EXCHANGE_DIR) -> List[Dict[str, Any]]:
    """Every batch with its progress on the iPad, oldest first; ``repaired``
    counts committed crops (one per crop, however often it was committed)."""
    out = []
    for folder in sorted((Path(exchange_dir) / BATCHES).glob('*')):
        path = folder / BATCH_FILE
        if not path.is_file():
            continue
        batch = json.loads(path.read_text(encoding='utf-8'))
        states = []
        for status in (folder / 'status').glob('*.json'):
            try:
                states.append(json.loads(status.read_text(encoding='utf-8')).get('state'))
            except (OSError, ValueError):
                pass
        out.append({'name': folder.name, 'folder': folder, 'source': batch.get('source'),
                    'mode': batch.get('mode', 'crops'),
                    'created': batch.get('created'), 'windows': len(batch.get('crops', [])),
                    'done': states.count('done'), 'skipped': states.count('skipped'),
                    'repaired': len({p.name[:-len('_img.tif')]
                                     for p in (folder / 'repaired').glob('*_img.tif')}
                                    - set(_replaced(folder / 'repaired')))})
    return out


def format_batches(batches: List[Dict[str, Any]]) -> str:
    """The batch list as plain text."""
    if not batches:
        return 'no batches yet'
    lines = [f"{'batch':34s} {'windows':>7s} {'done':>5s} {'skipped':>8s} {'crops':>6s}  source"]
    for b in batches:
        lines.append(f"{b['name']:34s} {b['windows']:7d} {b['done']:5d} {b['skipped']:8d} "
                     f"{b['repaired']:6d}  {b['source']}")
    return '\n'.join(lines)


def import_repaired(exchange_dir: Path, target_dir: Path,
                    apply: bool = False) -> Dict[str, Dict[str, List[str]]]:
    """Merge the crops committed on the iPad, batch by batch, into *target_dir*
    (:func:`crop_merge.merge_repair_crops`: add only, safe to repeat).

    A crop committed again on the iPad keeps its name: if it was imported
    before, its files in *target_dir* are replaced (``'updated'``; its tick
    state and train/test side stay).  Duplicates from the earlier app, which
    re-committed under a new name (``supersedes``), are not imported, and the
    earlier one is unticked if it was imported (``excluded_crops.json``,
    "replaced by ...") -- not deleted.

    Returns
    -------
    dict
        ``{batch name: merge report}`` for every batch with committed crops;
        replaced commits are listed under ``'superseded'``.
    """
    from crop_training import load_excluded_crops, save_excluded_crops

    reports = {}
    for b in list_batches(exchange_dir):
        repaired = b['folder'] / 'repaired'
        if not b['repaired'] or b['mode'] == 'binary':      # masks to verify: not crops
            continue
        replaced_by = _replaced(repaired)
        report = merge_repair_crops(repaired, target_dir, apply=apply, skip=replaced_by,
                                    replace=True)
        report['superseded'] = sorted(replaced_by)
        imported_old = [n for n in replaced_by if (Path(target_dir) / f'{n}_img.tif').exists()]
        if apply and imported_old:
            excluded = load_excluded_crops(target_dir)
            excluded.update({n: f'replaced by {replaced_by[n]}' for n in imported_old})
            save_excluded_crops(target_dir, excluded)
        if apply:
            for name in report['added'] + report['updated']:
                _write_before_from_window(b['folder'], repaired, target_dir, name)
        reports[b['name']] = report
    return reports


def _write_before_from_window(batch_dir: Path, repaired: Path, target_dir: Path,
                              name: str) -> None:
    """Cut the masks before the repair of crop *name* from its window; never raises."""
    try:
        meta = json.loads((repaired / f'{name}_meta.json').read_text())
        z0, z1, y0, y1, x0, x1 = (int(b) for b in meta['bounds_zyx'])
        window = tifffile.imread(batch_dir / 'crops' / f"{meta['window']}_masks.tif")
        crop_merge.write_before_masks(target_dir, name, window[z0:z1, y0:y1, x0:x1])
    except Exception as exc:
        logger.warning('masks before repair of %s not written: %s', name, exc)
