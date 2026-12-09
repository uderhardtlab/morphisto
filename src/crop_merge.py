"""
src/crop_merge.py
Bring repair crops committed on another machine into the training crops folder.

Repairs made away from the workstation are committed into that machine's crops
folder; the folder is then copied over and merged here.  Merging only ever
adds:

- a crop the target does not have is copied with its sidecar (``_meta.json``);
- a crop the target already has, byte for byte, is skipped -- so merging a full
  copy of the target folder, or merging twice, is harmless;
- a crop the target has under the same name but with different content (e.g.
  repaired again elsewhere) is reported and left alone, never overwritten;
- unticking (``excluded_crops.json``) travels with the crops it adds; the
  target's other exclusions and its train/test split (``crop_split.json``) are
  not touched -- new crops get their side at the next slice preparation.

Used by the merge section of ``notebooks/morphisto/E+_repair_labels.ipynb``.
"""

from __future__ import annotations

import filecmp
import logging
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from crop_training import load_excluded_crops, save_excluded_crops

logger = logging.getLogger(__name__)

IMG, MASKS, META = '_img.tif', '_masks.tif', '_meta.json'

# Masks before the repair: a subfolder, because Cellpose training code clears
# or collects every ``*.tif`` of the crops folder itself.
BEFORE_DIR = 'before_repair'


def before_path(crops_dir: Path, name: str) -> Path:
    """Where the masks of crop *name* before its repair are kept."""
    return Path(crops_dir) / BEFORE_DIR / f'{name}{MASKS}'


def write_before_masks(crops_dir: Path, name: str, masks: np.ndarray) -> Optional[Path]:
    """Write the pre-repair *masks* of crop *name*; never raises.

    Returns the path written, or None after logging a warning when the write
    failed (the crop itself is then complete without it).
    """
    try:
        import tifffile
        from cell_segmentation import label_tiff_dtype

        path = before_path(crops_dir, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(str(path), np.asarray(masks).astype(label_tiff_dtype(masks)),
                         photometric='minisblack')
        return path
    except Exception as exc:
        logger.warning('masks before repair of %s not written: %s', name, exc)
        return None


def crop_files(crops_dir: Path) -> Dict[str, List[Path]]:
    """Every crop of *crops_dir* with its files: image, masks, sidecar
    (``_meta.json``) and masks before the repair -- those that exist, also of
    a crop whose image is gone -- by crop name.  The folder's crop list
    (``excluded_crops.json``), split (``crop_split.json``) and prepared
    slices (``cellpose_training/``) are not crop files."""
    crops_dir = Path(crops_dir)
    names = set()
    for suffix in (IMG, MASKS, META):
        names |= {p.name[:-len(suffix)] for p in crops_dir.glob(f'*{suffix}')}
    files = {}
    for name in sorted(names):
        paths = [crops_dir / f'{name}{s}' for s in (IMG, MASKS, META)]
        paths.append(before_path(crops_dir, name))
        files[name] = [p for p in paths if p.is_file()]
    return files


def delete_crops(crops_dir: Path) -> int:
    """Delete every crop of *crops_dir* with all its files (:func:`crop_files`);
    returns how many crops.  Ask before calling: there is no undo."""
    files = crop_files(crops_dir)
    for paths in files.values():
        for path in paths:
            path.unlink()
    return len(files)


def merge_repair_crops(source_dir: Path, target_dir: Path, apply: bool = False,
                       skip: Iterable[str] = (), replace: bool = False) -> Dict[str, List[str]]:
    """Merge the crops of *source_dir* into *target_dir* (see module doc).

    Parameters
    ----------
    source_dir : Path
        Crops folder copied from the other machine.
    target_dir : Path
        The training crops folder (``results/repair_training_crops``).
    apply : bool
        False (default) only reports what a merge would do.
    skip : iterable of str
        Crops to leave out (e.g. replaced by a later commit), reported as
        ``'skipped'``.
    replace : bool
        A crop under a known name with different content is a newer version
        of it (the iPad's commits): copy it over, reported as ``'updated'``
        (its tick state and train/test side stay).  Default: a conflict, left
        alone.

    Returns
    -------
    dict
        Crop names under ``'added'`` (to add, or added when *apply*),
        ``'present'`` (identical crop already there), ``'conflict'`` (same
        name, different content: left alone), ``'updated'`` (with *replace*),
        ``'incomplete'`` (image without masks: skipped), ``'skipped'`` and
        ``'excluded'`` (added crops that arrive unticked).
    """
    source_dir, target_dir = Path(source_dir), Path(target_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f'no such folder: {source_dir}')
    if source_dir.resolve() == target_dir.resolve():
        raise ValueError('source and target are the same folder')

    skip = set(skip)
    report: Dict[str, List[str]] = {k: [] for k in ('added', 'present', 'updated', 'conflict',
                                                    'incomplete', 'skipped', 'excluded')}
    for img in sorted(source_dir.glob(f'*{IMG}')):
        name = img.name[:-len(IMG)]
        if name in skip:
            report['skipped'].append(name)
            continue
        masks = source_dir / f'{name}{MASKS}'
        if not masks.exists():
            report['incomplete'].append(name)
            continue
        there = [target_dir / f'{name}{s}' for s in (IMG, MASKS)]
        if not any(p.exists() for p in there):
            report['added'].append(name)
        elif all(p.exists() and filecmp.cmp(src, p, shallow=False)
                 for src, p in zip((img, masks), there)):
            report['present'].append(name)
        else:
            report['updated' if replace else 'conflict'].append(name)

    unticked = load_excluded_crops(source_dir)
    report['excluded'] = [n for n in report['added'] if n in unticked]
    if apply and (report['added'] or report['updated']):
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in report['added'] + report['updated']:
            for suffix in (IMG, MASKS, META):
                src = source_dir / f'{name}{suffix}'
                if src.exists():
                    shutil.copy2(src, target_dir / src.name)
            _copy_before(source_dir, target_dir, name)
        if report['excluded']:
            excluded = load_excluded_crops(target_dir)
            excluded.update({n: unticked[n] for n in report['excluded']})
            save_excluded_crops(target_dir, excluded)
    return report


def _copy_before(source_dir: Path, target_dir: Path, name: str) -> None:
    """Copy the before-repair masks of crop *name*, when present; never raises."""
    try:
        src = before_path(source_dir, name)
        if src.exists():
            dst = before_path(target_dir, name)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    except Exception as exc:
        logger.warning('masks before repair of %s not copied: %s', name, exc)


def format_merge_report(report: Dict[str, List[str]], applied: bool) -> str:
    """Plain-text account of a merge (or of a preview)."""
    verb = 'added' if applied else 'to add'
    lines = [('Merged' if applied else 'Preview (nothing changed)') + ': '
             f"{len(report['added'])} {verb}, {len(report.get('updated', []))} "
             f"{'updated' if applied else 'to update'}, {len(report['present'])} already present, "
             f"{len(report['conflict'])} conflicting, {len(report['incomplete'])} incomplete"]
    sections = [('added' if applied else 'to add', report['added']),
                ('committed again: ' + ('replaced' if applied else 'to replace'),
                 report.get('updated', [])),
                ('arrive unticked', report['excluded']),
                ('conflict -- same name, different content, left alone', report['conflict']),
                ('incomplete -- no masks file, skipped', report['incomplete']),
                ('replaced by a later commit, not imported', report.get('skipped', []))]
    for title, names in sections:
        if names:
            lines.append(f'  {title}:')
            lines.extend(f'    {n}' for n in names)
    return '\n'.join(lines)
