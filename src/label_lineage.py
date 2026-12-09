"""Label lineage: which exported label file was made from which.

Every exported label file gets a small ``<stem>_lineage.json`` beside it
(:func:`write`): its stage, the label file it was made from, its
classification table, the ids a step removed in bulk by reason
(:class:`Removals`) and the ``id_floor`` -- the largest id used anywhere in
the chain so far, so that later steps never reuse an id.  Notebook E's
automatic labels are saved once, named by a hash of their content
(:func:`save_root`), and are the root of every chain.

The sidecars are plain JSON next to the TIFFs; none of the readers of the
label folders match their names.  Writing never raises: a lineage that
cannot be written must not lose the export it describes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import socket
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

FORMAT = 1
STAGES = ('E-auto', 'E-repair', 'F', 'G')
REASONS = ('tissue_mask', 'unclassified', 'size_filter')
LINEAGE_SUFFIX = '_lineage.json'
SLAB_VOXELS = 1 << 24      # voxels cast to int32 at a time when hashing


def lineage_path(label_path: Path) -> Path:
    """The sidecar of *label_path*: ``<stem>_lineage.json`` beside it."""
    label_path = Path(label_path)
    return label_path.with_name(label_path.stem + LINEAGE_SUFFIX)


class Removals:
    """Ids a step removed in bulk, collected by reason (see ``REASONS``)."""

    def __init__(self) -> None:
        self._ids: Dict[str, set] = {reason: set() for reason in REASONS}

    def add(self, reason: str, ids: Iterable[int]) -> None:
        """Record *ids* as removed for *reason*; ValueError for an unknown reason."""
        if reason not in self._ids:
            raise ValueError(f'unknown removal reason {reason!r}; use one of {REASONS}')
        self._ids[reason].update(int(i) for i in np.asarray(list(ids)).ravel())

    def as_dict(self) -> Dict[str, List[int]]:
        """Sorted, unique ids per reason (every reason present)."""
        return {reason: sorted(ids) for reason, ids in self._ids.items()}


def write(label_path: Path, stage: str, input_path: Optional[Path], *,
          id_floor: int, classes: Optional[Path] = None,
          removed: Optional[Mapping[str, Iterable[int]]] = None,
          sample: Optional[str] = None) -> Optional[Path]:
    """Write the lineage sidecar of *label_path*; None (and a warning) on any failure.

    Parameters
    ----------
    label_path : Path
        The exported label file.
    stage : str
        One of ``STAGES``.
    input_path : Path or None
        The label file this one was made from (None for a root).
    id_floor : int
        Largest id used anywhere in the chain so far.
    classes : Path, optional
        Classification table of this file.
    removed : mapping, optional
        Ids removed in bulk by reason (``Removals.as_dict()``).
    sample : str, optional
        Sample name.
    """
    try:
        if stage not in STAGES:
            raise ValueError(f'unknown stage {stage!r}; use one of {STAGES}')
        bulk = Removals()
        for reason, ids in (removed or {}).items():
            bulk.add(reason, ids)
        record: Dict[str, Any] = {
            'format': FORMAT,
            'stage': stage,
            'labels': str(label_path),
            'input': None if input_path is None else str(input_path),
            'classes': None if classes is None else str(classes),
            'removed': bulk.as_dict(),
            'id_floor': int(id_floor),
            'sample': sample,
            'created': datetime.now().isoformat(timespec='seconds'),
            'host': socket.gethostname(),
        }
        path = lineage_path(label_path)
        path.write_text(json.dumps(record, indent=1), encoding='utf-8')
        return path
    except Exception as error:
        logger.warning('lineage of %s not written: %s', label_path, error)
        return None


def read(label_path: Path) -> Optional[dict]:
    """The lineage of *label_path*, or None without a sidecar or with a broken one."""
    try:
        record = json.loads(lineage_path(label_path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def id_floor_of(label_path: Optional[Path], labels: np.ndarray) -> int:
    """Largest id in the chain: the larger of *labels*' maximum and the
    ``id_floor`` of the lineage of *label_path* (when it has one)."""
    floor = int(labels.max()) if labels.size else 0
    record = read(label_path) if label_path is not None else None
    if record is not None:
        try:
            floor = max(floor, int(record.get('id_floor', 0)))
        except (TypeError, ValueError):
            pass
    return floor


def labels_sha1(labels: np.ndarray) -> str:
    """SHA-1 of *labels* as int32 C-order bytes, cast in Z slabs, so
    one volume hashes alike whatever its integer dtype."""
    digest = hashlib.sha1()
    per_plane = max(1, int(np.prod(labels.shape[1:], dtype=np.int64)))
    step = max(1, SLAB_VOXELS // per_plane)
    for z in range(0, labels.shape[0], step):
        slab = np.ascontiguousarray(labels[z:z + step], dtype=np.int32)
        digest.update(slab.tobytes())
    return digest.hexdigest()


def ledger_dir(workspace: Path) -> Path:
    """The ``label_ledger`` folder of *workspace* (not created).

    Always the workspace of the sample at hand (:func:`sample_workspace`),
    never the persisted one every notebook shares: that names whichever
    sample was opened last.
    """
    import workspace as workspaces

    return workspaces.output_dir_for(workspace, LEDGER_FOLDER)


def sample_workspace(path: Path) -> Path:
    """Workspace of a label file: the folder holding its stage folder
    (``STAGE_FOLDERS``), or, for a file anywhere else (a flat legacy
    folder), its own folder."""
    folder = Path(path).parent
    return folder.parent if folder.name in STAGE_FOLDERS else folder


def save_root(labels: np.ndarray, sample: str, folder: Path) -> Path:
    """Save notebook E's automatic *labels* once as
    ``<sample>_E-auto_<sha1[:8]>.tif`` in *folder* with their lineage
    (stage ``E-auto``); an existing file is returned untouched."""
    import tifffile
    from cell_segmentation import label_tiff_dtype

    folder = Path(folder)
    path = folder / f'{sample}_E-auto_{labels_sha1(labels)[:8]}.tif'
    if path.is_file():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, labels.astype(label_tiff_dtype(labels), copy=False),
                     compression='zlib', photometric='minisblack')
    write(path, 'E-auto', None, id_floor=int(labels.max()) if labels.size else 0,
          sample=sample)
    return path


def write_e_export(label_path: Path, *, input_path: Path, classes_path: Path,
                   removals: Optional[Removals], tissue_panel: Any,
                   unclassified: Sequence[int], id_floor: int,
                   labels: np.ndarray) -> Optional[Path]:
    """Write the lineage of notebook F's repaired labels; never raises.

    Ids the tissue mask took out of the panel (in ``tissue_panel.source``,
    not in ``tissue_panel.labels``) are recorded as ``tissue_mask``, the
    other *unclassified* ids as ``unclassified``, and the size filter's
    from *removals*.  ``id_floor`` is the larger of *id_floor* and the
    largest id of *labels*.

    Parameters
    ----------
    label_path : Path
        The exported repaired labels.
    input_path : Path
        The label file F was loaded from.
    classes_path : Path
        The exported classification table.
    removals : Removals or None
        Bulk removals collected during the session (size filter).
    tissue_panel : object or None
        Tissue mask panel (``source`` and ``labels`` volumes) or None.
    unclassified : sequence of int
        Ids deleted as unclassified (including those masked out).
    id_floor : int
        Largest id of the chain before this export.
    labels : np.ndarray
        The exported label volume.

    Returns
    -------
    Path or None
        The sidecar, or None when it could not be written.
    """
    try:
        from interactive_classifier import _parallel_unique_labels

        masked: set = set()
        source = getattr(tissue_panel, 'source', None)
        kept = getattr(tissue_panel, 'labels', None)
        if source is not None and kept is not None and source is not kept:
            masked = (set(_parallel_unique_labels(source).tolist())
                      - set(_parallel_unique_labels(kept).tolist()))
        removed = removals.as_dict() if removals is not None else {}
        removed = dict(removed)
        removed['tissue_mask'] = sorted(set(removed.get('tissue_mask', ())) | masked)
        removed['unclassified'] = sorted(
            set(removed.get('unclassified', ()))
            | ({int(i) for i in unclassified} - masked))
        top = int(labels.max()) if labels.size else 0
        return write(label_path, 'F', input_path, id_floor=max(int(id_floor), top),
                     classes=classes_path, removed=removed)
    except Exception as error:
        logger.warning('lineage of %s not written: %s', label_path, error)
        return None


# --- chains -----------------------------------------------------------------

REPAIRED_SUFFIX = '_repaired_nuclei'
CLASSES_SUFFIX = '_classification.csv'
E_FOLDER = 'E_nuclear_segmentation'
F_FOLDER = 'F_nuclear_classification'
G_FOLDER = 'G_cell_segmentation'
LEDGER_FOLDER = 'label_ledger'
STAGE_FOLDERS = (E_FOLDER, F_FOLDER, G_FOLDER, LEDGER_FOLDER)
_E_REPAIR_TAG = re.compile(r'(?:^|_)repaired[^_]*_\d{8}_\d{6}$')


@dataclass
class ChainFile:
    """One label file of a chain: its path, stage (see ``STAGES``) and, for
    F and G files, the classification table beside it."""

    path: Path
    stage: str
    classes: Optional[Path] = None


@dataclass
class Chain:
    """The ordered label files of one sample, root first.

    ``image`` (the nuclei image the root was segmented from, with its
    ``channel``) and ``flows`` (E's ``_flows_checkpoint.npz``) are optional
    and set by the panel that shows the chain; so is ``spacing``, the voxel
    size ``(z, y, x)`` in um.
    """

    sample: str
    files: List[ChainFile]
    image: Optional[Path] = None
    channel: Optional[int] = None
    flows: Optional[Path] = None
    spacing: Optional[Tuple[float, float, float]] = None

    @property
    def root_stage(self) -> str:
        """Stage of the first file."""
        return self.files[0].stage

    def save(self, path: Path) -> None:
        """Write the chain as JSON (paths as strings)."""
        def text(value: Optional[Path]) -> Optional[str]:
            return None if value is None else str(value)

        record = {
            'format': FORMAT,
            'sample': self.sample,
            'image': text(self.image),
            'channel': self.channel,
            'flows': text(self.flows),
            'spacing': None if self.spacing is None else list(self.spacing),
            'files': [{'path': str(f.path), 'stage': f.stage,
                       'classes': text(f.classes)} for f in self.files],
        }
        Path(path).write_text(json.dumps(record, indent=1), encoding='utf-8')

    @classmethod
    def load(cls, path: Path) -> 'Chain':
        """Read a chain written by :meth:`save`."""
        record = json.loads(Path(path).read_text(encoding='utf-8'))

        def where(value: Optional[str]) -> Optional[Path]:
            return None if value is None else Path(value)

        files = [ChainFile(Path(f['path']), f['stage'], where(f.get('classes')))
                 for f in record['files']]
        channel = record.get('channel')
        spacing = record.get('spacing')
        return cls(record['sample'], files, where(record.get('image')),
                   None if channel is None else int(channel),
                   where(record.get('flows')),
                   None if spacing is None else tuple(float(v) for v in spacing))


def _stage_of(path: Path) -> str:
    """Stage guessed from the folder (and, in E, the layer tag) of *path*."""
    folder = Path(path).parent.name
    if folder == G_FOLDER:
        return 'G'
    if folder == E_FOLDER:
        return 'E-repair' if _E_REPAIR_TAG.search(Path(path).stem) else 'E-auto'
    if folder == LEDGER_FOLDER:
        return 'E-auto'
    return 'F'


def _classes_beside(path: Path, stage: str) -> Optional[Path]:
    """The ``_classification.csv`` beside an F or G file, when it exists."""
    if stage not in ('F', 'G') or not path.stem.endswith(REPAIRED_SUFFIX):
        return None
    table = path.with_name(path.stem[:-len(REPAIRED_SUFFIX)] + CLASSES_SUFFIX)
    return table if table.is_file() else None


def _chain_file(path: Path, stage: Optional[str] = None) -> ChainFile:
    stage = stage or _stage_of(path)
    return ChainFile(path, stage, _classes_beside(path, stage))


def _sample_of(root: Path, record: Optional[dict]) -> str:
    sample = record.get('sample') if record else None
    return str(sample) if sample else root.stem


def chain_from_lineage(last: Path) -> Optional[Chain]:
    """Follow the ``input`` links from *last* back to a file without lineage
    or without input; None when *last* has no lineage."""
    last = Path(last)
    record = read(last)
    if record is None:
        return None
    files: List[ChainFile] = []
    seen = set()
    path = last
    while record is not None and path not in seen:
        seen.add(path)
        classes = record.get('classes')
        stage = record.get('stage')
        files.append(ChainFile(path, stage if stage in STAGES else _stage_of(path),
                               None if classes is None else Path(classes)))
        source = record.get('input')
        if source is None:
            break
        path = Path(source)
        record = read(path)
        if record is None:
            files.append(_chain_file(path))
    files.reverse()
    root_record = read(files[0].path)
    return Chain(_sample_of(files[0].path, root_record), files)


def _normalised(path: Path) -> str:
    """Stem without ``_repaired_nuclei``, named as F names its exports."""
    stem = path.stem
    if stem.endswith(REPAIRED_SUFFIX):
        stem = stem[:-len(REPAIRED_SUFFIX)]
    return stem.replace('_labels', '').replace('_nuclei', '')


def _candidates(workspace: Path, legacy_dirs: Sequence[Path]) -> List[ChainFile]:
    """Label files that can be in a chain (the folders only, no subfolders)."""
    workspace = Path(workspace)
    found: List[ChainFile] = []
    plan = [(workspace / E_FOLDER, '*.tif', None),
            (workspace / LEDGER_FOLDER, '*_E-auto_*.tif', 'E-auto'),
            (workspace / F_FOLDER, '*' + REPAIRED_SUFFIX + '.tif', 'F'),
            (workspace / G_FOLDER, '*' + REPAIRED_SUFFIX + '.tif', 'G')]
    plan += [(Path(d), '*' + REPAIRED_SUFFIX + '.tif', 'F') for d in legacy_dirs]
    for folder, pattern, stage in plan:
        if folder.is_dir():
            found += [_chain_file(p, stage) for p in sorted(folder.glob(pattern))
                      if p.is_file()]
    return found


def _parent_of(child: ChainFile, pool: Sequence[ChainFile]) -> Optional[ChainFile]:
    """The candidate *child* was made from: by name, or for G the newest F
    export older than it."""
    if child.stage == 'G':
        stamp = child.path.stat().st_mtime
        older = [c for c in pool if c.stage == 'F' and c.path.stat().st_mtime < stamp]
        return max(older, key=lambda c: c.path.stat().st_mtime, default=None)
    own = child.path.stem
    if own.endswith(REPAIRED_SUFFIX):
        own = own[:-len(REPAIRED_SUFFIX)]
    best: Optional[ChainFile] = None
    best_name = ''
    for cand in pool:
        name = _normalised(cand.path)
        if cand.stage == 'G' or not own.startswith(name + '_'):
            continue
        if len(name) > len(best_name):
            best, best_name = cand, name
    return best


def infer_chain(workspace: Path, last: Path,
                legacy_dirs: Sequence[Path] = ()) -> Chain:
    """Chain ending at *last*, inferred from the file names of the
    workspace folders (for exports made without lineage).

    Candidates are the files of ``E_nuclear_segmentation`` (``*.tif``),
    ``*_repaired_nuclei.tif`` of ``F_nuclear_classification``,
    ``G_cell_segmentation`` and *legacy_dirs*, and ``*_E-auto_*.tif`` of
    ``label_ledger``; subfolders (other samples) are not looked at.  The
    parent of a file is the candidate whose name, normalised as F names its
    exports, is the longest prefix of its own (at an underscore); the parent
    of a G file is the newest F export older than it.
    """
    last = Path(last)
    pool = _candidates(workspace, legacy_dirs)
    start = next((c for c in pool if c.path == last), None) or _chain_file(last)
    files = [start]
    while True:
        parent = _parent_of(files[-1], pool)
        if parent is None or any(parent.path == f.path for f in files):
            break
        files.append(parent)
    files.reverse()
    return Chain(_sample_of(files[0].path, read(files[0].path)), files)


def find_chain(workspace: Path, last: Path,
               legacy_dirs: Sequence[Path] = ()) -> Chain:
    """The chain ending at *last*: from its lineage when it has one, else
    inferred from file names (:func:`infer_chain`)."""
    return chain_from_lineage(last) or infer_chain(workspace, last, legacy_dirs)
