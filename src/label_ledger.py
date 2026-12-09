"""The correction ledger of one sample: every change along its chain of label
files, traced back to the root labels it started from.

:func:`build` diffs each consecutive pair of a :class:`label_lineage.Chain`
with :func:`label_diff.diff` and adds four columns to every change row:

* ``step`` -- position of the later file in the chain; ``stage`` its stage.
* ``reason`` -- for ``deleted`` rows, why the label went: the later file's
  lineage lists bulk removals (``tissue_mask``, ``unclassified``,
  ``size_filter``); a deletion it does not list is ``review``; without a
  lineage every deletion is ``unknown``.  Empty for every other kind.
* ``root_ids`` -- the labels of the root file the row goes back to:
  unchanged ids inherit their predecessor's roots through ``id_map``, and
  every label a change produced inherits the roots of all the labels it was
  made from.  ``added`` labels have none.

The **root** is the last file of the chain's leading run of ``E-auto`` files
(raw Cellpose -> refined: the refined labels, the ones the user reviewed);
the first file when the chain does not start with ``E-auto``.  Files before
the root are never loaded: their steps keep their numbers but have no rows
and an empty ``id_map``.  ``Ledger.root_index`` / ``Ledger.root_file`` name
it.

:func:`best_known` paints the root labels removed only in bulk back into the
last file -- the volume repair windows are cut from.  At most two label
volumes are held at a time.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
import tifffile

import label_diff
import label_lineage
from label_lineage import Chain, ChainFile

logger = logging.getLogger(__name__)

FORMAT = 1
AUTO_STAGE = "E-auto"
BULK_REASONS = ("tissue_mask", "unclassified", "unknown")
SLAB = 16

COLUMNS = ["step", "stage", "kind", "reason", "root_ids"] + [
    c for c in label_diff.COLUMNS if c != "kind"
]
_ID_COLUMNS = ("root_ids", "before_ids", "after_ids")
_TEXT_COLUMNS = ("stage", "kind", "reason", "bbox", "class_before", "class_after")

Roots = Dict[int, Tuple[int, ...]]


@dataclass(eq=False)
class Ledger:
    """The changes of one chain and the unchanged ids of every step.

    Attributes
    ----------
    chain : Chain
        The label files in order; the root is ``chain.files[root_index]``.
    rows : pd.DataFrame
        One row per change, columns ``COLUMNS``; ``root_ids``,
        ``before_ids`` and ``after_ids`` are sorted lists of int, ``bbox`` a
        tuple ``(z0, z1, y0, y1, x0, x1)``.  ``root_ids`` are ids of the
        root file.
    id_maps : list of dict of int to int
        Per step (``id_maps[step - 1]``) the unchanged 1 -> 1 pairs, earlier
        file id -> later file id; empty for the steps up to the root.
    n_root_labels : int
        Number of labels in the root file.
    """

    chain: Chain
    rows: pd.DataFrame
    id_maps: List[Dict[int, int]]
    n_root_labels: int = 0

    @property
    def root_index(self) -> int:
        """Position of the root file in the chain: the last file of the
        leading run of ``E-auto`` files, else 0."""
        return _root_index(self.chain)

    @property
    def root_file(self) -> ChainFile:
        """The root file; :func:`best_known` needs its labels as *root*."""
        return self.chain.files[self.root_index]

    def _unchanged_chains(self) -> Dict[int, int]:
        """Root id -> last file id of every root that reaches the last file
        through ``id_map`` at every step after the root."""
        current: Optional[Dict[int, int]] = None
        for id_map in self.id_maps[self.root_index :]:
            if current is None:
                current = dict(id_map)
            else:
                current = {r: id_map[i] for r, i in current.items() if i in id_map}
        return current or {}

    def unchanged_roots(self) -> np.ndarray:
        """Root ids that reach the last file through ``id_map`` at every step.

        Reclassified labels keep their geometry and count as unchanged.
        Empty when the root is the last file (no step was diffed).
        """
        return np.array(sorted(self._unchanged_chains()), dtype=np.int64)

    def bulk_removed_roots(self) -> np.ndarray:
        """Root ids of ``deleted`` rows removed in bulk (``BULK_REASONS``)."""
        bulk = self.rows[
            (self.rows["kind"] == "deleted") & self.rows["reason"].isin(BULK_REASONS)
        ]
        found = {int(r) for ids in bulk["root_ids"] for r in ids}
        return np.array(sorted(found), dtype=np.int64)

    def fixed_ids(self) -> np.ndarray:
        """Ids of the last file that are not the end of an unchanged root.

        Pieces, merged, reshaped, redrawn and added labels, whatever step
        changed them; together with the ends of :meth:`unchanged_roots` they
        are every label of the last file.  Empty when the root is the last
        file.
        """
        last_step = len(self.id_maps)
        if last_step <= self.root_index:
            return np.zeros(0, np.int64)
        last_ids = set(self.id_maps[-1].values())
        for ids in self.rows.loc[self.rows["step"] == last_step, "after_ids"]:
            last_ids.update(int(i) for i in ids)
        fixed = last_ids - set(self._unchanged_chains().values())
        return np.array(sorted(fixed), dtype=np.int64)

    def save(self, folder: Path) -> Dict[str, Path]:
        """Write ``<sample>_chain.json``, ``<sample>_ledger.csv`` and
        ``<sample>_ledger.json`` (per-step id maps, root label count).

        Parameters
        ----------
        folder : Path
            Target folder (created when missing), normally the workspace's
            ``label_ledger``.

        Returns
        -------
        dict of str to Path
            Keys ``chain``, ``ledger`` and ``meta``.
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        paths = _paths(folder, self.chain.sample)
        self.chain.save(paths["chain"])
        table = self.rows.copy()
        for col in _ID_COLUMNS + ("bbox",):
            table[col] = table[col].map(lambda ids: " ".join(str(int(i)) for i in ids))
        table.to_csv(paths["ledger"], index=False)
        meta = {
            "format": FORMAT,
            "sample": self.chain.sample,
            "n_root_labels": int(self.n_root_labels),
            "id_maps": [
                {
                    "before": [int(b) for b in id_map],
                    "after": [int(a) for a in id_map.values()],
                }
                for id_map in self.id_maps
            ],
        }
        paths["meta"].write_text(json.dumps(meta), encoding="utf-8")
        logger.info(
            "ledger of %s saved: %d rows in %s", self.chain.sample, len(table), folder
        )
        return paths

    @classmethod
    def load(cls, folder: Path, sample: str) -> "Ledger":
        """Read a ledger written by :meth:`save`.

        Parameters
        ----------
        folder : Path
            Folder holding the three files.
        sample : str
            Sample name, the prefix of the file names.

        Returns
        -------
        Ledger
            With list columns as int lists, ``bbox`` as tuples, empty
            reasons as ``""``, unknown classes as None and int-keyed id maps.
        """
        paths = _paths(Path(folder), sample)
        chain = Chain.load(paths["chain"])
        table = pd.read_csv(
            paths["ledger"], dtype={c: str for c in _ID_COLUMNS + _TEXT_COLUMNS}
        )
        for col in _ID_COLUMNS:
            table[col] = table[col].map(_int_list)
        table["bbox"] = table["bbox"].map(lambda text: tuple(_int_list(text)))
        table["reason"] = table["reason"].fillna("")
        meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
        id_maps = [
            dict(zip((int(b) for b in m["before"]), (int(a) for a in m["after"])))
            for m in meta["id_maps"]
        ]
        return cls(chain, _typed(table), id_maps, int(meta.get("n_root_labels", 0)))


def _paths(folder: Path, sample: str) -> Dict[str, Path]:
    return {
        "chain": folder / f"{sample}_chain.json",
        "ledger": folder / f"{sample}_ledger.csv",
        "meta": folder / f"{sample}_ledger.json",
    }


def _int_list(text: object) -> List[int]:
    """``"3 5 9"`` -> ``[3, 5, 9]``; an empty cell (NaN) -> ``[]``."""
    return [int(v) for v in text.split()] if isinstance(text, str) else []


def _typed(rows: pd.DataFrame) -> pd.DataFrame:
    """*rows* in ``COLUMNS`` order with one dtype per column, so a built
    and a loaded ledger compare equal."""
    rows = rows.reindex(columns=COLUMNS)
    for col in ("step", "before_voxels", "after_voxels"):
        rows[col] = rows[col].astype(np.int64)
    for col in ("centre_z", "centre_y", "centre_x", "iou"):
        rows[col] = rows[col].astype(np.float64)
    for col in ("class_before", "class_after"):
        rows[col] = pd.Series(
            [None if pd.isna(v) else v for v in rows[col]],
            index=rows.index,
            dtype=object,
        )
    return rows


def _read_classes(path: Optional[Path]) -> Optional[Dict[int, str]]:
    """``label_id`` -> ``class`` of a classification table; None without one
    (or, with a warning, when it cannot be read)."""
    if path is None:
        return None
    try:
        table = pd.read_csv(path, usecols=["label_id", "class"], dtype={"class": str})
    except (OSError, ValueError) as error:
        logger.warning("classes of %s not read: %s", path, error)
        return None
    table = table.dropna(subset=["label_id"])
    return dict(zip(table["label_id"].astype(np.int64).tolist(), table["class"]))


def _deletion_reasons(label_path: Path) -> Optional[Dict[int, str]]:
    """Bulk removal reason per id from the lineage of *label_path* (the first
    of ``label_lineage.REASONS`` that lists it); None without a lineage."""
    record = label_lineage.read(label_path)
    if record is None:
        return None
    removed = record.get("removed")
    if not isinstance(removed, dict):
        removed = {}
    reason_of: Dict[int, str] = {}
    for reason in label_lineage.REASONS:
        for label in removed.get(reason) or ():
            reason_of.setdefault(int(label), reason)
    return reason_of


def _reason(
    kind: str, before_ids: List[int], reason_of: Optional[Dict[int, str]]
) -> str:
    """Reason of a change row: see the module docstring."""
    if kind != "deleted":
        return ""
    if reason_of is None:
        return "unknown"
    return reason_of.get(before_ids[0], "review")


def _carry_roots(
    roots: Optional[Roots], changes: pd.DataFrame, id_map: Mapping[int, int]
) -> Tuple[Roots, List[Tuple[int, ...]]]:
    """Roots of every id of the later file, and of every change row.

    *roots* maps each id of the earlier file to its root ids; None for the
    root file itself (every id is its own root).
    """

    def of(label: int) -> Tuple[int, ...]:
        return (label,) if roots is None else roots.get(label, ())

    carried: Roots = {after: of(before) for before, after in id_map.items()}
    row_roots: List[Tuple[int, ...]] = []
    for before_ids, after_ids in zip(changes["before_ids"], changes["after_ids"]):
        union = tuple(sorted({r for b in before_ids for r in of(b)}))
        row_roots.append(union)
        for after in after_ids:
            carried[after] = union
    return carried, row_roots


def _root_index(chain: Chain) -> int:
    """Position of the last file of *chain*'s leading run of ``E-auto``
    files; 0 when the chain does not start with ``E-auto``."""
    files = chain.files
    index = 0
    while (
        index + 1 < len(files)
        and files[index].stage == AUTO_STAGE
        and files[index + 1].stage == AUTO_STAGE
    ):
        index += 1
    return index


def _present_ids(volume: np.ndarray, slab: int = SLAB) -> np.ndarray:
    """Sorted ids above 0 in *volume*, found in Z slabs (int64)."""
    found = [np.zeros(0, np.int64)]
    for z in range(0, volume.shape[0], slab):
        part = volume[z : z + slab]
        found.append(np.unique(part[part > 0]).astype(np.int64))
    return np.unique(np.concatenate(found))


def build(
    chain: Chain,
    slab: int = SLAB,
    load: Callable[[Path], np.ndarray] = tifffile.imread,
) -> Ledger:
    """Diff every consecutive pair of *chain* from its root on into one ledger.

    The root is the last file of the chain's leading run of ``E-auto``
    files (the first file when the chain does not start with one).  Files
    before it are not loaded; their steps get an empty ``id_map`` and no
    rows.  ``root_ids`` are ids of the root file.

    Parameters
    ----------
    chain : Chain
        Label files of one sample in order, all on one image grid.
    slab : int
        Z planes handled at once by the diff (memory only).
    load : callable
        Reads a label volume from a path.

    Returns
    -------
    Ledger
        Rows of every step after the root, the id map of every step, and
        the root file's label count.

    Raises
    ------
    ValueError
        For a chain without files or volumes of different shapes.
    """
    files = chain.files
    if not files:
        raise ValueError(f"chain of {chain.sample} has no files")
    first = _root_index(chain)
    if first:
        logger.info(
            "ledger %s: root is file %d (%s); the %d E-auto file(s) before it "
            "are not diffed",
            chain.sample,
            first,
            files[first].path,
            first,
        )
    before = load(files[first].path)
    classes_before = _read_classes(files[first].classes)
    last_is_root = first == len(files) - 1
    n_root_labels = len(_present_ids(before, slab)) if last_is_root else 0
    roots: Optional[Roots] = None
    records: List[dict] = []
    id_maps: List[Dict[int, int]] = [{} for _ in range(first)]
    for step in range(first + 1, len(files)):
        started = time.perf_counter()
        later = files[step]
        after = load(later.path)
        classes_after = _read_classes(later.classes)
        changes, id_map = label_diff.diff(
            before, after, classes_before, classes_after, slab=slab
        )
        before = after  # the earlier volume goes: never more than two held
        del after
        classes_before = classes_after
        if step == first + 1:
            n_root_labels = len(set(id_map).union(*changes["before_ids"]))
        roots, row_roots = _carry_roots(roots, changes, id_map)
        id_maps.append(id_map)
        reason_of = _deletion_reasons(later.path)
        for change, root_ids in zip(changes.to_dict("records"), row_roots):
            change["step"] = step
            change["stage"] = later.stage
            change["reason"] = _reason(change["kind"], change["before_ids"], reason_of)
            change["root_ids"] = list(root_ids)
            records.append(change)
        logger.info(
            "ledger %s step %d (%s): %d changes, %d unchanged, %.1f s",
            chain.sample,
            step,
            later.stage,
            len(changes),
            len(id_map),
            time.perf_counter() - started,
        )
    rows = _typed(pd.DataFrame(records, columns=COLUMNS))
    return Ledger(chain, rows, id_maps, n_root_labels)


def best_known(
    ledger: Ledger, root: np.ndarray, last: np.ndarray, id_floor: int
) -> np.ndarray:
    """The last file's labels plus the root labels removed only in bulk.

    Every root label of :meth:`Ledger.bulk_removed_roots` is painted where
    *last* is 0; one whose id is already present in *last* gets a new id
    above ``max(id_floor, last.max())``, in ascending root id order.
    Deleted-by-review and size-filtered labels stay out.

    Parameters
    ----------
    ledger : Ledger
        The chain's ledger.
    root : np.ndarray
        Labels of ``ledger.root_file`` -- the last file of the chain's
        leading ``E-auto`` run, not necessarily the chain's first file.
    last : np.ndarray
        Labels of the chain's last file, same shape as *root*.  Neither
        input is changed.
    id_floor : int
        Largest id used anywhere in the chain.

    Returns
    -------
    np.ndarray
        A new volume, int32 (int64 when the ids need it).

    Raises
    ------
    ValueError
        If *root* and *last* differ in shape.
    """
    if root.shape != last.shape:
        raise ValueError(
            f"label volumes differ in shape: root {root.shape}, last {last.shape}"
        )
    bulk = ledger.bulk_removed_roots()
    present = _present_ids(last)
    top = int(present[-1]) if present.size else 0
    taken = np.isin(bulk, present)
    base = max(int(id_floor), top, int(bulk.max()) if bulk.size else 0)
    painted = bulk.copy()
    painted[taken] = base + 1 + np.arange(int(taken.sum()), dtype=np.int64)
    highest = max(top, int(painted.max()) if painted.size else 0)
    dtype = np.int32 if highest <= np.iinfo(np.int32).max else np.int64

    root_top = int(root.max()) if root.size else 0
    lut = np.zeros(root_top + 1, dtype)
    inside = bulk <= root_top
    lut[bulk[inside]] = painted[inside]
    out = np.empty(last.shape, dtype)
    for z in range(0, last.shape[0], SLAB):
        part = out[z : z + SLAB]
        part[...] = last[z : z + SLAB]
        if bulk.size:
            free = part == 0
            part[free] = lut[root[z : z + SLAB][free]]
    logger.info(
        "best known: %d bulk-removed root labels painted back, %d re-id'd",
        int(inside.sum()),
        int(taken.sum()),
    )
    return out


# --- overview ---------------------------------------------------------------

OVERVIEW_NAME = "overview.html"
_NOT_ERRORS = ("unchanged", "reclassified")
_STYLE = (
    "body{font-family:system-ui,sans-serif;margin:2em;max-width:60em}"
    "table{border-collapse:collapse;margin:0.5em 0 1.5em}"
    "th,td{border:1px solid #bbb;padding:2px 10px;text-align:right}"
    "th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}"
    "th{background:#eee}"
)


def _html_table(header: List[str], body: List[List[object]]) -> str:
    """A plain ``<table>``; cells are escaped."""
    from html import escape

    def row(cells: List[object], tag: str) -> str:
        inner = "".join(f"<{tag}>{escape(str(c))}</{tag}>" for c in cells)
        return f"<tr>{inner}</tr>"

    lines = [row(header, "th")] + [row(cells, "td") for cells in body]
    return "<table>\n" + "\n".join(lines) + "\n</table>"


def _sample_section(sample: str, rows: pd.DataFrame, n_root: int) -> str:
    """Root labels, steps, errors and bulk removals of one ledger."""
    scale = 1000.0 / n_root if n_root else float("nan")
    removed = (rows["kind"] == "deleted") & rows["reason"].isin(BULK_REASONS)
    errors = rows[~rows["kind"].isin(_NOT_ERRORS) & ~removed]
    steps = rows[["step", "stage"]].drop_duplicates().sort_values("step")
    parts = [
        f"<h2>{_escape(sample)}</h2>",
        f"<p>{n_root} root labels, {len(steps)} step(s) with changes "
        f"({_escape(', '.join(f'{s} {t}' for s, t in steps.itertuples(index=False)))})."
        "</p>",
    ]
    counts = errors.groupby(["kind", "stage"], sort=True).size()
    body: List[List[object]] = [
        [kind, stage, int(n), f"{n * scale:.1f}"]
        for (kind, stage), n in counts.items()
    ]
    parts.append(
        _html_table(["error kind", "stage", "count", "per 1000 root labels"], body)
        if body
        else "<p>No errors.</p>"
    )
    bulk = rows[removed].groupby(["reason", "stage"], sort=True).size()
    if len(bulk):
        parts.append("<p>Deleted in bulk (not errors):</p>")
        parts.append(
            _html_table(
                ["bulk removed", "stage", "count", "per 1000 root labels"],
                [
                    [reason, stage, int(n), f"{n * scale:.1f}"]
                    for (reason, stage), n in bulk.items()
                ],
            )
        )
    return "\n".join(parts)


def _escape(text: object) -> str:
    from html import escape

    return escape(str(text))


def _crops_section(crops_ledger: Path) -> str:
    """Rows per kind and interior labels of every sample's crops."""
    table = pd.read_csv(crops_ledger, dtype={"sample": str, "kind": str})
    interior = table["interior"].astype(str).str.lower() == "true"
    table = table.assign(interior=interior)
    kinds = sorted(table["kind"].dropna().unique())
    body = []
    for sample, part in table.groupby("sample", sort=True):
        counts = part["kind"].value_counts()
        body.append(
            [sample, part["crop"].nunique()]
            + [int(counts.get(k, 0)) for k in kinds]
            + [int(part["interior"].sum())]
        )
    return "<h2>Crop totals</h2>\n" + _html_table(
        ["sample", "crops"] + kinds + ["interior labels"], body
    )


def write_overview(folder: Path, crops_ledger: Optional[Path] = None) -> Path:
    """Write ``<folder>/overview.html``: per saved ledger its root labels,
    steps and the errors per 1000 root labels by kind and stage, plus the
    crop totals per sample.

    ``unchanged`` and ``reclassified`` rows are no errors; deletions in bulk
    (``BULK_REASONS``: ``tissue_mask``, ``unclassified``, ``unknown``) are
    listed apart.  ``review`` and ``size_filter`` deletions corrected E and
    count as errors -- the labels the ranker learns as ``deleted``.

    Parameters
    ----------
    folder : Path
        Folder with ``<sample>_ledger.csv`` and ``<sample>_ledger.json``.
    crops_ledger : Path, optional
        ``crops_ledger.csv`` of :mod:`crop_ledger`; skipped when None or
        missing.

    Returns
    -------
    Path
        The page written (plain static HTML, ASCII).
    """
    folder = Path(folder)
    sections = []
    for ledger_csv in sorted(folder.glob("*_ledger.csv")):
        sample = ledger_csv.name[: -len("_ledger.csv")]
        meta_path = ledger_csv.with_name(f"{sample}_ledger.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        rows = pd.read_csv(ledger_csv, dtype={c: str for c in _TEXT_COLUMNS})
        rows["reason"] = rows["reason"].fillna("")
        sections.append(
            _sample_section(sample, rows, int(meta.get("n_root_labels", 0)))
        )
    if crops_ledger is not None and Path(crops_ledger).is_file():
        sections.append(_crops_section(Path(crops_ledger)))
    page = (
        "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\">"
        f"<title>Label feedback overview</title><style>{_STYLE}</style></head>\n"
        "<body>\n<h1>Label feedback overview</h1>\n"
        + "\n".join(sections)
        + "\n</body></html>\n"
    )
    path = folder / OVERVIEW_NAME
    path.write_text(page.encode("ascii", "replace").decode("ascii"), encoding="utf-8")
    logger.info("overview of %d ledger(s) written to %s", len(sections), path)
    return path
