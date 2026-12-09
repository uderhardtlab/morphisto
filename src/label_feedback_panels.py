"""Panels of notebook ``X_label_feedback``: build the correction ledger of a
sample from its chain of label files, the ledger of the repair crops, and
the suspect ranker learned from them.

:class:`LedgerPanel` finds the chain behind a chosen last label file
(:func:`label_lineage.find_chain`), lets the user correct it (remove a file,
move one up, add one), takes the nuclei image, its channel, the voxel size
and optionally E's flows checkpoint, and builds, saves and summarises the
ledger.  :class:`CropLedgerPanel` does the same for the repair crops.
:class:`RankerPanel` trains the ranker on chosen ledgers, reports how well it
ranks held-out labels against the gate, and saves the model; its work is done
by :func:`train_ranker` and :func:`ranker_report`, which run without widgets.
:class:`SuspectScorePanel` (notebook E+) scores a labels layer with a saved
model (:func:`score_sample`) and docks the suspect navigator.
"""

from __future__ import annotations

import html
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Optional, Sequence, Tuple

import ipywidgets as widgets
import numpy as np
import pandas as pd
from IPython.display import display

import morphisto_widgets as mw

LABEL_TYPES = [("Label images", "*.tif *.tiff"), ("All files", "*.*")]
IMAGE_TYPES = [("Images", "*.ims *.tif *.tiff *.h5 *.hdf5"), ("All files", "*.*")]
FLOWS_TYPES = [("Flows checkpoint", "*.npz"), ("All files", "*.*")]
LEDGER_TYPES = [("Sample ledgers", "*_ledger.csv"), ("All files", "*.*")]
CSV_TYPES = [("Crops ledger", "*.csv"), ("All files", "*.*")]


# ------------------------------------------------------------------ helpers
def clean_path(text: str) -> Optional[Path]:
    """The path typed or browsed into a text field; None when it is empty."""
    text = text.strip().strip('"')
    return Path(text) if text else None


def move_up(items: list, index: int) -> int:
    """Swap ``items[index]`` with its predecessor in place.

    Returns
    -------
    int
        The new position of the moved item (unchanged at the top).
    """
    if index <= 0 or index >= len(items):
        return index
    items[index - 1], items[index] = items[index], items[index - 1]
    return index - 1


def workspace_of(last: Path) -> Tuple[Path, Tuple[Path, ...]]:
    """Workspace and legacy folders for a last label file: the parent of its
    stage folder, or (a flat legacy folder) the folder itself, searched as a
    legacy folder (``label_lineage.sample_workspace``)."""
    from label_lineage import sample_workspace

    last = Path(last)
    workspace_dir = sample_workspace(last)
    return workspace_dir, (() if workspace_dir != last.parent else (last.parent,))


def image_spacing(path: Path) -> Optional[Tuple[float, float, float]]:
    """Voxel size ``(z, y, x)`` in um from an ``.ims`` file's metadata, or
    None for any other file or one without extents."""
    path = Path(path)
    if path.suffix.lower() != ".ims" or not path.is_file():
        return None
    from preprocessing import get_imaris_metadata

    meta = get_imaris_metadata(path)
    keys = ("z_spacing", "y_spacing", "x_spacing")
    if not all(k in meta for k in keys):
        return None
    return tuple(float(meta[k]) for k in keys)  # type: ignore[return-value]


def ledger_summary(rows: pd.DataFrame, n_root_labels: int, seconds: float) -> str:
    """Counts per kind and stage of a ledger and the build time."""
    lines = [f"{n_root_labels} root labels, {len(rows)} change rows, {seconds:.1f} s"]
    if len(rows):
        counts = rows.groupby(["kind", "stage"]).size()
        lines += [f"  {kind:<13s} {stage:<9s} {n:>7d}" for (kind, stage), n in counts.items()]
    return "\n".join(lines)


# ------------------------------------------------------------------ panels
class LedgerPanel:
    """Build the ledger of one sample into the ``label_ledger`` of its own
    workspace (the folder holding the stage folder of the last label file,
    :func:`workspace_of`), whatever workspace another notebook set.

    1. Browse for the last label file; **Find chain** lists the chain behind
       it (stage and path of each file).
    2. Correct the list: select a file and **Remove** or **Move up**, or
       Browse for a file and **Add** it at the end.
    3. Browse for the nuclei image (with ``Ch:``), enter the voxel size (filled
       from an ``.ims``) and, optionally, E's flows checkpoint.
    4. **Build** diffs the chain, saves the ledger and rewrites
       ``overview.html``.
    """

    def __init__(self) -> None:
        import label_lineage as ll

        self._ll = ll
        self.chain: Optional[ll.Chain] = None
        self._workspace: Optional[Path] = None
        self.w_last, row_last = mw.file_row("Last label file:", filetypes=LABEL_TYPES)
        self.btn_find = mw.action_button("Find chain", width="120px")
        self.files = widgets.Select(
            options=[], rows=6, layout=widgets.Layout(width="95%")
        )
        self.btn_remove = mw.action_button("Remove", style="", width="100px")
        self.btn_up = mw.action_button("Move up", style="", width="100px")
        self.w_add, row_add = mw.file_row("Add file:", filetypes=LABEL_TYPES)
        self.btn_add = mw.action_button("Add", style="", width="100px")
        self.w_image, row_image = mw.file_row("Nuclei image:", filetypes=IMAGE_TYPES)
        self.w_channel = mw.int_input("Ch:", 0)
        self.w_z = mw.float_input("Z (um):", 0.0)
        self.w_y = mw.float_input("Y (um):", 0.0)
        self.w_x = mw.float_input("X (um):", 0.0)
        self.w_flows, row_flows = mw.file_row(
            "Flows (optional):", filetypes=FLOWS_TYPES
        )
        self.status = widgets.HTML()
        self.out = mw.output_area()
        self.btn_build = mw.action_button("Build", style="success", width="120px")

        self.btn_find.on_click(mw.handler(self.out, self.btn_find)(self._find))
        self.btn_remove.on_click(mw.handler(self.out)(self._remove))
        self.btn_up.on_click(mw.handler(self.out)(self._up))
        self.btn_add.on_click(mw.handler(self.out)(self._add))
        self.btn_build.on_click(
            mw.handler(self.out, self.btn_build, busy="building...")(self._build)
        )
        self.w_image.observe(self._fill_spacing, names="value")
        self.panel = widgets.VBox(
            [
                widgets.HBox([row_last, self.btn_find]),
                self.files,
                widgets.HBox([self.btn_remove, self.btn_up]),
                widgets.HBox([row_add, self.btn_add]),
                widgets.HBox([row_image, self.w_channel]),
                widgets.HBox([self.w_z, self.w_y, self.w_x]),
                row_flows,
                self.btn_build,
                self.status,
                self.out,
            ]
        )

    # -- chain list
    def _refresh(self, selected: int = 0) -> None:
        assert self.chain is not None
        self.files.options = [
            (f"{i + 1}. [{f.stage}]  {f.path.name}", i)
            for i, f in enumerate(self.chain.files)
        ]
        if self.chain.files:
            self.files.index = min(selected, len(self.chain.files) - 1)

    def _find(self, _=None) -> None:
        last = clean_path(self.w_last.value)
        if last is None or not last.is_file():
            raise RuntimeError("choose the last label file first")
        workspace_dir, legacy = workspace_of(last)
        self.chain = self._ll.find_chain(workspace_dir, last, legacy)
        self._refresh(len(self.chain.files) - 1)
        self._workspace = workspace_dir
        print(f"chain of {self.chain.sample}: {len(self.chain.files)} file(s)")

    def _need_chain(self) -> "object":
        if self.chain is None:
            raise RuntimeError("find the chain first")
        return self.chain

    def _remove(self, _=None) -> None:
        chain = self._need_chain()
        if self.files.index is not None:
            del chain.files[self.files.index]
            self._refresh(self.files.index or 0)

    def _up(self, _=None) -> None:
        chain = self._need_chain()
        if self.files.index is not None:
            self._refresh(move_up(chain.files, self.files.index))

    def _add(self, _=None) -> None:
        chain = self._need_chain()
        path = clean_path(self.w_add.value)
        if path is None or not path.is_file():
            raise RuntimeError("choose the file to add first")
        chain.files.append(self._ll._chain_file(path))
        self._refresh(len(chain.files) - 1)
        self.w_add.value = ""

    # -- image
    def _fill_spacing(self, change) -> None:
        path = clean_path(change["new"])
        spacing = image_spacing(path) if path is not None else None
        if spacing is not None:
            self.w_z.value, self.w_y.value, self.w_x.value = spacing

    # -- build
    def _build(self, _=None) -> None:
        import crop_ledger
        import label_ledger

        chain = self._need_chain()
        if not chain.files:
            raise RuntimeError("the chain has no files")
        chain.image = clean_path(self.w_image.value)
        chain.channel = int(self.w_channel.value) if chain.image else None
        chain.flows = clean_path(self.w_flows.value)
        zyx = (self.w_z.value, self.w_y.value, self.w_x.value)
        chain.spacing = tuple(float(v) for v in zyx) if all(zyx) else None
        folder = self._ll.ledger_dir(self._workspace)
        started = time.perf_counter()
        ledger = label_ledger.build(chain)
        ledger.save(folder)
        crops = crop_ledger.DEFAULT_ROOT / "crops_ledger.csv"
        label_ledger.write_overview(folder, crops if crops.is_file() else None)
        seconds = time.perf_counter() - started
        text = ledger_summary(ledger.rows, ledger.n_root_labels, seconds)
        print(text)
        print(f"saved in {folder}")
        self.status.value = f"<pre>{text}</pre>"

    def display(self) -> None:
        display(self.panel)


class CropLedgerPanel:
    """Build the ledger of the repair crops: every crop's masks before and
    after repair, diffed (:mod:`crop_ledger`).

    Parameters
    ----------
    crops_dir : Path
        Default training crops folder.
    exchange_dir : Path
        Default Drive exchange folder.
    """

    def __init__(self, crops_dir: Path, exchange_dir: Path) -> None:
        self.w_crops, row_crops = mw.dir_row("Crops folder:", default=str(crops_dir))
        self.w_exchange, row_exchange = mw.dir_row(
            "Drive folder:", default=str(exchange_dir)
        )
        self.out = mw.output_area()
        self.btn = mw.action_button("Build", style="success", width="120px")
        self.btn.on_click(mw.handler(self.out, self.btn, busy="building...")(self._build))
        self.panel = widgets.VBox([row_crops, row_exchange, self.btn, self.out])

    def _build(self, _=None) -> None:
        import crop_ledger

        started = time.perf_counter()
        crops = clean_path(self.w_crops.value)
        exchange = clean_path(self.w_exchange.value)
        if crops is None or not crops.is_dir():
            raise RuntimeError("choose the crops folder first")
        pairs, skipped = crop_ledger.scan_crops(crops, exchange)
        rows = crop_ledger.crop_rows(pairs)
        path = crop_ledger.write_crops_ledger(rows, crop_ledger.DEFAULT_ROOT)
        interior = int(rows["interior"].sum()) if len(rows) else 0
        print(f"{len(pairs)} crop pairs, {skipped} skipped, {len(rows)} rows, "
              f"{interior} interior labels, {time.perf_counter() - started:.1f} s")
        print(f"saved in {path}")

    def display(self) -> None:
        display(self.panel)


# ------------------------------------------------------------------ ranker
LEDGER_SUFFIX = "_ledger.csv"
BLOCKS = 4                  # spatial blocks per axis of a lone sample
CROP_GROUP = "crops:"       # group prefix of a crop source volume
ROW_KEYS = ["origin", "sample", "crop", "label_id"]
_MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def ledger_of(path: Path) -> Tuple[Path, str]:
    """Folder and sample name of a ``<sample>_ledger.csv`` file."""
    path = Path(path)
    if not path.name.endswith(LEDGER_SUFFIX) or path.name == LEDGER_SUFFIX:
        raise ValueError(f"not a <sample>{LEDGER_SUFFIX} file: {path.name}")
    return path.parent, path.name[: -len(LEDGER_SUFFIX)]


def _samples(table: pd.DataFrame) -> np.ndarray:
    """Names of the samples (``origin == 'chain'``) in *table*."""
    return table.loc[table["origin"] == "chain", "sample"].unique()


def training_groups(table: pd.DataFrame, n: int = BLOCKS) -> np.ndarray:
    """Held-out group of every training row.

    Leave one sample out: each sample (``origin == 'chain'``) is one group,
    its name -- unless there is only one, which is split into ``n x n``
    spatial blocks (``label_suspects.spatial_blocks``) named
    ``<sample>:b<k>``.  Crop rows (``origin == 'crop'``) are always grouped
    by source volume: ``crops:<file stem of sample>``.

    Parameters
    ----------
    table : pd.DataFrame
        Columns ``origin``, ``sample``, ``centroid_y``, ``centroid_x``.

    Returns
    -------
    np.ndarray
        str, one group per row.
    """
    import label_suspects as ls

    blocked = len(_samples(table)) == 1
    groups = np.empty(len(table), dtype=object)
    keyed = table.groupby(["origin", "sample"], sort=False).indices
    for (origin, sample), rows in keyed.items():
        if origin == "crop":
            groups[rows] = CROP_GROUP + PureWindowsPath(str(sample)).stem
        elif blocked:
            blocks = ls.spatial_blocks(table.iloc[rows], n)
            groups[rows] = [f"{sample}:b{k}" for k in blocks]
        else:
            groups[rows] = str(sample)
    return groups.astype(str)


def grouping_note(table: pd.DataFrame) -> str:
    """How :func:`training_groups` held out the rows of *table*, and what the
    result therefore estimates."""
    samples = _samples(table)
    crops = (" plus one group per crop source volume"
             if (table["origin"] == "crop").any() else "")
    if len(samples) == 1:
        return (f"Held-out groups: {BLOCKS} x {BLOCKS} spatial blocks of the one "
                f"sample{crops}. This is a within-sample estimate (spatial blocks "
                "of one sample): the blocks share its staining and segmentation "
                "run, so a new sample may rank worse.")
    if len(samples) == 0:
        return "Held-out groups: one group per crop source volume."
    return (f"Held-out groups: leave-one-sample-out, each of the {len(samples)} "
            f"samples one group{crops}.")


@dataclass(eq=False)
class RankerRun:
    """What :func:`train_ranker` produced.

    Attributes
    ----------
    table : pd.DataFrame
        One row per training label: ``origin`` (``chain`` / ``crop``),
        ``sample``, ``crop`` (empty for a sample), ``label_id``, the features,
        centroids and the 0 / 1 targets.
    groups : np.ndarray
        Held-out group per row (:func:`training_groups`).
    report : pd.DataFrame
        ``label_suspects.evaluate`` output, pooled rows included.
    model : label_suspects.SuspectModel
        Trained on all rows.
    training : list of str
        The ledgers trained on (sample ledgers, then the crops ledger).
    seconds : dict of str to float
        Duration of each stage.
    notes : list of str
        What was left out, and why.
    """

    table: pd.DataFrame
    groups: np.ndarray
    report: pd.DataFrame
    model: Any
    training: List[str]
    seconds: Dict[str, float]
    notes: List[str]


def _sample_rows(path: Path, processes: int, notes: List[str]) -> pd.DataFrame:
    """Features and targets of one sample's root labels."""
    import label_ledger
    import label_suspects as ls

    folder, sample = ledger_of(path)
    ledger = label_ledger.Ledger.load(folder, sample)
    truth = ls.targets(ledger)
    rows = ls.sample_features(ledger, folder, processes).join(truth, how="inner")
    if len(rows) < len(truth):
        notes.append(f"{sample}: {len(truth) - len(rows)} ledger root ids are not "
                     f"in {Path(ledger.root_file.path).name}; left out")
    rows = rows.reset_index()
    rows.insert(0, "crop", "")
    rows.insert(0, "sample", sample)
    rows.insert(0, "origin", "chain")
    return rows


def _crop_rows(crops_ledger: Path, crops_dir: Path, exchange_dir: Optional[Path],
               notes: List[str]) -> pd.DataFrame:
    """Features and targets of the interior labels of the repaired crops."""
    import crop_ledger
    import label_suspects as ls

    recorded = pd.read_csv(crops_ledger)
    truth = ls.crop_targets(recorded)
    pairs, scan_skipped = crop_ledger.scan_crops(crops_dir, exchange_dir)
    measured, no_spacing = ls.crop_features(pairs, truth.index)
    rows = measured.join(truth, how="inner").reset_index()
    source = recorded.groupby("crop")["sample"].first()
    rows.insert(0, "sample", rows["crop"].map(source).astype(str))
    rows.insert(0, "origin", "crop")
    notes.append(f"crops: {len(pairs)} found ({scan_skipped} skipped by the scan), "
                 f"{no_spacing} without voxel size; {len(rows)} of {len(truth)} "
                 "interior labels measured")
    return rows


def train_ranker(ledgers: Sequence[Path], crops_ledger: Optional[Path] = None,
                 crops_dir: Optional[Path] = None,
                 exchange_dir: Optional[Path] = None,
                 processes: int = 0) -> RankerRun:
    """Train the suspect ranker on sample ledgers and the crops ledger.

    1. Per sample ledger: features of its root labels (cached as
       ``<sample>_features.parquet`` beside the ledger) joined with its
       targets (``label_suspects.targets``).
    2. Crops: the interior labels of ``crops_ledger.csv``
       (``label_suspects.crop_targets``), measured on the crops of
       *crops_dir* before repair (``crop_ledger.scan_crops``).
    3. ``label_suspects.evaluate`` over :func:`training_groups`, then one
       model on all rows.

    Parameters
    ----------
    ledgers : sequence of Path
        ``<sample>_ledger.csv`` files.
    crops_ledger : Path, optional
        ``crops_ledger.csv``; None trains on samples only.
    crops_dir : Path, optional
        Training crops folder (needed with *crops_ledger*).
    exchange_dir : Path, optional
        Drive exchange folder (``crop_ledger.scan_crops`` default when None).
    processes : int
        Worker processes for sample features.

    Returns
    -------
    RankerRun
    """
    import label_suspects as ls

    if not ledgers and crops_ledger is None:
        raise ValueError("no ledger chosen: add a sample ledger or a crops ledger")
    if crops_ledger is not None and crops_dir is None:
        raise ValueError("a crops ledger needs the training crops folder")
    seconds: Dict[str, float] = {}
    notes: List[str] = []
    parts: List[pd.DataFrame] = []
    training: List[str] = []
    for path in ledgers:
        started = time.perf_counter()
        parts.append(_sample_rows(Path(path), processes, notes))
        seconds[f"features {ledger_of(path)[1]}"] = time.perf_counter() - started
        training.append(str(path))
    if crops_ledger is not None:
        started = time.perf_counter()
        parts.append(
            _crop_rows(Path(crops_ledger), Path(crops_dir), exchange_dir, notes))
        seconds["crop features"] = time.perf_counter() - started
        training.append(str(crops_ledger))
    columns = ROW_KEYS + list(ls.FEATURES) + list(ls.CENTROIDS) + list(ls.KINDS)
    table = pd.concat(parts, ignore_index=True)[columns]
    groups = training_groups(table)
    started = time.perf_counter()
    report = ls.evaluate(table, groups)
    seconds["evaluation"] = time.perf_counter() - started
    started = time.perf_counter()
    model = ls.train(table)
    seconds["final model"] = time.perf_counter() - started
    return RankerRun(table, groups, report, model, training, seconds, notes)


def folds_without(report: pd.DataFrame) -> Tuple[int, Dict[str, int]]:
    """Held-out folds of *report*, and per kind (and ``split+merge``) how
    many of them lacked a kind of the saved model (pooled ``folds_without``;
    empty for a report without that column)."""
    import label_suspects as ls

    pooled = report["group"].astype(str) == ls.POOLED
    folds = int(report.loc[~pooled, "group"].nunique())
    if "folds_without" not in report:
        return folds, {}
    rows = report[pooled]
    return folds, {str(k): int(n) for k, n in zip(rows["kind"], rows["folds_without"])}


def gate_line(report: pd.DataFrame) -> str:
    """One line: whether the ranker passes the gate, and why; it names the
    folds whose model lacked a kind of the saved model, if any."""
    import label_suspects as ls

    rows = report[(report["kind"] == ls.SPLIT_MERGE)
                  & (report["group"].astype(str) == ls.POOLED)]
    verdict = "GATE PASSED" if ls.passes_gate(report) else "GATE NOT PASSED"
    if not len(rows):
        return f"{verdict}: no pooled row; judged on the best held-out group"
    folds, without = folds_without(report)
    suffix = ""
    if without.get(ls.SPLIT_MERGE, 0):
        lacking = ", ".join(k for k in ls.KINDS if without.get(k, 0))
        suffix = (f"; {without[ls.SPLIT_MERGE]} of {folds} folds lacked a kind of "
                  f"the saved model ({lacking})")
    errors, share = int(rows["positives"].iloc[0]), float(rows["top10"].iloc[0])
    if errors < ls.GATE_MIN_POSITIVES:
        return (f"{verdict}: not enough split/merge positives to evaluate "
                f"({errors}; the gate needs {ls.GATE_MIN_POSITIVES}){suffix}")
    if np.isnan(share):
        return (f"{verdict}: {errors} split+merge errors, but a held-out fold had "
                f"no split or merge positive to train on{suffix}")
    line = (f"{verdict}: pooled top 10 % holds {share * 100:.0f} % of {errors} "
            "split+merge errors")
    if not ls.passes_gate(report):
        line += f" (the gate needs {ls.GATE_TOP10 * 100:.0f} %)"
    return line + suffix


def _per_group(run: RankerRun) -> pd.DataFrame:
    """Compact held-out table: one line per group."""
    import label_suspects as ls

    report = run.report[run.report["group"].astype(str) != ls.POOLED]
    report = report.assign(group=report["group"].astype(str))
    top10 = report.pivot(index="group", columns="kind", values="top10")
    both = report[report["kind"] == ls.SPLIT_MERGE].set_index("group")
    table = pd.DataFrame({"labels": pd.Series(run.groups).value_counts(),
                          "errors": both["positives"]})
    for kind in list(ls.KINDS) + [ls.SPLIT_MERGE]:
        table[kind] = top10[kind]
    table["ap"] = both["ap"]
    if "folds_without" in report:
        lacked = report[report["kind"].isin(ls.KINDS) & (report["folds_without"] > 0)]
        table["lacks"] = lacked.groupby("group")["kind"].agg(",".join)
        table["lacks"] = table["lacks"].fillna("-")
    return table.loc[sorted(table.index)]


def ranker_report(run: RankerRun) -> str:
    """The training summary, held-out tables and gate line of a run."""
    import label_suspects as ls

    table = run.table
    sizes = table.groupby(["origin", "sample"], sort=False).size()
    lines = [f"{len(table)} training labels: " + "; ".join(
        f"crops of {PureWindowsPath(sample).stem} {n}" if origin == "crop"
        else f"{sample} {n}" for (origin, sample), n in sizes.items())]
    positives = {kind: int(table[kind].sum()) for kind in ls.KINDS}
    either = int((table["split"] | table["merge"]).sum())
    lines.append("positives: " + ", ".join(f"{k} {n}" for k, n in positives.items())
                 + f" (split or merge {either})")
    trained = [kind for kind in ls.KINDS if kind in run.model.models]
    skipped = ", ".join(f"{kind} ({n} < {ls.MIN_POSITIVES})"
                        for kind, n in run.model.skipped.items())
    lines.append(f"kinds trained: {', '.join(trained) or 'none'}; "
                 f"skipped: {skipped or 'none'}")
    folds, without = folds_without(run.report)
    lacking = ", ".join(f"{kind} {without[kind]} of {folds}"
                        for kind in ls.KINDS if without.get(kind, 0))
    lines.append(f"folds without a kind of the saved model: {lacking or 'none'} "
                 "(a fold whose training labels hold no error of a kind cannot "
                 "fit it)")
    lines += run.notes
    lines += ["", grouping_note(table), "",
              "Per held-out group: labels, split+merge errors, share of each kind's "
              "errors in the group's top 10 % (random: 0.10), split+merge "
              "average precision, kinds the fold's model lacked.",
              _per_group(run).to_string(float_format="{:.2f}".format, na_rep="-"),
              "", "pooled: every label ranked by the model of the fold that held "
              "it out (random: top5 0.05, top10 0.10, top20 0.20)."]
    pooled = run.report[run.report["group"].astype(str) == ls.POOLED]
    lines.append(pooled.drop(columns="group").to_string(
        index=False, float_format="{:.2f}".format, na_rep="-"))
    lines += ["", gate_line(run.report)]
    return "\n".join(lines)


class RankerPanel:
    """Train the suspect ranker, judge it on held-out labels, save it.

    1. Browse for a sample's ``<sample>_ledger.csv`` (in its workspace's
       ``label_ledger``) and **Add** it; repeat per sample.
    2. The crops ledger (part 2), the training crops folder and the Drive
       folder; clear the crops ledger to train on samples only.
    3. **Train** computes features (cached per sample), holds out each group
       in turn (:func:`training_groups`: each sample, or the spatial blocks
       of a lone sample, and each crop source volume), shows the report with
       the gate line and trains the model on all labels.
    4. **Save** writes ``results/label_suspects/models/<name>/``; a name in
       use is refused (the output says so) and the name field is cleared
       after a save, so the next training gets a fresh default name.

    Parameters
    ----------
    crops_dir : Path, optional
        Default training crops folder (``results/repair_training_crops``).
    exchange_dir : Path, optional
        Default Drive exchange folder (``ipad_batches.EXCHANGE_DIR``).
    """

    def __init__(self, crops_dir: Optional[Path] = None,
                 exchange_dir: Optional[Path] = None) -> None:
        import crop_ledger
        import label_suspects as ls

        if crops_dir is None:
            crops_dir = crop_ledger.DEFAULT_ROOT.parent / "repair_training_crops"
        if exchange_dir is None:
            import ipad_batches

            exchange_dir = ipad_batches.EXCHANGE_DIR
        crops_csv = crop_ledger.DEFAULT_ROOT / crop_ledger.LEDGER_NAME
        self.ledgers: List[Path] = []
        self.run: Optional[RankerRun] = None
        self.models_root = ls.MODELS_ROOT
        self.w_ledger, row_ledger = mw.file_row(
            "Sample ledger:", filetypes=LEDGER_TYPES)
        self.btn_add = mw.action_button("Add", style="", width="100px")
        self.files = widgets.Select(options=[], rows=4,
                                    layout=widgets.Layout(width="95%"))
        self.btn_remove = mw.action_button("Remove", style="", width="100px")
        self.w_crops_ledger, row_crops_ledger = mw.file_row(
            "Crops ledger:", default=str(crops_csv) if crops_csv.is_file() else "",
            filetypes=CSV_TYPES)
        self.w_crops, row_crops = mw.dir_row("Crops folder:", default=str(crops_dir))
        self.w_exchange, row_exchange = mw.dir_row(
            "Drive folder:", default=str(exchange_dir))
        self.w_processes = mw.int_input(
            "Processes:", min(32, max(1, (os.cpu_count() or 2) // 2)))
        self.btn_train = mw.action_button("Train", style="success", width="120px")
        self.status = widgets.HTML()
        self.w_name = mw.text_input("Model name:", "")
        self.btn_save = mw.action_button("Save", width="120px")
        self.btn_save.disabled = True
        self.out = mw.output_area()

        self.btn_add.on_click(mw.handler(self.out)(self._add))
        self.btn_remove.on_click(mw.handler(self.out)(self._remove))
        self.btn_train.on_click(
            mw.handler(self.out, self.btn_train, busy="training...")(self._train))
        self.btn_save.on_click(mw.handler(self.out, self.btn_save)(self._save))
        self.panel = widgets.VBox([
            widgets.HBox([row_ledger, self.btn_add]),
            self.files,
            self.btn_remove,
            row_crops_ledger,
            row_crops,
            row_exchange,
            self.w_processes,
            self.btn_train,
            self.status,
            widgets.HBox([self.w_name, self.btn_save]),
            self.out,
        ])

    # -- ledger list
    def _refresh(self) -> None:
        self.files.options = [(f"{ledger_of(p)[1]}   ({p.parent})", i)
                              for i, p in enumerate(self.ledgers)]

    def _add(self, _=None) -> None:
        path = clean_path(self.w_ledger.value)
        if path is None or not path.is_file():
            raise RuntimeError(f"choose a <sample>{LEDGER_SUFFIX} file first")
        ledger_of(path)
        if path not in self.ledgers:
            self.ledgers.append(path)
        self._refresh()
        self.w_ledger.value = ""

    def _remove(self, _=None) -> None:
        if self.files.index is not None:
            del self.ledgers[self.files.index]
            self._refresh()

    # -- train and save
    def _train(self, _=None) -> None:
        self.run = None
        self.btn_save.disabled = True
        self.status.value = ""
        crops_csv = clean_path(self.w_crops_ledger.value)
        if not self.ledgers and crops_csv is None:
            raise RuntimeError("add a sample ledger or choose the crops ledger first")
        crops_dir = None
        if crops_csv is not None:
            crops_dir = clean_path(self.w_crops.value)
            if not crops_csv.is_file():
                raise RuntimeError(f"crops ledger not found: {crops_csv}")
            if crops_dir is None or not crops_dir.is_dir():
                raise RuntimeError("choose the training crops folder first")
        run = train_ranker(self.ledgers, crops_csv, crops_dir,
                           clean_path(self.w_exchange.value),
                           int(self.w_processes.value))
        self.status.value = f"<pre>{html.escape(ranker_report(run))}</pre>"
        for stage, seconds in run.seconds.items():
            print(f"{stage}: {seconds:.1f} s")
        self.run = run
        if not self.w_name.value.strip():
            self.w_name.value = f"ranker_{datetime.now():%Y%m%d_%H%M}"
        self.btn_save.disabled = False

    def _save(self, _=None) -> None:
        import label_suspects as ls

        if self.run is None:
            raise RuntimeError("train first")
        name = self.w_name.value.strip()
        if not _MODEL_NAME.match(name):
            raise RuntimeError("the model name must be a plain folder name "
                               "(letters, digits, '.', '_', '-')")
        try:
            folder = ls.save_model(self.run.model, self.run.report, name,
                                   self.run.training, root=self.models_root)
        except FileExistsError as refusal:
            print(f"not saved: {refusal}")
            return
        print(f"saved in {folder}")
        self.w_name.value = ""

    def display(self) -> None:
        display(self.panel)


# ------------------------------------------------------------------ suspects
SUSPECTS_DOCK = "Suspects"
NO_MODEL = ("no model found in {root}: train and save one in notebook "
            "X_label_feedback (part 3) first")


@dataclass(eq=False)
class ScoredSample:
    """What :func:`score_sample` produced.

    Attributes
    ----------
    suspects : pd.DataFrame
        ``label_suspects.score`` output, most suspect first.
    root : Path
        The saved label file (``<sample>_E-auto_<sha8>.tif``) the suspects
        were scored on.
    sha1 : str
        SHA-1 of the label array (``label_lineage.labels_sha1``).
    csv, record : Path
        The suspects CSV and its JSON record.
    cached : bool
        True when the feature table came from the cache.
    seconds : dict of str to float
        Duration of the stages.
    """

    suspects: pd.DataFrame
    root: Path
    sha1: str
    csv: Path
    record: Path
    cached: bool
    seconds: Dict[str, float]


def score_sample(labels: np.ndarray, image: np.ndarray, spacing: Sequence[float],
                 lowhigh: Tuple[float, float], sample: str, model_folder: Path,
                 folder: Path, flows_path: Optional[Path] = None,
                 image_source: str = "", processes: int = 0,
                 channel: Optional[int] = None) -> ScoredSample:
    """Score the labels of a sample with a saved ranker model.

    In order: save *labels* as ``<sample>_E-auto_<sha8>.tif`` in *folder*
    (``label_lineage.save_root``; skipped when it exists), the features of
    every label (cached as ``<sample>_features.parquet`` under
    ``label_suspects.feature_key`` -- the key training uses, so a table
    measured by either serves both; with E's flows checkpoint the Cellpose
    features too), ``label_suspects.score``, and
    ``label_suspects.write_suspects`` (``<sample>_suspects.csv`` / ``.json``
    with the saved file and the SHA-1 of *labels*).

    Parameters
    ----------
    labels : np.ndarray
        ``(Z, Y, X)`` labels to score.
    image : np.ndarray
        ``(Z, Y, X)`` nuclear stain.
    spacing : sequence of float
        Voxel size ``(z, y, x)`` in um.
    lowhigh : (float, float)
        Tissue range of the stain.
    sample : str
        File stem the outputs are named after.
    model_folder : Path
        A ``results/label_suspects/models/<name>`` folder.
    folder : Path
        The ``label_ledger`` folder of the sample's workspace (created when
        missing).
    flows_path : Path, optional
        E's ``_flows_checkpoint.npz``; None gives NaN Cellpose features.
    image_source : str
        Names the image in the cache key: its file, as a ledger's chain
        names it.
    processes : int
        Worker processes for the features.
    channel : int, optional
        Channel of *image_source*, for the cache key.

    Returns
    -------
    ScoredSample
    """
    import label_lineage as ll
    import label_suspects as ls

    seconds: Dict[str, float] = {}
    folder = Path(folder)
    started = time.perf_counter()
    root = ll.save_root(labels, sample, folder)
    sha1 = ll.labels_sha1(labels)
    seconds["save labels"] = time.perf_counter() - started

    computed: List[bool] = []

    def compute() -> pd.DataFrame:
        computed.append(True)
        cellprob = dP = None
        if flows_path is not None:
            with np.load(str(flows_path), allow_pickle=False) as checkpoint:
                cellprob, dP = checkpoint["cellprob"], checkpoint["dP"]
        return ls.features(labels, image, spacing, lowhigh, cellprob, dP,
                           processes=processes)

    started = time.perf_counter()
    key = ls.feature_key(root, image_source, channel, spacing, lowhigh, flows_path)
    table = ls.cached(folder / f"{sample}{ls.FEATURES_SUFFIX}", key, compute)
    seconds["features"] = time.perf_counter() - started

    started = time.perf_counter()
    model = ls.load_model(model_folder)
    suspects = ls.score(model, table)
    csv, record = ls.write_suspects(suspects, folder, sample, root, sha1, model.name)
    seconds["score"] = time.perf_counter() - started
    return ScoredSample(suspects, root, sha1, csv, record, not computed, seconds)


def model_folders(root: Path) -> List[Path]:
    """Saved ranker models under *root* (folders holding ``model.joblib``),
    newest name first."""
    import label_suspects as ls

    root = Path(root)
    if not root.is_dir():
        return []
    return sorted((p for p in root.iterdir() if (p / ls.MODEL_FILE).is_file()),
                  key=lambda p: p.name, reverse=True)


def model_summary(folder: Path) -> str:
    """One line about a saved model: kinds trained and the gate."""
    import label_suspects as ls

    try:
        record = json.loads((Path(folder) / ls.RECORD_FILE).read_text("utf-8"))
    except (OSError, ValueError):
        return "no record.json beside the model"
    gate = "gate passed" if record.get("passes_gate") else "gate not passed"
    kinds = ", ".join(record.get("kinds_trained", [])) or "none"
    return f"kinds trained: {kinds}; {gate}"


def open_crop_repair_widget(viewer) -> Optional[Any]:
    """The crop-repair mode widget docked in *viewer*, if one is open."""
    from repair_widget import CropRepairModeWidget

    docks = getattr(viewer.window, "_dock_widgets", {})
    for dock in list(docks.values()):
        inner = dock.widget() if callable(getattr(dock, "widget", None)) else dock
        for candidate in (dock, inner):
            if isinstance(candidate, CropRepairModeWidget):
                return candidate
    return None


class SuspectScorePanel:
    """Score a labels layer with a saved ranker and walk the suspects.

    Pick the labels layer and a model, then **Score**: the labels are saved
    as ``<sample>_E-auto_<sha8>.tif`` in the ``label_ledger`` of E's
    workspace -- the parent of E's results folder, which E sets from the
    picked file (``workspace.notebook_output_dir``), so the label ledger
    sits beside the E exports of this sample -- their features computed
    (cached beside; with E's flows checkpoint the Cellpose features too),
    the model applied, ``<sample>_suspects.csv`` / ``.json`` written, and
    the suspect navigator (:mod:`suspect_navigator`) docked in napari, its
    *Add to crop selection* connected to the crop repair when it runs.
    Used by notebook ``E+_repair_labels`` (3. REVIEW).

    Parameters
    ----------
    viewer : napari.Viewer
    layer_picker_default : str
        Name, or start of the name, of the labels layer chosen first (e.g.
        ``'Refined'``).
    image : np.ndarray
        ``(Z, Y, X)`` nuclear stain the labels belong to.
    spacing : sequence of float
        Voxel size ``(z, y, x)`` in um.
    lowhigh : (float, float), optional
        Tissue range of the stain; when None, *range_from*.
    sample : str
        File stem the outputs are named after.
    flows_path : Path, optional
        E's ``_flows_checkpoint.npz``; used when the file exists.
    range_from : (path, channel), optional
        The original file and channel whose dataset range
        (``normalization.dataset_range``) scales the stain; without both
        *lowhigh* and *range_from* the tissue range of *image* is used.  It
        also names the image in the feature cache key, as a ledger's chain
        does, so training reuses the features measured here.
    models_root : Path, optional
        Models folder (``label_suspects.MODELS_ROOT``).
    """

    def __init__(self, viewer, layer_picker_default: str, image: np.ndarray,
                 spacing: Sequence[float],
                 lowhigh: Optional[Tuple[float, float]] = None, sample: str = "",
                 flows_path: Optional[Path] = None,
                 range_from: Optional[Tuple[Path, int]] = None,
                 models_root: Optional[Path] = None) -> None:
        import label_layers
        import label_suspects as ls

        self.viewer = viewer
        self.image = image
        self.spacing = tuple(float(s) for s in spacing)
        self.lowhigh = lowhigh
        self.range_from = range_from
        self.sample = sample
        self.flows_path = (Path(flows_path)
                           if flows_path and Path(flows_path).is_file() else None)
        self.models_root = Path(models_root) if models_root else ls.MODELS_ROOT
        self.navigator: Optional[Any] = None
        self.result: Optional[ScoredSample] = None

        self.w_layer = label_layers.labels_layer_picker(
            viewer, "Labels:", prefer=(layer_picker_default, "Segmentation"))
        named = [n for n in self.w_layer.options if n.startswith(layer_picker_default)]
        if named:
            self.w_layer.value = named[-1]
        folders = model_folders(self.models_root)
        self.w_model = mw.dropdown("Model:", options=[p.name for p in folders])
        self.model_note = widgets.HTML()
        self.w_processes = mw.int_input(
            "Processes:", min(32, max(1, (os.cpu_count() or 2) // 2)))
        self.btn_score = mw.action_button("Score", style="success", width="120px")
        self.out = mw.output_area()
        if folders:
            self.w_model.observe(self._model_changed, names="value")
            self._model_changed()
        else:
            self.btn_score.disabled = True
            self.btn_score.tooltip = "No saved model to score with"
            self.model_note.value = html.escape(
                NO_MODEL.format(root=self.models_root))
        self.btn_score.on_click(
            mw.handler(self.out, self.btn_score, busy="scoring...")(self._score))
        self.panel = widgets.VBox([
            self.w_layer, widgets.HBox([self.w_model, self.w_processes]),
            self.model_note, self.btn_score, self.out,
        ])

    def _model_changed(self, _=None) -> None:
        if self.w_model.value:
            self.model_note.value = html.escape(
                model_summary(self.models_root / self.w_model.value))

    # -- scoring
    def _tissue_range(self) -> Tuple[float, float]:
        """*lowhigh*, else the dataset range of the original, else the tissue
        range of the image."""
        if self.lowhigh is not None:
            return tuple(float(v) for v in self.lowhigh)  # type: ignore[return-value]
        import normalization

        if self.range_from is not None:
            path, channel = self.range_from
            path = Path(path)
            stored = normalization.dataset_range(
                path, int(channel),
                volume=None if path.suffix.lower() == ".ims" else self.image)
            low, high = stored["lowhigh"]
            return float(low), float(high)
        return normalization.tissue_range(self.image)

    def _picked_labels(self) -> np.ndarray:
        name = self.w_layer.value
        if not name or name not in self.viewer.layers:
            raise RuntimeError("pick a labels layer first")
        labels = np.asarray(self.viewer.layers[name].data)
        if labels.shape != self.image.shape:
            raise RuntimeError(f"layer '{name}' has shape {labels.shape}, the "
                               f"nuclei image {self.image.shape}")
        return labels

    def _score(self, _=None) -> None:
        import label_lineage as ll
        import workspace

        if not self.w_model.value:
            raise RuntimeError(NO_MODEL.format(root=self.models_root))
        labels = self._picked_labels()
        lowhigh = self._tissue_range()
        source, channel = ((str(self.range_from[0]), int(self.range_from[1]))
                           if self.range_from else (self.sample, None))
        folder = ll.ledger_dir(workspace.notebook_output_dir().parent)
        result = score_sample(
            labels, self.image, self.spacing, lowhigh, self.sample,
            self.models_root / self.w_model.value, folder, self.flows_path,
            source, int(self.w_processes.value), channel)
        self.result = result
        print(f"{len(result.suspects)} labels scored with {self.w_model.value} "
              f"({'features from cache' if result.cached else 'features computed'}); "
              + ", ".join(f"{k} {v:.1f} s" for k, v in result.seconds.items()))
        if self.flows_path is None:
            print("no flows checkpoint: Cellpose features are missing, the ranking "
                  "leans on shape and intensity only")
        print(f"labels saved as {result.root}")
        print(f"suspects in {result.csv}")
        self._dock(labels)

    def _dock(self, labels: np.ndarray) -> None:
        """Dock a navigator on the scored labels, in place of an earlier one."""
        from suspect_navigator import SuspectNavigator

        window = self.viewer.window
        docks = getattr(window, "_dock_widgets", {})
        if SUSPECTS_DOCK in docks:
            window.remove_dock_widget(docks[SUSPECTS_DOCK])
        crop = open_crop_repair_widget(self.viewer)
        self.navigator = SuspectNavigator(
            self.viewer, labels, self.result.suspects, self.spacing,
            None if crop is None else crop.add_label)
        window.add_dock_widget(self.navigator, name=SUSPECTS_DOCK, area="right")
        if crop is None:
            print("'Add to crop selection' works once the crop repair runs "
                  "(4. REPAIR, Mode: Crops)")

    def display(self) -> None:
        display(self.panel)
