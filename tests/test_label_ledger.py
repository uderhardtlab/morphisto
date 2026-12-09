"""label_ledger: every change along one sample's chain of label files, with
the reason of each deletion and the root labels each change goes back to."""
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import json  # noqa: E402
import weakref  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402

import label_ledger as lg  # noqa: E402
import label_lineage as ll  # noqa: E402
from label_lineage import Chain, ChainFile  # noqa: E402

SHAPE = (12, 48, 48)


def _empty(dtype=np.int32):
    return np.zeros(SHAPE, dtype)


def _cell(slot):
    """Z, Y, X ranges of an 8 x 8 x 8 box on a 4 x 4 grid with 3-voxel gaps."""
    y0 = 2 + (slot // 4) * 11
    x0 = 2 + (slot % 4) * 11
    return (2, 10), (y0, y0 + 8), (x0, x0 + 8)


def _put(vol, label, slot, *, grow=0, half=None):
    """Paint *label* into *slot*; *grow* widens it in X (a reshape), *half*
    0 / 1 keeps the left / right half of the widened box (split pieces)."""
    z, y, x = _cell(slot)
    x0, x1 = x[0], x[1] + grow
    if half == 0:
        x1 = (x0 + x1) // 2
    elif half == 1:
        x0 = (x0 + x1) // 2
    vol[z[0]:z[1], y[0]:y[1], x0:x1] = label
    return vol


def _region(slot):
    z, y, x = _cell(slot)
    return slice(*z), slice(*y), slice(*x)


def _chain(tmp_path, steps, sample="s"):
    """Chain from ``(stage, volume, classes or None)`` per file, root first."""
    files = []
    for i, (stage, vol, classes) in enumerate(steps):
        path = tmp_path / f"{sample}_{i}_{stage}.tif"
        tifffile.imwrite(path, vol, photometric="minisblack")
        table = None
        if classes is not None:
            table = tmp_path / f"{sample}_{i}_classification.csv"
            pd.DataFrame(
                {"label_id": list(classes), "class": list(classes.values())}
            ).to_csv(table, index=False)
        files.append(ChainFile(path, stage, table))
    return Chain(sample, files)


def _rows(ledger, kind=None, step=None):
    rows = ledger.rows
    if kind is not None:
        rows = rows[rows["kind"] == kind]
    if step is not None:
        rows = rows[rows["step"] == step]
    return rows


def _only(ledger, kind, step):
    rows = _rows(ledger, kind, step)
    assert len(rows) == 1, rows
    return rows.iloc[0]


def test_reasons_from_lineage_review_and_unknown(tmp_path):
    root = _empty()
    for label in range(1, 7):
        _put(root, label, label - 1)
    e = _put(_put(_empty(), 5, 4), 6, 5, grow=2)
    f = _put(_empty(), 6, 5, grow=2)
    chain = _chain(tmp_path, [("E-auto", root, None), ("F", e, None), ("G", f, None)])
    ll.write(
        chain.files[1].path,
        "F",
        chain.files[0].path,
        id_floor=6,
        removed={"tissue_mask": [1], "unclassified": [2], "size_filter": [3]},
    )

    ledger = lg.build(chain)

    deleted = _rows(ledger, "deleted", 1)
    reasons = {ids[0]: r for ids, r in zip(deleted["before_ids"], deleted["reason"])}
    assert reasons == {
        1: "tissue_mask",
        2: "unclassified",
        3: "size_filter",
        4: "review",
    }
    assert set(deleted["stage"]) == {"F"}
    assert _only(ledger, "reshaped", 1)["reason"] == ""
    late = _only(ledger, "deleted", 2)
    assert late["before_ids"] == [5]
    assert late["reason"] == "unknown"
    assert late["stage"] == "G"
    head = ["step", "stage", "kind", "reason", "root_ids"]
    assert list(ledger.rows.columns[:5]) == head


def test_roots_through_reshape_then_split(tmp_path):
    root = _put(_put(_put(_put(_empty(), 5, 0), 7, 1), 8, 2), 2, 3)
    e = _put(_put(_put(_put(_empty(), 9, 0, grow=2), 17, 1), 18, 2), 2, 3)
    f = _put(_put(_empty(), 20, 0, grow=2, half=0), 21, 0, grow=2, half=1)
    _put(_put(_put(f, 30, 1), 30, 2), 2, 3)
    chain = _chain(tmp_path, [("E-auto", root, None), ("F", e, None), ("G", f, None)])

    ledger = lg.build(chain)

    reshaped = _only(ledger, "reshaped", 1)
    assert reshaped["before_ids"] == [5] and reshaped["after_ids"] == [9]
    assert reshaped["root_ids"] == [5]
    split = _only(ledger, "split", 2)
    assert split["before_ids"] == [9] and split["after_ids"] == [20, 21]
    assert split["root_ids"] == [5]
    merge = _only(ledger, "merge", 2)
    assert merge["before_ids"] == [17, 18]
    assert merge["root_ids"] == [7, 8]
    assert len(ledger.rows) == 3


def test_added_has_no_root(tmp_path):
    root = _put(_empty(), 1, 0)
    e = _put(_put(_empty(), 1, 0), 2, 1)
    f = _put(_put(_put(_empty(), 1, 0), 3, 1, half=0), 4, 1, half=1)
    chain = _chain(tmp_path, [("E-auto", root, None), ("F", e, None), ("G", f, None)])

    ledger = lg.build(chain)

    added = _only(ledger, "added", 1)
    assert added["before_ids"] == [] and added["after_ids"] == [2]
    assert added["root_ids"] == []
    split = _only(ledger, "split", 2)
    assert split["before_ids"] == [2]
    assert split["root_ids"] == []


def test_unchanged_and_bulk_removed_roots(tmp_path):
    root = _empty()
    for label in range(1, 8):
        _put(root, label, label - 1)
    e = _put(_put(_put(_empty(), 11, 0), 2, 1), 4, 3)
    _put(_put(e, 60, 5, half=0), 61, 5, half=1)
    f = _put(_put(_empty(), 21, 0), 2, 1)
    _put(_put(f, 60, 5, half=0), 61, 5, half=1)
    chain = _chain(
        tmp_path,
        [
            ("E-auto", root, None),
            ("F", e, {11: "positive", 2: "positive", 4: "negative"}),
            ("G", f, {21: "positive", 2: "negative"}),
        ],
    )
    ll.write(
        chain.files[1].path,
        "F",
        chain.files[0].path,
        id_floor=61,
        removed={"tissue_mask": [3], "unclassified": [7]},
    )

    ledger = lg.build(chain)

    assert _only(ledger, "reclassified", 2)["before_ids"] == [2]
    assert _only(ledger, "deleted", 2)["reason"] == "unknown"
    unchanged = ledger.unchanged_roots()
    assert isinstance(unchanged, np.ndarray)
    assert unchanged.tolist() == [1, 2]
    bulk = ledger.bulk_removed_roots()
    assert isinstance(bulk, np.ndarray)
    assert bulk.tolist() == [3, 4, 7]


def _bulk_chain(tmp_path):
    """Root 1 kept, 3 masked out and 8 size-filtered in F, 5 deleted by
    review in F, 4 deleted in G (no lineage: unknown); F adds 9, which
    overlaps a corner of root 3 too little to link."""
    root = _empty(np.uint16)
    for label, slot in ((1, 0), (3, 1), (4, 2), (5, 3), (8, 4)):
        _put(root, label, slot)
    added = (slice(2, 10), slice(2, 10), slice(19, 24))
    e = _put(_put(_empty(np.uint16), 1, 0), 4, 2)
    e[added] = 9
    f = _put(_empty(np.uint16), 1, 0)
    f[added] = 9
    chain = _chain(tmp_path, [("E-auto", root, None), ("F", e, None), ("G", f, None)])
    ll.write(
        chain.files[1].path,
        "F",
        chain.files[0].path,
        id_floor=9,
        removed={"tissue_mask": [3], "size_filter": [8]},
    )
    return chain, root, f


def test_best_known_keeps_bulk_removed_drops_review_deleted(tmp_path):
    chain, root, last = _bulk_chain(tmp_path)
    ledger = lg.build(chain)
    root_copy, last_copy = root.copy(), last.copy()

    best = lg.best_known(ledger, root, last, id_floor=9)

    assert best is not last and best is not root
    np.testing.assert_array_equal(root, root_copy)
    np.testing.assert_array_equal(last, last_copy)
    expected = last.astype(np.int64)
    expected[(root == 3) & (last == 0)] = 3
    expected[root == 4] = 4
    np.testing.assert_array_equal(best.astype(np.int64), expected)
    assert not np.any(best == 5) and not np.any(best == 8)
    assert np.all(best[2:10, 2:10, 19:24] == 9)


def test_best_known_reids_collisions(tmp_path):
    root = _empty(np.uint16)
    for label in range(1, 5):
        _put(root, label, label - 1)
    e = _put(_put(_empty(np.uint16), 3, 0), 4, 1)
    chain = _chain(tmp_path, [("E-auto", root, None), ("F", e, None)])
    ll.write(
        chain.files[1].path,
        "F",
        chain.files[0].path,
        id_floor=65535,
        removed={"tissue_mask": [3, 4]},
    )
    ledger = lg.build(chain)
    assert ledger.bulk_removed_roots().tolist() == [3, 4]

    best = lg.best_known(ledger, root, e, id_floor=65535)

    assert np.iinfo(best.dtype).max >= 65537
    assert np.all(best[_region(0)] == 3) and np.all(best[_region(1)] == 4)
    assert np.all(best[_region(2)] == 65536)
    assert np.all(best[_region(3)] == 65537)
    assert sorted(np.unique(best).tolist()) == [0, 3, 4, 65536, 65537]

    low = lg.best_known(ledger, root, e, id_floor=0)
    assert np.all(low[_region(2)] == 5) and np.all(low[_region(3)] == 6)


def _fixes_chain(tmp_path):
    """Root 1 kept (reclassified in G), 2 split in F (piece 11 renamed 15 in
    G), 3 reshaped in F, 4 + 5 merged into 12 in F, 6 masked out in F, 13
    added in F."""
    root = _empty()
    for label in range(1, 7):
        _put(root, label, label - 1)
    e = _put(_put(_put(_empty(), 1, 0), 10, 1, half=0), 11, 1, half=1)
    _put(_put(_put(_put(e, 3, 2, grow=2), 12, 3), 12, 4), 13, 6)
    f = _put(_put(_put(_empty(), 1, 0), 10, 1, half=0), 15, 1, half=1)
    _put(_put(_put(_put(f, 3, 2, grow=2), 12, 3), 12, 4), 13, 6)
    chain = _chain(
        tmp_path,
        [
            ("E-auto", root, None),
            ("F", e, {1: "positive", 10: "negative"}),
            ("G", f, {1: "negative", 10: "negative"}),
        ],
        sample="NA13",
    )
    ll.write(
        chain.files[1].path,
        "F",
        chain.files[0].path,
        id_floor=13,
        removed={"tissue_mask": [6]},
    )
    return chain


def test_fixed_ids(tmp_path):
    ledger = lg.build(_fixes_chain(tmp_path))

    assert _only(ledger, "reclassified", 2)["after_ids"] == [1]
    fixed = ledger.fixed_ids()
    assert isinstance(fixed, np.ndarray)
    assert fixed.tolist() == [3, 10, 12, 13, 15]
    assert ledger.unchanged_roots().tolist() == [1]


def test_save_load_round_trip(tmp_path):
    ledger = lg.build(_fixes_chain(tmp_path))
    assert set(ledger.rows["kind"]) >= {
        "split",
        "merge",
        "reshaped",
        "added",
        "deleted",
        "reclassified",
    }

    paths = ledger.save(tmp_path / "label_ledger")

    assert set(paths) == {"chain", "ledger", "meta"}
    assert paths["chain"].name == "NA13_chain.json"
    assert paths["ledger"].name == "NA13_ledger.csv"
    assert paths["meta"].name == "NA13_ledger.json"
    assert all(p.is_file() for p in paths.values())
    header = paths["ledger"].read_text(encoding="utf-8").splitlines()[0]
    assert header.startswith("step,stage,kind,reason,root_ids,")
    assert json.loads(paths["meta"].read_text(encoding="utf-8"))["n_root_labels"] == 6

    back = lg.Ledger.load(tmp_path / "label_ledger", "NA13")

    assert back.n_root_labels == ledger.n_root_labels == 6
    assert back.id_maps == ledger.id_maps
    assert all(isinstance(k, int) for m in back.id_maps for k in m)
    assert [(f.path, f.stage, f.classes) for f in back.chain.files] == [
        (f.path, f.stage, f.classes) for f in ledger.chain.files
    ]
    assert list(back.rows.columns) == list(ledger.rows.columns)
    pd.testing.assert_frame_equal(
        back.rows.drop(columns=["root_ids", "before_ids", "after_ids", "bbox"]),
        ledger.rows.drop(columns=["root_ids", "before_ids", "after_ids", "bbox"]),
    )
    for col in ("root_ids", "before_ids", "after_ids"):
        assert back.rows[col].tolist() == ledger.rows[col].tolist()
        assert all(type(v) is int for ids in back.rows[col] for v in ids)
    assert back.rows["bbox"].tolist() == ledger.rows["bbox"].tolist()
    assert all(isinstance(b, tuple) for b in back.rows["bbox"])
    added = back.rows[back.rows["kind"] == "added"].iloc[0]
    assert added["before_ids"] == [] and added["root_ids"] == []
    assert back.rows.loc[back.rows["kind"] != "deleted", "reason"].eq("").all()
    assert back.unchanged_roots().tolist() == ledger.unchanged_roots().tolist()
    assert back.bulk_removed_roots().tolist() == ledger.bulk_removed_roots().tolist()
    assert back.fixed_ids().tolist() == ledger.fixed_ids().tolist()


def _raw_and_refined():
    """Raw Cellpose (1 + 2 halves of one nucleus, 5, 6, 8) and its
    refinement (1 merged, 5 reshaped, 6 renamed 16, 8 renamed 7)."""
    raw = _put(_put(_empty(), 1, 0, half=0), 2, 0, half=1)
    _put(_put(_put(raw, 5, 1), 6, 2), 8, 3)
    refined = _put(_put(_put(_empty(), 1, 0), 5, 1, grow=2), 16, 2)
    _put(refined, 7, 3)
    return raw, refined


def _recording(loaded):
    def load(path):
        loaded.append(Path(path))
        return tifffile.imread(path)

    return load


def test_root_is_last_leading_e_auto_file(tmp_path):
    """Raw -> refined (both E-auto) -> F: the refined labels are the root;
    the raw file is never loaded and leaves no trace in the ledger."""
    raw, refined = _raw_and_refined()
    e = _put(_put(_empty(), 30, 0, half=0), 31, 0, half=1)
    _put(_put(e, 5, 1, grow=2), 16, 2)
    chain = _chain(
        tmp_path, [("E-auto", raw, None), ("E-auto", refined, None), ("F", e, None)]
    )
    ll.write(
        chain.files[2].path,
        "F",
        chain.files[1].path,
        id_floor=31,
        removed={"tissue_mask": [7]},
    )
    loaded = []

    ledger = lg.build(chain, load=_recording(loaded))

    assert loaded == [chain.files[1].path, chain.files[2].path]
    assert ledger.root_index == 1
    assert ledger.root_file.path == chain.files[1].path
    assert set(ledger.rows["step"]) == {2}
    split = _only(ledger, "split", 2)
    assert split["before_ids"] == [1] and split["root_ids"] == [1]
    assert ledger.id_maps[0] == {} and len(ledger.id_maps) == 2
    assert ledger.n_root_labels == 4
    assert ledger.unchanged_roots().tolist() == [5, 16]
    assert ledger.bulk_removed_roots().tolist() == [7]
    assert ledger.fixed_ids().tolist() == [30, 31]
    best = lg.best_known(ledger, refined, e, id_floor=31)
    assert np.all(best[_region(3)] == 7)


def test_all_e_auto_chain_like_one_file_chain(tmp_path):
    raw, refined = _raw_and_refined()
    chain = _chain(tmp_path, [("E-auto", raw, None), ("E-auto", refined, None)])
    one = Chain("s", [chain.files[1]])
    loaded_all, loaded_one = [], []

    both = lg.build(chain, load=_recording(loaded_all))
    alone = lg.build(one, load=_recording(loaded_one))

    assert loaded_all == loaded_one == [chain.files[1].path]
    assert both.root_file.path == alone.root_file.path == chain.files[1].path
    assert both.id_maps == [{}] and alone.id_maps == []
    for ledger in (both, alone):
        assert len(ledger.rows) == 0
        assert ledger.n_root_labels == 4
        assert ledger.unchanged_roots().tolist() == []
        assert ledger.fixed_ids().tolist() == []
        assert ledger.bulk_removed_roots().tolist() == []


def test_build_holds_at_most_two_volumes():
    vols = [_put(_empty(), 1, 0), _put(_empty(), 1, 0, grow=1)]
    vols += [_put(_empty(), 1, 0, grow=2), _put(_empty(), 1, 0, grow=3)]
    alive = []

    def load(path):
        assert sum(ref() is not None for ref in alive) <= 1
        vol = vols[int(Path(path).stem)].copy()
        alive.append(weakref.ref(vol))
        return vol

    chain = Chain("m", [ChainFile(Path(f"{i}.tif"), "F") for i in range(4)])
    ledger = lg.build(chain, load=load)

    assert len(alive) == 4
    assert len(ledger.id_maps) == 3


def test_overview_lists_samples_and_rates(tmp_path):
    ledger = lg.build(_fixes_chain(tmp_path))
    folder = tmp_path / "label_ledger"
    ledger.save(folder)
    crops = tmp_path / "crops_ledger.csv"
    pd.DataFrame(
        {
            "crop": ["a", "a", "b"],
            "sample": ["NA13", "NA13", "OLD-1"],
            "kind": ["split", "unchanged", "merged"],
            "interior": [True, False, True],
        }
    ).to_csv(crops, index=False)

    path = lg.write_overview(folder, crops)

    assert path == folder / "overview.html"
    text = path.read_text(encoding="utf-8")
    assert text.isascii() and "<table" in text
    assert "NA13" in text and "OLD-1" in text
    rows = ledger.rows
    errors = rows[~rows["kind"].isin(["unchanged", "reclassified"])]
    errors = errors[~((errors["kind"] == "deleted")
                      & errors["reason"].isin(lg.BULK_REASONS))]
    n_split = int(((errors["kind"] == "split") & (errors["stage"] == "F")).sum())
    assert n_split >= 1
    assert f"{1000 * n_split / ledger.n_root_labels:.1f}" in text
    assert "bulk removed" in text  # the tissue_mask deletion, not an error
    assert "reclassified" not in text.split("bulk removed")[0].split("NA13")[-1]


def test_overview_counts_size_filter_deletions_as_errors(tmp_path):
    root = _empty()
    for label in range(1, 7):
        _put(root, label, label - 1)
    e = _put(_put(_empty(), 5, 4), 6, 5)
    f = _put(_empty(), 6, 5)
    chain = _chain(tmp_path, [("E-auto", root, None), ("F", e, None), ("G", f, None)])
    ll.write(chain.files[1].path, "F", chain.files[0].path, id_floor=6,
             removed={"tissue_mask": [1], "unclassified": [2], "size_filter": [3]})
    folder = tmp_path / "label_ledger"
    lg.build(chain).save(folder)

    text = lg.write_overview(folder).read_text(encoding="utf-8")

    errors, bulk = text.split("bulk removed")
    # F deleted 3 (size filter) and 4 (review): both errors
    assert "<td>deleted</td><td>F</td><td>2</td>" in errors
    assert all(r in bulk for r in ("tissue_mask", "unclassified", "unknown"))
    assert "size_filter" not in text


def test_overview_without_crops_ledger(tmp_path):
    ledger = lg.build(_fixes_chain(tmp_path))
    ledger.save(tmp_path)
    text = lg.write_overview(tmp_path).read_text(encoding="utf-8")
    assert "NA13" in text and "Crop" not in text


def test_label_feedback_notebook_compiles():
    nb_path = _root / "notebooks" / "X_label_feedback.ipynb"
    raw = nb_path.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    notebook = json.loads(raw.decode("utf-8"))
    sources = []
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code":
            compile(source, "X_label_feedback", "exec")
            assert "def " not in source and "class " not in source
        sources.append(source)
    joined = "\n".join(sources)
    assert "LedgerPanel().display()" in joined and "CropLedgerPanel" in joined
    # project style: markdown heading lines with a styled inner span (PyCharm
    # folds sections only under markdown headings), the environment line of
    # the other notebooks
    assert "<div" not in joined and "<h2" not in joined
    headings = [line for s in sources for line in s.splitlines()
                if line.startswith("#") and "<span" in line]
    assert headings[0].startswith('# <span style="display:block;background:#1e3a8a')
    assert sum(h.startswith("## <span") for h in headings) == 3
    assert "- environment: ***danuser***" in joined
