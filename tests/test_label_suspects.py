"""label_suspects: per-label shape, neighbour, intensity and Cellpose measures
the suspect ranker learns from, the flow-consistency map, the parquet cache,
the training targets from ledgers, the per-kind models, their held-out
evaluation and gate, the model records, scoring with the random share, and
the inputs and feature tables of samples and crops."""
import json
import os
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import numpy.testing as npt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

import label_ledger as lg  # noqa: E402
import label_suspects as ls  # noqa: E402
from label_lineage import Chain, ChainFile  # noqa: E402

LOWHIGH = (0.0, 1.0)


def _ball(shape, centre_um, radius_um, spacing):
    """Boolean ball of *radius_um* around *centre_um* (z, y, x in um)."""
    grids = np.ogrid[tuple(slice(0, n) for n in shape)]
    dist2 = sum((g * s - c) ** 2 for g, s, c in zip(grids, spacing, centre_um))
    return dist2 <= radius_um ** 2


def _features(labels, spacing, image=None, **kwargs):
    if image is None:
        image = np.zeros(labels.shape, np.float32)
    return ls.features(labels, image, spacing, LOWHIGH, **kwargs)


def _contact_labels():
    """1 and 2 two 4^3 cubes sharing a face, 3 an isolated cube."""
    labels = np.zeros((10, 10, 20), np.int32)
    labels[3:7, 3:7, 3:7] = 1
    labels[3:7, 3:7, 7:11] = 2
    labels[3:7, 3:7, 14:17] = 3
    return labels


def test_output_layout():
    table = _features(_contact_labels(), (1.0, 1.0, 1.0))
    assert table.index.name == "label_id"
    assert list(table.index) == [1, 2, 3]
    assert list(table.columns) == list(ls.FEATURES) + [
        "centroid_z", "centroid_y", "centroid_x"]
    npt.assert_allclose(table.loc[1, ["centroid_z", "centroid_y", "centroid_x"]],
                        [4.5, 4.5, 4.5])


def test_two_touching_spheres_vs_one():
    spacing = (0.5, 0.5, 0.5)
    shape = (24, 32, 56)
    labels = np.zeros(shape, np.int32)
    labels[_ball(shape, (6, 8, 7), 3, spacing)] = 1
    labels[_ball(shape, (6, 8, 12), 3, spacing)] = 1
    labels[_ball(shape, (6, 8, 22), 3, spacing)] = 2
    table = _features(labels, spacing)
    assert table.loc[1, "dt_peaks"] == 2
    assert table.loc[2, "dt_peaks"] == 1
    assert table.loc[1, "solidity"] < table.loc[2, "solidity"]
    assert 0 < table.loc[1, "solidity"] <= 1
    assert 0 < table.loc[2, "solidity"] <= 1
    assert table.loc[1, "n_pieces"] == 1
    npt.assert_allclose(table.loc[2, "max_inscribed_um"], 3.0, atol=0.5)


def test_volume_and_extents_in_um():
    spacing = (2.0, 0.5, 0.5)
    labels = np.zeros((8, 20, 20), np.int32)
    labels[2:5, 4:12, 6:10] = 1                       # 3 x 8 x 4 voxels
    labels[2:4, 15:17, 2:4] = 2                       # two separate pieces
    labels[5:7, 15:17, 12:14] = 2
    table = _features(labels, spacing)
    one = table.loc[1]
    npt.assert_allclose(one["volume_um3"], 96 * 0.5)
    npt.assert_allclose(one["z_extent_um"], 6.0)
    major = 4 * np.sqrt((8 ** 2 - 1) / 12 * 0.25)
    minor = 4 * np.sqrt((4 ** 2 - 1) / 12 * 0.25)
    npt.assert_allclose(one["xy_major_um"], major)
    npt.assert_allclose(one["xy_minor_um"], minor)
    npt.assert_allclose(one["elongation"], 1 - minor / major)
    npt.assert_allclose(one["solidity"], 1.0)
    npt.assert_allclose(one["max_inscribed_um"], 1.0)
    assert one["n_pieces"] == 1
    npt.assert_allclose(one[["centroid_z", "centroid_y", "centroid_x"]],
                        [3.0, 7.5, 7.5])
    two = table.loc[2]
    assert two["n_pieces"] == 2
    npt.assert_allclose(two["z_extent_um"], 10.0)
    npt.assert_allclose(two["volume_um3"], 16 * 0.5)


def test_duplicate_centroids_nn_dist_small():
    spacing = (2.0, 0.5, 0.5)
    shape = (12, 40, 120)
    labels = np.zeros(shape, np.int32)
    centre = (12, 10, 10)
    shell = _ball(shape, centre, 4, spacing) & ~_ball(shape, centre, 2.5, spacing)
    labels[shell] = 2
    labels[_ball(shape, centre, 2, spacing)] = 1
    labels[_ball(shape, (12, 10, 50), 2, spacing)] = 3
    table = _features(labels, spacing)
    assert table.loc[1, "nn_dist_um"] < 0.1
    assert table.loc[2, "nn_dist_um"] < 0.1
    npt.assert_allclose(table.loc[3, "nn_dist_um"], 40.0, atol=0.01)
    assert table.loc[1, "n_within_10um"] == 1
    assert table.loc[3, "n_within_10um"] == 0


def test_single_label_has_no_nearest_neighbour():
    labels = np.zeros((6, 10, 10), np.int32)
    labels[2:4, 3:6, 3:6] = 5
    table = _features(labels, (1.0, 1.0, 1.0))
    assert list(table.index) == [5]
    assert np.isnan(table.loc[5, "nn_dist_um"])
    assert table.loc[5, "n_within_10um"] == 0


def test_contact_share_and_touching():
    table = _features(_contact_labels(), (1.0, 1.0, 1.0))
    npt.assert_allclose(table.loc[1, "contact_share"], 16 / 56)
    npt.assert_allclose(table.loc[2, "contact_share"], 16 / 56)
    npt.assert_allclose(table.loc[3, "contact_share"], 0.0)
    assert table.loc[1, "n_touching"] == 1
    assert table.loc[2, "n_touching"] == 1
    assert table.loc[3, "n_touching"] == 0


def test_ids_subset_keeps_all_neighbours():
    labels = _contact_labels()
    full = _features(labels, (1.0, 1.0, 1.0))
    part = _features(labels, (1.0, 1.0, 1.0), ids=[3, 2, 99])
    assert list(part.index) == [2, 3]
    pd.testing.assert_frame_equal(part, full.loc[[2, 3]])


def test_intensity_scaled_by_lowhigh():
    spacing = (2.0, 0.5, 0.5)
    labels = np.zeros((6, 30, 40), np.int32)
    labels[2:4, 10:20, 10:20] = 1
    labels[2:4, 10:20, 20:24] = 2                     # bright neighbour
    image = np.full(labels.shape, 30, np.uint16)
    image[2:4, 10:20, 10:15] = 60
    image[2:4, 10:20, 15:20] = 160
    image[labels == 2] = 210
    table = ls.features(labels, image, spacing, (10, 210))
    one = table.loc[1]
    npt.assert_allclose(one["int_mean"], 0.5, atol=1e-6)
    npt.assert_allclose(one["int_p10"], 0.25, atol=1e-6)
    npt.assert_allclose(one["int_p90"], 0.75, atol=1e-6)
    npt.assert_allclose(one["int_cv"], 0.5, atol=1e-6)
    # shell: background only (0.1), never the bright neighbour
    npt.assert_allclose(one["shell_contrast"], 0.4, atol=1e-6)


def test_int_cv_nan_for_dark_label():
    labels = np.zeros((6, 10, 10), np.int32)
    labels[2:4, 3:6, 3:6] = 1
    image = np.zeros(labels.shape, np.float32)
    table = ls.features(labels, image, (1.0, 1.0, 1.0), (5.0, 10.0))
    assert np.isnan(table.loc[1, "int_cv"])


def test_int_peaks_two_blobs():
    spacing = (2.0, 0.5, 0.5)
    labels = np.zeros((5, 40, 100), np.int32)
    labels[1:4, 5:35, 5:55] = 1
    labels[1:4, 5:35, 60:95] = 2
    zz, yy, xx = np.ogrid[:5, :40, :100]
    image = np.zeros(labels.shape, np.float32)
    for x in (18, 38, 78):
        image += np.exp(-(((zz - 2) * 2.0) ** 2 / (2 * 2.0 ** 2)
                          + ((yy - 20) * 0.5) ** 2 / (2 * 1.5 ** 2)
                          + ((xx - x) * 0.5) ** 2 / (2 * 1.5 ** 2)))
    table = ls.features(labels, image, spacing, LOWHIGH)
    assert table.loc[1, "int_peaks"] == 2
    assert table.loc[2, "int_peaks"] == 1


XY = 0.4613


def _blob_and_label(shape, spacing, slope=0.0, centre=None):
    """One smooth blob (sigma 3 um in z, 2 um in xy) in an ellipsoidal label
    (semi-axes 6 / 4 / 4 um), its centre moving *slope* um in x per um in z."""
    centre = centre or tuple(n // 2 for n in shape)
    zz, yy, xx = np.ogrid[tuple(slice(0, n) for n in shape)]
    dz = (zz - centre[0]) * spacing[0]
    dy = (yy - centre[1]) * spacing[1]
    dx = (xx - centre[2]) * spacing[2] - slope * dz
    image = np.exp(-(dz ** 2 / (2 * 3.0 ** 2) + dy ** 2 / (2 * 2.0 ** 2)
                     + dx ** 2 / (2 * 2.0 ** 2))).astype(np.float32)
    labels = ((dz / 6.0) ** 2 + (dy / 4.0) ** 2 + (dx / 4.0) ** 2 <= 1).astype(np.int32)
    return labels, image


@pytest.mark.parametrize("spacing_z", [2.0, 2.0 + 4e-16, 2.0000001])
def test_int_peaks_robust_to_spacing_round_off(spacing_z):
    spacing = (spacing_z, XY, XY)
    labels, image = _blob_and_label((12, 60, 60), spacing)
    table = ls.features(labels, image, spacing, LOWHIGH)
    assert table.loc[1, "int_peaks"] == 1


@pytest.mark.parametrize("slope", [0.5, 0.75, 1.0])
def test_int_peaks_tilted_blob_counts_once(slope):
    spacing = (2.0, XY, XY)
    labels, image = _blob_and_label((12, 70, 70), spacing, slope=slope)
    table = ls.features(labels, image, spacing, LOWHIGH)
    assert table.loc[1, "int_peaks"] == 1
    assert table.loc[1, "dt_peaks"] == 1


@pytest.mark.parametrize("planes_apart", [0, 1])
def test_int_peaks_blobs_4um_apart_in_xy(planes_apart):
    spacing = (2.0, XY, XY)
    shape = (8, 40, 60)
    labels = np.zeros(shape, np.int32)
    labels[1:7, 8:32, 8:52] = 1
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    image = np.zeros(shape, np.float32)
    for z, x_um in ((3, 10.0), (3 + planes_apart, 14.0)):
        image += np.exp(-(((zz - z) * 2.0) ** 2 / (2 * 2.0 ** 2)
                          + ((yy - 20) * XY) ** 2 / (2 * 1.0 ** 2)
                          + (xx * XY - x_um) ** 2 / (2 * 1.0 ** 2)))
    table = ls.features(labels, image, spacing, LOWHIGH)
    assert table.loc[1, "int_peaks"] == 2


def test_shell_robust_to_spacing_round_off():
    exact = (2.0, 0.5, 0.5)
    rounded = (2.0, 0.5 + 1e-12, 0.5 + 1e-12)
    ball = ls._ellipsoid_um(ls.SHELL_UM, exact)
    assert ball.shape == (1, 5, 5)
    npt.assert_array_equal(ls._ellipsoid_um(ls.SHELL_UM, rounded), ball)
    labels = np.zeros((6, 30, 30), np.int32)
    labels[2:4, 10:20, 10:20] = 1
    image = np.full(labels.shape, 30, np.uint16)
    image[:, 8, :] = 230                              # 2 voxels (1 um) out
    image[labels == 1] = 110
    shells = []
    for spacing in (exact, rounded):
        mask = labels == 1
        shell = ndi.binary_dilation(mask, ls._ellipsoid_um(ls.SHELL_UM, spacing))
        shells.append(int((shell & ~mask).sum()))
        table = ls.features(labels, image, spacing, (10, 210))
        shells.append(table.loc[1, "shell_contrast"])
    assert shells[0] == shells[2]
    npt.assert_allclose(shells[1], shells[3], rtol=1e-9)


def test_cellpose_features_nan_without_maps():
    labels = _contact_labels()
    table = _features(labels, (1.0, 1.0, 1.0))
    for name in ("cellprob_mean", "cellprob_neg_share", "flow_error"):
        assert table[name].isna().all()
    cellprob = np.full(labels.shape, -5.0, np.float32)
    cellprob[labels > 0] = 3.0
    cellprob[3:5, 3:5, 3:5] = -2.0                   # 8 voxels of label 1
    table = _features(labels, (1.0, 1.0, 1.0), cellprob=cellprob)
    npt.assert_allclose(table.loc[1, "cellprob_neg_share"], 8 / 64)
    npt.assert_allclose(table.loc[1, "cellprob_mean"], (56 * 3.0 - 16) / 64)
    npt.assert_allclose(table.loc[2, "cellprob_neg_share"], 0.0)
    assert table["flow_error"].isna().all()


def _flow_labels():
    """Three balls (voxel units); 1 and 2 touch."""
    shape = (16, 48, 48)
    one = (1.0, 1.0, 1.0)
    labels = np.zeros(shape, np.int32)
    labels[_ball(shape, (8, 14, 14), 5, one)] = 1
    labels[_ball(shape, (8, 14, 24), 5, one) & (labels == 0)] = 2
    labels[_ball(shape, (8, 34, 32), 5, one)] = 3
    return labels


def test_flow_error_zero_for_self_consistent_flows():
    import torch
    from cellpose import dynamics

    labels = _flow_labels()
    flows = dynamics.masks_to_flows_gpu_3d(labels, device=torch.device("cpu"))
    dP = (ls.FLOW_SCALE * flows).astype(np.float32)
    whole = ls.flow_error_map(labels, dP)
    assert whole.dtype == np.float32
    assert whole.shape == labels.shape
    assert np.isfinite(whole).all()
    assert (whole[labels == 0] == 0).all()
    assert whole[labels > 0].max() < 1e-4
    blocks = ls.flow_error_map(labels, dP, block=24, margin=16)
    assert blocks[labels > 0].mean() < 1e-3
    assert (blocks[labels == 0] == 0).all()
    wrong = labels.copy()
    wrong[wrong == 2] = 1                            # merge two nuclei
    merged = ls.flow_error_map(wrong, dP)
    assert merged[wrong == 1].mean() > 0.1
    table = _features(labels, (1.0, 1.0, 1.0), dP=dP)
    assert (table["flow_error"] < 1e-4).all()
    table = _features(wrong, (1.0, 1.0, 1.0), dP=dP)
    assert table.loc[1, "flow_error"] > 0.1


def test_processes_fall_back_when_spawn_unsafe(monkeypatch):
    assert not ls._spawn_is_safe()

    def no_pool(processes):
        raise AssertionError("no process pool expected")

    monkeypatch.setattr(ls, "_process_pool", no_pool)
    labels = _contact_labels()
    sequential = _features(labels, (1.0, 1.0, 1.0))
    fallback = _features(labels, (1.0, 1.0, 1.0), processes=4)
    pd.testing.assert_frame_equal(fallback, sequential)


def test_pool_matches_sequential(monkeypatch):
    monkeypatch.setattr(ls, "_spawn_is_safe", lambda: True)
    labels = _contact_labels()
    sequential = _features(labels, (1.0, 1.0, 1.0))
    pooled = _features(labels, (1.0, 1.0, 1.0), processes=2)
    pd.testing.assert_frame_equal(pooled, sequential)


def test_cache_recomputes_on_new_key(tmp_path):
    path = tmp_path / "sample_features.parquet"
    frame = _features(_contact_labels(), (1.0, 1.0, 1.0))
    calls = []

    def compute():
        calls.append(1)
        return frame

    first = ls.cached(path, "key-a", compute)
    again = ls.cached(path, "key-a", compute)
    assert len(calls) == 1
    pd.testing.assert_frame_equal(again, first)
    ls.cached(path, "key-b", compute)
    assert len(calls) == 2
    path.write_bytes(b"not a parquet file")
    restored = ls.cached(path, "key-b", compute)
    assert len(calls) == 3
    pd.testing.assert_frame_equal(restored, frame)
    assert len(calls) == 3
    ls.cached(path, "key-b", compute)
    assert len(calls) == 3


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

def _ledger(changes, unchanged):
    """Ledger of an E-auto root and one F file: change rows ``(kind, reason,
    root_ids)``, and the root ids in *unchanged* kept through the step."""
    chain = Chain("s", [ChainFile(Path("s_root.tif"), "E-auto"),
                        ChainFile(Path("s_e.tif"), "F")])
    rows = pd.DataFrame(changes, columns=["kind", "reason", "root_ids"])
    rows["step"] = 1
    rows["stage"] = "F"
    rows["before_ids"] = rows["root_ids"]
    rows = rows.reindex(columns=lg.COLUMNS)
    return lg.Ledger(chain, rows, [{i: i for i in unchanged}])


def _positive_ids(table, kind):
    return table.index[table[kind] == 1].tolist()


def test_targets_kinds_and_exclusions():
    ledger = _ledger(
        [("split", "", [1]),
         ("merge", "", [2, 3]),
         ("deleted", "review", [4]),
         ("deleted", "size_filter", [5]),
         ("deleted", "tissue_mask", [6]),
         ("deleted", "unknown", [7]),
         ("deleted", "unclassified", [8]),
         ("reshaped", "", [9]),
         ("added", "", []),
         ("reclassified", "", [10]),
         ("reshaped", "", [11]),              # reshaped, later masked out
         ("deleted", "tissue_mask", [11])],
        unchanged=[10, 12, 13])
    table = ls.targets(ledger)
    assert ls.KINDS == ("split", "merge", "deleted", "reshaped")
    assert table.index.name == "label_id"
    assert list(table.columns) == list(ls.KINDS)
    assert all(dtype == np.int64 for dtype in table.dtypes)
    assert table.index.tolist() == [1, 2, 3, 4, 5, 9, 10, 12, 13]
    assert _positive_ids(table, "split") == [1]
    assert _positive_ids(table, "merge") == [2, 3]
    assert _positive_ids(table, "deleted") == [4, 5]
    assert _positive_ids(table, "reshaped") == [9]
    assert (table.loc[[10, 12, 13]] == 0).all(axis=None)


def test_tangled_counts_for_split_and_merge():
    ledger = _ledger([("tangled", "", [1, 2]), ("split", "", [3])], unchanged=[4])
    table = ls.targets(ledger)
    assert table.index.tolist() == [1, 2, 3, 4]
    assert _positive_ids(table, "split") == [1, 2, 3]
    assert _positive_ids(table, "merge") == [1, 2]
    assert (table[["deleted", "reshaped"]] == 0).all(axis=None)


def test_crop_targets_interior_only(tmp_path):
    rows = pd.DataFrame(
        [("a", "split", [1], [11, 12], True),
         ("a", "merge", [2, 3], [13], True),
         ("a", "deleted", [4], [], True),
         ("a", "reshaped", [5], [5], False),
         ("a", "unchanged", [6], [6], True),
         ("a", "unchanged", [7], [7], False),
         ("a", "added", [], [20], True),
         ("a", "tangled", [8, 9], [14, 15], True),
         ("b", "unchanged", [1], [1], True),
         ("b", "reshaped", [5], [5], True)],
        columns=["crop", "kind", "before_ids", "after_ids", "interior"])
    rows.insert(1, "sample", rows["crop"].map({"a": "vol1", "b": "vol2"}))
    rows.insert(2, "stage", "E-crop")
    table = ls.crop_targets(rows)
    assert table.index.names == ["crop", "label_id"]
    assert list(table.columns) == list(ls.KINDS)
    assert table.index.tolist() == [
        ("a", 1), ("a", 2), ("a", 3), ("a", 4), ("a", 6), ("a", 8), ("a", 9),
        ("b", 1), ("b", 5)]
    assert _positive_ids(table, "split") == [("a", 1), ("a", 8), ("a", 9)]
    assert _positive_ids(table, "merge") == [("a", 2), ("a", 3), ("a", 8), ("a", 9)]
    assert _positive_ids(table, "deleted") == [("a", 4)]
    assert _positive_ids(table, "reshaped") == [("b", 5)]
    # the CSV form (space-joined ids, lone ids read as numbers) gives the same
    path = tmp_path / "crops_ledger.csv"
    text = rows.copy()
    for col in ("before_ids", "after_ids"):
        text[col] = text[col].map(lambda ids: " ".join(str(i) for i in ids))
    text.to_csv(path, index=False)
    pd.testing.assert_frame_equal(ls.crop_targets(pd.read_csv(path)), table)
    lone = text[~text["kind"].isin(["merge", "tangled"])]
    lone.to_csv(path, index=False)
    assert pd.read_csv(path)["before_ids"].dtype != object
    pd.testing.assert_frame_equal(ls.crop_targets(pd.read_csv(path)),
                                  table.drop([("a", 2), ("a", 3), ("a", 8), ("a", 9)]))


# ---------------------------------------------------------------------------
# Models and evaluation
# ---------------------------------------------------------------------------

def _noise_table(n, seed=0):
    """*n* labels with Gaussian noise features, NaN Cellpose features (no
    checkpoint), uniform centroids and no positives."""
    rng = np.random.default_rng(seed)
    table = pd.DataFrame(rng.normal(size=(n, len(ls.FEATURES))),
                         columns=list(ls.FEATURES))
    table[list(ls.CELLPOSE_FEATURES)] = np.nan
    for name in ls.CENTROIDS:
        table[name] = rng.uniform(0, 1000, n)
    for kind in ls.KINDS:
        table[kind] = 0
    return table, rng


def _planted(n_rows=300, n_groups=3, n_split=15):
    """*n_groups* groups of *n_rows* labels; in each, *n_split* split errors
    are the only labels with two distance-transform peaks."""
    table, rng = _noise_table(n_rows * n_groups)
    for group in range(n_groups):
        rows = group * n_rows + rng.choice(n_rows, n_split, replace=False)
        table.loc[rows, "split"] = 1
    table["dt_peaks"] = 1 + table["split"]
    return table, np.repeat(np.arange(n_groups), n_rows)


def test_kind_below_min_positives_skipped():
    assert ls.MIN_POSITIVES == 30
    table, rng = _noise_table(400)
    order = rng.permutation(len(table))
    split, merge, reshaped = order[:30], order[30:59], order[59:89]
    table.loc[split, "split"] = 1
    table["dt_peaks"] = 1 + table["split"]
    table.loc[merge, "merge"] = 1
    table.loc[reshaped, "reshaped"] = 1
    table.loc[reshaped, "elongation"] += 5
    model = ls.train(table)
    assert sorted(model.models) == ["reshaped", "split"]
    assert model.skipped == {"merge": 29, "deleted": 0}
    assert model.features == list(ls.FEATURES)
    scored = model.predict(table)
    assert list(scored.columns) == ["p_split", "p_merge", "p_deleted", "p_reshaped",
                                    "score"]
    assert scored.index.equals(table.index)
    assert scored[["p_merge", "p_deleted"]].isna().all(axis=None)
    for kind in ("split", "reshaped"):
        assert scored[f"p_{kind}"].between(0, 1).all()
    npt.assert_allclose(
        scored["score"], 1 - (1 - scored["p_split"]) * (1 - scored["p_reshaped"]))
    assert scored["p_split"][split].min() > scored["p_split"].drop(split).max()


def test_planted_errors_ranked_top():
    table, groups = _planted()
    report = ls.evaluate(table, groups)
    assert list(report.columns) == ["group", "kind", "positives", "top5", "top10",
                                    "top20", "ap", "folds_without"]
    assert (report["folds_without"] == 0).all()
    assert len(report) == 4 * 5
    assert report["group"].tolist() == [0] * 5 + [1] * 5 + [2] * 5 + ["pooled"] * 5
    split = report[(report["kind"] == "split") & (report["group"] != "pooled")]
    assert split["group"].tolist() == [0, 1, 2]
    assert (split["positives"] == 15).all()
    assert (split["top10"] >= 0.8).all()
    both = report[report["kind"] == "split+merge"]
    assert (both["top10"] >= 0.8).all()
    assert (both["ap"] > 0.8).all()
    assert both["positives"].tolist() == [15, 15, 15, 45]
    for kind in ("merge", "deleted", "reshaped"):
        rows = report[report["kind"] == kind]
        assert (rows["positives"] == 0).all()
        assert rows[["top5", "top10", "top20", "ap"]].isna().all(axis=None)
    assert ls.passes_gate(report)


def test_pooled_metrics_equal_concatenated_out_of_fold_predictions():
    table, groups = _planted(n_rows=200, n_split=16)
    table.loc[[5, 250, 480], "merge"] = 1           # merge: too few to train
    report = ls.evaluate(table, groups)
    pooled = report[report["group"] == ls.POOLED].set_index("kind")
    assert ls.POOLED == "pooled"
    assert list(pooled.index) == list(ls.KINDS) + ["split+merge"]
    kinds = ls.trainable_kinds(table)
    assert kinds == ["split"]
    held_out = pd.concat([ls.train(table[groups != g], kinds=kinds)
                          .predict(table[groups == g])
                          for g in np.unique(groups)]).loc[table.index]
    values = {kind: held_out[f"p_{kind}"] for kind in ls.KINDS}
    values["split+merge"] = held_out["score"]
    truth = {kind: table[kind] for kind in ls.KINDS}
    truth["split+merge"] = table["split"] | table["merge"]
    for kind in pooled.index:
        expected = ls._ranking_metrics(truth[kind], values[kind])
        got = pooled.loc[kind]
        assert got["positives"] == expected["positives"]
        npt.assert_allclose(got[["top5", "top10", "top20", "ap"]].to_numpy(float),
                            [expected[c] for c in ("top5", "top10", "top20", "ap")])
    assert pooled.loc["split+merge", "positives"] == truth["split+merge"].sum()
    assert pooled.loc["split", "positives"] == 48
    assert pooled[["top5", "top10", "top20", "ap"]].loc["merge"].isna().all()
    assert pooled.loc["split+merge", "top10"] >= 0.8


def test_evaluate_refuses_a_group_named_pooled():
    table, groups = _planted(n_rows=50, n_split=2)
    with pytest.raises(ValueError, match="pooled"):
        ls.evaluate(table, np.where(groups == 0, "pooled", "other"))


def test_top_shares_use_ceil_and_ties_count_against():
    truth = np.zeros(20, np.int64)
    truth[[0, 3, 19]] = 1
    value = np.zeros(20)
    value[[0, 1]] = 0.9                       # tie of a positive and a negative
    value[3] = 0.5
    metrics = ls._ranking_metrics(truth, value)
    assert metrics["positives"] == 3
    assert metrics["top5"] == 0               # ceil(1.0) = 1 row: the negative
    npt.assert_allclose(metrics["top10"], 1 / 3)
    npt.assert_allclose(metrics["top20"], 2 / 3)
    metrics = ls._ranking_metrics(truth[:15], value[:15])
    npt.assert_allclose(metrics["top10"], 1 / 2)      # ceil(1.5) = 2 rows


def test_spatial_blocks_disjoint_and_cover():
    table, _ = _noise_table(1000)
    blocks = ls.spatial_blocks(table, n=4)
    assert blocks.shape == (1000,)
    assert set(blocks.tolist()) == set(range(16))
    rows, cols = blocks // 4, blocks % 4
    y, x = table["centroid_y"], table["centroid_x"]
    for i in range(3):
        assert y[rows == i].max() < y[rows == i + 1].min()
        assert x[cols == i].max() < x[cols == i + 1].min()


def test_evaluate_leaves_group_out(monkeypatch):
    table, groups = _planted()
    real_train = ls.train
    folds = []

    def spy(training, **kwargs):
        model = real_train(training, **kwargs)
        fold = {"trained": set(training.index)}
        folds.append(fold)
        predict = model.predict

        def scoring(scored):
            fold["scored"] = set(scored.index)
            return predict(scored)

        model.predict = scoring
        return model

    monkeypatch.setattr(ls, "train", spy)
    report = ls.evaluate(table, groups)
    assert len(folds) == 3
    every = set(table.index)
    for group, fold in zip(range(3), folds):
        assert fold["scored"] == set(table.index[groups == group])
        assert fold["trained"].isdisjoint(fold["scored"])
        assert fold["trained"] | fold["scored"] == every
    groups_reported = set(report["group"])
    assert ls.POOLED in groups_reported                 # pooled: no extra fold
    assert sorted(groups_reported - {ls.POOLED}) == [0, 1, 2]


def _spy_folds(monkeypatch):
    """Record the kinds every fold of :func:`evaluate` trained."""
    real_train = ls.train
    trained = []

    def spy(training, **kwargs):
        model = real_train(training, **kwargs)
        trained.append(sorted(model.models))
        return model

    monkeypatch.setattr(ls, "train", spy)
    return trained


def test_fold_short_of_min_positives_still_trains_a_global_kind(monkeypatch):
    table, groups = _planted()
    table.loc[groups == 0, "split"] = 0
    table.loc[groups == 0, "dt_peaks"] = 1
    # 30 split errors in all: the saved model trains split, so every fold
    # trains it -- also those holding out group 1 or 2 (15 training positives)
    assert ls.trainable_kinds(table) == ["split"]
    trained = _spy_folds(monkeypatch)
    full = ls.evaluate(table, groups)
    assert trained == [["split"]] * 3
    report = full[full["group"] != ls.POOLED].set_index(["group", "kind"])
    for group in (1, 2):
        assert report.loc[(group, "split"), "positives"] == 15
        assert not np.isnan(report.loc[(group, "split"), "top10"])
        assert not np.isnan(report.loc[(group, "split+merge"), "top10"])
    assert report.loc[(0, "split"), "positives"] == 0
    assert (full["folds_without"] == 0).all()
    pooled = full[(full["group"] == ls.POOLED) & (full["kind"] == "split+merge")]
    assert pooled["positives"].tolist() == [30]
    assert not pooled["top10"].isna().any()


def test_kind_below_min_positives_never_trained_in_a_fold(monkeypatch):
    table, groups = _planted()
    rows = np.flatnonzero(groups == 0)[:29]
    table.loc[rows, "merge"] = 1                     # 29: under MIN_POSITIVES
    table.loc[rows, "volume_um3"] += 50              # learnable, were it trained
    assert ls.trainable_kinds(table) == ["split"]
    trained = _spy_folds(monkeypatch)
    report = ls.evaluate(table, groups)
    assert trained == [["split"]] * 3
    merge = report[report["kind"] == "merge"]
    assert merge[["top5", "top10", "top20", "ap"]].isna().all(axis=None)
    assert (merge["folds_without"] == 0).all()      # not a kind of the saved model
    assert ls.train(table).skipped["merge"] == 29


def test_folds_without_counts_folds_lacking_a_global_kind(tmp_path):
    table, groups = _planted()
    rows = np.flatnonzero(groups == 0)[:30]
    table.loc[rows, "reshaped"] = 1                  # all 30 in group 0
    table.loc[rows, "elongation"] += 5
    assert ls.trainable_kinds(table) == ["split", "reshaped"]
    report = ls.evaluate(table, groups)
    per_group = report[report["group"] != ls.POOLED].set_index(["group", "kind"])
    assert per_group.loc[(0, "reshaped"), "folds_without"] == 1
    assert per_group.loc[(0, "split+merge"), "folds_without"] == 1
    assert per_group.loc[(0, "split"), "folds_without"] == 0
    assert per_group.loc[(1, "reshaped"), "folds_without"] == 0
    pooled = report[report["group"] == ls.POOLED].set_index("kind")
    assert pooled["folds_without"].to_dict() == {
        "split": 0, "merge": 0, "deleted": 0, "reshaped": 1, "split+merge": 1}
    assert report["folds_without"].dtype == np.int64
    # the fold without reshaped scores its rows without it: pooled is NaN
    assert np.isnan(pooled.loc["reshaped", "top10"])
    assert not np.isnan(pooled.loc["split+merge", "top10"])
    folder = ls.save_model(ls.train(table), report, "m", ["x"], root=tmp_path)
    record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
    assert record["folds"] == 3
    assert record["folds_without"] == {
        "split": 0, "merge": 0, "deleted": 0, "reshaped": 1, "split+merge": 1}


def test_train_kinds_argument():
    table, rng = _noise_table(300)
    table.loc[rng.choice(300, 5, replace=False), "split"] = 1
    table.loc[rng.choice(300, 40, replace=False), "merge"] = 1
    assert sorted(ls.train(table).models) == ["merge"]
    model = ls.train(table, kinds=["split", "deleted"])
    assert sorted(model.models) == ["split"]          # deleted: no positive
    assert model.skipped == {"merge": 40, "deleted": 0, "reshaped": 0}
    with pytest.raises(ValueError, match="kind"):
        ls.train(table, kinds=["tangled"])


def test_gate_without_pooled_row_uses_any_group():
    def report(rows):
        return pd.DataFrame(rows, columns=["group", "kind", "top10"])

    assert ls.passes_gate(report([("a", "split+merge", 0.4),
                                  ("b", "split+merge", 0.5)]))
    assert not ls.passes_gate(report([("a", "split+merge", 0.49),
                                      ("b", "split", 0.9),
                                      ("c", "split+merge", np.nan)]))
    assert not ls.passes_gate(report([]))


def _gate_report(rows):
    return pd.DataFrame(rows, columns=["group", "kind", "positives", "top10"])


def test_gate_lucky_block_does_not_pass_when_pooled_is_low():
    assert ls.GATE_MIN_POSITIVES == 20
    report = _gate_report([("b3", "split+merge", 1, 1.0),
                           ("b4", "split+merge", 29, 0.3),
                           ("pooled", "split", 30, 0.9),
                           ("pooled", "split+merge", 30, 0.4)])
    assert not ls.passes_gate(report)
    report = _gate_report([("b3", "split+merge", 1, 0.0),
                           ("pooled", "split+merge", 20, 0.5)])
    assert ls.passes_gate(report)


def test_gate_pooled_needs_twenty_positives():
    report = _gate_report([("b3", "split+merge", 19, 1.0),
                           ("pooled", "split+merge", 19, 1.0)])
    assert not ls.passes_gate(report)
    report = _gate_report([("pooled", "split+merge", 40, np.nan)])
    assert not ls.passes_gate(report)


def test_save_load_round_trip(tmp_path):
    table, groups = _planted()
    model = ls.train(table)
    report = ls.evaluate(table, groups)
    folder = ls.save_model(model, report, "planted", ["s1_ledger.csv", "crops"],
                           root=tmp_path / "models")
    assert folder == tmp_path / "models" / "planted"
    assert (folder / "model.joblib").is_file()

    def refuse(constant):
        raise AssertionError(f"record.json holds {constant}")

    record = json.loads((folder / "record.json").read_text(encoding="utf-8"),
                        parse_constant=refuse)
    assert record["name"] == "planted"
    assert record["created"]
    assert record["training"] == ["s1_ledger.csv", "crops"]
    assert record["features"] == list(ls.FEATURES)
    assert record["kinds_trained"] == ["split"]
    assert record["kinds_skipped"] == {"merge": 0, "deleted": 0, "reshaped": 0}
    assert len(record["held_out"]) == len(report)
    first = record["held_out"][0]
    assert {k: first[k] for k in ("group", "kind", "positives")} == {
        "group": 0, "kind": "split", "positives": 15}
    assert set(first) == set(report.columns)
    merge = [r for r in record["held_out"] if r["kind"] == "merge"][0]
    assert merge["top10"] is None
    assert record["settings"]["MIN_POSITIVES"] == 30
    assert record["settings"]["hgb"]["class_weight"] == "balanced"
    assert record["settings"]["hgb"]["random_state"] == 0
    assert record["passes_gate"] is True
    assert record["held_out"][-1]["group"] == "pooled"
    loaded = ls.load_model(folder)
    assert isinstance(loaded, ls.SuspectModel)
    assert loaded.features == model.features
    assert loaded.skipped == model.skipped
    assert loaded.name == "planted"
    pd.testing.assert_frame_equal(loaded.predict(table), model.predict(table))
    # a second model of that name is refused; the first stays as it was
    files = {p.name: p.read_bytes() for p in folder.iterdir()}
    with pytest.raises(FileExistsError) as error:
        ls.save_model(model, report, "planted", ["other"], root=tmp_path / "models")
    assert str(folder) in str(error.value)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == files


# ---------------------------------------------------------------------------
# Scoring, suspects files, random share
# ---------------------------------------------------------------------------

SUSPECT_COLUMNS = ["label_id", "centroid_z", "centroid_y", "centroid_x", "p_split",
                   "p_merge", "p_deleted", "p_reshaped", "score", "rank", "model"]


def test_score_columns_and_rank():
    table, _ = _planted(n_rows=240, n_groups=1, n_split=40)
    table.index = pd.Index(np.arange(1, len(table) + 1) * 3, name="label_id")
    model = ls.train(table)
    model.name = "m1"
    features = table.drop(columns=list(ls.KINDS))
    suspects = ls.score(model, features)
    assert list(suspects.columns) == SUSPECT_COLUMNS
    assert suspects["rank"].tolist() == list(range(1, len(table) + 1))
    assert suspects["rank"].dtype == np.int64
    assert suspects["label_id"].dtype == np.int64
    assert sorted(suspects["label_id"]) == sorted(table.index)
    # by score, ties by label id
    order = suspects.sort_values(["score", "label_id"], ascending=[False, True])
    assert order.index.tolist() == suspects.index.tolist()
    assert (suspects["model"] == "m1").all()
    expected = model.predict(features).loc[suspects["label_id"]]
    npt.assert_allclose(suspects["score"], expected["score"])
    npt.assert_allclose(suspects["p_split"], expected["p_split"])
    npt.assert_allclose(suspects[list(ls.CENTROIDS)],
                        features.loc[suspects["label_id"], list(ls.CENTROIDS)])
    assert suspects[["p_merge", "p_deleted", "p_reshaped"]].isna().all(axis=None)
    planted = set(table.index[table["split"] == 1])
    assert set(suspects["label_id"].iloc[:40]) == planted


def _suspects(n, seed=0):
    """Suspects table of *n* labels in score order (ids 2, 4, ...)."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"label_id": np.arange(1, n + 1, dtype=np.int64) * 2})
    for name in ls.CENTROIDS:
        frame[name] = rng.uniform(0, 100, n)
    frame["p_split"] = rng.uniform(0, 1, n)
    frame["p_merge"] = rng.uniform(0, 1, n)
    frame["p_deleted"] = np.nan
    frame["p_reshaped"] = np.nan
    frame["score"] = 1 - (1 - frame["p_split"]) * (1 - frame["p_merge"])
    frame = frame.sort_values("score", ascending=False, ignore_index=True)
    frame["rank"] = np.arange(1, n + 1, dtype=np.int64)
    frame["model"] = "m1"
    return frame


def test_suspects_round_trip(tmp_path):
    suspects = _suspects(30)
    labels_path = tmp_path / "ws" / "s1_refined.tif"
    csv, record_path = ls.write_suspects(suspects, tmp_path / "ledger", "s1",
                                         labels_path, "ab" * 20, "m1")
    assert csv == tmp_path / "ledger" / "s1_suspects.csv"
    assert record_path == tmp_path / "ledger" / "s1_suspects.json"
    frame, record = ls.read_suspects(tmp_path / "ledger", "s1")
    pd.testing.assert_frame_equal(frame, suspects)
    assert record["sample"] == "s1"
    assert record["labels"] == str(labels_path)
    assert record["sha1"] == "ab" * 20
    assert record["model"] == "m1"
    assert record["n_labels"] == 30
    assert record["created"]


def _best_remaining(listed, suspects, column):
    rest = suspects[~suspects["label_id"].isin(listed)]
    return rest.sort_values([column, "label_id"], ascending=[False, True])[
        "label_id"].iloc[0]


def test_every_tenth_is_random():
    assert ls.RANDOM_EVERY == 10
    suspects = _suspects(95)
    ranked = ls.ranked_with_random(suspects, seed=3)
    assert list(ranked.columns) == list(suspects.columns) + ["role"]
    assert len(ranked) == 95
    assert ranked.index.tolist() == list(range(95))
    positions = np.flatnonzero(ranked["role"] == "random") + 1
    assert positions.tolist() == list(range(10, 91, 10))
    assert set(ranked["role"]) == {"suspect", "random"}
    listed = []
    for label, role in zip(ranked["label_id"], ranked["role"]):
        if role == "suspect":
            assert label == _best_remaining(listed, suspects, "score")
        listed.append(label)
    # the random picks are not just the next suspects
    randoms = ranked.loc[ranked["role"] == "random", "label_id"].tolist()
    nexts = [_best_remaining(ranked["label_id"].iloc[:p - 1], suspects, "score")
             for p in positions]
    assert randoms != nexts
    pd.testing.assert_frame_equal(ls.ranked_with_random(suspects, seed=3), ranked)
    other = ls.ranked_with_random(suspects, seed=4)
    assert other["label_id"].tolist() != ranked["label_id"].tolist()
    every_5 = ls.ranked_with_random(suspects, every=5, seed=3)
    assert (np.flatnonzero(every_5["role"] == "random") + 1).tolist() == list(
        range(5, 96, 5))


def test_random_never_repeats_a_listed_label():
    suspects = _suspects(40)
    for seed in range(25):
        for every in (1, 2, 3, 10):
            ranked = ls.ranked_with_random(suspects, every=every, seed=seed)
            assert ranked["label_id"].is_unique
            assert sorted(ranked["label_id"]) == sorted(suspects["label_id"])
    assert (ls.ranked_with_random(suspects, every=1)["role"] == "random").all()
    short = ls.ranked_with_random(suspects.head(9))
    assert (short["role"] == "suspect").all()
    assert short["label_id"].tolist() == suspects["label_id"].head(9).tolist()
    with pytest.raises(ValueError):
        ls.ranked_with_random(suspects, every=0)


def test_kind_filter_orders_by_kind():
    suspects = _suspects(60)
    by_merge = ls.ranked_with_random(suspects, every=1000, kind="merge")
    assert (by_merge["role"] == "suspect").all()
    assert by_merge["p_merge"].is_monotonic_decreasing
    assert not by_merge["score"].is_monotonic_decreasing
    ranked = ls.ranked_with_random(suspects, kind="merge", seed=1)
    listed = []
    for label, role in zip(ranked["label_id"], ranked["role"]):
        if role == "suspect":
            assert label == _best_remaining(listed, suspects, "p_merge")
        listed.append(label)
    with pytest.raises(ValueError, match="kind"):
        ls.ranked_with_random(suspects, kind="tangled")


# ---------------------------------------------------------------------------
# Sample inputs and feature tables for training
# ---------------------------------------------------------------------------

def _chain(tmp_path, image=None, flows=None, spacing=(2.0, 0.5, 0.5)):
    return Chain("s1", [ChainFile(tmp_path / "s1_raw.tif", "E-auto"),
                        ChainFile(tmp_path / "s1_refined.tif", "E-auto"),
                        ChainFile(tmp_path / "s1_e.tif", "F")],
                 image=image, channel=0, flows=flows, spacing=spacing)


def test_load_sample_inputs_tif_and_flows(tmp_path):
    import tifffile

    import normalization

    rng = np.random.default_rng(0)
    image = rng.integers(0, 200, (6, 20, 24)).astype(np.uint16)
    tif = tmp_path / "nuclei.tif"
    tifffile.imwrite(tif, image)
    cellprob = rng.normal(size=image.shape).astype(np.float32)
    dP = rng.normal(size=(3,) + image.shape).astype(np.float32)
    flows = tmp_path / "s1_flows_checkpoint.npz"
    np.savez(flows, dP=dP, cellprob=cellprob, signature="{}")
    chain = _chain(tmp_path, image=tif, flows=flows)
    got, lowhigh, got_cellprob, got_dP = ls.load_sample_inputs(chain)
    npt.assert_array_equal(got, image)
    assert lowhigh == tuple(normalization.dataset_range(tif, 0)["lowhigh"])
    assert all(isinstance(v, float) for v in lowhigh)
    npt.assert_array_equal(got_cellprob, cellprob)
    npt.assert_array_equal(got_dP, dP)
    chain.flows = None
    assert ls.load_sample_inputs(chain)[2:] == (None, None)


def test_load_sample_inputs_ims_reads_the_channel(tmp_path, monkeypatch):
    import normalization
    import preprocessing

    ims = tmp_path / "nuclei.ims"
    ims.write_bytes(b"")
    calls = []
    image = np.ones((4, 5, 6), np.uint16)

    def fake_stack(path, channel=0, resolution_level=0):
        calls.append(("stack", Path(path), channel))
        return image, {}

    def fake_range(path, channel, **kwargs):
        calls.append(("range", Path(path), channel))
        return {"lowhigh": [3, 212], "channel": channel}

    monkeypatch.setattr(preprocessing, "load_imaris_stack", fake_stack)
    monkeypatch.setattr(normalization, "dataset_range", fake_range)
    chain = _chain(tmp_path, image=ims)
    chain.channel = 5
    got, lowhigh, cellprob, dP = ls.load_sample_inputs(chain)
    assert got is image
    assert lowhigh == (3.0, 212.0)
    assert cellprob is None and dP is None
    assert calls == [("stack", ims, 5), ("range", ims, 5)]


def test_load_sample_inputs_names_the_chain(tmp_path):
    chain = _chain(tmp_path, image=None)
    with pytest.raises(ValueError, match="s1"):
        ls.load_sample_inputs(chain)
    chain = _chain(tmp_path, image=tmp_path / "nuclei.tif", spacing=None)
    with pytest.raises(ValueError, match="s1"):
        ls.load_sample_inputs(chain)


def test_sample_features_from_the_root_file_cached(tmp_path, monkeypatch):
    import tifffile

    raw = np.zeros((6, 20, 24), np.int32)
    raw[1:4, 2:6, 2:6] = 1
    refined = np.zeros(raw.shape, np.int32)
    refined[1:4, 2:6, 2:6] = 5
    refined[1:4, 10:14, 2:6] = 7
    refined[1:4, 10:14, 12:18] = 9
    image = np.random.default_rng(1).integers(5, 30, raw.shape).astype(np.uint16)
    image[refined > 0] += 100
    tifffile.imwrite(tmp_path / "nuclei.tif", image)
    tifffile.imwrite(tmp_path / "s1_raw.tif", raw)
    tifffile.imwrite(tmp_path / "s1_refined.tif", refined)
    chain = _chain(tmp_path, image=tmp_path / "nuclei.tif")
    ledger = lg.Ledger(chain, pd.DataFrame(columns=lg.COLUMNS), [{}, {}])
    assert ledger.root_index == 1
    folder = tmp_path / "label_ledger"
    table = ls.sample_features(ledger, folder)
    assert table.index.tolist() == [5, 7, 9]
    assert (folder / "s1_features.parquet").is_file()
    expected = ls.features(refined, image, chain.spacing,
                           ls.load_sample_inputs(chain)[1])
    pd.testing.assert_frame_equal(table, expected)

    real_features = ls.features
    calls = []

    def counting(*args, **kwargs):
        calls.append(1)
        return real_features(*args, **kwargs)

    monkeypatch.setattr(ls, "features", counting)
    pd.testing.assert_frame_equal(ls.sample_features(ledger, folder), table)
    assert calls == []
    chain.spacing = (2.0, 0.25, 0.25)                 # new settings: recompute
    ls.sample_features(ledger, folder)
    assert len(calls) == 1
    ls.sample_features(ledger, folder)
    assert len(calls) == 1
    stat = (tmp_path / "s1_refined.tif").stat()       # root file touched
    os.utime(tmp_path / "s1_refined.tif", ns=(stat.st_atime_ns,
                                              stat.st_mtime_ns + 10 ** 9))
    ls.sample_features(ledger, folder)
    assert len(calls) == 2


def test_feature_key_names_the_inputs(tmp_path):
    root = tmp_path / "s1_refined.tif"
    root.write_bytes(b"1234")
    flows = tmp_path / "s1_flows_checkpoint.npz"
    flows.write_bytes(b"123456")
    image = tmp_path / "nuclei.ims"

    def key(**change):
        args = {"labels_path": root, "image": image, "channel": 0,
                "spacing": (2.0, 0.5, 0.5), "lowhigh": (3, 212), "flows_path": None}
        args.update(change)
        return ls.feature_key(**args)

    record = json.loads(key())
    assert record["version"] == ls.FEATURES_VERSION
    assert record["labels"] == {"path": str(root), "size": 4,
                                "mtime_ns": root.stat().st_mtime_ns}
    assert record["image"] == str(image) and record["channel"] == 0
    assert record["spacing"] == [2.0, 0.5, 0.5]
    assert record["lowhigh"] == [3.0, 212.0]
    assert record["flows"] is None
    assert record["settings"]["FLOW_SCALE"] == ls.FLOW_SCALE
    assert json.loads(key(flows_path=flows))["flows"]["size"] == 6
    assert key(image=str(image)) == key()               # str or Path alike
    for change in ({"channel": 1}, {"lowhigh": (3, 213)}, {"flows_path": flows},
                   {"spacing": (2.0, 0.25, 0.25)}, {"image": tmp_path / "x.ims"}):
        assert key(**change) != key(), change


def _crop_pair(tmp_path, name, spacing, meta, sample="X:\\vol\\src1.ims"):
    import tifffile

    from crop_ledger import CropPair

    labels = np.zeros((8, 20, 24), np.uint16)
    labels[2:5, 3:7, 3:7] = 1
    labels[2:5, 10:15, 3:7] = 2
    labels[2:5, 10:15, 12:24] = 3                      # touches a face
    image = np.full(labels.shape, 20, np.uint16)
    image[labels > 0] = 90
    image[labels == 2] = 140
    img = tmp_path / f"{name}_img.tif"
    tifffile.imwrite(img, image)
    return CropPair(name, img, labels, labels.copy(), meta, spacing, sample), image


def test_crop_features_skip_pairs_without_spacing(tmp_path):
    import normalization

    spacing = (2.0, 0.5, 0.5)
    a, image = _crop_pair(tmp_path, "a", spacing, {"volume_lowhigh": [10, 210]})
    b, _ = _crop_pair(tmp_path, "b", None, {"volume_lowhigh": [10, 210]})
    c, _ = _crop_pair(tmp_path, "c", spacing, {})
    d, _ = _crop_pair(tmp_path, "d", None, {})        # no interior labels wanted
    keys = pd.MultiIndex.from_tuples(
        [("a", 1), ("a", 2), ("b", 1), ("c", 2), ("e", 1)], names=["crop", "label_id"])
    table, no_spacing = ls.crop_features([a, b, c, d], keys)
    assert no_spacing == 1
    assert table.index.names == ["crop", "label_id"]
    assert table.index.tolist() == [("a", 1), ("a", 2), ("c", 2)]
    assert list(table.columns) == list(ls.FEATURES) + list(ls.CENTROIDS)
    expected = ls.features(a.before, image, spacing, (10, 210), ids=[1, 2])
    pd.testing.assert_frame_equal(table.loc["a"], expected)
    expected = ls.features(c.before, image, spacing,
                           normalization.tissue_range(image), ids=[2])
    pd.testing.assert_frame_equal(table.loc["c"], expected)
