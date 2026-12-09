"""dot_candidates: 3-4 um blobs of one channel (protrusion dots), the G
cell of each, and the features the dot classifier learns from."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dot_candidates as dcand  # noqa: E402

SPACING = (2.0, 0.46, 0.46)
BODY_BLOBS = [(5, 25, 30), (5, 25, 62), (6, 40, 46)]
GAP_BLOB = (6, 72, 75)
EDGE_BLOB = (5, 1, 70)
SPECKLES = [(5, 15, 15), (5, 15, 45), (5, 45, 20), (5, 45, 70), (7, 35, 80), (4, 15, 80)]
RIDGE_Y, RIDGE_X = 73, (15, 46)


def _blob(shape, centre, height, fwhm_um=3.5):
    s = fwhm_um / 2.355
    zz, yy, xx = np.ogrid[:shape[0], :shape[1], :shape[2]]
    r2 = (((zz - centre[0]) * SPACING[0]) ** 2 + ((yy - centre[1]) * SPACING[1]) ** 2
          + ((xx - centre[2]) * SPACING[2]) ** 2)
    return height * np.exp(-r2 / (2 * s * s))


def _scene():
    """Two cell bodies (100), 3.5 um blobs (+120) on cell 1, one in a gap,
    one at the volume's edge, a 1 px membrane ridge (+100) in cell 2 and
    single-voxel speckles (255) on cell 1."""
    shape = (12, 96, 96)
    signal = np.zeros(shape, np.float32)
    cells = np.zeros(shape, np.int32)
    cells[3:9, 10:50, 10:87] = 1
    cells[3:9, 60:87, 10:50] = 2
    signal[cells > 0] = 100
    for centre in BODY_BLOBS:
        signal += _blob(shape, centre, 120)
    signal += _blob(shape, GAP_BLOB, 220) + _blob(shape, EDGE_BLOB, 220)
    signal[3:9, RIDGE_Y, RIDGE_X[0]:RIDGE_X[1]] += 100
    for z, y, x in SPECKLES:
        signal[z, y, x] = 255
    return np.clip(signal, 0, 255).astype(np.uint8), cells


@pytest.fixture(scope="module")
def scene():
    signal, cells = _scene()
    candidates = dcand.find_candidates(signal, SPACING)
    return signal, cells, candidates


def _nearest(candidates, point):
    d = np.hypot(np.hypot((candidates["y"] - point[1]) * SPACING[1],
                          (candidates["x"] - point[2]) * SPACING[2]),
                 (candidates["z"] - point[0]) * SPACING[0])
    return int(np.argmin(d.to_numpy())), float(d.min())


def test_candidates_find_the_blobs(scene):
    _, _, candidates = scene
    assert list(candidates.columns[:5]) == ["z", "y", "x", "peak", "dog"]
    for centre in BODY_BLOBS + [GAP_BLOB]:
        _, distance = _nearest(candidates, centre)
        assert distance <= 1.0, centre


def test_speckles_are_faint_next_to_blobs(scene):
    _, _, candidates = scene
    blob_dog = min(candidates["dog"].iloc[_nearest(candidates, c)[0]] for c in BODY_BLOBS)
    for speckle in SPECKLES:
        i, distance = _nearest(candidates, speckle)
        if distance <= 1.0:                                # a candidate there: a weak one
            assert candidates["dog"].iloc[i] < 0.2 * blob_dog, speckle


def test_candidates_are_two_um_apart(scene):
    _, _, candidates = scene
    c = candidates[["z", "y", "x"]].to_numpy()
    for i in range(len(c)):
        near_plane = np.abs(c[:, 0] - c[i, 0]) <= 1
        d = np.hypot((c[:, 1] - c[i, 1]) * SPACING[1], (c[:, 2] - c[i, 2]) * SPACING[2])
        d[i] = np.inf
        assert d[near_plane].min() >= 2.0 - 1e-6


def test_assign_cells_within_reach():
    _, cells = _scene()
    points = pd.DataFrame({"z": [5, 5, 5], "y": [30, 53, 60], "x": [40, 75, 75]})
    assert dcand.assign_cells(points, cells, SPACING).tolist() == [1, 1, 0]


def test_features_tell_a_blob_from_a_ridge(scene):
    signal, cells, candidates = scene
    ids = dcand.assign_cells(candidates, cells, SPACING)
    features = dcand.candidate_features(candidates, signal, SPACING, cell_ids=ids,
                                        cells=cells)
    on_body = [_nearest(candidates, c)[0] for c in BODY_BLOBS]
    assert (features["roundness"].iloc[on_body] > 0.5).all()
    ridge = pd.DataFrame({"z": [5, 6], "y": [RIDGE_Y, RIDGE_Y], "x": [25, 35]})  # its middle
    assert (dcand.candidate_features(ridge, signal, SPACING)["roundness"] < 0.3).all()
    gap = _nearest(candidates, GAP_BLOB)[0]
    assert features["r2_dark"].iloc[gap] > features["r2_dark"].iloc[on_body].max()
    assert np.isfinite(features["to_median"].iloc[on_body]).all()
    assert np.isnan(features["to_median"].iloc[gap])                # in no cell


def test_features_at_the_volume_edge_are_nan_not_errors(scene):
    signal, _, candidates = scene
    edge = candidates[(candidates["y"] <= 3) & (candidates["x"] - EDGE_BLOB[2]).abs().le(3)]
    assert len(edge)
    features = dcand.candidate_features(edge, signal, SPACING)
    assert features[["r1_median", "r2_p90", "r3_dark", "hess_l1"]].isna().all().all()


def test_feature_columns_in_order(scene):
    signal, _, candidates = scene
    features = dcand.candidate_features(candidates.head(3), signal, SPACING,
                                        second=signal)
    assert list(features.columns) == list(dcand.FEATURE_NAMES)
    assert np.allclose(features["second_ratio"], 1.0)
    assert len(features) == 3 and (features.index == candidates.head(3).index).all()
