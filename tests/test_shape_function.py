"""
tests/test_shape_function.py
Shape -> function prediction for notebook H v2 (src/shape_function.py):
cross-validation in spatial blocks, so neighbouring cells -- alike in shape
and in marker because they share a place -- never sit on both sides of a
split, and every prediction is set against what size and depth alone predict.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import shape_function as sf  # noqa: E402


def test_tiles_group_cells_that_lie_close():
    positions = np.array([[10.0, 10.0, 0.0], [60.0, 40.0, 5.0],
                          [110.0, 10.0, 0.0], [10.0, 160.0, 0.0]])
    tiles = sf.spatial_blocks(positions, block_um=100.0)
    assert tiles[0] == tiles[1]
    assert len({tiles[0], tiles[2], tiles[3]}) == 3


def test_blocked_folds_never_split_a_tile():
    rng = np.random.default_rng(0)
    tiles = rng.integers(0, 23, 400)
    folds = sf.blocked_folds(tiles, n_splits=5, seed=0)
    assert len(folds) == 5
    tested = np.concatenate([test for _train, test in folds])
    assert sorted(tested.tolist()) == list(range(400))          # every cell tested once
    for train, test in folds:
        assert not set(tiles[train]) & set(tiles[test])


def _places(n_tiles=40, per_tile=25, seed=1):
    """Cells whose label is set by the place they sit in, not by their shape."""
    rng = np.random.default_rng(seed)
    centres = rng.uniform(0, 1000, (n_tiles, 2))
    tile = np.repeat(np.arange(n_tiles), per_tile)
    xy = centres[tile] + rng.normal(0, 5, (len(tile), 2))
    positions = np.column_stack([xy, np.zeros(len(tile))])
    label = rng.integers(0, 2, n_tiles)[tile]
    return positions, label, rng


def test_blocked_validation_does_not_reward_memorising_places():
    positions, label, _rng = _places()
    features = positions[:, :2]                 # "shape" that only encodes the place
    tiles = sf.spatial_blocks(positions, block_um=50.0)
    random_folds = sf.random_folds(len(label), n_splits=5, seed=0)
    blocked = sf.blocked_folds(tiles, n_splits=5, seed=0)
    leaky = sf.cross_validated_score(features, label, random_folds, n_estimators=50)
    honest = sf.cross_validated_score(features, label, blocked, n_estimators=50)
    assert leaky > 0.9
    assert honest < 0.7


def test_added_value_is_what_the_full_set_adds_over_the_baseline():
    table = pd.DataFrame({
        "target": ["a", "a", "b", "b"], "features": ["base", "all", "base", "all"],
        "metric": ["R2", "R2", "balanced accuracy", "balanced accuracy"],
        "score": [0.10, 0.25, 0.50, 0.45], "chance": [0.0, 0.0, 0.33, 0.33]})
    added = sf.added_value(table, full="all", baseline="base").set_index("target")
    assert added.loc["a", "added"] == pytest.approx(0.15)
    assert added.loc["b", "added"] == pytest.approx(-0.05)
    assert added.loc["b", "metric"] == "balanced accuracy"


def test_prediction_table_sets_shape_against_size_and_depth():
    positions, _label, rng = _places(seed=2)
    n = len(positions)
    size = rng.lognormal(7, 0.4, n)
    marker_class = (size > np.median(size)).astype(int)        # set by size alone
    marker_level = np.log(size) + rng.normal(0, 0.05, n)
    table = sf.prediction_table(
        targets={"marker class": marker_class, "marker level": marker_level},
        feature_sets={"size + depth": np.column_stack([size, rng.normal(size=n)]),
                      "shape": rng.normal(size=(n, 6))},
        positions_um=positions, block_um=50.0, n_estimators=50)
    score = table.set_index(["target", "features"])["score"]
    assert set(table["metric"]) == {"balanced accuracy", "R2"}
    assert score["marker class", "size + depth"] > 0.85
    assert score["marker class", "shape"] < 0.65
    assert score["marker level", "size + depth"] > 0.8
    assert score["marker level", "shape"] < 0.2
    chance = table.set_index(["target", "features"])["chance"]
    assert chance["marker class", "shape"] == pytest.approx(0.5)
    assert chance["marker level", "shape"] == pytest.approx(0.0)
