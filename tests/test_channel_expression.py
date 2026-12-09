"""Tests for channel_expression: parsing and evaluating channel fields."""
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import numpy.testing as npt
import pytest

from channel_expression import evaluate_spec, load_specs, parse_channel_specs

SHAPE = (2, 3, 4)


def _volumes():
    """Three uint16 channels with distinct, partly zero values."""
    rng = np.random.default_rng(0)
    vols = {c: rng.integers(0, 4, SHAPE).astype(np.uint16) * (c + 1) for c in (0, 1, 7)}
    return vols


class TestParse:
    def test_plain_indices(self):
        specs = parse_channel_specs(" 1, 3 ;3")
        assert [s.label for s in specs] == ["c1", "c3"]
        assert [s.channels for s in specs] == [(1,), (3,)]
        assert all(s.is_single for s in specs)

    def test_blank_and_int(self):
        assert [s.label for s in parse_channel_specs("")] == ["c0"]
        assert [s.label for s in parse_channel_specs(2)] == ["c2"]

    def test_expressions_split_at_top_level_commas(self):
        specs = parse_channel_specs("0, max(c1, c7), c0 + c1 + c7")
        assert [s.label for s in specs] == ["c0", "max(c1,c7)", "c0+c1+c7"]
        assert [s.channels for s in specs] == [(0,), (1, 7), (0, 1, 7)]
        assert [s.is_single for s in specs] == [True, False, False]

    def test_channel_reference_alone_is_single(self):
        specs = parse_channel_specs("c3, ch4")
        assert [s.label for s in specs] == ["c3", "c4"]
        assert all(s.is_single for s in specs)

    def test_duplicates_dropped(self):
        assert [s.label for s in parse_channel_specs("1, c1, c0+c1, c0 + c1")] == [
            "c1", "c0+c1"]

    @pytest.mark.parametrize("text", [
        "-1",                      # negative index
        "0+1+7",                   # constants only: channels need the c prefix
        "c1 ** 2",                 # operator not supported
        "__import__('os')",        # arbitrary call
        "c1.real",                 # attribute access
        "foo(c1)",                 # unknown function
        "max()",                   # function without arguments
        "max(c1, key=c2)",         # keyword argument
        "c1 +",                    # syntax error
        "(c1, c2)",                # tuple
        "x1",                      # unknown name
    ])
    def test_rejects(self, text):
        with pytest.raises(ValueError):
            parse_channel_specs(text)


class TestEvaluate:
    def test_single_channel_returned_unchanged(self):
        vols = _volumes()
        out = load_specs(parse_channel_specs("7"), vols.__getitem__)
        assert list(out) == ["c7"]
        assert out["c7"] is vols[7]

    def test_composite_sum_is_float32_without_overflow(self):
        vols = {0: np.full(SHAPE, 60000, np.uint16), 1: np.full(SHAPE, 60000, np.uint16)}
        out = load_specs(parse_channel_specs("c0+c1"), vols.__getitem__)["c0+c1"]
        assert out.dtype == np.float32
        npt.assert_array_equal(out, 120000)

    @pytest.mark.parametrize("text, expected", [
        ("c0+c1+c7", lambda v: v[0] + v[1] + v[7]),
        ("0.5*c0 - c1", lambda v: 0.5 * v[0] - v[1]),
        ("-c7 + 2", lambda v: -v[7] + 2),
        ("max(c0, c1, c7)", lambda v: np.maximum(np.maximum(v[0], v[1]), v[7])),
        ("min(c0, c7)", lambda v: np.minimum(v[0], v[7])),
        ("mean(c0, c1, c7)", lambda v: (v[0] + v[1] + v[7]) / 3),
        ("(c0 + c1) * 2", lambda v: (v[0] + v[1]) * 2),
    ])
    def test_arithmetic(self, text, expected):
        vols = _volumes()
        out = evaluate_spec(parse_channel_specs(text)[0], vols.__getitem__)
        ref = expected({c: v.astype(np.float64) for c, v in vols.items()})
        assert out.dtype == np.float32
        npt.assert_allclose(out, ref, rtol=1e-6)

    def test_division_by_zero_gives_zero(self):
        vols = {0: np.array([4.0, 6.0, 1.0]), 1: np.array([2.0, 0.0, 4.0])}
        out = evaluate_spec(parse_channel_specs("c0 / c1")[0], vols.__getitem__)
        npt.assert_allclose(out, [2.0, 0.0, 0.25])

    def test_binary_set_operations(self):
        a = np.array([0, 3, 0, 5], np.uint16)
        b = np.array([0, 0, 2, 7], np.uint16)
        vols = {0: a, 1: b}
        out = load_specs(parse_channel_specs("0, c0+c1, c0*c1, c0-c1, max(c0,c1)"),
                         vols.__getitem__, binary=True)
        assert all(v.dtype == bool for v in out.values())
        npt.assert_array_equal(out["c0"], [0, 1, 0, 1])
        npt.assert_array_equal(out["c0+c1"], [0, 1, 1, 1])
        npt.assert_array_equal(out["c0*c1"], [0, 0, 0, 1])
        npt.assert_array_equal(out["c0-c1"], [0, 1, 0, 0])
        npt.assert_array_equal(out["max(c0,c1)"], [0, 1, 1, 1])

    def test_each_channel_read_once(self):
        vols = _volumes()
        calls = []

        def load(c):
            calls.append(c)
            return vols[c]

        out = load_specs(parse_channel_specs("c0, c0+c1, max(c0, c1, c7)"), load)
        assert list(out) == ["c0", "c0+c1", "max(c0,c1,c7)"]
        assert sorted(calls) == [0, 1, 7]
