"""
tests/test_h_reports.py
Notebook H's printed output: one aligned line per pipeline step, the
feature summary reading the right columns, and the UMAP selector leaving
pyplot's backend and style alone.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import interpretation_utils as iu  # noqa: E402


def test_report_lines_align_with_the_workspace_lines(capsys):
    from morphology_pipeline import cells, report
    report("Masks", "x")
    report("Shape axes", "y")
    out = capsys.readouterr().out.splitlines()
    assert out == ["Masks      : x", "Shape axes : y"]
    assert out[0].index(":") == len("Workspace  ")
    assert cells(1) == "1 cell" and cells(3) == "3 cells"


def test_clustering_reports_one_line(capsys):
    from morphology_config import create_default_config
    from morphology_pipeline import MorphologyPipeline
    rng = np.random.default_rng(0)
    pipeline = MorphologyPipeline(create_default_config())
    pipeline.umap_features = np.vstack([rng.normal(0, 0.1, (40, 2)),
                                        rng.normal(5, 0.1, (40, 2))])
    labels = pipeline.cluster_cells(2, method="kmeans", use_umap=True, view="AE")
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1 and out[0].startswith("Clusters   : AE: 2 by kmeans")
    assert "sizes 40 40" in out[0] and len(set(labels)) == 2


def _orientation(n=100):
    """Columns: elongation, flatness, sphericity, azimuth, elevation (rad),
    xy_alignment, z_alignment, anisotropy."""
    features = np.zeros((n, 8))
    features[:, 0] = 0.6                          # elongation, 0-1
    features[:, 2] = 0.2                          # sphericity
    features[:, 4] = np.radians(np.r_[np.full(n - 10, 10.0), np.full(10, 80.0)])
    features[:, 5] = np.cos(features[:, 4])       # XY alignment
    features[:, 6] = np.sin(features[:, 4])       # Z alignment
    return features


def test_axes_summary_reads_elevation_not_z_alignment():
    text = iu.axes_summary(_orientation())
    assert "elongation 0.60" in text and "sphericity 0.20" in text
    assert "within 30 deg of XY in 90 (90%)" in text


def test_summary_block_skips_failed_cells_and_names_each_group(capsys):
    spectral = np.vstack([np.zeros((1, 5)), np.linspace(1, 2, 50)[:, None] * np.ones(5)])
    curvature = np.random.default_rng(1).normal(0.01, 0.002, (51, 10))
    iu.generate_morphology_interpretation(
        spectral, {"compute_curvature": True, "compute_orientation": True},
        curvature_features=curvature, orientation_features=_orientation(51),
        polarity_dict={"polarity_strength": 0.05})
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("Summary    : median (25-75%) over the 51 cells")
    names = [line[13:24].strip() for line in out[1:]]
    assert names == ["Spectral", "Curvature", "Shape axes", "Polarity"]
    assert "lambda1 1.5 (1.25 to 1.75)" in out[1]      # the zero row left out
    assert "no preferred direction" in out[4]


def test_umap_selector_leaves_the_pyplot_backend():
    matplotlib = pytest.importorskip("matplotlib")
    pytest.importorskip("qtpy")
    matplotlib.use("Agg", force=True)
    import umap_selector_widget
    assert matplotlib.get_backend().lower() == "agg"
    assert "backend" not in umap_selector_widget._PLAIN_STYLE
