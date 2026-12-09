"""
tests/test_morphology_plots_v2.py
The feature overview of notebook H v2 (src/morphology_plots_v2.py): one
panel per computed group, failed cells (NaN rows) left out, groups that were
not computed left out.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import shape_descriptors as sd  # noqa: E402
from morphology_config import create_default_config  # noqa: E402
from morphology_pipeline_v2 import MorphologyPipeline  # noqa: E402
from morphology_plots_v2 import plot_shape_features  # noqa: E402


def test_reconstruction_views_show_the_cell_face_on_and_side_on():
    from morphology_pipeline_v2 import Voxel3DAutoencoder
    from morphology_plots_v2 import plot_autoencoder_views
    # A flat plate in the plane of the long and middle axes (grid axes 0 and 1)
    grid = np.zeros((16, 16, 16), np.float32)
    grid[3:13, 4:12, 7:9] = 1.0
    model = Voxel3DAutoencoder(latent_dim=4, input_size=16)
    fig = plot_autoencoder_views(model, np.stack([grid, grid]), sample_indices=[0, 1], device="cpu")
    panels = {ax.get_title(): ax for ax in fig.axes if ax.get_title()}
    face = panels["Cell 0 original, face on"].get_images()[0].get_array()
    side = panels["Cell 0 original, side on"].get_images()[0].get_array()
    np.testing.assert_array_equal(face, grid[:, :, 8])       # the plate seen whole
    np.testing.assert_array_equal(side, grid[:, 8, :])       # the plate seen edge on
    assert "Cell 1 reconstructed, face on" in panels


def test_gallery_shows_each_cell_face_on_above_side_on():
    from morphology_plots_v2 import plot_cell_gallery
    rng = np.random.default_rng(1)
    rows = [[rng.random((12, 12, 12)) for _ in range(3)] for _ in range(2)]
    fig = plot_cell_gallery(rows, ["mode 1", "mode 2"], ["5%", "50%", "95%"])
    image = fig.axes[0].get_images()[0].get_array()
    np.testing.assert_allclose(image[:12], rows[0][0].max(axis=2))      # face on
    np.testing.assert_allclose(image[-12:], rows[0][0].max(axis=1))     # side on
    assert len([ax for ax in fig.axes if ax.get_images()]) == 6


def test_continuum_plots_draw_what_they_are_given():
    import pandas as pd
    import morphology_continuum as mc
    from morphology_plots_v2 import (plot_archetype_scan, plot_archetypes, plot_enrichment,
                                     plot_mode_loadings, plot_variograms)
    rng = np.random.default_rng(2)
    loadings = pd.DataFrame(rng.uniform(-1, 1, (3, 5)), index=["mode 1", "mode 2", "mode 3"],
                            columns=list("abcde"))
    assert plot_mode_loadings(loadings).axes[0].get_images()
    positions = np.column_stack([np.zeros(300), rng.uniform(0, 300, (300, 2))])
    v = mc.variogram(rng.normal(size=300), positions, max_distance_um=150, n_permutations=5)
    fig = plot_variograms({"mode 1": v, "sphericity": v})
    titles = [ax.get_title() for ax in fig.axes]
    assert any(t.startswith("mode 1:") for t in titles) and any(t.startswith("sphericity:") for t in titles)
    assert all(mc.correlation_summary(v) in t for t in titles if t)
    pcs = rng.dirichlet(np.ones(3), 300) @ np.array([[0, 0, 0], [3, 0, 0], [1, 2, 0.0]])
    pcs[:, 2] = rng.normal(0, 0.1, 300)
    scan, fits = mc.archetype_scan(pcs, m_values=(3, 4), n_shuffles=5)
    assert len(plot_archetype_scan(scan, fits).axes) == 2
    fig = plot_archetypes(pcs, fits[4]["fit"], values=pcs[:, 0], label="PC1")
    assert len([t for t in fig.axes[0].texts if t.get_text().startswith("A")]) == 4
    table = mc.archetype_enrichment(mc.archetype_distances(pcs, fits[3]["fit"]),
                                    pd.DataFrame({"x": pcs[:, 0], "noise": rng.normal(size=300)}))
    assert plot_enrichment(table).axes[0].get_images()


def test_hotspot_maps_show_each_archetype_with_its_hot_and_cold_cells():
    import morphology_continuum as mc
    from morphology_plots_v2 import plot_weight_hotspots
    rng = np.random.default_rng(3)
    positions = np.column_stack([np.zeros(400), rng.uniform(0, 200, (400, 2))])
    weights = rng.dirichlet(np.ones(3), 400)
    weights[positions[:, 2] < 40] = [0.9, 0.05, 0.05]
    result = mc.weight_hotspots(weights, positions)
    fig = plot_weight_hotspots(positions[:, 2], positions[:, 1], result, ["A1", "A2", "A3"])
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert [t.split(":")[0] for t in titles] == ["A1", "A2", "A3"]
    n_hot = int((result["hot"] == 1).sum())
    assert f"{n_hot} hot" in titles[0]


def test_overview_has_a_panel_per_computed_group_despite_failed_cells():
    rng = np.random.default_rng(0)
    p = MorphologyPipeline(create_default_config())
    n = 30
    p.spectral_features = rng.random((n, 50))
    p.curvature_features = rng.random((n, len(sd.CURVATURE_FEATURES)))
    p.zernike_features = rng.random((n, len(sd.zernike_pairs(10))))
    p.form_features = rng.random((n, len(sd.FORM_FEATURES)))
    p.spharm_features = rng.random((n, 10))
    p.spharm_residual = rng.random(n) * 0.3
    for features in (p.spectral_features, p.curvature_features, p.form_features):
        features[4] = np.nan
    fig = plot_shape_features(p)
    titled = [ax.get_title() for ax in fig.axes if ax.get_visible() and ax.get_title()]
    assert len(titled) == 7
    make_up = next(ax for ax in fig.axes if ax.get_title().startswith("Surface make-up"))
    assert [t.get_text() for t in make_up.get_xticklabels()][0] == "flat"

    p.cell_polarity = rng.random((n, len(sd.POLARITY_FEATURES)))
    p.cell_polarity[4] = np.nan
    fig = plot_shape_features(p)
    titled = [ax.get_title() for ax in fig.axes if ax.get_visible() and ax.get_title()]
    assert len(titled) == 8 and any(t.startswith("Polarity") for t in titled)
    p.cell_polarity = None

    p.zernike_features = None
    p.spharm_features, p.spharm_residual = None, None
    fig = plot_shape_features(p)
    assert len([ax for ax in fig.axes if ax.get_visible() and ax.get_title()]) == 4
