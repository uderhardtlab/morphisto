"""Overview plots of notebook H v2's shape features."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

import shape_descriptors as sd

_SHAPE_CLASSES = ('flat', 'cup', 'rut', 'saddle', 'ridge', 'cap')


def _rows(values: np.ndarray) -> np.ndarray:
    """The cells whose features did not fail."""
    return values[np.isfinite(values).all(axis=1)]


def _median_iqr(ax, values: np.ndarray, labels, color: str, log: bool = False) -> None:
    q25, q50, q75 = np.percentile(values, [25, 50, 75], axis=0)
    x = np.arange(values.shape[1])
    ax.bar(x, q50, color=color, alpha=0.75)
    ax.errorbar(x, q50, yerr=[q50 - q25, q75 - q50], fmt='none', ecolor='#444444', lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=90 if len(labels) > 12 else 0, fontsize=7)
    if log:
        ax.set_yscale('log')
    ax.grid(True, alpha=0.3)


def plot_autoencoder_views(model, grids: np.ndarray, sample_indices=None, n_samples: int = 4,
                           device=None) -> plt.Figure:
    """Autoencoder input and reconstruction of a few cells, face on and side on.

    The grids hold each cell in its principal axes (long, middle, short): the
    face-on view is the middle plane of the long and middle axes, the side-on
    view that of the long and short axes.  A section across the long axis
    shows little but the Z sampling of a flat cell.
    """
    import torch

    if sample_indices is None:
        sample_indices = np.linspace(0, len(grids) - 1, min(n_samples, len(grids)), dtype=int)
    device = torch.device(device if device is not None else
                          ('cuda' if torch.cuda.is_available() else 'cpu'))
    model = model.to(device).eval()
    mid = grids.shape[1] // 2
    fig, axes = plt.subplots(4, len(sample_indices), figsize=(3 * len(sample_indices), 12),
                             squeeze=False)
    with torch.no_grad():
        for col, idx in enumerate(sample_indices):
            original = np.asarray(grids[idx], np.float32)
            batch = torch.from_numpy(original[None, None]).to(device)
            reconstructed = model(batch)[0].cpu().numpy()[0, 0]
            panels = [(original[:, :, mid], 'original, face on'),
                      (reconstructed[:, :, mid], 'reconstructed, face on'),
                      (original[:, mid, :], 'original, side on'),
                      (reconstructed[:, mid, :], 'reconstructed, side on')]
            for row, (image, name) in enumerate(panels):
                ax = axes[row, col]
                ax.imshow(image, cmap='gray', vmin=0, vmax=1)
                ax.set_title(f'Cell {idx} {name}', fontsize=9)
                ax.axis('off')
    plt.tight_layout()
    return fig


def plot_shape_features(pipeline) -> plt.Figure:
    """One panel per computed shape group: medians and spread over the cells.

    Spectral curves, the shape-index make-up of the surface, mean curvature,
    the 3D Zernike invariants, form, the per-degree SPHARM amplitudes and the
    SPHARM misfit (cells above 0.1 are not star-shaped) and the polarity along
    the tissue normal.
    """
    panels = []
    if pipeline.spectral_features is not None:
        panels.append('spectral')
    if pipeline.curvature_features is not None:
        panels += ['shape index', 'mean curvature']
    if pipeline.zernike_features is not None:
        panels.append('zernike')
    if getattr(pipeline, 'form_features', None) is not None:
        panels.append('form')
    if pipeline.spharm_features is not None:
        panels.append('spharm')
    if getattr(pipeline, 'spharm_residual', None) is not None:
        panels.append('misfit')
    if getattr(pipeline, 'cell_polarity', None) is not None:
        panels.append('polarity')

    n_cols = 4
    n_rows = max(1, int(np.ceil(len(panels) / n_cols)))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4.2 * n_rows), squeeze=False)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)

    for ax, panel in zip(axes.flat, panels):
        if panel == 'spectral':
            spectral = _rows(pipeline.spectral_features)
            for row in spectral[np.linspace(0, len(spectral) - 1, min(10, len(spectral))).astype(int)]:
                ax.plot(row[:20], alpha=0.7)
            ax.set_yscale('log')
            ax.set_xlabel('eigenvalue index')
            ax.set_title('Spectral curves (Laplace-Beltrami)')
            ax.grid(True, alpha=0.3)
        elif panel == 'shape index':
            names = list(sd.CURVATURE_FEATURES)
            fractions = _rows(pipeline.curvature_features)[:, [names.index(f'curv_frac_{c}')
                                                               for c in _SHAPE_CLASSES]]
            _median_iqr(ax, fractions, _SHAPE_CLASSES, 'steelblue')
            ax.set_ylabel('fraction of the surface')
            ax.set_title('Surface make-up (shape index)')
        elif panel == 'mean curvature':
            h = _rows(pipeline.curvature_features)[:, list(sd.CURVATURE_FEATURES).index('curv_H_mean')]
            ax.hist(h, bins=40, color='coral', alpha=0.8)
            ax.axvline(1.0, color='#444444', ls='--', lw=1)
            ax.set_xlabel('mean curvature x equal-area radius (ball = 1)')
            ax.set_title('Mean curvature')
            ax.grid(True, alpha=0.3)
        elif panel == 'zernike':
            count = pipeline.zernike_features.shape[1]
            order = next(k for k in range(64) if len(sd.zernike_pairs(k)) >= count)
            labels = [f'{n},{l}' for n, l in sd.zernike_pairs(order)][:count]
            _median_iqr(ax, _rows(pipeline.zernike_features), labels, 'teal', log=True)
            ax.set_xlabel('(n, l)')
            ax.set_title('3D Zernike invariants')
        elif panel == 'form':
            form = _rows(pipeline.form_features)
            names = list(sd.FORM_FEATURES)
            dots = ax.scatter(form[:, names.index('elongation')], form[:, names.index('flatness')],
                              c=form[:, names.index('solidity')], cmap='viridis', s=12, alpha=0.7)
            fig.colorbar(dots, ax=ax, label='solidity')
            ax.set_xlabel('elongation')
            ax.set_ylabel('flatness')
            ax.set_title('Form')
            ax.grid(True, alpha=0.3)
        elif panel == 'spharm':
            spharm = _rows(pipeline.spharm_features)
            _median_iqr(ax, spharm, [str(l) for l in range(1, spharm.shape[1] + 1)],
                        'purple', log=True)
            ax.set_xlabel('degree l')
            ax.set_ylabel('amplitude / degree 0')
            ax.set_title('SPHARM amplitudes')
        elif panel == 'misfit':
            misfit = pipeline.spharm_residual[np.isfinite(pipeline.spharm_residual)]
            ax.hist(misfit, bins=40, color='gray', alpha=0.8)
            ax.axvline(0.1, color='red', ls='--', lw=1)
            ax.set_xlabel('radial misfit / mean radius')
            ax.set_title(f'SPHARM misfit ({int(np.sum(misfit > 0.1))} cells not star-shaped)')
            ax.grid(True, alpha=0.3)
        elif panel == 'polarity':
            names = list(sd.POLARITY_FEATURES)
            polarity = pipeline.cell_polarity[:, [names.index('pol_base_breadth'),
                                                  names.index('pol_apex_breadth'),
                                                  names.index('pol_volume_balance')]]
            polarity = _rows(polarity)
            dots = ax.scatter(polarity[:, 0], polarity[:, 1], c=np.log2(polarity[:, 2]),
                              cmap='coolwarm', vmin=-1, vmax=1, s=12, alpha=0.7)
            fig.colorbar(dots, ax=ax, label='log2 volume upper / lower half')
            top = max(polarity[:, :2].max(), 1.0)
            ax.plot([0, top], [0, top], color='#444444', ls='--', lw=1)
            ax.set_xlabel('base breadth (lowest quarter / whole)')
            ax.set_ylabel('apex breadth (highest quarter / whole)')
            narrowing = np.mean(polarity[:, 1] < polarity[:, 0]) * 100
            ax.set_title(f'Polarity along the tissue normal ({narrowing:.0f}% narrow upwards)')
            ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


# ======================================================================
# The continuum: shape modes, spatial correlation, archetypes
# ======================================================================

def _views(grid: np.ndarray) -> np.ndarray:
    """A cell in its own axes: face on (max over the short axis) above side
    on (max over the middle axis)."""
    grid = np.asarray(grid, float)
    face, side = grid.max(axis=2), grid.max(axis=1)
    return np.vstack([face, np.zeros((2, face.shape[1])), side])


def plot_cell_gallery(rows, row_labels, col_labels, title: str = None) -> plt.Figure:
    """Cells in a grid of panels, each face on above side on.

    *rows* holds one list of canonical grids (``MorphologyPipeline.cell_grids``)
    per row, e.g. the cells along a shape mode or those nearest an archetype.
    """
    n_rows, n_cols = len(rows), max(len(r) for r in rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.2 * n_cols, 3.6 * n_rows), squeeze=False)
    for i, row in enumerate(rows):
        for j in range(n_cols):
            ax = axes[i, j]
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if j < len(row):
                ax.imshow(_views(row[j]), cmap='gray', vmin=0, vmax=1)
            if i == 0 and j < len(col_labels):
                ax.set_title(col_labels[j], fontsize=9)
            if j == 0:
                ax.set_ylabel(row_labels[i], fontsize=9)
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    return fig


def plot_mode_loadings(loadings, top: int = 10, title: str = None) -> plt.Figure:
    """Spearman r of the shape modes (rows) with the named descriptors (columns)
    that load most."""
    strongest = loadings.abs().max(axis=0).sort_values(ascending=False).index[:top]
    part = loadings[strongest]
    fig, ax = plt.subplots(figsize=(1.0 + 0.75 * len(strongest), 0.9 + 0.5 * len(part)))
    image = ax.imshow(part.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    for (i, j), value in np.ndenumerate(part.values):
        if np.isfinite(value):
            ax.text(j, i, f'{value:.2f}', ha='center', va='center', fontsize=7,
                    color='white' if abs(value) > 0.6 else 'black')
    ax.set_xticks(range(len(strongest)))
    ax.set_xticklabels(strongest, rotation=40, ha='right', fontsize=8)
    ax.set_yticks(range(len(part)))
    ax.set_yticklabels(part.index)
    ax.set_title(title or 'What the shape modes mean (Spearman r with named descriptors)')
    fig.colorbar(image, ax=ax, shrink=0.8)
    plt.tight_layout()
    return fig


def plot_variograms(results) -> plt.Figure:
    """Semivariance against distance, one panel per value: chance envelope
    shaded, the fitted exponential model, correlation length in the title."""
    import morphology_continuum as mc

    names = list(results)
    n_cols = min(4, len(names))
    n_rows = int(np.ceil(len(names) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.4 * n_rows), squeeze=False)
    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    for ax, name in zip(axes.flat, names):
        v = results[name]
        h = v['distance_um']
        ax.fill_between(h, v['envelope'][0], v['envelope'][1], color='#bbbbbb', alpha=0.5,
                        label='shuffled cells (95%)')
        ax.plot(h, v['gamma'], 'o', color='steelblue', ms=4, label='cells')
        if np.isfinite(v['length_um']):
            fine = np.linspace(0, h.max(), 100)
            ax.plot(fine, mc._exponential(fine, v['nugget'], v['sill'], v['length_um']),
                    color='coral', lw=1.5, label='exponential fit')
        ax.axhline(1.0, color='#444444', ls='--', lw=1)
        ax.set_xlabel('distance (um)')
        ax.set_ylabel('semivariance (1 = unrelated)')
        ax.set_title(f"{name}: {mc.correlation_summary(v)}, "
                     f"{v['structured']:.0%} structured", fontsize=9)
        ax.grid(True, alpha=0.3)
    axes.flat[0].legend(fontsize=7)
    plt.tight_layout()
    return fig


def plot_archetype_scan(scan, fits) -> plt.Figure:
    """Variance explained and the t-ratio test for every number of archetypes."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(scan['m'], scan['explained'], 'o-', color='steelblue')
    axes[0].set_xlabel('archetypes')
    axes[0].set_ylabel('variance of modes 1..m-1 explained')
    axes[0].set_title('Fit of the polytope')
    axes[0].grid(True, alpha=0.3)
    for k, m in enumerate(scan['m']):
        shuffled = fits[m]['t_shuffled']
        jitter = np.random.default_rng(k).uniform(-0.15, 0.15, len(shuffled))
        axes[1].scatter(k + jitter, shuffled, s=8, color='#999999', alpha=0.6)
        axes[1].plot(k, fits[m]['t_ratio'], 'o', color='crimson', ms=8)
        axes[1].text(k, fits[m]['t_ratio'], f"  p {fits[m]['p']:.3f}", fontsize=8, va='center')
    axes[1].set_xticks(range(len(scan)))
    axes[1].set_xticklabels([str(m) for m in scan['m']])
    axes[1].set_xlabel('archetypes')
    axes[1].set_ylabel('t-ratio (polytope / hull volume)')
    axes[1].set_title('Cells (red) against cells shuffled mode by mode (grey)')
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_archetypes(pcs, fit, values=None, label: str = '') -> plt.Figure:
    """The cells in the first shape modes with the archetype polytope; colour by *values*."""
    z = np.asarray(fit['archetypes'], float)
    x = np.asarray(pcs, float)[:, :z.shape[1]]
    pairs = [(0, 1)] + ([(0, 2)] if z.shape[1] >= 3 else [])
    fig, axes = plt.subplots(1, len(pairs), figsize=(6 * len(pairs), 5), squeeze=False)
    for ax, (a, b) in zip(axes[0], pairs):
        dots = ax.scatter(x[:, a], x[:, b], s=8, alpha=0.6, cmap='viridis',
                          c=values if values is not None else '#888888')
        for i in range(len(z)):
            for j in range(i + 1, len(z)):
                ax.plot(z[[i, j], a], z[[i, j], b], color='crimson', lw=1, alpha=0.7)
        ax.scatter(z[:, a], z[:, b], color='crimson', s=60, zorder=3)
        for k, point in enumerate(z):
            ax.text(point[a], point[b], f'A{k + 1}', fontsize=11, fontweight='bold',
                    color='crimson', ha='left', va='bottom')
        ax.set_xlabel(f'mode {a + 1}')
        ax.set_ylabel(f'mode {b + 1}')
        ax.grid(True, alpha=0.3)
        if values is not None:
            fig.colorbar(dots, ax=ax, label=label)
    fig.suptitle(f'{len(z)} archetypes in the shape continuum')
    plt.tight_layout()
    return fig


def plot_enrichment(table, q_max: float = 0.1, top: int = 15) -> plt.Figure:
    """Effect (median difference near the archetype over IQR) per archetype and
    tested feature; * marks q <= *q_max* -- within tiles where they were
    compared (``q_tile``), else cell by cell."""
    if 'role' in table.columns:
        table = table[table['role'] == 'tests']
    q_column = 'q_tile' if 'q_tile' in table.columns else 'q'
    effect = table.pivot(index='archetype', columns='feature', values='effect')
    q = table.pivot(index='archetype', columns='feature', values=q_column)
    hits = q.min(axis=0)
    chosen = hits[hits <= q_max].index
    if len(chosen) == 0:
        chosen = effect.columns
    chosen = list(effect[chosen].abs().max(axis=0).sort_values(ascending=False).index[:top])
    part, part_q = effect[chosen], q[chosen]
    fig, ax = plt.subplots(figsize=(1.2 + 0.7 * len(chosen), 1.2 + 0.6 * len(part)))
    values = part.values.astype(float)
    limit = np.nanmax(np.abs(values)) if np.isfinite(values).any() else 1.0
    image = ax.imshow(values, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
    for (i, j), value in np.ndenumerate(values):
        if np.isfinite(value):
            star = '*' if part_q.values[i, j] <= q_max else ''
            ax.text(j, i, f'{value:.2f}{star}', ha='center', va='center', fontsize=7)
    ax.set_xticks(range(len(chosen)))
    ax.set_xticklabels(chosen, rotation=40, ha='right', fontsize=8)
    ax.set_yticks(range(len(part)))
    ax.set_yticklabels([f'A{a}' for a in part.index])
    basis = 'within tiles' if q_column == 'q_tile' else 'cell by cell'
    ax.set_title(f'Enriched near each archetype (effect in IQR; * q <= {q_max:g}, {basis})')
    fig.colorbar(image, ax=ax, shrink=0.8)
    plt.tight_layout()
    return fig


def plot_weight_hotspots(x, y, result, names, alpha: float = 0.05) -> plt.Figure:
    """One tissue map per archetype: Gi* z of its weight around every cell
    (:func:`morphology_continuum.weight_hotspots`); significant cells ringed."""
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    z = np.asarray(result['z'], float)
    x, y = np.asarray(x, float), np.asarray(y, float)
    limit = np.nanmax(np.abs(z)) if np.isfinite(z).any() else 1.0
    # A field wider than tall is stacked, one map per row, so each map stays large
    aspect = np.ptp(y[np.isfinite(y)]) / max(np.ptp(x[np.isfinite(x)]), 1e-9)
    m = z.shape[1]
    if aspect < 1:
        fig, axes = plt.subplots(m, 1, figsize=(10, m * (10 * aspect + 1.0)), squeeze=False)
    else:
        fig, axes = plt.subplots(1, m, figsize=(m * (4.5 / aspect + 1.2), 5.0), squeeze=False)
    for k, (ax, name) in enumerate(zip(axes.ravel(), names)):
        dots = ax.scatter(x, y, c=z[:, k], cmap='RdBu_r', vmin=-limit, vmax=limit, s=10)
        hot, cold = result['hot'] == k + 1, result['cold'] == k + 1
        for chosen, colour in ((hot, 'darkred'), (cold, 'navy')):
            ax.scatter(x[chosen], y[chosen], s=22, facecolors='none', edgecolors=colour,
                       linewidths=0.8)
        ax.set_title(f'{name}: {int(hot.sum())} hot, {int(cold.sum())} cold cells')
        ax.set_aspect('equal')
        ax.set_xlabel('x (um)')
        ax.set_ylabel('y (um)')
        bar = make_axes_locatable(ax).append_axes('right', size='2.5%', pad=0.08)
        fig.colorbar(dots, cax=bar, label='Gi* z')
    fig.suptitle(f'Where each archetype gathers (ringed: q <= {alpha:g}, FDR over cells)')
    plt.tight_layout()
    return fig
