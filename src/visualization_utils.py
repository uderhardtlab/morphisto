"""
Visualization utilities for morphology analysis.

This module contains all plotting functions used in the morphology analysis pipeline,
keeping the main notebook clean and focused on execution.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional, Dict, Tuple, List
from datetime import datetime

# Import consistent dark theme styling
try:
    from . import plot_style
    from .plot_style import get_subplots, style_axis, finalize_plot
except ImportError:
    import plot_style
    from plot_style import get_subplots, style_axis, finalize_plot


def save_and_show(fig_or_ax, name: str, output_dir: Optional[Path] = None,
                  dpi: int = 200) -> Path:
    """Save figure as timestamped PNG and display it.

    Parameters
    ----------
    fig_or_ax : Figure, Axes, or array of Axes
        Matplotlib figure or axes (figure is extracted automatically).
    name : str
        Short descriptive name (e.g. 'clustering', 'concordance').
        Spaces and special characters are replaced with underscores.
    output_dir : Path or None
        Directory for output. If None, uses ``results/plots``.
    dpi : int
        Resolution.

    Returns
    -------
    Path
        Path to the saved file.
    """
    # Accept fig, single ax, or array of axes
    if isinstance(fig_or_ax, plt.Figure):
        fig = fig_or_ax
    elif hasattr(fig_or_ax, 'get_figure'):
        fig = fig_or_ax.get_figure()
    elif hasattr(fig_or_ax, 'flat'):
        fig = fig_or_ax.flat[0].get_figure()
    else:
        fig = plt.gcf()

    if output_dir is None:
        # Check for global output dir set by the notebook
        import builtins
        output_dir = Path(getattr(builtins, 'MORPHISTO_OUTPUT_DIR', 'results/plots'))
    output_dir.mkdir(parents=True, exist_ok=True)

    safe_name = name.replace(' ', '_').replace('/', '_')
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = output_dir / f"{safe_name}_{stamp}.png"

    fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.show()
    abs_path = path.resolve()
    print(f"  -> {abs_path}")
    return abs_path


def plot_dual_clustering(
    umap_ae: np.ndarray,
    umap_explicit: np.ndarray,
    umap_combined: np.ndarray,
    labels_ae: np.ndarray,
    labels_explicit: np.ndarray,
    labels_combined: np.ndarray,
    figsize: Tuple[int, int] = (18, 10),
) -> Tuple[plt.Figure, Dict]:
    """Compare AE-only, explicit-only, and combined Leiden clusterings.

    Parameters
    ----------
    umap_ae, umap_explicit, umap_combined : ndarray
        (n_cells, 2) UMAP embeddings for each view.
    labels_ae, labels_explicit, labels_combined : ndarray
        Cluster labels from each view.
    figsize : tuple
        Figure size.

    Returns
    -------
    fig : Figure
    stats : dict
        Concordance statistics (ARI, NMI, contingency table).
    """
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    n_cells = len(labels_ae)
    bg = plot_style.Colors.background
    text = plot_style.Colors.text

    fig, axes = plt.subplots(2, 3, figsize=figsize)
    fig.patch.set_facecolor(bg)

    # --- Row 1: three UMAP scatter plots ---
    view_data = [
        (umap_ae, labels_ae, "Autoencoder only"),
        (umap_explicit, labels_explicit, "Explicit morphometrics"),
        (umap_combined, labels_combined, "Combined (balanced)"),
    ]
    for ax, (emb, labels, title) in zip(axes[0], view_data):
        ax.set_facecolor(bg)
        unique = np.unique(labels)
        n_clust = len([c for c in unique if c >= 0])
        for c in unique:
            mask = labels == c
            color = '#555555' if c == -1 else plot_style.CATEGORICAL_COLORS[c % len(plot_style.CATEGORICAL_COLORS)]
            ax.scatter(emb[mask, 0], emb[mask, 1], c=color, s=8, alpha=0.6)
        ax.set_title(f"{title}\n{n_clust} clusters", color=text, fontsize=11)
        ax.set_xlabel('UMAP1', color='#888888', fontsize=9)
        ax.set_ylabel('UMAP2', color='#888888', fontsize=9)
        ax.tick_params(colors='#888888', labelsize=8)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)

    # --- Row 2, Col 0: Concordance map on combined UMAP ---
    concordant = labels_ae == labels_explicit
    # Remap: cells where ae and explicit disagree don't literally have same
    # integer labels. Use cross-tabulation to find best-match mapping first.
    from scipy.optimize import linear_sum_assignment
    n_ae = labels_ae.max() + 1
    n_exp = labels_explicit.max() + 1
    contingency = np.zeros((n_ae, n_exp), dtype=int)
    for a, e in zip(labels_ae, labels_explicit):
        if a >= 0 and e >= 0:
            contingency[a, e] += 1
    # Hungarian algorithm for best label alignment
    row_ind, col_ind = linear_sum_assignment(-contingency)
    ae_to_exp = dict(zip(row_ind, col_ind))
    mapped_ae = np.array([ae_to_exp.get(a, -1) for a in labels_ae])
    concordant = mapped_ae == labels_explicit

    ax_conc = axes[1, 0]
    ax_conc.set_facecolor(bg)
    ax_conc.scatter(
        umap_combined[concordant, 0], umap_combined[concordant, 1],
        c='#3fb950', s=8, alpha=0.5, label=f'concordant ({concordant.sum()})'
    )
    ax_conc.scatter(
        umap_combined[~concordant, 0], umap_combined[~concordant, 1],
        c='#ff7b72', s=8, alpha=0.5, label=f'discordant ({(~concordant).sum()})'
    )
    pct = concordant.sum() / n_cells * 100
    ax_conc.set_title(f"Concordance: {pct:.0f}%", color=text, fontsize=11)
    ax_conc.legend(fontsize=8, facecolor=bg, edgecolor='#444444', labelcolor=text)
    ax_conc.set_xlabel('UMAP1', color='#888888', fontsize=9)
    ax_conc.set_ylabel('UMAP2', color='#888888', fontsize=9)
    ax_conc.tick_params(colors='#888888', labelsize=8)
    ax_conc.grid(False)
    for spine in ax_conc.spines.values():
        spine.set_visible(False)

    # --- Row 2, Col 1: Cross-tabulation heatmap ---
    ax_ct = axes[1, 1]
    ax_ct.set_facecolor(bg)
    # Normalize by AE cluster (row-wise)
    row_sums = contingency.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    ct_norm = contingency / row_sums
    nr, nc_ct = contingency.shape
    im = ax_ct.pcolormesh(np.arange(nc_ct + 1), np.arange(nr + 1), ct_norm,
                          cmap='YlOrRd', vmin=0, vmax=1,
                          edgecolors='none', linewidth=0, antialiased=False)
    ax_ct.set_xlabel('Explicit cluster', color='#888888', fontsize=9)
    ax_ct.set_ylabel('AE cluster', color='#888888', fontsize=9)
    ax_ct.set_title('Cross-tabulation (row-normalized)', color=text, fontsize=11)
    ax_ct.set_xticks(np.arange(nc_ct) + 0.5)
    ax_ct.set_xticklabels(range(nc_ct), fontsize=8)
    ax_ct.set_yticks(np.arange(nr) + 0.5)
    ax_ct.set_yticklabels(range(nr), fontsize=8)
    ax_ct.set_xlim(0, nc_ct)
    ax_ct.set_ylim(0, nr)
    ax_ct.invert_yaxis()
    ax_ct.tick_params(colors='#888888', labelsize=8, length=0)
    ax_ct.grid(False)
    for spine in ax_ct.spines.values():
        spine.set_visible(False)
    for i in range(nr):
        for j in range(nc_ct):
            if contingency[i, j] > 0:
                ax_ct.text(j + 0.5, i + 0.5, str(contingency[i, j]),
                          ha='center', va='center', fontsize=7,
                          color='black', fontweight='bold')
    cbar = fig.colorbar(im, ax=ax_ct, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors='#888888', labelsize=7)

    # --- Row 2, Col 2: Summary statistics ---
    ari = adjusted_rand_score(labels_ae, labels_explicit)
    nmi = normalized_mutual_info_score(labels_ae, labels_explicit)
    ari_ae_comb = adjusted_rand_score(labels_ae, labels_combined)
    ari_exp_comb = adjusted_rand_score(labels_explicit, labels_combined)

    ax_stats = axes[1, 2]
    ax_stats.set_facecolor(bg)
    ax_stats.axis('off')

    stats_text = (
        f"AE vs Explicit\n"
        f"  ARI:  {ari:.3f}\n"
        f"  NMI:  {nmi:.3f}\n"
        f"  Concordance: {pct:.1f}%\n\n"
        f"AE vs Combined\n"
        f"  ARI:  {ari_ae_comb:.3f}\n\n"
        f"Explicit vs Combined\n"
        f"  ARI:  {ari_exp_comb:.3f}\n\n"
        f"AE clusters:       {len(np.unique(labels_ae[labels_ae >= 0]))}\n"
        f"Explicit clusters:  {len(np.unique(labels_explicit[labels_explicit >= 0]))}\n"
        f"Combined clusters:  {len(np.unique(labels_combined[labels_combined >= 0]))}"
    )
    ax_stats.text(0.1, 0.95, stats_text, transform=ax_stats.transAxes,
                 fontsize=11, color=text, fontfamily='monospace',
                 verticalalignment='top')
    ax_stats.set_title('Agreement statistics', color=text, fontsize=11)

    plt.tight_layout()

    stats = {
        'ari_ae_explicit': ari,
        'nmi_ae_explicit': nmi,
        'concordance_pct': pct,
        'ari_ae_combined': ari_ae_comb,
        'ari_explicit_combined': ari_exp_comb,
        'contingency': contingency,
    }
    return fig, stats


def plot_spectral_curves(
    spectral_features: np.ndarray,
    n_samples: int = 10,
    n_eigenvalues: int = 20,
    figsize: Tuple[int, int] = (12, 4)
) -> plt.Figure:
    """
    Plot eigenvalue curves and first eigenvalue distribution.

    Parameters
    ----------
    spectral_features : np.ndarray
        Spectral features array (n_cells, n_eigenvalues)
    n_samples : int
        Number of sample cells to plot
    n_eigenvalues : int
        Number of eigenvalues to show in curves
    figsize : tuple
        Figure size

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object
    """
    fig, axes = get_subplots(1, 2, figsize=figsize)

    # Sample cells
    sample_indices = np.linspace(0, len(spectral_features)-1, n_samples, dtype=int)

    # Eigenvalue curves
    for idx in sample_indices:
        axes[0].plot(spectral_features[idx, :n_eigenvalues], alpha=0.7, linewidth=1.5)

    axes[0].set_xlabel('Eigenvalue Index', fontsize=12)
    axes[0].set_ylabel('Eigenvalue', fontsize=12)
    axes[0].set_title(f'Spectral Curves (first {n_eigenvalues} eigenvalues, {n_samples} cells)',
                     fontsize=13, fontweight='bold')

    # First eigenvalue distribution
    axes[1].hist(spectral_features[:, 0], bins=30, edgecolor=plot_style.Colors.grid,
                alpha=0.8, color=plot_style.Colors.blue)
    axes[1].set_xlabel('First Eigenvalue (lambda1)', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('First Eigenvalue Distribution', fontsize=13, fontweight='bold')

    finalize_plot(fig)
    return fig


def plot_curvature_features(
    curvature_features: np.ndarray,
    figsize: Tuple[int, int] = (12, 4)
) -> plt.Figure:
    """
    Plot curvature feature distributions.

    Parameters
    ----------
    curvature_features : np.ndarray
        Curvature features array (n_cells, n_features)
    figsize : tuple
        Figure size

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object
    """
    fig, axes = get_subplots(1, 2, figsize=figsize)

    # Mean curvature distribution
    axes[0].hist(curvature_features[:, 0], bins=30, edgecolor=plot_style.Colors.grid,
                alpha=0.8, color=plot_style.Colors.green)
    axes[0].set_xlabel('Mean Curvature', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('Mean Curvature Distribution', fontsize=13, fontweight='bold')

    # High curvature fraction distribution
    axes[1].hist(curvature_features[:, -1], bins=30, edgecolor=plot_style.Colors.grid,
                alpha=0.8, color=plot_style.Colors.orange)
    axes[1].set_xlabel('Fraction of High Curvature Vertices', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Surface Complexity (High Curvature)', fontsize=13, fontweight='bold')

    finalize_plot(fig)
    return fig


def plot_zernike_moments(
    zernike_features: np.ndarray,
    n_moments: int = 20,
    figsize: Tuple[int, int] = (10, 4)
) -> plt.Figure:
    """
    Plot Zernike moments distribution.

    Parameters
    ----------
    zernike_features : np.ndarray
        Zernike features array (n_cells, n_moments)
    n_moments : int
        Number of moments to show
    figsize : tuple
        Figure size

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)

    n_moments_show = min(n_moments, zernike_features.shape[1])
    ax.boxplot([zernike_features[:, i] for i in range(n_moments_show)])
    ax.set_xlabel('Zernike Moment Index')
    ax.set_ylabel('Moment Value')
    ax.set_title(f'Zernike Moments Distribution (first {n_moments_show} moments)')
    ax.grid(True, alpha=0.3, axis='y')

    finalize_plot(fig)
    return fig


def plot_fractal_dimension(
    fractal_features: np.ndarray,
    figsize: Tuple[int, int] = (8, 4)
) -> plt.Figure:
    """
    Plot fractal dimension distribution.

    Parameters
    ----------
    fractal_features : np.ndarray
        Fractal features array (n_cells, 1)
    figsize : tuple
        Figure size

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)

    ax.hist(fractal_features.flatten(), bins=30, edgecolor=plot_style.Colors.grid, alpha=0.7)
    ax.set_xlabel('Fractal Dimension')
    ax.set_ylabel('Frequency')
    ax.set_title('Fractal Dimension Distribution')
    ax.grid(True, alpha=0.3)
    ax.axvline(x=2.0, color=plot_style.Colors.orange, linestyle='--', label='2D surface')
    ax.axvline(x=3.0, color=plot_style.Colors.blue, linestyle='--', label='3D volume')
    ax.legend()

    finalize_plot(fig)
    return fig


def plot_spharm_analysis(
    spharm_features: np.ndarray,
    degree: int,
    n_coeffs_show: int = 10,
    figsize: Tuple[int, int] = (12, 4)
) -> plt.Figure:
    """
    Plot SPHARM power spectrum and coefficient distributions.

    Parameters
    ----------
    spharm_features : np.ndarray
        SPHARM features array (n_cells, n_coefficients)
    degree : int
        Maximum degree of spherical harmonics
    n_coeffs_show : int
        Number of coefficients to show in boxplot
    figsize : tuple
        Figure size

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object
    """
    fig, axes = get_subplots(1, 2, figsize=figsize)

    # Compute power per degree (L)
    power_by_degree = []
    idx = 0
    for l in range(degree + 1):
        n_m = 2 * l + 1
        power = np.sum(spharm_features[:, idx:idx+n_m]**2, axis=1).mean()
        power_by_degree.append(power)
        idx += n_m

    # Power spectrum
    axes[0].plot(range(degree + 1), power_by_degree, marker='o')
    axes[0].set_xlabel('Spherical Harmonic Degree (L)')
    axes[0].set_ylabel('Mean Power')
    axes[0].set_title('SPHARM Power Spectrum')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_yscale('log')

    # Coefficient distribution
    n_coeffs = min(n_coeffs_show, spharm_features.shape[1])
    axes[1].boxplot([spharm_features[:, i] for i in range(n_coeffs)])
    axes[1].set_xlabel('Coefficient Index')
    axes[1].set_ylabel('Coefficient Value')
    axes[1].set_title(f'SPHARM Coefficient Distribution (first {n_coeffs})')
    axes[1].grid(True, alpha=0.3, axis='y')

    finalize_plot(fig)
    return fig


def plot_orientation_analysis(
    orientation_features: np.ndarray,
    polarity_dict: Dict,
    metadata: Optional[pd.DataFrame] = None,
    figsize: Tuple[int, int] = (16, 10)
) -> plt.Figure:
    """
    Comprehensive orientation and polarity visualization (3x3 grid).

    Parameters
    ----------
    orientation_features : np.ndarray
        Orientation features (n_cells, 9)
    polarity_dict : dict
        Polarity analysis results
    metadata : pd.DataFrame, optional
        Cell metadata with position_x, position_y columns
    figsize : tuple
        Figure size

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object
    """
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # Row 1: Shape descriptors
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(orientation_features[:, 0], bins=30, edgecolor=plot_style.Colors.grid, alpha=0.7)
    ax1.set_xlabel('Elongation')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Elongation Distribution')
    ax1.axvline(x=orientation_features[:, 0].mean(), color=plot_style.Colors.orange, linestyle='--', label='Mean')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.hist(orientation_features[:, 2], bins=30, edgecolor=plot_style.Colors.grid, alpha=0.7)
    ax2.set_xlabel('Sphericity')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Sphericity Distribution')
    ax2.axvline(x=orientation_features[:, 2].mean(), color=plot_style.Colors.orange, linestyle='--', label='Mean')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.scatter(orientation_features[:, 0], orientation_features[:, 2], alpha=0.5, s=20)
    ax3.set_xlabel('Elongation')
    ax3.set_ylabel('Sphericity')
    ax3.set_title('Elongation vs Sphericity')
    ax3.grid(True, alpha=0.3)

    # Row 2: Orientation analysis
    ax4 = fig.add_subplot(gs[1, 0], projection='polar')
    azimuths = orientation_features[:, 3]
    azimuth_hist, azimuth_bins = np.histogram(azimuths, bins=36)
    azimuth_centers = (azimuth_bins[:-1] + azimuth_bins[1:]) / 2
    ax4.bar(azimuth_centers, azimuth_hist, width=2*np.pi/36, alpha=0.7, edgecolor=plot_style.Colors.grid)
    ax4.set_theta_zero_location('E')
    ax4.set_theta_direction(1)
    ax4.set_title(f'Orientation Rose Diagram\nMean: {np.degrees(polarity_dict["mean_azimuth"]):.1f}deg', y=1.08)

    ax5 = fig.add_subplot(gs[1, 1])
    ax5.hist(orientation_features[:, 6], bins=30, edgecolor=plot_style.Colors.grid, alpha=0.7)
    ax5.set_xlabel('XY Alignment')
    ax5.set_ylabel('Frequency')
    ax5.set_title('Alignment with XY Plane')
    ax5.set_xlim(0, 1)
    ax5.grid(True, alpha=0.3)

    ax6 = fig.add_subplot(gs[1, 2])
    ax6.text(0.1, 0.9, 'Tissue Polarity Summary:', fontsize=12, weight='bold', transform=ax6.transAxes)
    ax6.text(0.1, 0.75, f'Mean Azimuth: {np.degrees(polarity_dict["mean_azimuth"]):.1f}deg',
             fontsize=10, transform=ax6.transAxes)
    ax6.text(0.1, 0.65, f'Polarity Strength: {polarity_dict["polarity_strength"]:.3f}',
             fontsize=10, transform=ax6.transAxes)
    ax6.text(0.1, 0.55, f'  (0=random, 1=aligned)', fontsize=8, style='italic', transform=ax6.transAxes)
    ax6.text(0.1, 0.45, f'Mean Local Alignment: {polarity_dict["local_alignment"].mean():.3f}',
             fontsize=10, transform=ax6.transAxes)
    ax6.text(0.1, 0.3, f'Mean Elongation: {orientation_features[:, 0].mean():.3f}',
             fontsize=10, transform=ax6.transAxes)
    ax6.text(0.1, 0.2, f'Mean Sphericity: {orientation_features[:, 2].mean():.3f}',
             fontsize=10, transform=ax6.transAxes)
    ax6.axis('off')

    # Row 3: Polarity features
    ax7 = fig.add_subplot(gs[2, 0])
    ax7.hist(polarity_dict['local_alignment'], bins=30, edgecolor=plot_style.Colors.grid, alpha=0.7)
    ax7.set_xlabel('Local Alignment')
    ax7.set_ylabel('Frequency')
    ax7.set_title('Local Alignment with Neighbors')
    ax7.set_xlim(-1, 1)
    ax7.axvline(x=0, color=plot_style.Colors.grid, linestyle='--', alpha=0.5)
    ax7.grid(True, alpha=0.3)

    ax8 = fig.add_subplot(gs[2, 1])
    ax8.hist(polarity_dict['alignment_with_mean'], bins=30, edgecolor=plot_style.Colors.grid, alpha=0.7)
    ax8.set_xlabel('Alignment with Tissue Mean')
    ax8.set_ylabel('Frequency')
    ax8.set_title('Alignment with Global Orientation')
    ax8.set_xlim(-1, 1)
    ax8.axvline(x=0, color=plot_style.Colors.grid, linestyle='--', alpha=0.5)
    ax8.grid(True, alpha=0.3)

    # Spatial map if metadata available
    if metadata is not None and 'position_x' in metadata.columns:
        ax9 = fig.add_subplot(gs[2, 2])

        # Check if metadata length matches features
        n_features = len(orientation_features)
        positions = metadata[['position_x', 'position_y']].values

        if len(positions) != n_features:
            # Truncate or pad to match
            if len(positions) > n_features:
                positions = positions[:n_features]
                print(f"  Warning: Using first {n_features} positions from metadata (had {len(metadata)})")
            else:
                # Metadata too short - skip spatial plot
                ax9.text(0.5, 0.5, f'Metadata mismatch:\n{len(positions)} positions,\n{n_features} cells analyzed',
                        ha='center', va='center', transform=ax9.transAxes)
                ax9.axis('off')
                return fig

        scatter = ax9.scatter(positions[:, 0], positions[:, 1],
                             c=polarity_dict['local_alignment'],
                             cmap='RdBu', vmin=-1, vmax=1, s=20, alpha=0.7)
        ax9.set_xlabel('X Position')
        ax9.set_ylabel('Y Position')
        ax9.set_title('Local Alignment (Spatial Map)')
        ax9.set_aspect('equal')
        fig.colorbar(scatter, ax=ax9, label='Local Alignment')
    else:
        ax9 = fig.add_subplot(gs[2, 2])
        ax9.text(0.5, 0.5, 'No spatial coordinates\navailable',
                ha='center', va='center', transform=ax9.transAxes)
        ax9.axis('off')

    fig.tight_layout()
    return fig


def plot_autoencoder_reconstruction(
    autoencoder_model,
    voxel_grids: np.ndarray,
    device,
    voxel_grid_size: int,
    n_samples: int = 4,
    sample_indices: Optional[np.ndarray] = None,
    figsize: Optional[Tuple[int, int]] = None
) -> plt.Figure:
    """
    Visualize autoencoder reconstruction quality.

    Parameters
    ----------
    autoencoder_model : torch.nn.Module
        Trained autoencoder model
    voxel_grids : np.ndarray
        Voxelized meshes
    device : torch.device
        Computation device
    voxel_grid_size : int
        Grid size
    n_samples : int
        Number of samples to show (ignored if sample_indices provided)
    sample_indices : np.ndarray, optional
        Explicit cell indices to display. If None, evenly spaced indices are used.
    figsize : tuple, optional
        Figure size

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object
    """
    import torch

    if sample_indices is not None:
        n_samples = len(sample_indices)
    else:
        n_samples = min(n_samples, len(voxel_grids))
        sample_indices = np.linspace(0, len(voxel_grids)-1, n_samples, dtype=int)

    if figsize is None:
        figsize = (3*n_samples, 8)

    fig, axes = get_subplots(3, n_samples, figsize=figsize)

    autoencoder_model.eval()
    with torch.no_grad():
        for col, idx in enumerate(sample_indices):
            voxel = torch.FloatTensor(voxel_grids[idx:idx+1]).unsqueeze(1).to(device)
            reconstructed, _ = autoencoder_model(voxel)

            original = voxel_grids[idx]
            recon = reconstructed.cpu().numpy()[0, 0]
            error = np.abs(original - recon)

            mid_slice = voxel_grid_size // 2

            axes[0, col].imshow(original[mid_slice], cmap='gray')
            axes[0, col].set_title(f'Original (Cell {idx})')
            axes[0, col].axis('off')

            axes[1, col].imshow(recon[mid_slice], cmap='gray')
            axes[1, col].set_title('Reconstructed')
            axes[1, col].axis('off')

            axes[2, col].imshow(error[mid_slice], cmap='hot')
            axes[2, col].set_title(f'Error (MAE: {error.mean():.3f})')
            axes[2, col].axis('off')

    finalize_plot(fig)
    return fig


def plot_pca_analysis(
    pca_model,
    pca_features: np.ndarray,
    figsize: Tuple[int, int] = (12, 4)
) -> plt.Figure:
    """
    Plot PCA variance explained.

    Parameters
    ----------
    pca_model : sklearn.decomposition.PCA
        Fitted PCA model
    pca_features : np.ndarray
        PCA-transformed features
    figsize : tuple
        Figure size

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object
    """
    fig, axes = get_subplots(1, 2, figsize=figsize)

    variance_explained = pca_model.explained_variance_ratio_

    # Scree plot
    axes[0].bar(range(1, len(variance_explained)+1), variance_explained, alpha=0.7)
    axes[0].set_xlabel('Principal Component')
    axes[0].set_ylabel('Variance Explained')
    axes[0].set_title('PCA Scree Plot')
    axes[0].grid(True, alpha=0.3)

    # Cumulative variance
    cumulative_variance = np.cumsum(variance_explained)
    axes[1].plot(range(1, len(cumulative_variance)+1), cumulative_variance, marker='o')
    axes[1].axhline(y=0.9, color=plot_style.Colors.orange, linestyle='--', label='90% threshold')
    axes[1].set_xlabel('Principal Component')
    axes[1].set_ylabel('Cumulative Variance Explained')
    axes[1].set_title('Cumulative Variance Explained')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    finalize_plot(fig)
    return fig


def plot_umap_grid(
    umap_features: np.ndarray,
    cluster_labels: np.ndarray,
    pca_features: np.ndarray,
    spectral_features: np.ndarray,
    results_df: pd.DataFrame,
    output_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (12, 12)
) -> plt.Figure:
    """
    Create comprehensive UMAP 2x2 visualization grid.

    Parameters
    ----------
    umap_features : np.ndarray
        UMAP coordinates (n_cells, 2)
    cluster_labels : np.ndarray
        Cluster assignments
    pca_features : np.ndarray
        PCA features
    spectral_features : np.ndarray
        Spectral features
    results_df : pd.DataFrame
        Results dataframe with metadata
    output_path : Path, optional
        Path to save figure
    figsize : tuple
        Figure size

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object
    """
    fig, axes = get_subplots(2, 2, figsize=figsize)

    # Top-left: Colored by cluster
    scatter1 = axes[0, 0].scatter(
        umap_features[:, 0], umap_features[:, 1],
        c=cluster_labels, cmap='tab10', s=50, alpha=0.7
    )
    axes[0, 0].set_xlabel('UMAP 1')
    axes[0, 0].set_ylabel('UMAP 2')
    axes[0, 0].set_title('UMAP Colored by Cluster')
    plt.colorbar(scatter1, ax=axes[0, 0], label='Cluster')

    # Top-right: Colored by experimental group (if available)
    if 'group' in results_df.columns:
        group_categories = results_df['group'].astype('category')
        scatter2 = axes[0, 1].scatter(
            umap_features[:, 0], umap_features[:, 1],
            c=group_categories.cat.codes, cmap='Set1', s=50, alpha=0.7
        )
        axes[0, 1].set_xlabel('UMAP 1')
        axes[0, 1].set_ylabel('UMAP 2')
        axes[0, 1].set_title('UMAP Colored by Experimental Group')
        plt.colorbar(scatter2, ax=axes[0, 1], label='Group')
    else:
        axes[0, 1].text(0.5, 0.5, 'No experimental groups', ha='center', va='center')
        axes[0, 1].set_title('UMAP (No Metadata)')

    # Bottom-left: Colored by PC1
    scatter3 = axes[1, 0].scatter(
        umap_features[:, 0], umap_features[:, 1],
        c=pca_features[:, 0], cmap='viridis', s=50, alpha=0.7
    )
    axes[1, 0].set_xlabel('UMAP 1')
    axes[1, 0].set_ylabel('UMAP 2')
    axes[1, 0].set_title('UMAP Colored by PC1')
    plt.colorbar(scatter3, ax=axes[1, 0], label='PC1')

    # Bottom-right: Colored by first eigenvalue
    scatter4 = axes[1, 1].scatter(
        umap_features[:, 0], umap_features[:, 1],
        c=spectral_features[:, 0], cmap='plasma', s=50, alpha=0.7
    )
    axes[1, 1].set_xlabel('UMAP 1')
    axes[1, 1].set_ylabel('UMAP 2')
    axes[1, 1].set_title('UMAP Colored by Lambda1')
    plt.colorbar(scatter4, ax=axes[1, 1], label='Lambda1')

    finalize_plot(fig)

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')

    return fig


def plot_pca_biplot(
    pca_features: np.ndarray,
    cluster_labels: np.ndarray,
    variance_explained: np.ndarray,
    output_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (8, 6)
) -> plt.Figure:
    """
    Create PCA biplot colored by clusters.

    Parameters
    ----------
    pca_features : np.ndarray
        PCA features
    cluster_labels : np.ndarray
        Cluster assignments
    variance_explained : np.ndarray
        Explained variance ratios
    output_path : Path, optional
        Path to save figure
    figsize : tuple
        Figure size

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    scatter = ax.scatter(
        pca_features[:, 0], pca_features[:, 1],
        c=cluster_labels, cmap='tab10', s=50, alpha=0.7
    )
    ax.set_xlabel(f'PC1 ({variance_explained[0]:.1%} variance)')
    ax.set_ylabel(f'PC2 ({variance_explained[1]:.1%} variance)')
    ax.set_title('PCA Biplot Colored by Cluster')
    plt.colorbar(scatter, ax=ax, label='Cluster')
    ax.grid(True, alpha=0.3)
    finalize_plot(fig)

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')

    return fig


def plot_cluster_composition(
    results_df: pd.DataFrame,
    output_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (10, 6)
) -> Optional[plt.Figure]:
    """
    Plot cluster composition by experimental group.

    Parameters
    ----------
    results_df : pd.DataFrame
        Results dataframe with cluster and group columns
    output_path : Path, optional
        Path to save figure
    figsize : tuple
        Figure size

    Returns
    -------
    fig : matplotlib.figure.Figure or None
        Figure object if groups available, None otherwise
    """
    if 'group' not in results_df.columns:
        return None

    composition = pd.crosstab(results_df['cluster'], results_df['group'], normalize='index')

    fig, ax = plt.subplots(figsize=figsize)
    composition.plot(kind='bar', stacked=True, ax=ax, colormap='Set2')
    ax.set_xlabel('Cluster')
    ax.set_ylabel('Proportion')
    ax.set_title('Cluster Composition by Experimental Group')
    ax.legend(title='Group', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.xticks(rotation=0)
    finalize_plot(fig)

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')

    return fig


def plot_spatial_features(
    spatial_features: pd.DataFrame,
    figsize: Tuple[int, int] = (15, 4)
) -> plt.Figure:
    """
    Visualize spatial features distributions.

    Parameters
    ----------
    spatial_features : pd.DataFrame
        Spatial features dataframe
    figsize : tuple
        Figure size

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object
    """
    fig, axes = get_subplots(1, 3, figsize=figsize)

    # Local density
    axes[0].hist(spatial_features['local_density'], bins=30, edgecolor=plot_style.Colors.grid, alpha=0.7)
    axes[0].set_xlabel('Local Density')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Spatial Distribution')
    axes[0].grid(True, alpha=0.3)

    # Neighborhood similarity
    axes[1].hist(spatial_features['neighborhood_similarity'], bins=30, edgecolor=plot_style.Colors.grid, alpha=0.7)
    axes[1].set_xlabel('Neighborhood Similarity')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Morphology Similarity (Neighbors)')
    axes[1].grid(True, alpha=0.3)

    # Cluster homogeneity
    axes[2].hist(spatial_features['cluster_homogeneity'], bins=30, edgecolor=plot_style.Colors.grid, alpha=0.7)
    axes[2].set_xlabel('Cluster Homogeneity')
    axes[2].set_ylabel('Frequency')
    axes[2].set_title('Spatial Cluster Mixing')
    axes[2].grid(True, alpha=0.3)

    finalize_plot(fig)
    return fig


def plot_cluster_discovery(
    discovery_result: Dict,
    umap_features: Optional[np.ndarray] = None,
    figsize: Tuple[int, int] = (20, 5),
) -> plt.Figure:
    """Visualize cluster discovery: silhouette, stability, and recommended k.

    Parameters
    ----------
    discovery_result : dict
        Output of ``discover_optimal_clusters``.
    umap_features : ndarray or None
        If provided, shows UMAP colored by recommended clustering.
    figsize : tuple
        Figure size.

    Returns
    -------
    plt.Figure
    """
    k_vals = discovery_result['k_values']
    sil = discovery_result['silhouette_scores']
    stab = discovery_result['stability_scores']
    combined = discovery_result['combined_scores']
    rec_k = discovery_result['recommended_k']

    n_panels = 3 if umap_features is not None and rec_k in discovery_result['all_labels'] else 2
    fig, axes = plt.subplots(1, n_panels, figsize=figsize)
    fig.patch.set_facecolor(plot_style.Colors.background)

    # Panel 1: Silhouette + stability vs k
    ax = axes[0]
    ax.set_facecolor(plot_style.Colors.background)

    sil_vals = [sil[k] for k in k_vals]
    stab_vals = [stab[k] for k in k_vals]
    comb_vals = [combined[k] for k in k_vals]

    ax.plot(k_vals, sil_vals, 'o-', color='#58a6ff', label='Silhouette', linewidth=1.5, markersize=5)
    ax.plot(k_vals, stab_vals, 's-', color='#3fb950', label='Stability (ARI)', linewidth=1.5, markersize=5)
    ax.axvline(rec_k, color='#ff7b72', linestyle='--', linewidth=1.5, alpha=0.8,
              label=f'Recommended k={rec_k}')
    ax.set_xlabel('Number of clusters', color='#888888', fontsize=9)
    ax.set_ylabel('Score', color='#888888', fontsize=9)
    ax.set_title('Silhouette & Stability', color=plot_style.Colors.text, fontsize=11)
    ax.legend(fontsize=8, facecolor=plot_style.Colors.background,
             edgecolor=plot_style.Colors.grid, labelcolor=plot_style.Colors.text)
    ax.tick_params(colors='#888888', labelsize=8)
    ax.set_xticks(k_vals)
    ax.grid(True, alpha=0.15)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Panel 2: Combined score
    ax2 = axes[1]
    ax2.set_facecolor(plot_style.Colors.background)

    colors_bar = ['#ff7b72' if k == rec_k else '#58a6ff' for k in k_vals]
    ax2.bar(k_vals, comb_vals, color=colors_bar, alpha=0.8)
    ax2.set_xlabel('Number of clusters', color='#888888', fontsize=9)
    ax2.set_ylabel('Combined score', color='#888888', fontsize=9)
    ax2.set_title(f'Combined (best: k={rec_k})', color=plot_style.Colors.text, fontsize=11)
    ax2.tick_params(colors='#888888', labelsize=8)
    ax2.set_xticks(k_vals)
    ax2.grid(False)
    for spine in ax2.spines.values():
        spine.set_visible(False)

    # Panel 3: UMAP with recommended clustering
    if n_panels == 3:
        ax3 = axes[2]
        ax3.set_facecolor(plot_style.Colors.background)
        labels = discovery_result['all_labels'][rec_k]
        for cid in sorted(set(labels)):
            mask = labels == cid
            color = plot_style.CATEGORICAL_COLORS[cid % len(plot_style.CATEGORICAL_COLORS)]
            ax3.scatter(umap_features[mask, 0], umap_features[mask, 1],
                       c=color, s=10, alpha=0.6, label=f'C{cid}')
        ax3.set_xlabel('UMAP1', color='#888888', fontsize=8)
        ax3.set_ylabel('UMAP2', color='#888888', fontsize=8)
        ax3.set_title(f'Recommended: k={rec_k}', color=plot_style.Colors.text, fontsize=11)
        ax3.legend(fontsize=6, facecolor=plot_style.Colors.background,
                  edgecolor=plot_style.Colors.grid, labelcolor=plot_style.Colors.text,
                  ncol=max(1, (rec_k + 3) // 4), loc='upper right')
        ax3.tick_params(colors='#888888', labelsize=7)
        ax3.grid(False)
        for spine in ax3.spines.values():
            spine.set_visible(False)

    plt.tight_layout()
    return fig


def plot_neighborhood_enrichment(
    enrichment_dict: Dict,
    figsize: Tuple[int, int] = (14, 6),
) -> plt.Figure:
    """Heatmap of neighborhood enrichment z-scores and observed counts.

    Parameters
    ----------
    enrichment_dict : dict
        Output of ``neighborhood_enrichment_test``.
    figsize : tuple
        Figure size.

    Returns
    -------
    plt.Figure
    """
    z = enrichment_dict['z_scores']
    obs = enrichment_dict['observed']
    ids = enrichment_dict['cluster_ids']
    labels = [f'C{c}' for c in ids]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    fig.patch.set_facecolor(plot_style.Colors.background)

    text = plot_style.Colors.text

    # Z-score heatmap (diverging) -- pcolormesh avoids white line artifacts
    ax1.set_facecolor(plot_style.Colors.background)
    vmax = max(abs(z.min()), abs(z.max()), 3)
    n = len(labels)
    im1 = ax1.pcolormesh(np.arange(n + 1), np.arange(n + 1), z,
                         cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                         edgecolors='none', linewidth=0, antialiased=False)
    ax1.set_xticks(np.arange(n) + 0.5)
    ax1.set_yticks(np.arange(n) + 0.5)
    ax1.set_xticklabels(labels, fontsize=8, color=text)
    ax1.set_yticklabels(labels, fontsize=8, color=text)
    ax1.set_xlim(0, n)
    ax1.set_ylim(0, n)
    ax1.invert_yaxis()
    ax1.set_title('Enrichment z-score', color=text, fontsize=11)
    ax1.grid(False)
    ax1.tick_params(length=0)
    for spine in ax1.spines.values():
        spine.set_visible(False)
    for i in range(n):
        for j in range(n):
            val = z[i, j]
            ax1.text(j + 0.5, i + 0.5, f'{val:.1f}', ha='center', va='center',
                    fontsize=8, color='black', fontweight='bold')
    cb1 = fig.colorbar(im1, ax=ax1, shrink=0.8)
    cb1.ax.tick_params(colors='#888888', labelsize=7)

    # Observed counts
    ax2.set_facecolor(plot_style.Colors.background)
    im2 = ax2.pcolormesh(np.arange(n + 1), np.arange(n + 1), obs,
                         cmap='YlOrRd', edgecolors='none', linewidth=0,
                         antialiased=False)
    ax2.set_xticks(np.arange(n) + 0.5)
    ax2.set_yticks(np.arange(n) + 0.5)
    ax2.set_xticklabels(labels, fontsize=8, color=text)
    ax2.set_yticklabels(labels, fontsize=8, color=text)
    ax2.set_xlim(0, n)
    ax2.set_ylim(0, n)
    ax2.invert_yaxis()
    ax2.set_title('Observed neighbor pairs', color=text, fontsize=11)
    ax2.grid(False)
    ax2.tick_params(length=0)
    for spine in ax2.spines.values():
        spine.set_visible(False)
    for i in range(n):
        for j in range(n):
            val = int(obs[i, j])
            if val > 0:
                ax2.text(j + 0.5, i + 0.5, str(val), ha='center', va='center',
                        fontsize=8, color='black', fontweight='bold')
    cb2 = fig.colorbar(im2, ax=ax2, shrink=0.8)
    cb2.ax.tick_params(colors='#888888', labelsize=7)

    plt.tight_layout()
    return fig


def plot_spatial_gradients(
    gradient_dict: Dict,
    max_features: int = 4,
    figsize: Tuple[int, int] = (18, 8),
) -> plt.Figure:
    """Quiver plots and magnitude heatmaps for spatial gradients.

    Parameters
    ----------
    gradient_dict : dict
        Output of ``compute_spatial_gradients``.
    max_features : int
        Maximum number of features to display.
    figsize : tuple
        Figure size.

    Returns
    -------
    plt.Figure
    """
    positions = gradient_dict['positions']
    gradients = gradient_dict['gradient_vectors']
    magnitudes = gradient_dict['gradient_magnitude']
    names = gradient_dict['feature_names'][:max_features]
    n_feat = len(names)

    fig, axes = plt.subplots(2, n_feat, figsize=figsize)
    fig.patch.set_facecolor(plot_style.Colors.background)
    if n_feat == 1:
        axes = axes.reshape(2, 1)

    xy = positions[:, :2]
    text = plot_style.Colors.text

    for fi, name in enumerate(names):
        mag = magnitudes[:, fi]

        # Top row: quiver plot -- only top 25% by magnitude
        ax = axes[0, fi]
        ax.set_facecolor('#0d1117')

        # Show all cells as dim background
        ax.scatter(xy[:, 0], xy[:, 1], c='#1a2332', s=6, alpha=0.4,
                  edgecolors='#2d3748', linewidths=0.3)

        # Only draw arrows for cells with high gradient magnitude
        mag_thresh = np.percentile(mag, 75)
        strong = mag >= mag_thresh
        strong_idx = np.where(strong)[0]

        # Subsample if still too many
        if len(strong_idx) > 200:
            step = max(1, len(strong_idx) // 200)
            strong_idx = strong_idx[::step]

        gx = gradients[strong_idx, fi, 0]
        gy = gradients[strong_idx, fi, 1]
        mag_sub = mag[strong_idx]

        # Color by magnitude: dark red (weak) -> bright yellow/white (strongest)
        q = ax.quiver(xy[strong_idx, 0], xy[strong_idx, 1], gx, gy, mag_sub,
                     cmap='inferno', scale_units='xy', angles='xy',
                     alpha=0.9, width=0.004, headwidth=4,
                     clim=[mag_sub.min(), mag_sub.max()])
        cb_q = fig.colorbar(q, ax=ax, shrink=0.5, pad=0.02)
        cb_q.ax.tick_params(colors='#888888', labelsize=6)
        n_shown = len(strong_idx)
        ax.set_title(f'{name} gradient (top {n_shown})', color=text, fontsize=10)
        ax.set_xlabel('X', color='#888888', fontsize=8)
        ax.set_ylabel('Y', color='#888888', fontsize=8)
        ax.tick_params(colors='#888888', labelsize=7)
        ax.set_aspect('equal')
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)

        # Bottom row: magnitude heatmap
        ax2 = axes[1, fi]
        ax2.set_facecolor('#0d1117')
        # Use hot colormap on black -- high contrast for magnitude
        sc = ax2.scatter(xy[:, 0], xy[:, 1], c=mag, cmap='hot',
                        s=20, alpha=0.9, edgecolors='none')
        # Mark top 10% as boundary candidates
        thresh = np.percentile(mag, 90)
        boundary = mag > thresh
        if boundary.sum() > 0:
            ax2.scatter(xy[boundary, 0], xy[boundary, 1],
                       facecolors='none', edgecolors='#3fb950', s=50,
                       linewidths=1.5, alpha=0.9)
        ax2.set_title(f'|grad| (green=top 10%)', color=text, fontsize=10)
        ax2.set_xlabel('X', color='#888888', fontsize=8)
        ax2.set_ylabel('Y', color='#888888', fontsize=8)
        ax2.tick_params(colors='#888888', labelsize=7)
        ax2.set_aspect('equal')
        ax2.grid(False)
        for spine in ax2.spines.values():
            spine.set_visible(False)
        cb = fig.colorbar(sc, ax=ax2, shrink=0.7, pad=0.02)
        cb.ax.tick_params(colors='#888888', labelsize=7)

    plt.tight_layout()
    return fig


def _prepare_mesh(mask_3d, decimate_target=64_000, smooth_iters=1):
    """Extract, smooth, and optionally decimate a surface mesh from a 3D mask.

    Parameters
    ----------
    mask_3d : ndarray
        Binary 3D mask.
    decimate_target : int
        If voxel count exceeds this, downsample before marching cubes.
    smooth_iters : int
        Laplacian smoothing iterations (0 = no smoothing).

    Returns
    -------
    verts : ndarray (V, 3)
    faces : ndarray (F, 3)
    normals : ndarray (F, 3)  -- per-face unit normals
    """
    from skimage import measure as sk_measure
    from scipy.ndimage import gaussian_filter, zoom as ndi_zoom
    from scipy import sparse

    from scipy.ndimage import binary_fill_holes, binary_closing

    # Close contact-surface gaps (dilate then erode) + fill enclosed holes
    mask_3d = binary_closing(mask_3d, iterations=2).astype(mask_3d.dtype)
    mask_3d = binary_fill_holes(mask_3d).astype(mask_3d.dtype)

    # Decimate large masks
    if mask_3d.size > decimate_target:
        factor = (decimate_target / mask_3d.size) ** (1 / 3)
        if factor < 0.9:
            mask_3d = ndi_zoom(mask_3d.astype(np.float32), factor, order=1) > 0.5

    smoothed = gaussian_filter(mask_3d.astype(np.float32), sigma=1.0)
    verts, faces, _, _ = sk_measure.marching_cubes(smoothed, level=0.5)

    # Laplacian mesh smoothing
    if smooth_iters > 0 and len(verts) > 0:
        n_verts = len(verts)
        # Build adjacency from faces
        edges = set()
        for f in faces:
            for a, b in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])]:
                edges.add((min(a, b), max(a, b)))
        rows, cols = zip(*edges) if edges else ([], [])
        rows, cols = list(rows) + list(cols), list(cols) + list(rows)
        data = np.ones(len(rows), dtype=np.float32)
        adj = sparse.csr_matrix((data, (rows, cols)), shape=(n_verts, n_verts))
        degree = np.array(adj.sum(axis=1)).ravel()
        degree[degree == 0] = 1
        for _ in range(smooth_iters):
            verts = adj.dot(verts) / degree[:, None]

    # Per-face normals for shading
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms[norms == 0] = 1
    normals = normals / norms

    return verts, faces, normals


def _shade_faces(normals, base_rgb, light_dir=(0.3, 0.5, 0.8),
                 ambient=0.45, diffuse=0.50, specular=0.25, shininess=24):
    """Compute per-face RGBA colors with Lambertian + specular shading.

    Parameters
    ----------
    normals : ndarray (F, 3)
        Per-face unit normals.
    base_rgb : tuple
        (R, G, B) base color in [0, 1].
    light_dir : tuple
        Light direction (will be normalized).
    ambient, diffuse, specular : float
        Phong shading coefficients.
    shininess : float
        Specular exponent.

    Returns
    -------
    colors : ndarray (F, 4)
        Per-face RGBA.
    """
    L = np.array(light_dir, dtype=np.float64)
    L = L / np.linalg.norm(L)
    base = np.array(base_rgb, dtype=np.float64)

    # Lambertian diffuse
    NdotL = np.clip(normals @ L, 0, 1)

    # Specular (Blinn-Phong with view along Z)
    V = np.array([0, 0, 1], dtype=np.float64)
    H = L + V
    H = H / np.linalg.norm(H)
    NdotH = np.clip(normals @ H, 0, 1)
    spec = NdotH ** shininess

    # Combine
    intensity = ambient + diffuse * NdotL
    rgb = np.outer(intensity, base) + specular * spec[:, None]
    rgb = np.clip(rgb, 0, 1)

    colors = np.column_stack([rgb, np.full(len(rgb), 0.95)])
    return colors.astype(np.float32)


def _render_3d_thumbnail(
    mask_3d: np.ndarray,
    color: str,
    thumb_size: int = 200,
    elev: float = 20,
    azim: float = -45,
    smooth_iters: int = None,
    ambient: float = None,
    diffuse: float = None,
    specular: float = None,
    shininess: float = None,
) -> np.ndarray:
    """Render a 3D cell mask as a shaded surface thumbnail.

    Uses Laplacian mesh smoothing and Lambertian + specular shading.
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib.colors import to_rgb
    import io as _io

    _mesh_kw = {} if smooth_iters is None else {'smooth_iters': smooth_iters}
    try:
        verts, faces, normals = _prepare_mesh(mask_3d, **_mesh_kw)
    except (ValueError, RuntimeError):
        return np.ones((thumb_size, thumb_size, 4), dtype=np.float32)

    center = verts.mean(axis=0)
    verts = verts - center

    rgb = to_rgb(color)
    _shade_kw = {k: v for k, v in [
        ('ambient', ambient), ('diffuse', diffuse),
        ('specular', specular), ('shininess', shininess)] if v is not None}
    face_colors = _shade_faces(normals, rgb, **_shade_kw)

    dpi = 150
    fig_size = thumb_size / dpi
    fig_3d = plt.figure(figsize=(fig_size, fig_size), dpi=dpi)
    ax_3d = fig_3d.add_subplot(111, projection='3d')

    mesh = Poly3DCollection(verts[faces], facecolors=face_colors,
                            edgecolors='none', linewidths=0)
    ax_3d.add_collection3d(mesh)

    max_extent = np.abs(verts).max() * 0.75
    ax_3d.set_xlim(-max_extent, max_extent)
    ax_3d.set_ylim(-max_extent, max_extent)
    ax_3d.set_zlim(-max_extent, max_extent)
    ax_3d.view_init(elev=elev, azim=azim)
    ax_3d.set_box_aspect([1, 1, 1])
    ax_3d.set_axis_off()
    fig_3d.patch.set_alpha(0.0)
    ax_3d.set_facecolor((0, 0, 0, 0))
    fig_3d.subplots_adjust(left=0, right=1, top=1, bottom=0)

    buf = _io.BytesIO()
    fig_3d.savefig(buf, format='png', dpi=dpi, transparent=True,
                   bbox_inches='tight', pad_inches=0.0)
    plt.close(fig_3d)
    buf.seek(0)
    from PIL import Image
    img = Image.open(buf).convert('RGBA').resize(
        (thumb_size, thumb_size), Image.LANCZOS)
    return np.array(img, dtype=np.float32) / 255.0


def render_rotating_shape(
    mask_3d: np.ndarray,
    color: str,
    n_frames: int = 36,
    size: int = 300,
    elev: float = 20,
    smooth_iters: int = 1,
    ambient: float = 0.45,
    diffuse: float = 0.50,
    specular: float = 0.25,
    shininess: float = 24,
) -> list:
    """Render a rotating 3D shape with Lambertian shading.

    Mesh is Laplacian-smoothed. Rotation around the principal axis.
    Per-face shading is recomputed each frame as the light is fixed
    in camera space.
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib.colors import to_rgb
    from PIL import Image
    import io as _io

    try:
        verts, faces, _ = _prepare_mesh(mask_3d, smooth_iters=smooth_iters)
    except (ValueError, RuntimeError):
        blank = np.ones((size, size, 4), dtype=np.uint8) * 255
        return [blank] * n_frames

    # PCA alignment: longest axis -> Z
    center = verts.mean(axis=0)
    verts_c = verts - center
    cov = np.cov(verts_c, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)
    verts_aligned = verts_c @ eigvecs[:, order]

    rgb = to_rgb(color)
    max_ext = np.abs(verts_aligned).max() * 0.8
    tri_verts = verts_aligned[faces]

    # Precompute normals (fixed in object space)
    v0 = verts_aligned[faces[:, 0]]
    v1 = verts_aligned[faces[:, 1]]
    v2 = verts_aligned[faces[:, 2]]
    obj_normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(obj_normals, axis=1, keepdims=True)
    norms[norms == 0] = 1
    obj_normals = obj_normals / norms

    dpi = 72
    fig_size = size / dpi
    fig_3d = plt.figure(figsize=(fig_size, fig_size), dpi=dpi)
    ax_3d = fig_3d.add_subplot(111, projection='3d')
    ax_3d.set_xlim(-max_ext, max_ext)
    ax_3d.set_ylim(-max_ext, max_ext)
    ax_3d.set_zlim(-max_ext, max_ext)
    ax_3d.set_box_aspect([1, 1, 1])
    ax_3d.set_axis_off()
    fig_3d.patch.set_facecolor('white')
    ax_3d.set_facecolor('white')
    fig_3d.subplots_adjust(left=0, right=1, top=1, bottom=0)

    frames = []
    _prev_mesh = None
    for i in range(n_frames):
        azim = i * (360.0 / n_frames)

        # Rotate light with camera so shading changes with viewing angle
        azim_rad = np.radians(azim)
        elev_rad = np.radians(elev)
        light_dir = (
            np.cos(elev_rad) * np.sin(azim_rad) + 0.3,
            np.cos(elev_rad) * np.cos(azim_rad) + 0.3,
            np.sin(elev_rad) + 0.5,
        )
        face_colors = _shade_faces(obj_normals, rgb, light_dir=light_dir,
                                   ambient=ambient, diffuse=diffuse,
                                   specular=specular, shininess=shininess)

        if _prev_mesh is not None:
            _prev_mesh.remove()
        mesh = Poly3DCollection(tri_verts, facecolors=face_colors,
                                edgecolors='none', linewidths=0)
        ax_3d.add_collection3d(mesh)
        _prev_mesh = mesh
        ax_3d.view_init(elev=elev, azim=azim)

        buf = _io.BytesIO()
        fig_3d.savefig(buf, format='raw', dpi=dpi)
        buf.seek(0)
        w, h = fig_3d.canvas.get_width_height()
        raw = np.frombuffer(buf.getvalue(), dtype=np.uint8).reshape(h, w, 4)
        if raw.shape[0] != size or raw.shape[1] != size:
            img = Image.fromarray(raw).resize((size, size), Image.LANCZOS)
            raw = np.array(img, dtype=np.uint8)
        frames.append(raw)

    plt.close(fig_3d)
    return frames


def save_rotating_gallery(
    representatives: Dict,
    cluster_labels: np.ndarray,
    output_path: str,
    n_frames: int = 36,
    frame_size: int = 250,
    fps: int = 12,
    **shade_kwargs,
) -> str:
    """Save a grid of rotating 3D shapes as an animated GIF.

    Parameters
    ----------
    representatives : dict
        Output of ``find_cluster_representatives``.
    cluster_labels : ndarray
        Cluster assignments.
    output_path : str
        Path for the output GIF.
    n_frames : int
        Frames per rotation.
    frame_size : int
        Size of each shape in pixels.
    fps : int
        Frames per second.

    Returns
    -------
    str
        Path to the saved GIF.
    """
    from PIL import Image, ImageDraw, ImageFont

    cids = sorted(representatives.keys())
    n = len(cids)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols

    label_h = 24
    cell_w = frame_size
    cell_h = frame_size + label_h
    grid_w = cols * cell_w
    grid_h = rows * cell_h

    # Render all shapes (a progress bar while it takes, cleared when done)
    from tqdm import tqdm
    all_frames = {}
    for cid in tqdm(cids, desc='Rendering shapes', leave=False):
        rep = representatives[cid]
        mask_3d = rep.get('medoid_mask_3d')
        if mask_3d is None or mask_3d.sum() == 0:
            all_frames[cid] = None
            continue
        color = plot_style.CATEGORICAL_COLORS[cid % len(plot_style.CATEGORICAL_COLORS)]
        all_frames[cid] = render_rotating_shape(
            mask_3d, color, n_frames=n_frames, size=frame_size,
            **shade_kwargs)

    # Composite into grid frames
    grid_frames = []
    for fi in range(n_frames):
        grid = Image.new('RGBA', (grid_w, grid_h), (255, 255, 255, 255))
        draw = ImageDraw.Draw(grid)

        for idx, cid in enumerate(cids):
            row, col = divmod(idx, cols)
            x0 = col * cell_w
            y0 = row * cell_h

            frames = all_frames.get(cid)
            if frames is not None:
                frame_img = Image.fromarray(frames[fi])
                grid.paste(frame_img, (x0, y0))

            # Label
            color = plot_style.CATEGORICAL_COLORS[cid % len(plot_style.CATEGORICAL_COLORS)]
            n_cells = representatives[cid]['cluster_size']
            label = f"C{cid} (n={n_cells})"
            draw.text((x0 + cell_w // 2, y0 + frame_size + 4),
                     label, fill=color, anchor='mt')

        grid_frames.append(grid.convert('RGB'))

    # Save GIF
    duration = int(1000 / fps)
    grid_frames[0].save(
        output_path,
        save_all=True,
        append_images=grid_frames[1:],
        duration=duration,
        loop=0,
        optimize=True,
    )
    print(f"{'GIF':<10} : {n} cluster shapes x {n_frames} frames at {frame_size} px "
          f"-- {output_path}")
    return output_path


def plot_cluster_representatives(
    representatives: Dict,
    umap_features: np.ndarray,
    cluster_labels: np.ndarray,
    figsize: Tuple[int, int] = (18, 12),
    thumb_size: int = 200,
    dot_size: float = 8.0,
    dot_alpha: float = 0.2,
    dot_edges: bool = False,
    dot_edge_width: float = 0.3,
    bg_color: str = 'white',
    show_shapes: bool = True,
    shape_zoom: float = 0.5,
    show_frame: bool = True,
    label_fontsize: float = 8.0,
    show_outliers: bool = False,
) -> plt.Figure:
    """UMAP with 3D rendered representative shapes per cluster.

    Parameters
    ----------
    representatives : dict
        Output of ``find_cluster_representatives`` (must include
        ``medoid_mask_3d``).
    umap_features : ndarray
        (n_cells, 2) UMAP embedding.
    cluster_labels : ndarray
        Cluster assignments.
    figsize : tuple
        Figure size.
    thumb_size : int
        Thumbnail render resolution in pixels.
    dot_size : float
        Scatter point size.
    dot_alpha : float
        Scatter point opacity (0-1).
    dot_edges : bool
        Draw edges on scatter points.
    bg_color : str
        Background color for figure and axes.
    shape_zoom : float
        Scale factor for 3D shape thumbnails on the plot.
    show_frame : bool
        Draw a border frame around each shape.
    label_fontsize : float
        Font size for cluster labels.
    show_outliers : bool
        Ignored (kept for API compatibility).

    Returns
    -------
    plt.Figure
    """
    from matplotlib.offsetbox import OffsetImage, AnnotationBbox

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    # Text color adapts to background brightness
    from matplotlib.colors import to_rgb
    _bg_lum = sum(to_rgb(bg_color)) / 3
    _txt_color = '#333333' if _bg_lum > 0.5 else '#dddddd'
    _spine_color = '#cccccc' if _bg_lum > 0.5 else '#444444'

    # Background scatter
    edge_kw = {'edgecolors': 'black', 'linewidths': dot_edge_width} if dot_edges else {'edgecolors': 'none'}
    for cid in sorted(representatives.keys()):
        mask = cluster_labels == cid
        color = plot_style.CATEGORICAL_COLORS[cid % len(plot_style.CATEGORICAL_COLORS)]
        ax.scatter(umap_features[mask, 0], umap_features[mask, 1],
                  c=color, s=dot_size, alpha=dot_alpha, **edge_kw)

    # 3D thumbnails at cluster centroids
    for cid, rep in representatives.items():
        if not show_shapes:
            break
        color = plot_style.CATEGORICAL_COLORS[cid % len(plot_style.CATEGORICAL_COLORS)]
        cluster_mask = cluster_labels == cid
        centroid_umap = umap_features[cluster_mask].mean(axis=0)

        mask_3d = rep.get('medoid_mask_3d')
        if mask_3d is None or mask_3d.sum() == 0:
            continue

        thumb = _render_3d_thumbnail(mask_3d, color, thumb_size=thumb_size)

        im = OffsetImage(thumb, zoom=shape_zoom)
        im.image.axes = ax

        frame_kw = dict(
            edgecolor=color, facecolor=bg_color,
            linewidth=1.5, alpha=0.85,
            boxstyle='round,pad=0.02') if show_frame else dict(
            edgecolor='none', facecolor='none')
        ab = AnnotationBbox(
            im, (centroid_umap[0], centroid_umap[1]),
            frameon=show_frame, pad=0.02,
            bboxprops=frame_kw)
        ax.add_artist(ab)

        label_text = f'C{cid} (n={rep["cluster_size"]})'
        ax.annotate(
            label_text,
            xy=(centroid_umap[0], centroid_umap[1]),
            xytext=(0, -thumb_size * shape_zoom / 2 - 6),
            textcoords='offset points',
            fontsize=label_fontsize, color=color, ha='center',
            fontweight='bold')

    ax.set_xlabel('UMAP1', color=_txt_color, fontsize=10)
    ax.set_ylabel('UMAP2', color=_txt_color, fontsize=10)
    ax.set_title('Cluster Representatives (3D medoid shapes)',
                 color=_txt_color, fontsize=12)
    ax.tick_params(colors=_txt_color, labelsize=8)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_color(_spine_color)

    plt.tight_layout()
    return fig


def find_diverse_representatives(
    features: np.ndarray,
    individual_masks: list,
    n: int = 8,
) -> list:
    """Pick N maximally diverse shapes from a condition via farthest-point sampling.

    Parameters
    ----------
    features : ndarray (N_cells, D)
        Embedding features.
    individual_masks : list
        List of (label_id, mask_3d) tuples.
    n : int
        Number of shapes to pick.

    Returns
    -------
    list of dict
        Each has 'mask_3d', 'idx'.
    """
    n_cells = len(features)
    n = min(n, n_cells)
    if n == 0:
        return []

    # Farthest-point sampling: start from centroid, iteratively pick
    # the point farthest from all already-selected points
    selected = []
    centroid = features.mean(axis=0)
    dists = np.linalg.norm(features - centroid, axis=1)
    first = np.argmin(dists)  # start with the medoid
    selected.append(first)

    # Min-distance from each point to the selected set
    min_dists = np.linalg.norm(features - features[first], axis=1)

    for _ in range(n - 1):
        # Pick the point farthest from all selected
        next_idx = np.argmax(min_dists)
        selected.append(next_idx)
        # Update min distances
        new_dists = np.linalg.norm(features - features[next_idx], axis=1)
        min_dists = np.minimum(min_dists, new_dists)

    result = []
    for idx in selected:
        mask_3d = None
        if idx < len(individual_masks):
            item = individual_masks[idx]
            mask_3d = item[1] if len(item) >= 2 else None
        result.append({'mask_3d': mask_3d, 'idx': int(idx)})
    return result


def find_condition_representatives(
    predictions: np.ndarray,
    features: np.ndarray,
    individual_masks: list,
    class_mapping: Dict,
    n_per_cluster: int = 1,
) -> Dict:
    """Find representative cells per cluster for a condition.

    Parameters
    ----------
    predictions : ndarray
        Per-cell class predictions.
    features : ndarray
        Per-cell feature embeddings.
    individual_masks : list
        List of (label_id, mask_3d) tuples.
    class_mapping : dict
        {class_id: class_name}.
    n_per_cluster : int
        Number of representatives per cluster.

    Returns
    -------
    dict
        {cluster_id: [{'mask_3d': ndarray, 'idx': int, 'dist': float}, ...]}.
    """
    reps = {}
    for cid in sorted(class_mapping.keys()):
        mask = predictions == cid
        idx_in_full = np.where(mask)[0]
        if len(idx_in_full) == 0:
            continue
        feats = features[mask]
        centroid = feats.mean(axis=0)
        dists = np.linalg.norm(feats - centroid, axis=1)
        # Pick n closest to centroid
        n = min(n_per_cluster, len(dists))
        top_local = np.argsort(dists)[:n]
        entries = []
        for loc_idx in top_local:
            full_idx = idx_in_full[loc_idx]
            mask_3d = None
            if full_idx < len(individual_masks):
                item = individual_masks[full_idx]
                mask_3d = item[1] if len(item) >= 2 else None
            entries.append({
                'mask_3d': mask_3d,
                'idx': int(full_idx),
                'dist': float(dists[loc_idx]),
            })
        reps[cid] = entries
    return reps


def save_comparison_gallery(
    ref_reps: Dict,
    test_reps: Dict,
    class_mapping: Dict,
    output_path: str,
    n_frames: int = 72,
    frame_size: int = 200,
    fps: int = 18,
    ref_color: str = '#3498db',
    test_color: str = '#e74c3c',
    cluster_ids: list = None,
    **shade_kwargs,
) -> str:
    """Save a side-by-side rotating gallery: reference vs test.

    Each row is one cluster. Left column(s) = reference, right = test.
    All reference shapes use ``ref_color``, all test shapes use ``test_color``.

    Parameters
    ----------
    ref_reps : dict
        From ``find_condition_representatives`` on reference data.
    test_reps : dict
        From ``find_condition_representatives`` on test data.
    class_mapping : dict
        {class_id: class_name}.
    output_path : str
        GIF output path.
    n_frames, frame_size, fps : int
        Animation settings.
    **shade_kwargs
        Passed to ``render_rotating_shape``.

    Returns
    -------
    str
        Path to saved GIF.
    """
    from PIL import Image, ImageDraw

    if cluster_ids is not None:
        cids = [c for c in cluster_ids if c in ref_reps or c in test_reps]
    else:
        cids = sorted(set(list(ref_reps.keys()) + list(test_reps.keys())))
    n_per = max(
        max((len(v) for v in ref_reps.values()), default=1),
        max((len(v) for v in test_reps.values()), default=1))

    label_h = 22
    header_w = 80  # left column for condition labels
    cell_w = frame_size
    n_cols = len(cids) * n_per
    grid_w = header_w + n_cols * cell_w
    # 2 rows (ref, test) + cluster header row
    cluster_header_h = 20
    grid_h = cluster_header_h + 2 * (frame_size + label_h)

    print(f"  Rendering {len(cids)} clusters x 2 conditions x {n_per} reps "
          f"x {n_frames} frames...")

    # Pre-render all shapes -- same color per condition
    rendered = {}
    for cond_name, reps, cond_color in [
            ('ref', ref_reps, ref_color), ('test', test_reps, test_color)]:
        for cid, entries in reps.items():
            if cid not in cids:
                continue
            for ri, entry in enumerate(entries):
                mask_3d = entry.get('mask_3d')
                if mask_3d is None or mask_3d.sum() == 0:
                    rendered[(cond_name, cid, ri)] = None
                    continue
                rendered[(cond_name, cid, ri)] = render_rotating_shape(
                    mask_3d, cond_color, n_frames=n_frames, size=frame_size,
                    **shade_kwargs)
                print(f"    {cond_name} C{cid}[{ri}] done")

    # Composite frames: rows = conditions, columns = clusters
    grid_frames = []
    for fi in range(n_frames):
        grid = Image.new('RGB', (grid_w, grid_h), (255, 255, 255))
        draw = ImageDraw.Draw(grid)

        # Cluster headers across the top
        for col, cid in enumerate(cids):
            cname = class_mapping.get(cid, f'C{cid}')
            ccolor = plot_style.CATEGORICAL_COLORS[cid % len(plot_style.CATEGORICAL_COLORS)]
            for ri in range(n_per):
                x_center = header_w + (col * n_per + ri) * cell_w + cell_w // 2
                draw.text((x_center, 4), cname, fill=ccolor, anchor='mt')

        # Row 0 = Reference, Row 1 = Test
        for row_idx, (cond_name, cond_label, cond_color) in enumerate([
                ('ref', 'Reference', ref_color), ('test', 'Test', test_color)]):
            y0 = cluster_header_h + row_idx * (frame_size + label_h)

            # Condition label on the left
            draw.text((header_w // 2, y0 + frame_size // 2),
                     cond_label, fill=cond_color, anchor='mm')

            # Shapes across columns
            for col, cid in enumerate(cids):
                for ri in range(n_per):
                    x0 = header_w + (col * n_per + ri) * cell_w
                    frames = rendered.get((cond_name, cid, ri))
                    if frames is not None:
                        grid.paste(Image.fromarray(frames[fi]), (x0, y0))

        # Horizontal divider between rows
        y_div = cluster_header_h + frame_size + label_h
        draw.line([(0, y_div), (grid_w, y_div)], fill='#cccccc', width=1)

        grid_frames.append(grid)

    duration = int(1000 / fps)
    grid_frames[0].save(
        output_path, save_all=True, append_images=grid_frames[1:],
        duration=duration, loop=0, optimize=True)
    print(f"  Saved: {output_path}")
    return output_path


def plot_shape_diversity_panel(
    ref_shapes: list,
    test_shapes: list,
    labels: list = None,
    ref_color: str = '#3498db',
    test_color: str = '#e74c3c',
    thumb_size: int = 250,
    figsize: Tuple[int, int] = None,
    elev: float = 20,
    azim: float = -45,
    title: str = 'Morphological Diversity: Reference vs Test',
    smooth_iters: int = None,
    ambient: float = None,
    diffuse: float = None,
    specular: float = None,
    shininess: float = None,
) -> plt.Figure:
    """Static panel comparing shape diversity between two conditions.

    Top row: reference shapes. Bottom row: test shapes.
    Rendered as a PIL composite for pixel-perfect sizing.

    Parameters
    ----------
    ref_shapes : list of dict
        Each has 'mask_3d'. From ``find_diverse_representatives``
        or ``find_condition_representatives``.
    test_shapes : list of dict
        Same format.
    labels : list of str or None
        Per-column labels (e.g. cluster names). Length must match
        max(len(ref_shapes), len(test_shapes)).
    ref_color, test_color : str
        Uniform color per condition.
    thumb_size : int
        Render resolution per shape in pixels.
    figsize : tuple or None
        Matplotlib figure size. Auto-computed if None.
    elev, azim : float
        Camera angles.
    title : str
        Figure title.

    Returns
    -------
    plt.Figure
    """
    from PIL import Image as PILImage, ImageDraw

    n_cols = max(len(ref_shapes), len(test_shapes))
    if n_cols == 0:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, 'No shapes to render', ha='center', va='center')
        ax.axis('off')
        return fig

    label_h = 24
    cond_label_w = 90
    title_h = 30
    cell_px = thumb_size
    grid_w = cond_label_w + n_cols * cell_px
    grid_h = title_h + label_h + 2 * cell_px

    canvas = PILImage.new('RGB', (grid_w, grid_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    # Title
    draw.text((grid_w // 2, 8), title, fill='#222222', anchor='mt')

    # Column labels
    if labels:
        for col in range(min(len(labels), n_cols)):
            x = cond_label_w + col * cell_px + cell_px // 2
            draw.text((x, title_h + 4), labels[col], fill='#666666', anchor='mt')

    # Render shapes
    print(f"  Rendering {n_cols} ref + {len(test_shapes)} test shapes...",
          end='', flush=True)

    for row_idx, (shapes, cond_color, cond_label) in enumerate([
            (ref_shapes, ref_color, 'Reference'),
            (test_shapes, test_color, 'Test')]):
        y0 = title_h + label_h + row_idx * cell_px

        # Condition label
        draw.text((cond_label_w // 2, y0 + cell_px // 2),
                 cond_label, fill=cond_color, anchor='mm')

        for col, entry in enumerate(shapes):
            mask_3d = entry.get('mask_3d')
            if mask_3d is None or mask_3d.sum() == 0:
                continue

            thumb = _render_3d_thumbnail(
                mask_3d, cond_color,
                thumb_size=cell_px, elev=elev, azim=azim,
                smooth_iters=smooth_iters, ambient=ambient,
                diffuse=diffuse, specular=specular, shininess=shininess)

            # Convert float RGBA to uint8 PIL image
            thumb_uint8 = (np.clip(thumb, 0, 1) * 255).astype(np.uint8)
            thumb_pil = PILImage.fromarray(thumb_uint8, 'RGBA')

            x0 = cond_label_w + col * cell_px
            canvas.paste(thumb_pil, (x0, y0), thumb_pil)  # alpha composite

    print(" done")

    # Divider between rows
    y_div = title_h + label_h + cell_px
    draw.line([(cond_label_w, y_div), (grid_w, y_div)], fill='#dddddd', width=1)

    # Convert to matplotlib figure for save_and_show compatibility
    if figsize is None:
        dpi = 150
        figsize = (grid_w / dpi, grid_h / dpi)

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    fig.patch.set_facecolor('white')
    ax.imshow(np.array(canvas))
    ax.axis('off')
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    return fig


def plot_anatomical_proximity(
    proximity_result: Dict,
    umap_features: np.ndarray,
    cluster_labels: np.ndarray,
    structure_mask: Optional[np.ndarray] = None,
    positions: Optional[np.ndarray] = None,
    figsize: Tuple[int, int] = (22, 5),
) -> plt.Figure:
    """Visualize cluster proximity to an anatomical structure.

    Parameters
    ----------
    proximity_result : dict
        Output of ``anatomical_proximity_analysis``.
    umap_features : ndarray
        (n_cells, 2) UMAP embedding.
    cluster_labels : ndarray
        Cluster assignments.
    structure_mask : ndarray or None
        Binary 3D mask of the structure (for MIP overlay).
    positions : ndarray or None
        (n_cells, 3) cell positions in (x, y, z).
    figsize : tuple
        Figure size.

    Returns
    -------
    plt.Figure
    """
    cell_distances = proximity_result['cell_distances']
    cluster_stats = proximity_result['cluster_stats']
    cluster_ids = proximity_result['cluster_ids']
    structure_name = proximity_result['structure_name']
    text = plot_style.Colors.text

    n_panels = 4 if structure_mask is not None and positions is not None else 3
    fig, axes = plt.subplots(1, n_panels, figsize=figsize)
    fig.patch.set_facecolor(plot_style.Colors.background)

    # Panel 1: UMAP colored by distance to structure
    ax = axes[0]
    ax.set_facecolor(plot_style.Colors.background)
    # Clip extreme distances for better colormap range
    d_clip = np.clip(cell_distances, 0, np.percentile(cell_distances, 95))
    sc = ax.scatter(umap_features[:, 0], umap_features[:, 1],
                   c=d_clip, cmap='RdYlGn', s=10, alpha=0.6)
    ax.set_title(f'Distance to {structure_name}', color=text, fontsize=10)
    ax.set_xlabel('UMAP1', color='#888888', fontsize=8)
    ax.set_ylabel('UMAP2', color='#888888', fontsize=8)
    ax.tick_params(colors='#888888', labelsize=7)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cb = fig.colorbar(sc, ax=ax, shrink=0.7)
    cb.set_label('Distance (um)', color='#888888', fontsize=8)
    cb.ax.tick_params(colors='#888888', labelsize=7)

    # Panel 2: Per-cluster median distance with z-score coloring
    ax2 = axes[1]
    ax2.set_facecolor(plot_style.Colors.background)
    medians = [cluster_stats[c]['median_distance'] for c in cluster_ids]
    z_scores = [cluster_stats[c]['z_score'] for c in cluster_ids]
    x_pos = np.arange(len(cluster_ids))
    colors_bar = []
    for z in z_scores:
        if z < -2:
            colors_bar.append('#3fb950')  # enriched (closer)
        elif z > 2:
            colors_bar.append('#ff7b72')  # depleted (farther)
        else:
            colors_bar.append('#888888')  # not significant

    bars = ax2.bar(x_pos, medians, color=colors_bar, alpha=0.8)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f'C{c}' for c in cluster_ids], fontsize=8, color=text)
    ax2.set_ylabel(f'Median distance to {structure_name}', color='#888888', fontsize=9)
    ax2.set_title('Per-cluster proximity (green=enriched, red=depleted)',
                 color=text, fontsize=10)
    ax2.tick_params(colors='#888888', labelsize=7)
    ax2.grid(False)
    for spine in ax2.spines.values():
        spine.set_visible(False)
    # Add z-score annotations
    for i, (med, z) in enumerate(zip(medians, z_scores)):
        sig = '***' if abs(z) > 3.3 else '**' if abs(z) > 2.58 else '*' if abs(z) > 1.96 else ''
        ax2.text(i, med + max(medians) * 0.02, f'z={z:.1f}{sig}',
                ha='center', va='bottom', fontsize=7, color=text)

    # Panel 3: Distance distributions per cluster (violin)
    ax3 = axes[2]
    ax3.set_facecolor(plot_style.Colors.background)
    violin_data = []
    violin_pos = []
    for ci, cid in enumerate(cluster_ids):
        mask = cluster_labels == cid
        d = cell_distances[mask]
        violin_data.append(d)
        violin_pos.append(ci)

    if violin_data:
        parts = ax3.violinplot(violin_data, positions=violin_pos, showmedians=True,
                              showextrema=False)
        for i, pc in enumerate(parts['bodies']):
            color = plot_style.CATEGORICAL_COLORS[cluster_ids[i] % len(plot_style.CATEGORICAL_COLORS)]
            pc.set_facecolor(color)
            pc.set_alpha(0.5)
        parts['cmedians'].set_color(text)

    ax3.set_xticks(violin_pos)
    ax3.set_xticklabels([f'C{c}' for c in cluster_ids], fontsize=8, color=text)
    ax3.set_ylabel(f'Distance to {structure_name}', color='#888888', fontsize=9)
    ax3.set_title('Distance distributions', color=text, fontsize=10)
    ax3.tick_params(colors='#888888', labelsize=7)
    ax3.grid(False)
    for spine in ax3.spines.values():
        spine.set_visible(False)

    # Panel 4: Structure MIP + cell positions colored by cluster (enriched highlighted)
    if n_panels == 4:
        ax4 = axes[3]
        ax4.set_facecolor(plot_style.Colors.background)

        # Structure mask MIP (max projection along Z)
        # MIP shape is (Y, X). imshow origin='lower' so Y increases upward,
        # matching scatter coordinates.
        struct_mip = structure_mask.max(axis=0).astype(np.float32)
        ax4.imshow(struct_mip, cmap='gray', alpha=0.4, aspect='equal',
                  origin='lower',
                  extent=[0, struct_mip.shape[1], 0, struct_mip.shape[0]])

        # Find most enriched and depleted clusters (lowest/highest z-score)
        z_dict = {c: cluster_stats[c]['z_score'] for c in cluster_ids}

        # Scale dot sizes relative to tissue extent
        tissue_area = (positions[:, 0].ptp() * positions[:, 1].ptp())
        base_size = max(8, min(60, 2e6 / max(tissue_area, 1)))

        # Plot all cells as small grey dots
        ax4.scatter(positions[:, 0], positions[:, 1],
                   c='#444444', s=base_size * 0.5, alpha=0.2)

        # Overlay each cluster, highlight significant ones
        for cid in cluster_ids:
            mask = cluster_labels == cid
            z = z_dict[cid]
            color = plot_style.CATEGORICAL_COLORS[cid % len(plot_style.CATEGORICAL_COLORS)]

            if z < -1.96:
                # Enriched (closer) -- larger, fully opaque
                ax4.scatter(positions[mask, 0], positions[mask, 1],
                           c=color, s=base_size * 3, alpha=0.8,
                           label=f'C{cid} z={z:.1f}',
                           edgecolors='white', linewidths=0.3)
            elif z > 1.96:
                # Depleted (farther) -- medium, semi-transparent
                ax4.scatter(positions[mask, 0], positions[mask, 1],
                           c=color, s=base_size * 1.5, alpha=0.5,
                           label=f'C{cid} z={z:.1f}',
                           edgecolors='none')
            else:
                # Not significant -- normal size
                ax4.scatter(positions[mask, 0], positions[mask, 1],
                           c=color, s=base_size, alpha=0.4)

        ax4.set_xlabel('X', color='#888888', fontsize=8)
        ax4.set_ylabel('Y', color='#888888', fontsize=8)
        ax4.set_title(f'Tissue: {structure_name} + clusters',
                     color=text, fontsize=10)
        ax4.tick_params(colors='#888888', labelsize=7)
        ax4.set_aspect('equal')
        ax4.grid(False)
        for spine in ax4.spines.values():
            spine.set_visible(False)

        # Legend for significant clusters only
        handles, labels = ax4.get_legend_handles_labels()
        if handles:
            ax4.legend(fontsize=7, facecolor=plot_style.Colors.background,
                      edgecolor=plot_style.Colors.grid, labelcolor=text,
                      loc='upper right')

    plt.tight_layout()
    return fig




def plot_hotspot_analysis(
    hotspot_dict: Dict,
    umap_features: np.ndarray,
    pca_features: np.ndarray,
    metadata: Optional[pd.DataFrame] = None,
    method: str = 'local_clustering',
    autoencoder_embeddings: Optional[np.ndarray] = None,
    positions: Optional[np.ndarray] = None,
    figsize: Tuple[int, int] = (16, 10)
) -> plt.Figure:
    """
    Comprehensive hotspot visualization (2x3 grid).

    Parameters
    ----------
    hotspot_dict : dict
        Hotspot detection results
    umap_features : np.ndarray
        UMAP coordinates
    pca_features : np.ndarray
        PCA features
    metadata : pd.DataFrame, optional
        Cell metadata with position_x, position_y
    method : str
        Detection method used
    autoencoder_embeddings : np.ndarray, optional
        Autoencoder latent embeddings (n_cells, latent_dim)
    figsize : tuple
        Figure size

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object
    """
    fig, axes = get_subplots(2, 3, figsize=figsize)
    plt.subplots_adjust(hspace=0.35, wspace=0.35)

    hotspot_labels = hotspot_dict['hotspot_labels']
    hotspot_scores = hotspot_dict['hotspot_scores']
    n_hotspots = hotspot_dict['n_hotspots']
    non_hotspot = hotspot_labels == -1
    hotspot_mask = hotspot_labels >= 0

    text_color = plot_style.Colors.text

    # Use consistent colors
    try:
        from .plot_style import CATEGORICAL_COLORS
    except ImportError:
        from plot_style import CATEGORICAL_COLORS

    # Plot 1: Spatial distribution
    ax1 = axes[0, 0]
    if positions is None and metadata is not None:
        for xc, yc in [('position_x', 'position_y'),
                        ('centroid_x', 'centroid_y'),
                        ('cell_centroid_x', 'cell_centroid_y')]:
            if xc in metadata.columns:
                positions = metadata[[xc, yc]].values
                break
    if positions is not None:
        if positions.shape[1] > 2:
            positions = positions[:, :2]  # Use X, Y only

        ax1.scatter(positions[non_hotspot, 0], positions[non_hotspot, 1],
                   c='#555555', s=10, alpha=0.3)
        for hotspot_id in range(n_hotspots):
            mask = hotspot_labels == hotspot_id
            color = CATEGORICAL_COLORS[hotspot_id % len(CATEGORICAL_COLORS)]
            ax1.scatter(positions[mask, 0], positions[mask, 1],
                       c=[color], label=f'H{hotspot_id}', s=30, alpha=0.7)

        ax1.set_xlabel('X Position')
        ax1.set_ylabel('Y Position')
        ax1.set_title(f'Spatial Distribution ({n_hotspots} hotspots)')
        if n_hotspots > 0:
            ax1.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=7)
        ax1.set_aspect('equal')
    else:
        ax1.text(0.5, 0.5, 'No spatial data', ha='center', va='center',
                 transform=ax1.transAxes, color=text_color)
        ax1.set_title('Spatial Distribution')

    # Plot 2: Hotspot scores distribution
    ax2 = axes[0, 1]
    if hotspot_mask.sum() > 0:
        ax2.hist(hotspot_scores[hotspot_mask], bins=30, alpha=0.7,
                 color=CATEGORICAL_COLORS[0], label='Hotspot', edgecolor='none')
    ax2.hist(hotspot_scores[non_hotspot], bins=30, alpha=0.5,
             color='#555555', label='Non-hotspot', edgecolor='none')
    ax2.set_xlabel('Hotspot Score')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Score Distribution')
    ax2.legend(loc='upper right', fontsize=8)

    # Plot 3: UMAP colored by hotspot
    ax3 = axes[0, 2]
    ax3.scatter(umap_features[non_hotspot, 0], umap_features[non_hotspot, 1],
               c='#555555', s=15, alpha=0.3)
    for hotspot_id in range(n_hotspots):
        mask = hotspot_labels == hotspot_id
        color = CATEGORICAL_COLORS[hotspot_id % len(CATEGORICAL_COLORS)]
        ax3.scatter(umap_features[mask, 0], umap_features[mask, 1],
                   c=[color], label=f'H{hotspot_id}', s=40, alpha=0.7)
    ax3.set_xlabel('UMAP 1')
    ax3.set_ylabel('UMAP 2')
    ax3.set_title('UMAP by Hotspot')
    if n_hotspots > 0:
        ax3.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=7)

    # Plot 4: Hotspot size distribution
    ax4 = axes[1, 0]
    hotspot_sizes = [(hotspot_labels == i).sum() for i in range(n_hotspots)]
    colors = [CATEGORICAL_COLORS[i % len(CATEGORICAL_COLORS)] for i in range(n_hotspots)]
    ax4.bar(range(n_hotspots), hotspot_sizes, alpha=0.8, color=colors, edgecolor='none')
    ax4.set_xlabel('Hotspot ID')
    ax4.set_ylabel('Number of Cells')
    ax4.set_title('Hotspot Sizes')
    ax4.set_xticks(range(n_hotspots))

    # Plot 5: Autoencoder embeddings per hotspot (or PC1 if no embeddings)
    ax5 = axes[1, 1]
    if autoencoder_embeddings is not None and len(autoencoder_embeddings) > 0:
        # Reduce autoencoder embeddings to 2D for visualization if needed
        if autoencoder_embeddings.shape[1] > 2:
            from sklearn.decomposition import PCA
            pca_ae = PCA(n_components=2)
            ae_2d = pca_ae.fit_transform(autoencoder_embeddings)
            explained = pca_ae.explained_variance_ratio_.sum() * 100
            xlabel, ylabel = f'AE-PC1 ({pca_ae.explained_variance_ratio_[0]*100:.0f}%)', \
                            f'AE-PC2 ({pca_ae.explained_variance_ratio_[1]*100:.0f}%)'
        else:
            ae_2d = autoencoder_embeddings
            explained = 100
            xlabel, ylabel = 'AE Dim 1', 'AE Dim 2'

        ax5.scatter(ae_2d[non_hotspot, 0], ae_2d[non_hotspot, 1],
                   c='#555555', s=15, alpha=0.3)
        for hotspot_id in range(n_hotspots):
            mask = hotspot_labels == hotspot_id
            color = CATEGORICAL_COLORS[hotspot_id % len(CATEGORICAL_COLORS)]
            ax5.scatter(ae_2d[mask, 0], ae_2d[mask, 1],
                       c=[color], label=f'H{hotspot_id}', s=40, alpha=0.7)
        ax5.set_xlabel(xlabel)
        ax5.set_ylabel(ylabel)
        ax5.set_title('Autoencoder Embeddings by Hotspot')
        ax5.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=7)
    else:
        # Fallback to PC1 boxplot
        box_colors = []
        box_data = []
        for hotspot_id in range(n_hotspots):
            mask = hotspot_labels == hotspot_id
            if mask.sum() > 0:
                box_data.append(pca_features[mask, 0])
                box_colors.append(CATEGORICAL_COLORS[hotspot_id % len(CATEGORICAL_COLORS)])

        if box_data:
            bp = ax5.boxplot(box_data, positions=range(len(box_data)), widths=0.6, patch_artist=True)
            for patch, color in zip(bp['boxes'], box_colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            for element in ['whiskers', 'caps', 'medians']:
                for item in bp[element]:
                    item.set_color(text_color)
        ax5.set_xlabel('Hotspot ID')
        ax5.set_ylabel('PC1 (Morphology)')
        ax5.set_title('Morphology per Hotspot')
        ax5.set_xticks(range(n_hotspots))

    # Plot 6: Summary statistics
    ax6 = axes[1, 2]
    ax6.axis('off')
    summary_text = f"""Detection Summary

Method: {method}
Hotspots: {n_hotspots}
Cells: {hotspot_mask.sum()}/{len(hotspot_labels)} ({hotspot_mask.sum()/len(hotspot_labels)*100:.1f}%)

Sizes:
"""
    for hotspot_id in range(min(n_hotspots, 8)):
        size = (hotspot_labels == hotspot_id).sum()
        pct = size / len(hotspot_labels) * 100
        summary_text += f"  H{hotspot_id}: {size} ({pct:.1f}%)\n"
    if n_hotspots > 8:
        summary_text += f"  ... +{n_hotspots - 8} more\n"

    ax6.text(0.05, 0.95, summary_text, fontsize=9, family='monospace',
             verticalalignment='top', transform=ax6.transAxes, color=text_color)

    finalize_plot(fig, tight_layout=False)
    fig.tight_layout(rect=[0, 0, 0.92, 1])
    return fig


def plot_hotspot_cluster_correspondence(
    hotspot_labels: np.ndarray,
    cluster_labels: np.ndarray,
    umap_features: np.ndarray,
    autoencoder_embeddings: Optional[np.ndarray] = None,
    figsize: Tuple[int, int] = (15, 9)
) -> Tuple[plt.Figure, Dict]:
    """
    Analyze and visualize correspondence between spatial hotspots and UMAP clusters.

    Parameters
    ----------
    hotspot_labels : np.ndarray
        Hotspot assignments (-1 = no hotspot, >=0 = hotspot ID)
    cluster_labels : np.ndarray
        UMAP cluster assignments
    umap_features : np.ndarray
        UMAP coordinates (n_cells, 2)
    autoencoder_embeddings : np.ndarray, optional
        Autoencoder latent embeddings (n_cells, latent_dim)
    figsize : tuple
        Figure size

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object
    stats : dict
        Correspondence statistics (ARI, contingency, enrichment)
    """
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    from scipy.stats import chi2_contingency

    n_hotspots = len(set(hotspot_labels)) - (1 if -1 in hotspot_labels else 0)
    n_clusters = len(set(cluster_labels))
    hotspot_mask = hotspot_labels >= 0

    # Compute correspondence metrics (only for hotspot cells)
    if hotspot_mask.sum() > 0:
        ari = adjusted_rand_score(hotspot_labels[hotspot_mask], cluster_labels[hotspot_mask])
        nmi = normalized_mutual_info_score(hotspot_labels[hotspot_mask], cluster_labels[hotspot_mask])
    else:
        ari, nmi = 0.0, 0.0

    # Build contingency table
    contingency = np.zeros((n_hotspots, n_clusters), dtype=int)
    for h_id in range(n_hotspots):
        h_mask = hotspot_labels == h_id
        for c_id in range(n_clusters):
            contingency[h_id, c_id] = np.sum(h_mask & (cluster_labels == c_id))

    # Chi-square test for independence
    # Filter out empty rows/columns to avoid zero expected frequencies
    row_mask = contingency.sum(axis=1) > 0
    col_mask = contingency.sum(axis=0) > 0
    contingency_filtered = contingency[row_mask][:, col_mask]

    if (contingency_filtered.sum() > 0 and contingency_filtered.shape[0] > 1
            and contingency_filtered.shape[1] > 1):
        try:
            chi2, p_value, dof, expected_filtered = chi2_contingency(contingency_filtered)
            # Reconstruct full expected matrix
            expected = np.zeros_like(contingency, dtype=float)
            expected[np.ix_(row_mask, col_mask)] = expected_filtered
        except ValueError:
            # Fallback if chi-square still fails
            chi2, p_value, dof = 0.0, 1.0, 0
            expected = contingency.astype(float)
    else:
        chi2, p_value, dof = 0.0, 1.0, 0
        expected = contingency.astype(float)

    # Compute enrichment (observed / expected)
    with np.errstate(divide='ignore', invalid='ignore'):
        enrichment = np.where(expected > 0, contingency / expected, 0)

    # Determine dominant cluster per hotspot
    dominant_clusters = []
    if n_hotspots > 0 and contingency.size > 0:
        for h_id in range(n_hotspots):
            dom_cluster = np.argmax(contingency[h_id, :])
            dom_pct = contingency[h_id, dom_cluster] / max(contingency[h_id, :].sum(), 1) * 100
            dominant_clusters.append((dom_cluster, dom_pct))

    # Create figure with uniform layout and proper theming
    fig, axes = get_subplots(2, 3, figsize=figsize)
    plt.subplots_adjust(hspace=0.4, wspace=0.35)

    # Consistent styling
    s_point = 20
    cbar_shrink = 0.7
    text_color = plot_style.Colors.text

    # Use CATEGORICAL_COLORS for clusters
    try:
        from .plot_style import CATEGORICAL_COLORS
    except ImportError:
        from plot_style import CATEGORICAL_COLORS

    # Plot 1: UMAP with clusters (legend outside)
    ax1 = axes[0, 0]
    for c_id in range(n_clusters):
        mask = cluster_labels == c_id
        color = CATEGORICAL_COLORS[c_id % len(CATEGORICAL_COLORS)]
        ax1.scatter(umap_features[mask, 0], umap_features[mask, 1],
                    c=[color], s=s_point, alpha=0.6, label=f'C{c_id}')
    ax1.set_xlabel('UMAP 1')
    ax1.set_ylabel('UMAP 2')
    ax1.set_title('UMAP Clusters')
    # Legend outside to the right
    ax1.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=7,
               framealpha=0.9, ncol=1)

    # Plot 2: UMAP with hotspots (legend outside)
    ax2 = axes[0, 1]
    ax2.scatter(umap_features[~hotspot_mask, 0], umap_features[~hotspot_mask, 1],
                c='#555555', s=s_point * 0.7, alpha=0.3)
    cmap_h = plt.cm.Set1
    for h_id in range(n_hotspots):
        mask = hotspot_labels == h_id
        ax2.scatter(umap_features[mask, 0], umap_features[mask, 1],
                    c=[cmap_h(h_id / max(n_hotspots, 1))], s=s_point * 1.5,
                    alpha=0.8, label=f'H{h_id}')
    ax2.set_xlabel('UMAP 1')
    ax2.set_ylabel('UMAP 2')
    ax2.set_title('Hotspots on UMAP')
    if n_hotspots > 0:
        ax2.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=7,
                   framealpha=0.9, ncol=1)

    # Plot 3: Contingency heatmap
    ax3 = axes[0, 2]
    if contingency.size > 0 and n_hotspots > 0:
        im3 = ax3.pcolormesh(np.arange(n_clusters + 1), np.arange(n_hotspots + 1),
                             contingency, cmap='Blues', edgecolors='none',
                             linewidth=0, antialiased=False)
        ax3.set_xlabel('Cluster')
        ax3.set_ylabel('Hotspot')
        ax3.set_title('Contingency (counts)')
        ax3.set_xticks(np.arange(n_clusters) + 0.5)
        ax3.set_xticklabels([str(i) for i in range(n_clusters)])
        ax3.set_yticks(np.arange(n_hotspots) + 0.5)
        ax3.set_yticklabels([str(i) for i in range(n_hotspots)])
        ax3.set_xlim(0, n_clusters)
        ax3.set_ylim(0, n_hotspots)
        ax3.invert_yaxis()
        ax3.grid(False)
        ax3.tick_params(length=0)
        for spine in ax3.spines.values():
            spine.set_visible(False)
        cbar3 = plt.colorbar(im3, ax=ax3, shrink=cbar_shrink)
        cbar3.set_label('Cells', fontsize=9, color=text_color)
        cbar3.ax.yaxis.set_tick_params(color=text_color)
        plt.setp(plt.getp(cbar3.ax.axes, 'yticklabels'), color=text_color)
        for i in range(n_hotspots):
            for j in range(n_clusters):
                ax3.text(j + 0.5, i + 0.5, str(contingency[i, j]),
                         ha='center', va='center', color='black',
                         fontsize=8, fontweight='bold')
    else:
        ax3.text(0.5, 0.5, 'No hotspots', ha='center', va='center',
                 transform=ax3.transAxes, color=text_color)
        ax3.set_title('Contingency')

    # Plot 4: Enrichment heatmap
    ax4 = axes[1, 0]
    if enrichment.size > 0 and n_hotspots > 0:
        vmax = max(2.0, np.nanmax(enrichment))
        im4 = ax4.pcolormesh(np.arange(n_clusters + 1), np.arange(n_hotspots + 1),
                             enrichment, cmap='RdBu_r', vmin=0, vmax=vmax,
                             edgecolors='none', linewidth=0, antialiased=False)
        ax4.set_xlabel('Cluster')
        ax4.set_ylabel('Hotspot')
        ax4.set_title('Enrichment (obs/exp)')
        ax4.set_xticks(np.arange(n_clusters) + 0.5)
        ax4.set_xticklabels([str(i) for i in range(n_clusters)])
        ax4.set_yticks(np.arange(n_hotspots) + 0.5)
        ax4.set_yticklabels([str(i) for i in range(n_hotspots)])
        ax4.set_xlim(0, n_clusters)
        ax4.set_ylim(0, n_hotspots)
        ax4.invert_yaxis()
        ax4.grid(False)
        ax4.tick_params(length=0)
        for spine in ax4.spines.values():
            spine.set_visible(False)
        cbar4 = plt.colorbar(im4, ax=ax4, shrink=cbar_shrink)
        cbar4.set_label('Fold', fontsize=9, color=text_color)
        cbar4.ax.yaxis.set_tick_params(color=text_color)
        plt.setp(plt.getp(cbar4.ax.axes, 'yticklabels'), color=text_color)
        for i in range(n_hotspots):
            for j in range(n_clusters):
                val = enrichment[i, j]
                ax4.text(j + 0.5, i + 0.5, f'{val:.1f}',
                         ha='center', va='center', color='black',
                         fontsize=8, fontweight='bold')
    else:
        ax4.text(0.5, 0.5, 'No hotspots', ha='center', va='center',
                 transform=ax4.transAxes, color=text_color)
        ax4.set_title('Enrichment')

    # Plot 5: Cluster composition per hotspot (stacked bar, legend outside)
    ax5 = axes[1, 1]
    if n_hotspots > 0:
        hotspot_totals = contingency.sum(axis=1, keepdims=True)
        hotspot_totals = np.where(hotspot_totals > 0, hotspot_totals, 1)
        pct = contingency / hotspot_totals * 100

        bottom = np.zeros(n_hotspots)
        for c_id in range(n_clusters):
            color = CATEGORICAL_COLORS[c_id % len(CATEGORICAL_COLORS)]
            ax5.bar(range(n_hotspots), pct[:, c_id], bottom=bottom,
                    color=color, label=f'C{c_id}', width=0.7)
            bottom += pct[:, c_id]
        ax5.set_xlabel('Hotspot')
        ax5.set_ylabel('Composition (%)')
        ax5.set_title('Cluster per Hotspot')
        ax5.set_xticks(range(n_hotspots))
        ax5.set_ylim(0, 100)
        ax5.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=7,
                   framealpha=0.9, ncol=1)
    else:
        ax5.text(0.5, 0.5, 'No hotspots', ha='center', va='center',
                 transform=ax5.transAxes, color=text_color)
        ax5.set_title('Cluster Distribution')

    # Plot 6: Summary statistics
    ax6 = axes[1, 2]
    ax6.axis('off')

    summary = f"""Correspondence Statistics

ARI: {ari:.3f}  (0=random, 1=perfect)
NMI: {nmi:.3f}  (0=independent, 1=correlated)

Chi2: {chi2:.1f} (p={p_value:.1e})
  {'Significant' if p_value < 0.05 else 'Not significant'} association

Hotspots: {n_hotspots}  |  Clusters: {n_clusters}
Hotspot cells: {hotspot_mask.sum()}/{len(hotspot_labels)}
"""
    if dominant_clusters:
        summary += "\nDominant cluster:\n"
        for h_id, (dom_c, pct) in enumerate(dominant_clusters):
            summary += f"  H{h_id} -> C{dom_c} ({pct:.0f}%)\n"

    ax6.text(0.05, 0.95, summary, fontsize=9, family='monospace',
             verticalalignment='top', transform=ax6.transAxes, color=text_color)

    finalize_plot(fig, tight_layout=False)
    # Use constrained layout manually to accommodate external legends
    fig.tight_layout(rect=[0, 0, 0.92, 1])

    stats = {
        'adjusted_rand_index': ari,
        'normalized_mutual_info': nmi,
        'chi_square': chi2,
        'p_value': p_value,
        'contingency': contingency,
        'enrichment': enrichment,
        'dominant_clusters': dominant_clusters
    }

    return fig, stats


def plot_autoencoder_training(
    train_losses: List[float],
    val_losses: Optional[List[float]] = None,
    figsize: Tuple[int, int] = (12, 5)
) -> plt.Figure:
    """
    Plot autoencoder training and validation loss curves.

    Parameters
    ----------
    train_losses : list of float
        Training loss per epoch
    val_losses : list of float, optional
        Validation loss per epoch
    figsize : tuple
        Figure size

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object
    """
    fig, axes = get_subplots(1, 2, figsize=figsize)

    epochs = np.arange(1, len(train_losses) + 1)

    # Plot 1: Loss curves
    axes[0].plot(epochs, train_losses, color=plot_style.Colors.blue, linewidth=2, label='Training Loss')
    if val_losses is not None:
        axes[0].plot(epochs, val_losses, color=plot_style.Colors.orange, linestyle='--', linewidth=2, label='Validation Loss')
        axes[0].legend()

    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Autoencoder Training Progress')
    axes[0].grid(True, alpha=0.3)

    # Add best epoch marker if validation loss provided
    if val_losses is not None:
        best_epoch = np.argmin(val_losses) + 1
        best_loss = val_losses[best_epoch - 1]
        axes[0].axvline(best_epoch, color=plot_style.Colors.green, linestyle=':', alpha=0.5)
        axes[0].plot(best_epoch, best_loss, 'o', color=plot_style.Colors.green, markersize=10,
                    label=f'Best (epoch {best_epoch})')
        axes[0].legend()

    # Plot 2: Loss improvement rate
    if len(train_losses) > 1:
        loss_change = np.diff(train_losses)
        axes[1].plot(epochs[1:], loss_change, color=plot_style.Colors.blue, linewidth=2, label='Training')
        if val_losses is not None and len(val_losses) > 1:
            val_change = np.diff(val_losses)
            axes[1].plot(epochs[1:], val_change, color=plot_style.Colors.orange, linestyle='--', linewidth=2, label='Validation')
            axes[1].legend()

        axes[1].axhline(0, color=plot_style.Colors.text, linestyle='-', linewidth=0.5, alpha=0.5)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss Change')
        axes[1].set_title('Training Convergence (negative = improving)')
        axes[1].grid(True, alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, 'Need >1 epoch\nfor convergence plot',
                    ha='center', va='center', fontsize=12)
        axes[1].set_title('Training Convergence')

    finalize_plot(fig)
    return fig


def plot_umap_clustering(
    umap_features: np.ndarray,
    cluster_labels: np.ndarray,
    cluster_method: str = 'kmeans',
    metadata: Optional[pd.DataFrame] = None,
    figsize: Tuple[int, int] = (15, 5)
) -> plt.Figure:
    """
    Comprehensive UMAP clustering visualization.

    Parameters
    ----------
    umap_features : np.ndarray
        UMAP coordinates (n_cells, 2)
    cluster_labels : np.ndarray
        Cluster assignments
    cluster_method : str
        Clustering method name (for title)
    metadata : pd.DataFrame, optional
        Metadata with condition/group info
    figsize : tuple
        Figure size

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object
    """
    n_clusters = len(np.unique(cluster_labels))

    # Determine number of subplots
    n_plots = 3 if metadata is not None and 'condition' in metadata.columns else 2
    fig, axes = get_subplots(1, n_plots, figsize=figsize)

    if n_plots == 2:
        axes = [axes[0], axes[1]]
    else:
        axes = [axes[0], axes[1], axes[2]]

    # Plot 1: Clusters with labels (vibrant colors)
    # Use bright, saturated colormaps for better visibility
    if n_clusters <= 10:
        colors = plt.cm.Set1(np.linspace(0, 1, n_clusters))
    elif n_clusters <= 20:
        colors = plt.cm.tab20(np.linspace(0, 1, n_clusters))
    else:
        colors = plt.cm.gist_rainbow(np.linspace(0, 1, n_clusters))

    scatter1 = axes[0].scatter(
        umap_features[:, 0],
        umap_features[:, 1],
        c=[colors[label] for label in cluster_labels],
        s=80,
        alpha=0.8,
        edgecolors='black',
        linewidth=0.5
    )

    # Add cluster centroids
    for cluster_id in np.unique(cluster_labels):
        mask = cluster_labels == cluster_id
        centroid = umap_features[mask].mean(axis=0)
        axes[0].plot(centroid[0], centroid[1], 'k*', markersize=15,
                    markeredgewidth=2, markeredgecolor='white')
        axes[0].text(centroid[0], centroid[1], str(cluster_id),
                    fontsize=12, fontweight='bold', ha='center', va='center',
                    color='white',
                    bbox=dict(boxstyle='circle', facecolor='black', alpha=0.7))

    axes[0].set_xlabel('UMAP 1', fontsize=12)
    axes[0].set_ylabel('UMAP 2', fontsize=12)
    axes[0].set_title(f'UMAP Clustering ({cluster_method.upper()})\n{n_clusters} Clusters',
                     fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.2)

    # Plot 2: Cluster size distribution
    unique, counts = np.unique(cluster_labels, return_counts=True)

    bars = axes[1].bar(unique, counts, color=colors, edgecolor=plot_style.Colors.grid, linewidth=1.5)
    axes[1].set_xlabel('Cluster ID', fontsize=12)
    axes[1].set_ylabel('Number of Cells', fontsize=12)
    axes[1].set_title('Cluster Size Distribution', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')

    # Add count labels on bars
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(count)}\n({count/len(cluster_labels)*100:.1f}%)',
                    ha='center', va='bottom', fontsize=9, fontweight='bold')

    # Plot 3: Condition overlay (if metadata available)
    if n_plots == 3 and metadata is not None and 'condition' in metadata.columns:
        conditions = metadata['condition'].values
        unique_conditions = np.unique(conditions)
        condition_colors = {cond: plt.cm.Set3(i/len(unique_conditions))
                          for i, cond in enumerate(unique_conditions)}

        for condition in unique_conditions:
            mask = conditions == condition
            axes[2].scatter(
                umap_features[mask, 0],
                umap_features[mask, 1],
                c=[condition_colors[condition]],
                label=condition,
                s=80,
                alpha=0.7,
                edgecolors='black',
                linewidth=0.5
            )

        axes[2].set_xlabel('UMAP 1', fontsize=12)
        axes[2].set_ylabel('UMAP 2', fontsize=12)
        axes[2].set_title('UMAP by Experimental Condition', fontsize=14, fontweight='bold')
        axes[2].legend(title='Condition', loc='best', frameon=True, fancybox=True, shadow=True)
        axes[2].grid(True, alpha=0.2)

    finalize_plot(fig)

    # Force background colors (in case something reset them)
    fig.patch.set_facecolor(plot_style.Colors.background)
    for ax in fig.axes:
        ax.set_facecolor(plot_style.Colors.background)

    return fig


def plot_embedding_comparison(
    embeddings: np.ndarray,
    cluster_labels: np.ndarray,
    embedding_name: str = 'Autoencoder',
    n_components: int = 3,
    figsize: Tuple[int, int] = (15, 5)
) -> plt.Figure:
    """
    Visualize high-dimensional embeddings in 2D/3D projections.

    Parameters
    ----------
    embeddings : np.ndarray
        Embedding vectors (n_cells, n_features)
    cluster_labels : np.ndarray
        Cluster assignments
    embedding_name : str
        Name of the embedding type
    n_components : int
        Number of components to visualize (2 or 3)
    figsize : tuple
        Figure size

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object
    """
    from sklearn.decomposition import PCA

    n_clusters = len(np.unique(cluster_labels))

    # Use vibrant colors matching plot_umap_clustering
    if n_clusters <= 10:
        colors = plt.cm.Set1(np.linspace(0, 1, n_clusters))
    elif n_clusters <= 20:
        colors = plt.cm.tab20(np.linspace(0, 1, n_clusters))
    else:
        colors = plt.cm.gist_rainbow(np.linspace(0, 1, n_clusters))

    # Apply PCA to reduce to 2D/3D for visualization
    pca = PCA(n_components=min(n_components, embeddings.shape[1]))
    reduced = pca.fit_transform(embeddings)

    fig, axes = get_subplots(1, 3, figsize=figsize)

    # Plot 1: PC1 vs PC2 (vibrant colors)
    for cluster_id in np.unique(cluster_labels):
        mask = cluster_labels == cluster_id
        axes[0].scatter(
            reduced[mask, 0],
            reduced[mask, 1],
            c=[colors[cluster_id]],
            label=f'Cluster {cluster_id}',
            s=60,
            alpha=0.8,
            edgecolors='black',
            linewidth=0.5
        )

    axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=11)
    axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=11)
    axes[0].set_title(f'{embedding_name} Embeddings\n(PC1 vs PC2)', fontsize=12, fontweight='bold')
    axes[0].legend(loc='best', frameon=True, fancybox=True, ncol=2, fontsize=8)
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Variance explained
    var_exp = pca.explained_variance_ratio_[:min(10, len(pca.explained_variance_ratio_))]
    cum_var = np.cumsum(var_exp)

    x = np.arange(1, len(var_exp) + 1)
    axes[1].bar(x, var_exp * 100, alpha=0.7, color=plot_style.Colors.blue, edgecolor=plot_style.Colors.grid, linewidth=1.5)
    axes[1].plot(x, cum_var * 100, color=plot_style.Colors.orange, marker='o', linewidth=2, markersize=6, label='Cumulative')

    axes[1].set_xlabel('Principal Component', fontsize=11)
    axes[1].set_ylabel('Variance Explained (%)', fontsize=11)
    axes[1].set_title('Embedding Variance Explained', fontsize=12, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')

    # Plot 3: Embedding dimension statistics
    # Show distribution of embedding values
    axes[2].boxplot([embeddings[:, i] for i in range(min(8, embeddings.shape[1]))],
                   labels=[f'D{i+1}' for i in range(min(8, embeddings.shape[1]))],
                   patch_artist=True,
                   boxprops=dict(facecolor=plot_style.Colors.blue, alpha=0.5),
                   medianprops=dict(color=plot_style.Colors.orange, linewidth=2))

    axes[2].set_xlabel('Embedding Dimension', fontsize=11)
    axes[2].set_ylabel('Value', fontsize=11)
    axes[2].set_title(f'{embedding_name} Dimension Stats\n(first {min(8, embeddings.shape[1])} dims)',
                     fontsize=12, fontweight='bold')
    axes[2].grid(True, alpha=0.3, axis='y')
    axes[2].axhline(0, color=plot_style.Colors.text, linestyle='--', linewidth=1, alpha=0.5)

    finalize_plot(fig)

    # Force background colors (in case something reset them)
    fig.patch.set_facecolor(plot_style.Colors.background)
    for ax in fig.axes:
        ax.set_facecolor(plot_style.Colors.background)

    return fig


def plot_nuclei_model_comparison(image: np.ndarray,
                                 results: Dict[str, Dict],
                                 z: Optional[int] = None,
                                 save_dir: Optional[Path] = None) -> plt.Figure:
    """
    Show a nuclei crop and each model's labels on one Z slice, side by side.

    Parameters
    ----------
    image : np.ndarray
        The crop passed to compare_nuclei_models, (Z, Y, X) or (Y, X).
    results : dict
        Output of nuclei_segmentation.compare_nuclei_models, mapping model name
        to {'labels', 'n_objects', 'seconds', 'error'}.
    z : int, optional
        Z slice to display. Defaults to the slice with the most signal.
    save_dir : Path, optional
        If given, save a timestamped PNG there.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from skimage.segmentation import find_boundaries

    if image.ndim == 3:
        if z is None:
            per_slice = image.reshape(image.shape[0], -1).sum(axis=1)
            z = int(np.argmax(per_slice))
        raw = image[z]
        z_suffix = f" (z={z})"

        def _pick(lbl):
            return None if lbl is None else lbl[z]
    else:
        raw = image
        z_suffix = ""

        def _pick(lbl):
            return lbl

    lo, hi = np.percentile(raw, (1, 99.5))
    disp = np.clip((raw.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)

    names = list(results.keys())
    n_panels = 1 + len(names)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.0 * n_panels, 4.4))
    if n_panels == 1:
        axes = [axes]

    axes[0].imshow(disp, cmap='gray')
    axes[0].set_title(f'Nuclei crop{z_suffix}', fontsize=10)
    axes[0].axis('off')

    rng = np.random.default_rng(0)
    for ax, name in zip(axes[1:], names):
        result = results[name]
        lbl = _pick(result.get('labels'))
        comp = np.repeat(disp[..., None], 3, axis=2)

        if lbl is None:
            ax.imshow(comp)
            ax.set_title(f'{name}\nFAILED', fontsize=10, color='#dd5555')
            ax.text(0.5, 0.5, (result.get('error') or '')[:80],
                    transform=ax.transAxes, ha='center', va='center',
                    color='#dd5555', fontsize=7, wrap=True)
        else:
            n_obj = int(lbl.max())
            if n_obj > 0:
                colors = rng.random((n_obj + 1, 3))
                colors[0] = 0.0
                overlay = colors[lbl]
                mask = lbl > 0
                comp[mask] = disp[mask][..., None] * 0.35 + overlay[mask] * 0.65
                boundaries = find_boundaries(lbl, mode='outer')
                comp[boundaries] = [1.0, 1.0, 0.0]
            ax.imshow(np.clip(comp, 0, 1))
            ax.set_title(
                f'{name}\n{result["n_objects"]} obj, {result["seconds"]:.1f}s',
                fontsize=10,
            )
        ax.axis('off')

    fig.tight_layout()

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        out_path = save_dir / f'model_comparison_{stamp}.png'
        fig.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
        print(f'Saved: {out_path}')

    return fig
