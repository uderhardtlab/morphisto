"""
Data-driven summary of the morphology features (notebook H, 'Show summary
for each analysis step'): one line per feature group -- median and quartiles
over the cells, then what they say.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

# Indented under the 'Summary    :' line, as the pipeline's report lines
_INDENT = ' ' * 13


def _spread(values: np.ndarray, digits: str = '.3g') -> str:
    """``median (q25 to q75)``; round-off around 0 shown as 0."""
    q25, median, q75 = (0.0 if abs(v) < 1e-9 else v
                        for v in np.percentile(values, [25, 50, 75]))
    return f'{median:{digits}} ({q25:{digits}} to {q75:{digits}})'


def _outliers(values: np.ndarray):
    """Cells below and above the 1.5 x IQR fences."""
    q25, q75 = np.percentile(values, [25, 75])
    iqr = q75 - q25
    return int(np.sum(values < q25 - 1.5 * iqr)), int(np.sum(values > q75 + 1.5 * iqr))


def _share(count: int, total: int) -> str:
    return f'{count} ({100 * count / max(total, 1):.0f}%)'


def spectral_summary(spectral_features: np.ndarray) -> str:
    """First Laplace-Beltrami eigenvalue: low = elongated, high = compact."""
    valid = spectral_features[~np.all(spectral_features == 0, axis=1)]
    lambda1 = valid[:, 0]
    low, high = _outliers(lambda1)
    verdict = ('no outliers -- one population' if low + high == 0 else
               f'outliers: {low} elongated, {high} compact -- distinct shapes')
    return f'lambda1 {_spread(lambda1)}; {verdict}'


def curvature_summary(curvature_features: np.ndarray) -> str:
    """Mean Gaussian curvature of a cell and its spread over the surface."""
    valid = curvature_features[~np.all(curvature_features == 0, axis=1)]
    low, high = _outliers(valid[:, 1])
    return (f'mean {_spread(valid[:, 0], ".2g")}, spread over the surface '
            f'{_spread(valid[:, 1], ".2g")}; {high} cells unusually rough')


def fractal_summary(fractal_features: np.ndarray) -> str:
    """Box-counting dimension: 2 = smooth surface, towards 3 = convoluted."""
    values = fractal_features.ravel()
    values = values[values > 0]
    rough, smooth = int(np.sum(values > 2.7)), int(np.sum(values < 2.3))
    median = np.median(values)
    verdict = ('complex surfaces (ruffling, blebbing)' if median > 2.7 else
               'smooth surfaces' if median < 2.3 else 'moderately textured surfaces')
    return (f'dimension {_spread(values)}; rough (> 2.7) {_share(rough, len(values))}, '
            f'smooth (< 2.3) {_share(smooth, len(values))} -- {verdict}')


def axes_summary(orientation_features: np.ndarray) -> str:
    """Elongation, sphericity (0-1) and where the long axis points."""
    elongation, sphericity = orientation_features[:, 0], orientation_features[:, 2]
    elevation = np.degrees(orientation_features[:, 4])
    in_plane = int(np.sum(elevation < 30))
    return (f'elongation {_spread(elongation, ".2f")}, sphericity '
            f'{_spread(sphericity, ".2f")}, both 0-1; long axis within 30 deg of XY '
            f'in {_share(in_plane, len(elevation))}')


def polarity_summary(polarity_dict: Dict) -> str:
    """Order of the long axes in XY: 0 random, 1 all parallel."""
    strength = polarity_dict['polarity_strength']
    verdict = ('strongly aligned tissue' if strength > 0.6 else
               'some preferred direction' if strength > 0.3 else
               'no preferred direction')
    return f'strength {strength:.3f} -- {verdict}'


def spharm_summary(spharm_features: np.ndarray) -> str:
    """How many coefficients carry 90% of the shape variance."""
    variance = np.sort(spharm_features.var(axis=0))[::-1]
    n_modes = int(np.searchsorted(np.cumsum(variance), 0.9 * variance.sum()) + 1)
    total = spharm_features.shape[1]
    verdict = ('a few dominant modes' if n_modes < 0.3 * total
               else 'many modes, diverse shapes')
    return f'{n_modes} of {total} coefficients carry 90% of the variance -- {verdict}'


def generate_morphology_interpretation(
    spectral_features: np.ndarray,
    morphometric_params: Dict,
    curvature_features: Optional[np.ndarray] = None,
    fractal_features: Optional[np.ndarray] = None,
    orientation_features: Optional[np.ndarray] = None,
    polarity_dict: Optional[Dict] = None,
    spharm_features: Optional[np.ndarray] = None
) -> None:
    """Print the summary: a header line, then one line per feature group.

    Parameters
    ----------
    spectral_features : ndarray
        Laplace-Beltrami eigenvalues per cell (rows of zeros: failed cells).
    morphometric_params : dict
        Which optional groups were computed (``compute_*``).
    curvature_features, fractal_features, orientation_features, spharm_features
        The optional groups (None when not computed).
    polarity_dict : dict or None
        From ``compute_polarity_features``.
    """
    lines: List[Tuple[str, str]] = [("Spectral", spectral_summary(spectral_features))]
    if morphometric_params.get('compute_curvature') and curvature_features is not None:
        lines.append(('Curvature', curvature_summary(curvature_features)))
    if morphometric_params.get('compute_fractal') and fractal_features is not None:
        lines.append(('Fractal', fractal_summary(fractal_features)))
    if morphometric_params.get('compute_orientation') and orientation_features is not None:
        lines.append(('Shape axes', axes_summary(orientation_features)))
        if polarity_dict is not None:
            lines.append(('Polarity', polarity_summary(polarity_dict)))
    if morphometric_params.get('compute_spharm') and spharm_features is not None:
        lines.append(('SPHARM', spharm_summary(spharm_features)))

    print(f"{'Summary':<10} : median (25-75%) over the {len(spectral_features)} cells")
    for name, text in lines:
        print(f'{_INDENT}{name:<11}{text}')
