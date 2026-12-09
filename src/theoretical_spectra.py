"""
src/theoretical_spectra.py
Build a theoretical mixing matrix from fluorophore emission spectra and
detector bandpass definitions.

Emission spectra can come from:
  1. FPbase (via ``fpbase`` PyPI package or REST API)
  2. Local CSV files (wavelength_nm, intensity columns)
  3. Manual dictionaries {fluorophore: (wavelengths, intensities)}

Detector channels are defined as bandpass ranges [(lo_nm, hi_nm), ...].
The mixing matrix entry A[ch, fl] = integral of emission(fl) over [lo, hi].
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Emission spectrum loading
# ---------------------------------------------------------------------------

def load_emission_csv(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Load emission spectrum from a two-column CSV (wavelength_nm, intensity).

    Returns
    -------
    wavelengths : (N,) nm
    intensities : (N,) normalised to peak=1
    """
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    wl = data[:, 0]
    em = data[:, 1]
    em = em / (em.max() + 1e-12)
    return wl, em


def _fpbase_substring_lookup(name: str):
    """Try substring match against the fpbase fluorophore index.

    FPbase uses verbose keys like ``"pe (r-pe / r-phycoerythrin)"`` that
    difflib fails to match from short queries like ``"r-pe"``.  A substring
    search on the lowered key set is much more reliable.

    Returns the ``Fluorophore`` object, or raises ``ValueError`` with
    candidate suggestions.
    """
    import fpbase

    client = fpbase.FPbaseClient.instance()
    ids = client._fluorophore_ids
    query = name.lower().strip()

    # Exact hit (already tried by caller, but cheap to repeat)
    if query in ids:
        return fpbase.get_fluorophore(query)

    # Substring matches -- prefer shortest key (most specific)
    # Exclude keys ending in "-default" (fpbase internal state aliases)
    candidates = sorted(
        (k for k in ids if query in k and not k.endswith("-default")),
        key=len,
    )
    if len(candidates) == 1:
        log.info("FPbase: '%s' -> '%s' (substring match)", name, candidates[0])
        return fpbase.get_fluorophore(candidates[0])
    if len(candidates) > 1:
        # Prefer the shortest match -- base fluorophore over conjugates
        # (e.g. "pe (r-pe / ...)" over "alexa fluor 647-r-phycoerythrin (r-pe)")
        best = candidates[0]
        log.info(
            "FPbase: '%s' -> '%s' (shortest of %d substring matches)",
            name, best, len(candidates),
        )
        return fpbase.get_fluorophore(best)
    raise ValueError(
        f"'{name}' not found on FPbase (tried exact + substring match). "
        f"Check spelling or use fpbase.list_fluorophores() to browse."
    )


def load_emission_fpbase(name: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Fetch emission spectrum from FPbase via the ``fpbase`` Python package.

    Tries exact lookup first, then falls back to substring matching against
    the full fluorophore index (handles verbose FPbase names like
    ``"PE (R-PE / R-phycoerythrin)"`` from queries like ``"R-PE"``).

    Parameters
    ----------
    name : str
        Fluorophore name as it appears on FPbase (e.g. "EGFP", "mCherry",
        "Alexa Fluor 488", "DRAQ7", "DAPI", "R-PE").

    Returns
    -------
    wavelengths : (N,) nm
    intensities : (N,) normalised to peak=1
    """
    try:
        import fpbase
    except ImportError:
        raise ImportError(
            "fpbase package not installed. Run: pip install fpbase"
        )

    try:
        fluor = fpbase.get_fluorophore(name)
    except ValueError:
        fluor = None

    if fluor is None:
        fluor = _fpbase_substring_lookup(name)

    state = fluor.default_state
    spectrum = state.emission_spectrum
    if spectrum is None:
        raise ValueError(
            f"'{name}' found on FPbase but has no emission spectrum data."
        )

    # spectrum.data is list[tuple[float, float]] -> [(wl, intensity), ...]
    pairs = np.array(spectrum.data, dtype=np.float64)
    wl = pairs[:, 0]
    em = pairs[:, 1]
    em = em / (em.max() + 1e-12)
    log.info("FPbase: %-20s  em_max=%d nm  %d points", name, int(wl[em.argmax()]), len(wl))
    return wl, em


def load_emission(
    source: str | Path | tuple[np.ndarray, np.ndarray],
    fpbase_fallback: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load emission from any supported source.

    Parameters
    ----------
    source
        - Path or str ending in .csv -> load_emission_csv
        - str (no .csv) -> try FPbase lookup
        - tuple of (wavelengths, intensities) -> pass through
    fpbase_fallback : bool
        If True and source is a string that doesn't look like a file path,
        try FPbase.
    """
    if isinstance(source, tuple):
        wl, em = source
        return np.asarray(wl), np.asarray(em)

    source = str(source)
    p = Path(source)
    if p.suffix.lower() == ".csv" and p.exists():
        return load_emission_csv(p)

    if fpbase_fallback:
        return load_emission_fpbase(source)

    raise FileNotFoundError(f"Cannot load emission from: {source}")


# ---------------------------------------------------------------------------
# Detector bandpass integration
# ---------------------------------------------------------------------------

def integrate_bandpass(
    wavelengths: np.ndarray,
    intensities: np.ndarray,
    lo_nm: float,
    hi_nm: float,
) -> float:
    """
    Integrate emission intensity over a detector bandpass [lo_nm, hi_nm].

    Uses trapezoidal integration over the emission curve within the
    bandpass window.
    """
    mask = (wavelengths >= lo_nm) & (wavelengths <= hi_nm)
    if mask.sum() < 2:
        # Sparse data -- interpolate
        wl_fine = np.linspace(lo_nm, hi_nm, 200)
        em_fine = np.interp(wl_fine, wavelengths, intensities, left=0, right=0)
        return float(np.trapz(em_fine, wl_fine))
    return float(np.trapz(intensities[mask], wavelengths[mask]))


def build_theoretical_matrix(
    fluorophores: dict[str, str | Path | tuple[np.ndarray, np.ndarray]],
    bandpasses: Sequence[tuple[float, float]],
    channel_names: list[str] | None = None,
    normalise: bool = True,
) -> tuple[np.ndarray, list[str], list[str]]:
    """
    Build theoretical mixing matrix A from emission spectra and detector
    bandpass definitions.

    Parameters
    ----------
    fluorophores : dict
        {label: source} where source is a CSV path, FPbase name, or
        (wavelengths, intensities) tuple.
    bandpasses : sequence of (lo_nm, hi_nm)
        One entry per detector channel.
    channel_names : list[str], optional
        Human-readable names for each channel. If None, uses "ch0", "ch1", ...
    normalise : bool
        If True, L2-normalise each column (consistent with build_mixing_matrix).

    Returns
    -------
    A : (C, M) mixing matrix
    fluorophore_labels : list[str]
    channel_names : list[str]
    """
    labels = list(fluorophores.keys())
    C = len(bandpasses)
    M = len(labels)

    if channel_names is None:
        channel_names = [f"ch{i}" for i in range(C)]

    A = np.zeros((C, M), dtype=np.float64)

    for j, label in enumerate(labels):
        wl, em = load_emission(fluorophores[label])
        for i, (lo, hi) in enumerate(bandpasses):
            A[i, j] = integrate_bandpass(wl, em, lo, hi)
        log.info(
            "%-15s  bands: %s",
            label,
            "  ".join(f"{A[i,j]:.3f}" for i in range(C)),
        )

    if normalise:
        norms = np.linalg.norm(A, axis=0, keepdims=True)
        A = A / np.where(norms == 0, 1, norms)

    cond = float(np.linalg.cond(A))
    log.info("Condition number: %.1f", cond)

    return A, labels, channel_names


def compare_theoretical_vs_empirical(
    A_theo: np.ndarray,
    A_emp: np.ndarray,
    labels: list[str],
) -> np.ndarray:
    """
    Cosine similarity between theoretical and empirical spectra per
    fluorophore. Values near 1.0 = good agreement; low values flag
    contaminated ROIs.

    Returns
    -------
    similarities : (M,) array of cosine similarities
    """
    M = A_theo.shape[1]
    sims = np.zeros(M)
    for j in range(M):
        t = A_theo[:, j]
        e = A_emp[:, j]
        dot = np.dot(t, e)
        norm = np.linalg.norm(t) * np.linalg.norm(e) + 1e-12
        sims[j] = dot / norm

    for j, label in enumerate(labels):
        quality = "good" if sims[j] > 0.95 else "check ROI" if sims[j] > 0.8 else "WARNING"
        log.info("%-15s  cos_sim=%.3f  (%s)", label, sims[j], quality)

    return sims
