"""
src/chalign/spots.py
Point-like structures in one block: detection and sub-voxel Gaussian fits.

Broad-spectrum structures -- lipofuscin granules, autofluorescent cells,
bleed-through of a bright punctate stain -- appear in several channels with
one geometry.  Their centres are true correspondences between channels, and a
Gaussian fit locates a bright spot to a small fraction of a voxel, far more
precisely than a block correlation over mixed structure.

Detection
---------
Background removal (subtract a wide Gaussian), difference-of-Gaussians tuned
to the expected spot size (per axis, in um, so anisotropic voxels are
handled), local maxima above ``threshold`` robust standard deviations of the
DoG response, strongest ``max_spots`` kept.

Fit
---
``f = B + A exp(-0.5 sum_a ((x_a - mu_a) / s_a)^2)`` on a patch of +-2
expected sigmas, batched Levenberg-Marquardt over all spots of a block (no
Python loop per spot).  The covariance of the fit gives a localisation
uncertainty per spot and axis, used to weight matches downstream.  The fitted
widths ``s_a`` are the apparent spot sizes: object convolved with the PSF.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import ndimage

FIT_COLS = ["z_um", "y_um", "x_um", "amp", "bg", "sz_um", "sy_um", "sx_um",
            "loc_z_um", "loc_y_um", "loc_x_um", "snr", "dog"]


@dataclass
class SpotParams:
    """Spot detection and fitting (physical units)."""

    sigma_um: tuple[float, float, float] = (2.5, 1.2, 1.2)   # expected spot sigma z, y, x
    background_um: float = 12.0          # sigma of the background estimate
    threshold: float = 6.0               # DoG maxima above this many robust SDs
    max_spots: int = 400                 # strongest spots kept per block and channel
    max_width_factor: float = 3.0        # fitted sigma at most this times the expected
    max_loc_um: float = 0.5              # localisation uncertainty limit per axis
    isolation: float = 1.5               # no other maximum within this many patch radii
    iterations: int = 20

    def to_dict(self) -> dict:
        return asdict(self)


def _voxels(um: Sequence[float], voxel_um: Sequence[float]) -> np.ndarray:
    return np.asarray(um, float) / np.asarray(voxel_um, float)


def half_width(params: SpotParams, voxel_um: Sequence[float]) -> np.ndarray:
    """Fit patch half-width per axis: two expected sigmas, at least 2 voxels."""
    return np.maximum(np.ceil(2.0 * _voxels(params.sigma_um, voxel_um)), 2).astype(int)


def detect(block: np.ndarray, voxel_um: Sequence[float], params: SpotParams,
           exclude_zeros: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Candidate spot centres (integer indices) in one block.

    Returns
    -------
    (idx, dog_value, highpass)
        ``idx`` (N, 3) voxel indices, strongest first; ``dog_value`` (N,) in
        robust SDs; ``highpass`` the background-free block (float32) the fit
        runs on.
    """
    v = block.astype(np.float32)
    s = np.maximum(_voxels(params.sigma_um, voxel_um), 0.5)
    bg = ndimage.gaussian_filter(v, np.maximum(_voxels([params.background_um] * 3,
                                                       voxel_um), 1.0))
    hp = v - bg
    dog = ndimage.gaussian_filter(hp, 0.7 * s) - ndimage.gaussian_filter(hp, 1.6 * s)
    med = float(np.median(dog))
    sd = float(1.4826 * np.median(np.abs(dog - med))) + 1e-12
    z = (dog - med) / sd
    h = half_width(params, voxel_um)
    footprint = tuple(int(2 * hh + 1) for hh in h)
    local_max = ndimage.maximum_filter(z, size=footprint, mode="nearest") == z
    peaks = local_max & (z > params.threshold)
    # weaker maxima count as neighbours: a second spot inside the fit patch
    # pulls the fitted centre (measured: 5-10x the error of isolated spots)
    # (3x3x3 maxima: the patch-sized footprint above suppresses exactly the
    # close neighbours that matter)
    near_max = ndimage.maximum_filter(z, size=3, mode="nearest") == z
    neighbours = np.argwhere(near_max & (z > 0.5 * params.threshold))
    # keep patches inside the block (and away from pre-zeroed regions)
    inner = np.zeros_like(peaks)
    inner[h[0] + 1:-h[0] - 1 or None, h[1] + 1:-h[1] - 1 or None,
          h[2] + 1:-h[2] - 1 or None] = True
    peaks &= inner
    if exclude_zeros:
        zero = ndimage.maximum_filter((block == 0).astype(np.uint8), size=footprint) > 0
        peaks &= ~zero
    idx = np.argwhere(peaks)
    vals = z[peaks]
    if params.isolation > 0 and len(idx) and len(neighbours) > 1:
        from scipy.spatial import cKDTree

        scale = 1.0 / (params.isolation * h)            # isolation zone -> unit ball
        d, _ = cKDTree(neighbours * scale).query(idx * scale, k=2)
        isolated = d[:, 1] > 1.0                          # d[:, 0] is the spot itself
        idx, vals = idx[isolated], vals[isolated]
    order = np.argsort(vals)[::-1][: params.max_spots]
    return idx[order], vals[order], hp


def fit(hp: np.ndarray, idx: np.ndarray, voxel_um: Sequence[float],
        params: SpotParams) -> pd.DataFrame:
    """Batched 3D Gaussian fits around candidate centres.

    Parameters
    ----------
    hp : (Z, Y, X) float array
        Background-free block (from :func:`detect`).
    idx : (N, 3) int
        Candidate centres, at least ``half_width + 1`` from every face.
    voxel_um : (dz, dy, dx)
    params : SpotParams

    Returns
    -------
    DataFrame
        One row per converged fit: centre in voxel units of the block
        (``cz, cy, cx``), amplitude, background, sigmas and localisation
        uncertainties in um, ``snr`` (amplitude over residual SD) and ``ok``.
    """
    voxel = np.asarray(voxel_um, float)
    n = len(idx)
    cols = ["cz", "cy", "cx", "amp", "bg", "sz_um", "sy_um", "sx_um",
            "loc_z_um", "loc_y_um", "loc_x_um", "snr", "ok"]
    if n == 0:
        return pd.DataFrame(columns=cols)
    h = half_width(params, voxel)
    grids = np.meshgrid(*[np.arange(-hh, hh + 1) for hh in h], indexing="ij")
    off = np.stack([g.ravel() for g in grids], 1).astype(float)          # (P, 3)
    coords = idx[:, None, :] + off[None].astype(int)                    # (N, P, 3)
    V = hp[coords[..., 0], coords[..., 1], coords[..., 2]].astype(float)  # (N, P)
    s0 = np.maximum(_voxels(params.sigma_um, voxel), 0.5)
    s_max = params.max_width_factor * s0

    # parameters: A, mu(3) relative to the patch centre, s(3), B
    theta = np.empty((n, 8))
    theta[:, 4:7] = s0
    theta[:, 7] = np.percentile(V, 10, axis=1)
    centre = V[:, len(off) // 2]
    theta[:, 0] = np.maximum(centre - theta[:, 7], 1e-3)
    theta[:, 1:4] = 0.0
    lam = np.full(n, 1e-2)

    def model(t):
        q = (off[None] - t[:, None, 1:4]) / t[:, None, 4:7]              # (N, P, 3)
        g = np.exp(-0.5 * (q ** 2).sum(-1))
        return t[:, None, 7] + t[:, None, 0] * g, g, q

    f, g, q = model(theta)
    cost = ((f - V) ** 2).sum(1)
    for _ in range(params.iterations):
        A = theta[:, 0][:, None]
        J = np.empty((n, len(off), 8))
        J[..., 0] = g
        J[..., 1:4] = (A * g)[..., None] * q / theta[:, None, 4:7]
        J[..., 4:7] = (A * g)[..., None] * q ** 2 / theta[:, None, 4:7]
        J[..., 7] = 1.0
        r = f - V
        JtJ = np.einsum("npi,npj->nij", J, J)
        Jtr = np.einsum("npi,np->ni", J, r)
        diag = np.einsum("nii->ni", JtJ)
        lhs = JtJ + lam[:, None, None] * np.einsum("ni,ij->nij", diag + 1e-9, np.eye(8))
        try:
            step = -np.linalg.solve(lhs, Jtr[..., None])[..., 0]
        except np.linalg.LinAlgError:
            step = -np.stack([np.linalg.lstsq(l, j, rcond=None)[0]
                              for l, j in zip(lhs, Jtr)])
        trial = theta + step
        trial[:, 0] = np.maximum(trial[:, 0], 1e-6)
        trial[:, 4:7] = np.clip(trial[:, 4:7], 0.3, s_max)
        trial[:, 1:4] = np.clip(trial[:, 1:4], -h + 0.5, h - 0.5)
        f2, g2, q2 = model(trial)
        cost2 = ((f2 - V) ** 2).sum(1)
        better = cost2 < cost
        theta[better] = trial[better]
        f[better], g[better], q[better], cost[better] = f2[better], g2[better], \
            q2[better], cost2[better]
        lam = np.where(better, lam * 0.3, lam * 10.0)

    # localisation uncertainty from the final Jacobian
    A = theta[:, 0][:, None]
    J = np.empty((n, len(off), 8))
    J[..., 0] = g
    J[..., 1:4] = (A * g)[..., None] * q / theta[:, None, 4:7]
    J[..., 4:7] = (A * g)[..., None] * q ** 2 / theta[:, None, 4:7]
    J[..., 7] = 1.0
    dof = max(len(off) - 8, 1)
    res_var = cost / dof
    JtJ = np.einsum("npi,npj->nij", J, J)
    with np.errstate(all="ignore"):
        cov = np.linalg.pinv(JtJ) * res_var[:, None, None]
    loc = np.sqrt(np.clip(np.einsum("nii->ni", cov)[:, 1:4], 0, None)) * voxel
    sig_um = theta[:, 4:7] * voxel
    snr = theta[:, 0] / np.sqrt(np.maximum(res_var, 1e-12))
    ok = ((np.abs(theta[:, 1:4]) < h - 0.5).all(1)
          & (theta[:, 4:7] > 0.31).all(1) & (theta[:, 4:7] < s_max - 1e-6).all(1)
          & (loc <= params.max_loc_um).all(1) & np.isfinite(loc).all(1)
          & (theta[:, 0] > 0))
    centre_vox = idx + theta[:, 1:4]
    return pd.DataFrame({
        "cz": centre_vox[:, 0], "cy": centre_vox[:, 1], "cx": centre_vox[:, 2],
        "amp": theta[:, 0], "bg": theta[:, 7],
        "sz_um": sig_um[:, 0], "sy_um": sig_um[:, 1], "sx_um": sig_um[:, 2],
        "loc_z_um": loc[:, 0], "loc_y_um": loc[:, 1], "loc_x_um": loc[:, 2],
        "snr": snr, "ok": ok,
    })


def find_spots(block: np.ndarray, voxel_um: Sequence[float], origin_um: Sequence[float],
               params: SpotParams) -> pd.DataFrame:
    """Detect and fit the spots of one block; positions in um (shared frame).

    *origin_um* is the physical position of the block's first voxel.
    """
    idx, dog, hp = detect(block, voxel_um, params)
    res = fit(hp, idx, voxel_um, params)
    if len(res) == 0:
        return pd.DataFrame(columns=FIT_COLS)
    res = res[res["ok"]].copy()
    res["dog"] = dog[res.index.to_numpy()]
    pos = np.asarray(origin_um, float) + res[["cz", "cy", "cx"]].to_numpy(float) * \
        np.asarray(voxel_um, float)
    res["z_um"], res["y_um"], res["x_um"] = pos[:, 0], pos[:, 1], pos[:, 2]
    return res[FIT_COLS].reset_index(drop=True)


def width_filter(df: pd.DataFrame, tolerance: float = 0.3) -> pd.Series:
    """True for spots whose fitted sigmas lie within +-*tolerance* of the
    median of the table, per axis.

    Two spots closer than about three sigmas merge into one blob with a
    single maximum; no detection footprint separates them, but the fit sees
    a blob wider than the population along the line joining them, and the
    centre lands between the two.
    """
    if len(df) == 0:
        return pd.Series(dtype=bool)
    ok = pd.Series(True, index=df.index)
    for col in ("sz_um", "sy_um", "sx_um"):
        med = float(df[col].median())
        ok &= (df[col] > (1 - tolerance) * med) & (df[col] < (1 + tolerance) * med)
    return ok
