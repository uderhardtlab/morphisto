"""
src/channel_zshift.py
Z offset of one channel against another, read from point-like structures that
both channels record (granules, cross-talk of one dye into another channel,
chromocentres bleeding into a neighbour band).

Why not block matching
----------------------
On a confocal stack of stained cells, most structure two channels share is
biology: two membrane markers on the same cell, a cytoplasmic marker around a
nucleus.  A correlation of such blocks reads an apical enrichment of one marker
as a Z shift.  A point-like structure of sub-cell size sits at one place for
every channel that records it, so the Z difference of its images is optical.

Estimator
---------
At every trigger point (a punctum fitted in one channel, see
:func:`detect_puncta`), each channel's Z profile is read as the mean over a
small lateral core (radius ``core_um``) minus the mean over a ring around it
(``ring_um``).  The ring removes everything laterally wider than the punctum --
the cell body, a membrane sheet, a layer above or below -- which would
otherwise pull the profile towards wherever that channel's biology lies.  The
profiles of all triggers are averaged per channel and a Gaussian is fitted to
each mean (:func:`profile_centre`); the offset is the difference of the two
centres.

Both means are taken over the same points with the same sub-voxel phases, so
the half-voxel blur of rounding the triggers to voxels and the pixel locking
of 2 um planes cancel in the difference.  Different PSF widths do not move a
Gaussian centre.

Uncertainty
-----------
Neighbouring puncta share tissue, illumination and depth, so they are not
independent: the confidence interval resamples lateral tiles (``tile_um``)
with replacement (cluster bootstrap) and re-fits both means each time.

Planting
--------
:func:`plant_z_shift` moves a whole channel by a known sub-voxel distance along
Z (cubic B-spline, which shifts the first moment exactly), so the method's own
response and precision can be read on real data: plant, re-measure, take the
difference.

Coordinates are (z, y, x) in um with the first voxel centre at 0; a positive
offset means the channel's image lies at higher z than the reference's.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import ndimage, optimize

from chalign import spots as sp


# ----------------------------------------------------------------------------
# Planting a known shift
# ----------------------------------------------------------------------------

def _bspline3(x: np.ndarray) -> np.ndarray:
    """Cubic B-spline kernel."""
    a = np.abs(x)
    return np.where(a < 1, 2.0 / 3.0 - a ** 2 + 0.5 * a ** 3,
                    np.where(a < 2, (2.0 - a) ** 3 / 6.0, 0.0))


def plant_z_shift(volume: np.ndarray, shift_um: float, voxel_z_um: float) -> np.ndarray:
    """The volume with its content moved by *shift_um* towards higher z.

    Cubic B-spline interpolation along Z only: the spline reproduces linear
    functions, so the intensity-weighted Z centre of every structure moves by
    exactly the planted distance (whole planes are moved exactly).  The faces
    repeat the edge plane; negative overshoot is clipped to zero, as in the
    background-subtracted data.

    Parameters
    ----------
    volume : (Z, Y, X) array
    shift_um : float
        Distance (um); positive moves the content to higher z.
    voxel_z_um : float
        Plane spacing (um).

    Returns
    -------
    ndarray
        float32, same shape.
    """
    coef = ndimage.spline_filter1d(np.asarray(volume, np.float32), order=3, axis=0,
                                   mode="nearest", output=np.float32)
    s = float(shift_um) / float(voxel_z_um)
    t = np.arange(volume.shape[0]) - s            # sample positions of the output planes
    base = np.floor(t).astype(int)
    out = np.zeros(volume.shape, np.float32)
    last = volume.shape[0] - 1
    for m in (-1, 0, 1, 2):
        idx = np.clip(base + m, 0, last)
        w = _bspline3(t - (base + m)).astype(np.float32)
        out += w[:, None, None] * coef[idx]
    np.clip(out, 0.0, None, out=out)
    return out


# ----------------------------------------------------------------------------
# Profiles at trigger points
# ----------------------------------------------------------------------------

@dataclass
class ProfileSet:
    """Core and ring Z profiles of several channels at the same points.

    Attributes
    ----------
    core, ring : (C, N, L) float arrays
        Mean over the lateral core / ring per plane, ``L = 2 * half_planes + 1``
        planes centred on each point's nearest plane.
    points_um : (N, 3) array
        The points kept (z, y, x um).
    kept : (M,) bool array
        Which of the input points were kept (clear of the faces).
    half_planes : int
    voxel_z_um : float
    """

    core: np.ndarray
    ring: np.ndarray
    points_um: np.ndarray
    kept: np.ndarray
    half_planes: int
    voxel_z_um: float

    @property
    def punctate(self) -> np.ndarray:
        """Core minus ring: the part of each profile narrower than the ring."""
        return self.core - self.ring

    def subset(self, select: np.ndarray) -> "ProfileSet":
        """The profiles of the points where *select* (N,) is True."""
        select = np.asarray(select, bool)
        return ProfileSet(self.core[:, select], self.ring[:, select],
                          self.points_um[select], self.kept.copy(),
                          self.half_planes, self.voxel_z_um)


def _disc_offsets(radius_lo: float, radius_hi: float, voxel_xy: float,
                  half: int) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    rr = np.hypot(yy, xx) * voxel_xy
    sel = (rr >= radius_lo) & (rr <= radius_hi)
    return yy[sel], xx[sel]


def punctate_profiles(
    volumes: Sequence[np.ndarray],
    points_um: np.ndarray,
    voxel_um: Sequence[float],
    half_planes: int = 4,
    core_um: float = 0.5,
    ring_um: tuple[float, float] = (1.4, 2.3),
) -> ProfileSet:
    """Z profiles of every channel at *points_um*: lateral core and ring means.

    Parameters
    ----------
    volumes : sequence of (Z, Y, X) arrays
        The channels, on one grid.
    points_um : (N, 3) array
        Trigger points (z, y, x um).
    voxel_um : (dz, dy, dx)
    half_planes : int
        Planes read above and below the point's nearest plane.
    core_um : float
        Radius of the core disc (um).
    ring_um : (inner, outer)
        Radii of the ring (um): wider than the punctum's image, narrow enough to
        sample the same cell.

    Returns
    -------
    ProfileSet
        Points whose box leaves the volume are dropped (``kept`` False).
    """
    vox = np.asarray(voxel_um, float)
    shape = np.asarray(volumes[0].shape)
    half_xy = int(np.ceil(ring_um[1] / vox[1]))
    pts = np.atleast_2d(np.asarray(points_um, float))
    idx = np.round(pts / vox).astype(int)
    reach = np.array([half_planes, half_xy, half_xy])
    kept = ((idx >= reach) & (idx < shape - reach)).all(1)
    idx = idx[kept]
    dz = np.arange(-half_planes, half_planes + 1)
    cy, cx = _disc_offsets(0.0, core_um, vox[1], half_xy)
    ry, rx = _disc_offsets(ring_um[0], ring_um[1], vox[1], half_xy)
    n, n_planes = len(idx), len(dz)
    core = np.empty((len(volumes), n, n_planes), np.float32)
    ring = np.empty((len(volumes), n, n_planes), np.float32)
    zi = idx[:, 0, None, None] + dz[None, :, None]
    for c, vol in enumerate(volumes):
        for out, oy, ox in ((core, cy, cx), (ring, ry, rx)):
            yi = idx[:, 1, None, None] + oy[None, None, :]
            xi = idx[:, 2, None, None] + ox[None, None, :]
            out[c] = vol[zi, yi, xi].mean(-1)
    return ProfileSet(core, ring, pts[kept], kept, int(half_planes), float(vox[0]))


# ----------------------------------------------------------------------------
# Centres and offsets
# ----------------------------------------------------------------------------

def _gauss(z, a, mu, s, b):
    return b + a * np.exp(-0.5 * ((z - mu) / s) ** 2)


def profile_centre(profile: np.ndarray, voxel_z_um: float) -> tuple[float, float, float]:
    """Centre, width and amplitude of a Gaussian bump (or dip) on a Z profile.

    The profile's planes are centred on 0 (``(i - L // 2) * voxel_z_um``).
    A dip (negative amplitude) is fitted as such: a structure one channel
    excludes, e.g. a protein absent from chromocentres.

    Returns
    -------
    (centre_um, sigma_um, amplitude)
        NaN when nothing can be fitted or the centre leaves the profile.
    """
    nan = (float("nan"),) * 3
    p = np.asarray(profile, float)
    if not np.all(np.isfinite(p)) or np.ptp(p) == 0:
        return nan
    half = len(p) // 2
    z = (np.arange(len(p)) - half) * float(voxel_z_um)
    dev = p - np.median(p)
    sign = 1.0 if dev[max(half - 1, 0):half + 2].sum() >= 0 else -1.0
    q = sign * p
    span = float(z[-1] - z[0])
    p0 = [float(q.max() - q.min()), float(z[np.argmax(q)]), float(voxel_z_um),
          float(q.min())]
    try:
        par, _ = optimize.curve_fit(
            _gauss, z, q, p0=p0, maxfev=20000,
            bounds=([0.0, z[0], 0.25 * voxel_z_um, -np.inf],
                    [np.inf, z[-1], 2.0 * span, np.inf]))
    except (RuntimeError, ValueError):
        return nan
    a, mu, s, _ = par
    if a <= 0 or not z[0] < mu < z[-1]:
        return nan
    return float(mu), float(s), float(sign * a)


def _tiles(points_um: np.ndarray, tile_um: float) -> np.ndarray:
    ty = np.floor(points_um[:, 1] / tile_um).astype(int)
    tx = np.floor(points_um[:, 2] / tile_um).astype(int)
    return ty * 100000 + tx


def zshift(
    profiles: ProfileSet,
    reference: int,
    channel: int,
    tile_um: float = 92.0,
    n_boot: int = 500,
    seed: int = 0,
) -> dict:
    """Z offset of *channel* against *reference* from their punctate profiles.

    Parameters
    ----------
    profiles : ProfileSet
    reference, channel : int
        Indices into the channels of *profiles*.
    tile_um : float
        Lateral tile of the cluster bootstrap.
    n_boot : int
        Bootstrap resamples (0: no interval).
    seed : int

    Returns
    -------
    dict
        ``dz_um`` (channel centre minus reference centre), ``lo_um`` / ``hi_um``
        (95% percentile interval), ``se_um``, ``n`` points, ``n_tiles``, and per
        channel the fitted ``ref_sigma_um`` / ``mov_sigma_um`` and amplitudes.
    """
    punct = profiles.punctate
    ref, mov = punct[reference], punct[channel]
    vz = profiles.voxel_z_um
    n = ref.shape[0]
    out = {"n": int(n), "n_tiles": 0, "dz_um": np.nan, "lo_um": np.nan, "hi_um": np.nan,
           "se_um": np.nan, "ref_sigma_um": np.nan, "mov_sigma_um": np.nan,
           "ref_amp": np.nan, "mov_amp": np.nan}
    if n == 0:
        return out
    c_ref, s_ref, a_ref = profile_centre(ref.mean(0), vz)
    c_mov, s_mov, a_mov = profile_centre(mov.mean(0), vz)
    out.update(dz_um=c_mov - c_ref, ref_sigma_um=s_ref, mov_sigma_um=s_mov,
               ref_amp=a_ref, mov_amp=a_mov)
    tiles = _tiles(profiles.points_um, tile_um)
    _, inverse = np.unique(tiles, return_inverse=True)
    n_tiles = int(inverse.max()) + 1
    out["n_tiles"] = n_tiles
    if n_boot <= 0 or n_tiles < 2:
        return out
    # per-tile sums: a resample of tiles is a weighted sum of these
    counts = np.bincount(inverse, minlength=n_tiles).astype(float)
    sum_ref = np.zeros((n_tiles, ref.shape[1]))
    sum_mov = np.zeros((n_tiles, mov.shape[1]))
    np.add.at(sum_ref, inverse, ref)
    np.add.at(sum_mov, inverse, mov)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(int(n_boot)):
        w = np.bincount(rng.integers(n_tiles, size=n_tiles), minlength=n_tiles)
        total = float(w @ counts)
        d = profile_centre(w @ sum_mov / total, vz)[0] - profile_centre(w @ sum_ref / total, vz)[0]
        if np.isfinite(d):
            draws.append(d)
    if len(draws) >= 10:
        out["lo_um"], out["hi_um"] = (float(v) for v in np.percentile(draws, [2.5, 97.5]))
        out["se_um"] = float(np.std(draws, ddof=1))
    return out


def zshift_by(
    profiles: ProfileSet,
    reference: int,
    channel: int,
    groups: np.ndarray,
    **kwargs,
) -> pd.DataFrame:
    """:func:`zshift` per group of points (depth bands, field quadrants).

    Parameters
    ----------
    groups : (N,) array
        One label per point of *profiles*.
    **kwargs
        Passed to :func:`zshift`.

    Returns
    -------
    DataFrame
        One row per group (sorted), the :func:`zshift` fields as columns.
    """
    groups = np.asarray(groups)
    rows = {g: zshift(profiles.subset(groups == g), reference, channel, **kwargs)
            for g in np.unique(groups)}
    return pd.DataFrame.from_dict(rows, orient="index")


# ----------------------------------------------------------------------------
# Trigger points
# ----------------------------------------------------------------------------

def detect_puncta(
    volume: np.ndarray,
    voxel_um: Sequence[float],
    sigma_um: tuple[float, float, float] = (1.5, 0.6, 0.6),
    threshold: float = 6.0,
    background_um: float = 6.0,
    max_width_um: float = 1.0,
    min_snr: float = 8.0,
    tile: int = 256,
    workers: int | None = None,
) -> pd.DataFrame:
    """Compact puncta of one channel, fitted at sub-voxel precision.

    ``chalign.spots`` detection (DoG maxima, isolated from other maxima) and
    3D Gaussian fits, tile by tile; zero voxels count as data (the background
    is subtracted to zero, not padded).  Kept: lateral widths below
    *max_width_um* and SNR above *min_snr*.

    Returns
    -------
    DataFrame
        ``z_um, y_um, x_um``, ``amp``, ``snr``, fitted widths ``sz_um, sy_um,
        sx_um``, ``loc_z_um`` and ``isolation``: 1 minus the ring over the core
        at the punctum's plane (1 = nothing around it, 0 = part of a larger
        bright structure).
    """
    vox = np.asarray(voxel_um, float)
    params = sp.SpotParams(sigma_um=tuple(float(v) for v in sigma_um),
                           background_um=background_um, threshold=threshold,
                           max_spots=100000, max_loc_um=1.0)
    pad = int(np.ceil(3 * max(sigma_um[1:]) / vox[1])) + 4
    shape = volume.shape

    def run(start):
        y, x = start
        y0, x0 = max(y - pad, 0), max(x - pad, 0)
        y1, x1 = min(y + tile + pad, shape[1]), min(x + tile + pad, shape[2])
        block = np.asarray(volume[:, y0:y1, x0:x1])
        if block.max() == block.min():
            return None
        idx, dog, hp = sp.detect(block, vox, params, exclude_zeros=False)
        fit = sp.fit(hp, idx, vox, params)
        if len(fit) == 0:
            return None
        fit = fit[fit["ok"]].copy()
        fit["z_um"] = fit["cz"] * vox[0]
        fit["y_um"] = (y0 + fit["cy"]) * vox[1]
        fit["x_um"] = (x0 + fit["cx"]) * vox[2]
        inside = ((fit["y_um"] >= y * vox[1]) & (fit["y_um"] < (y + tile) * vox[1])
                  & (fit["x_um"] >= x * vox[2]) & (fit["x_um"] < (x + tile) * vox[2]))
        return fit[inside]

    starts = [(y, x) for y in range(0, shape[1], tile) for x in range(0, shape[2], tile)]
    n_workers = workers or max(1, min(32, (os.cpu_count() or 4) // 2))
    with ThreadPoolExecutor(n_workers) as pool:
        parts = [p for p in pool.map(run, starts) if p is not None and len(p)]
    cols = ["z_um", "y_um", "x_um", "amp", "snr", "sz_um", "sy_um", "sx_um", "loc_z_um"]
    if not parts:
        return pd.DataFrame(columns=cols + ["isolation"])
    found = pd.concat(parts, ignore_index=True)
    found = found[(found["sy_um"] < max_width_um) & (found["sx_um"] < max_width_um)
                  & (found["snr"] > min_snr)][cols].reset_index(drop=True)
    prof = punctate_profiles([volume], found[["z_um", "y_um", "x_um"]].to_numpy(), vox,
                             half_planes=0)
    isolation = np.full(len(found), np.nan)
    core, ring = prof.core[0, :, 0], prof.ring[0, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        isolation[prof.kept] = np.where(core > 0, 1.0 - ring / core, np.nan)
    found["isolation"] = isolation
    return found
