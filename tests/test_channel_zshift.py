"""
tests/test_channel_zshift.py
Z offset of one channel against another from point-like structures both record
(src/channel_zshift.py): punctate (core minus ring) Z profiles at trigger points,
their Gaussian centres, tile-bootstrap confidence intervals, a planted sub-voxel
shift, on synthetic granules at the LSM 880 voxel size.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import channel_zshift as cz  # noqa: E402

VOXEL = (2.0, 0.4613, 0.4613)            # Z 2 um, XY 0.46 um, as on the LSM 880
SHAPE = (40, 360, 360)


def _granules(n: int, seed: int) -> np.ndarray:
    """Granule centres (um) at continuous positions, clear of the faces."""
    rng = np.random.default_rng(seed)
    extent = (np.array(SHAPE) - 1) * np.array(VOXEL)
    lo = np.array([12.0, 6.0, 6.0])
    return lo + rng.random((n, 3)) * (extent - 2 * lo)


def _render(points_um: np.ndarray, sigma_um, amplitude: float = 60.0,
            shift_z_um: float = 0.0) -> np.ndarray:
    """Anisotropic Gaussians sampled on the voxel grid (content at z + shift)."""
    vol = np.zeros(SHAPE, np.float64)
    vox = np.array(VOXEL)
    sig = np.asarray(sigma_um, float)
    half = np.ceil(4 * sig / vox).astype(int)
    for p in points_um + np.array([shift_z_um, 0.0, 0.0]):
        c = np.round(p / vox).astype(int)
        lo, hi = np.maximum(c - half, 0), np.minimum(c + half + 1, SHAPE)
        grids = np.meshgrid(*[np.arange(a, b) * v for a, b, v in zip(lo, hi, vox)],
                            indexing="ij")
        g = np.exp(-0.5 * sum(((x - q) / s) ** 2 for x, q, s in zip(grids, p, sig)))
        vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] += amplitude * g
    return vol


def _noisy(vol: np.ndarray, background: float, seed: int) -> np.ndarray:
    """Poisson noise on a flat background, background subtracted and clipped at 0."""
    rng = np.random.default_rng(seed)
    return np.clip(rng.poisson(vol + background) - background, 0, None).astype(np.float32)


@pytest.fixture(scope="module")
def pair():
    """Channel B records channel A's granules 0.6 um higher, with a wider PSF."""
    pts = _granules(400, seed=1)
    a = _noisy(_render(pts, (1.2, 0.4, 0.4)), 2.0, seed=2)
    b = _noisy(_render(pts, (1.7, 0.5, 0.5), amplitude=30.0, shift_z_um=0.6), 2.0, seed=3)
    return pts, a, b


# ---------------------------------------------------------------- planting


def test_plant_z_shift_moves_the_centroid_by_the_planted_amount():
    pts = _granules(30, seed=4)
    vol = _render(pts, (1.4, 0.4, 0.4)).astype(np.float32)
    z = np.arange(SHAPE[0]) * VOXEL[0]

    def centroid(v):
        w = v.sum((1, 2))
        return float((w * z).sum() / w.sum())

    for shift in (0.5, 1.0, 2.0, -1.0):
        moved = cz.plant_z_shift(vol, shift, VOXEL[0])
        assert moved.dtype == np.float32 and moved.shape == vol.shape
        assert moved.min() >= 0.0
        assert centroid(moved) - centroid(vol) == pytest.approx(shift, abs=0.02)


def test_plant_z_shift_by_whole_planes_is_exact():
    vol = np.random.default_rng(0).random(SHAPE).astype(np.float32)
    moved = cz.plant_z_shift(vol, 4.0, VOXEL[0])
    np.testing.assert_allclose(moved[2:], vol[:-2], atol=1e-5)


# ---------------------------------------------------------------- profiles


@pytest.mark.parametrize("mu", [-1.3, -0.5, 0.0, 0.37, 0.9])
def test_profile_centre_recovers_a_sampled_gaussian(mu):
    z = (np.arange(9) - 4) * VOXEL[0]
    profile = 3.0 + 50.0 * np.exp(-0.5 * ((z - mu) / 2.4) ** 2)
    centre, sigma, amplitude = cz.profile_centre(profile, VOXEL[0])
    assert centre == pytest.approx(mu, abs=1e-3)
    assert sigma == pytest.approx(2.4, abs=1e-3)
    assert amplitude == pytest.approx(50.0, rel=1e-3)


def test_profile_centre_of_a_dip_is_the_dip():
    z = (np.arange(9) - 4) * VOXEL[0]
    profile = -2.0 * np.exp(-0.5 * ((z - 0.8) / 2.0) ** 2)
    centre, _, amplitude = cz.profile_centre(profile, VOXEL[0])
    assert centre == pytest.approx(0.8, abs=1e-3)
    assert amplitude < 0


def test_profile_centre_of_noise_is_nan():
    centre, sigma, amplitude = cz.profile_centre(np.zeros(9), VOXEL[0])
    assert np.isnan(centre) and np.isnan(sigma) and np.isnan(amplitude)


def test_punctate_profiles_drop_points_too_close_to_the_faces(pair):
    pts, a, b = pair
    edge = np.array([[1.0, 50.0, 50.0], [40.0, 0.5, 50.0], [40.0, 50.0, 50.0]])
    prof = cz.punctate_profiles([a, b], edge, VOXEL)
    assert prof.kept.tolist() == [False, False, True]
    assert prof.core.shape == (2, 1, 2 * prof.half_planes + 1)


def test_ring_subtraction_removes_a_laterally_extended_layer(pair):
    """A bright layer above every granule in B alone must not pull B's centre."""
    pts, a, b = pair
    layered = b.copy()
    for p in pts:
        z, y, x = np.round(p / np.array(VOXEL)).astype(int)
        layered[z + 2, y - 12:y + 13, x - 12:x + 13] += 15.0
    prof = cz.punctate_profiles([a, layered], pts, VOXEL)
    est = cz.zshift(prof, reference=0, channel=1, n_boot=100)
    assert est["dz_um"] == pytest.approx(0.6, abs=0.12)
    raw = cz.profile_centre(prof.core[1].mean(0), VOXEL[0])[0] \
        - cz.profile_centre(prof.core[0].mean(0), VOXEL[0])[0]
    assert raw > est["dz_um"] + 0.5          # without the ring the layer wins


# ---------------------------------------------------------------- estimates


def test_zshift_recovers_the_shift_with_a_covering_interval(pair):
    pts, a, b = pair
    prof = cz.punctate_profiles([a, b], pts, VOXEL)
    est = cz.zshift(prof, reference=0, channel=1, n_boot=300, seed=0)
    assert est["n"] == int(prof.kept.sum())
    assert est["dz_um"] == pytest.approx(0.6, abs=0.08)
    assert est["lo_um"] <= 0.6 <= est["hi_um"]
    assert est["hi_um"] - est["lo_um"] < 0.3
    back = cz.zshift(prof, reference=1, channel=0, n_boot=50)
    assert back["dz_um"] == pytest.approx(-est["dz_um"], abs=1e-9)


def test_zshift_of_unshifted_channels_covers_zero(pair):
    pts, a, _ = pair
    a2 = _noisy(_render(pts, (1.7, 0.5, 0.5), amplitude=30.0), 2.0, seed=7)
    prof = cz.punctate_profiles([a, a2], pts, VOXEL)
    est = cz.zshift(prof, reference=0, channel=1, n_boot=300)
    assert est["lo_um"] <= 0.0 <= est["hi_um"]
    assert abs(est["dz_um"]) < 0.08


def test_zshift_by_groups_gives_one_row_per_group(pair):
    pts, a, b = pair
    prof = cz.punctate_profiles([a, b], pts, VOXEL)
    groups = np.where(prof.points_um[:, 2] < 80.0, "left", "right")
    table = cz.zshift_by(prof, 0, 1, groups, n_boot=50)
    assert list(table.index) == ["left", "right"]
    assert set(table.columns) >= {"dz_um", "lo_um", "hi_um", "n"}
    assert table["n"].sum() == int(prof.kept.sum())
    assert np.allclose(table["dz_um"], 0.6, atol=0.15)


def test_planted_shift_is_recovered_on_top_of_the_measured_one(pair):
    """The validation the NA13 report uses: plant, re-measure, take the difference."""
    pts, a, b = pair
    base = cz.zshift(cz.punctate_profiles([a, b], pts, VOXEL), 0, 1, n_boot=50)
    planted = cz.plant_z_shift(b, 1.0, VOXEL[0])
    moved = cz.zshift(cz.punctate_profiles([a, planted], pts, VOXEL), 0, 1, n_boot=50)
    assert moved["dz_um"] - base["dz_um"] == pytest.approx(1.0, abs=0.06)


# ---------------------------------------------------------------- triggers


def test_detect_puncta_finds_the_granules_at_sub_voxel_precision(pair):
    pts, a, _ = pair
    found = cz.detect_puncta(a, VOXEL, sigma_um=(1.2, 0.4, 0.4), max_width_um=1.0)
    assert isinstance(found, pd.DataFrame)
    assert {"z_um", "y_um", "x_um", "snr", "isolation"} <= set(found.columns)
    from scipy.spatial import cKDTree

    d, j = cKDTree(pts).query(found[["z_um", "y_um", "x_um"]].to_numpy(), k=1)
    hit = d < 1.0
    assert hit.mean() > 0.9 and hit.sum() > 0.6 * len(pts)
    dz = found["z_um"].to_numpy()[hit] - pts[j[hit], 0]
    assert abs(np.median(dz)) < 0.05 and np.median(np.abs(dz)) < 0.2
