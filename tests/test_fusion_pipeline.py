"""
tests/test_fusion_pipeline.py
Unit tests for the dataset registration / fusion library (src/fusion_pipeline.py).

Covers the pieces the general fusion notebook relies on:

- flatten_affine: composite of linear stages collapses to one affine that
  maps points identically; a B-spline stage makes it refuse.
- landmark_transform: recovers a known similarity from paired points.
- transform registry: save / list / load / delete round-trip with metadata.
- fuse_channels_to_ims: copy-through and transformed channels, from one
  file and from two files, land on the reference grid; copy-through of a
  foreign grid is refused.
- refine_local with the correlation metric recovers a small known shift.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import SimpleITK as sitk  # noqa: E402

import fusion_pipeline as fp  # noqa: E402
from ims_writer import read_geometry, write_ims  # noqa: E402

VOXEL = (4.0, 2.0, 2.0)  # (z, y, x) um


def _blob_volume(shape_zyx, centres, sigma=3.0, amplitude=3000.0):
    """Sum of Gaussian blobs (voxel units) on a low background."""
    Z, Y, X = shape_zyx
    zz, yy, xx = np.meshgrid(np.arange(Z), np.arange(Y), np.arange(X),
                             indexing="ij")
    vol = np.full(shape_zyx, 100.0, np.float32)
    for cz, cy, cx in centres:
        d2 = ((zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2)
        vol += amplitude * np.exp(-d2 / (2 * sigma ** 2))
    return vol


def _translation(shift_xyz_um):
    t = sitk.AffineTransform(3)
    t.SetTranslation(tuple(float(v) for v in shift_xyz_um))
    return t


# ----------------------------------------------------------------------------
# Transforms
# ----------------------------------------------------------------------------

class TestFlattenAffine:
    def test_matches_composite(self):
        a = sitk.AffineTransform(3)
        a.SetMatrix((np.eye(3) * 1.05 + np.array([[0, .1, 0], [0, 0, 0],
                                                  [.05, 0, 0]])).ravel())
        a.SetTranslation((5.0, -3.0, 2.0))
        a.SetCenter((10.0, 20.0, 30.0))
        b = sitk.Euler3DTransform()
        b.SetRotation(0.1, 0.2, 0.3)
        b.SetTranslation((1.0, 2.0, 3.0))
        b.SetCenter((3.0, 2.0, 1.0))
        c = sitk.TranslationTransform(3, (0.5, 0.25, -1.0))
        comp = sitk.CompositeTransform(3)
        for t in (a, b, c):
            comp.AddTransform(t)
        flat = fp.flatten_affine(comp)
        assert isinstance(flat, sitk.AffineTransform)
        rng = np.random.default_rng(0)
        for p in rng.uniform(-50, 50, size=(5, 3)):
            npt.assert_allclose(flat.TransformPoint(tuple(p)),
                                comp.TransformPoint(tuple(p)), atol=1e-9)

    def test_nested_composite(self):
        inner = sitk.CompositeTransform(3)
        inner.AddTransform(_translation((1, 0, 0)))
        inner.AddTransform(_translation((0, 2, 0)))
        outer = sitk.CompositeTransform(3)
        outer.AddTransform(inner)
        outer.AddTransform(_translation((0, 0, 3)))
        flat = fp.flatten_affine(outer)
        npt.assert_allclose(flat.TransformPoint((0.0, 0.0, 0.0)), (1, 2, 3))

    def test_bspline_refused(self):
        img = sitk.Image(8, 8, 8, sitk.sitkFloat32)
        bs = sitk.BSplineTransformInitializer(img, [2, 2, 2])
        comp = sitk.CompositeTransform(3)
        comp.AddTransform(_translation((1, 1, 1)))
        comp.AddTransform(bs)
        assert fp.flatten_affine(comp) is None
        assert fp.transform_summary(comp)["linear"] is False

    def test_summary_reports_parts(self):
        t = sitk.Similarity3DTransform()
        t.SetScale(1.03)
        t.SetTranslation((3.0, 4.0, 0.0))
        s = fp.transform_summary(t)
        assert s["linear"] and not s["mirrored"]
        assert abs(s["scale"] - 1.03) < 1e-6
        assert abs(s["shift_um"] - 5.0) < 1e-6


class TestLandmarkTransform:
    def test_recovers_similarity(self):
        rng = np.random.default_rng(1)
        fixed = rng.uniform(0, 1000, size=(8, 3))          # (z, y, x)
        truth = sitk.Similarity3DTransform()
        truth.SetRotation((0.0, 0.0, 1.0), 0.2)
        truth.SetScale(0.97)
        truth.SetTranslation((30.0, -20.0, 10.0))
        moving = np.array([truth.TransformPoint(tuple(p[::-1]))[::-1]
                           for p in fixed])
        tx, rms, scale = fp.landmark_transform(fixed, moving)
        assert rms < 1e-6
        assert abs(scale - 0.97) < 1e-6
        errs = fp.landmark_error_um(tx, fixed, moving)
        assert errs.max() < 1e-6


# ----------------------------------------------------------------------------
# Registry
# ----------------------------------------------------------------------------

class TestRegistry:
    def test_roundtrip(self, tmp_path):
        ref = tmp_path / "reference.ims"
        ref.touch()
        t = _translation((1.0, 2.0, 3.0))
        pts_f = np.arange(12, dtype=float).reshape(4, 3)
        pts_m = pts_f + 1.0
        meta = {"moving_path": tmp_path / "moving.ims", "moving_channel": 2,
                "ref_channel": 0, "moving_voxel_ratio": (1.0, 1.0, 1.0),
                "log": ["round 1: 4 pairs"]}
        rec = fp.save_transform(ref, "mov ch2 -> ch0", t, meta, pts_f, pts_m)
        assert rec["name"] == "mov ch2 to ch0"
        assert rec["n_landmarks"] == 4
        assert rec["summary"]["linear"] is True
        assert fp.registry_dir(ref) == tmp_path / "reference_registration"

        listed = fp.list_transforms(ref)
        assert [r["name"] for r in listed] == ["mov ch2 to ch0"]
        assert listed[0]["moving_channel"] == 2
        assert listed[0]["moving_path"] == str(tmp_path / "moving.ims")

        t2, f2, m2, meta2 = fp.load_transform(ref, "mov ch2 -> ch0")
        npt.assert_allclose(t2.TransformPoint((0.0, 0.0, 0.0)), (1, 2, 3))
        npt.assert_array_equal(f2, pts_f)
        npt.assert_array_equal(m2, pts_m)
        assert meta2["log"] == ["round 1: 4 pairs"]

        # overwrite keeps a single entry; delete removes every file
        fp.save_transform(ref, "mov ch2 -> ch0", t, meta)
        assert len(fp.list_transforms(ref)) == 1
        fp.delete_transform(ref, "mov ch2 -> ch0")
        assert fp.list_transforms(ref) == []
        assert not any(fp.registry_dir(ref).iterdir())

    def test_safe_name(self):
        assert fp.safe_name("a/b:c*d") == "a_b_c_d"
        assert fp.safe_name("   ") == "transform"
        assert fp.safe_name("x  ->  y") == "x to y"

    def test_default_name(self):
        n = fp.default_transform_name("D:/data/round2.ims", 1, "CD3", 0, "DAPI")
        assert n == "round2 ch1 CD3 to ch0 DAPI"


# ----------------------------------------------------------------------------
# Fusion
# ----------------------------------------------------------------------------

@pytest.fixture
def blob_file(tmp_path):
    """Two-channel file: channel 1 is channel 0 shifted by +3 voxels in x."""
    shape = (16, 40, 48)
    ch0 = _blob_volume(shape, [(8, 20, 20), (5, 10, 30), (11, 30, 12)])
    ch1 = np.roll(ch0, 3, axis=2)
    ch1[..., :3] = 100.0
    vol = np.stack([ch0, ch1]).astype(np.uint16)
    path = tmp_path / "pair.ims"
    write_ims(path, vol, voxel_um=VOXEL, channel_names=["A", "A shifted"])
    return path, vol


class TestFuseChannels:
    def test_same_file_transformed_channel_lands_on_reference(
            self, blob_file, tmp_path):
        path, vol = blob_file
        # reference point x corresponds to moving point x + 3 voxels in x
        tx = _translation((3 * VOXEL[2], 0.0, 0.0))
        out = fp.fuse_channels_to_ims(
            path,
            [fp.FusionChannel(path, 0),
             fp.FusionChannel(path, 1, transform=tx, name="A aligned"),
             fp.FusionChannel(path, 1)],
            tmp_path / "fused.ims", slab_z=4)
        g = read_geometry(out)
        assert g.channel_names == ["A", "A aligned", "A shifted"]
        assert tuple(g.shape_zyx) == vol.shape[1:]
        npt.assert_allclose(g.voxel_um, VOXEL)
        ref, _, _ = fp.load_level(out, 0, 0)
        aligned, _, _ = fp.load_level(out, 0, 1)
        raw, _, _ = fp.load_level(out, 0, 2)
        npt.assert_array_equal(ref, vol[0])
        npt.assert_array_equal(raw, vol[1])
        # interior agrees with the reference to interpolation rounding
        inner = (slice(None), slice(None), slice(0, 44))
        diff = np.abs(aligned[inner].astype(float) - vol[0][inner])
        assert np.percentile(diff, 99) <= 1.0
        # and disagrees with the unaligned channel where the blobs are
        assert np.abs(raw.astype(float) - vol[0]).max() > 1000

    def test_two_files_and_copy_through_refusal(self, blob_file, tmp_path):
        ref_path, vol = blob_file
        # second file: coarser grid holding the same blobs (same physical
        # width, so sigma halves in voxels), plus a uint8 channel
        mov = _blob_volume((8, 20, 24), [(4, 10, 10), (2.5, 5, 15), (5.5, 15, 6)],
                           sigma=1.5)
        mov8 = (mov / mov.max() * 255).astype(np.uint8)
        mov_path = tmp_path / "other.ims"
        write_ims(mov_path, mov.astype(np.uint16), voxel_um=(8.0, 4.0, 4.0),
                  channel_names=["B"])
        mov8_path = tmp_path / "other8.ims"
        write_ims(mov8_path, mov8, voxel_um=(8.0, 4.0, 4.0),
                  channel_names=["B8"])

        with pytest.raises(ValueError, match="copy-through"):
            fp.fuse_channels_to_ims(ref_path, [fp.FusionChannel(mov_path, 0)],
                                    tmp_path / "bad.ims")

        # both level-0 frames anchor their first voxel centre at 0, so the
        # same physical content means an identity map
        tx = sitk.AffineTransform(3)
        out = fp.fuse_channels_to_ims(
            ref_path,
            [fp.FusionChannel(ref_path, 0),
             fp.FusionChannel(mov_path, 0, transform=tx),
             fp.FusionChannel(mov8_path, 0, transform=tx, name="B8 up")],
            tmp_path / "fused2.ims", slab_z=4)
        g = read_geometry(out)
        assert g.channel_names == ["A", "B", "B8 up"]
        a, _, _ = fp.load_level(out, 0, 0)
        b, _, _ = fp.load_level(out, 0, 1)
        b8, _, _ = fp.load_level(out, 0, 2)
        def _corr(x, y):
            x = x.astype(float).ravel() - x.mean()
            y = y.astype(float).ravel() - y.mean()
            return float(x @ y / np.sqrt((x @ x) * (y @ y)))

        # the coarse blobs land on the reference blobs ...
        assert _corr(a, b) > 0.95
        assert _corr(a, b8) > 0.95
        # ... and the match is specific to the position
        assert _corr(np.roll(a, (4, 4), axis=(1, 2)), b) < 0.9
        assert b8.max() > 60000                    # uint8 promoted to uint16
        assert b8.max() > 60000                    # uint8 promoted to uint16

    def test_legacy_wrapper(self, blob_file, tmp_path):
        path, vol = blob_file
        tx = _translation((3 * VOXEL[2], 0.0, 0.0))
        out = fp.fuse_to_ims(path, path, tx, tmp_path / "legacy.ims",
                             ls_channels=[0], ct_channel_name="moved")
        g = read_geometry(out)
        assert g.channel_names == ["A", "moved"]


# ----------------------------------------------------------------------------
# Full-resolution blocks
# ----------------------------------------------------------------------------

class TestBlocks:
    def test_read_block_clips_and_places(self, blob_file):
        path, vol = blob_file
        block, voxel, origin = fp.read_block(path, 0, 0, (2, 10, -5), (5, 100, 8))
        npt.assert_array_equal(block, vol[0][2:5, 10:40, 0:8])
        npt.assert_allclose(voxel, VOXEL)
        npt.assert_allclose(origin, (2 * VOXEL[0], 10 * VOXEL[1], 0.0))
        empty, _, _ = fp.read_block(path, 0, 0, (20, 0, 0), (25, 5, 5))
        assert empty.size == 0

    def test_full_res_patch_matches_fusion(self, blob_file):
        path, vol = blob_file
        tx = _translation((3 * VOXEL[2], 0.0, 0.0))
        p = fp.full_res_patch(path, 0, path, 1, tx, centre_um=(32, 40, 40),
                              size_um=(16, 20, 20))
        assert p is not None and p["ref"].shape == p["mov"].shape
        inner = (slice(1, -1), slice(1, -1), slice(1, -1))
        assert np.percentile(np.abs(p["ref"][inner] - p["mov"][inner]), 99) <= 1.0
        assert fp.full_res_patch(path, 0, path, 1, tx, centre_um=(500, 40, 40),
                                 size_um=(16, 20, 20)) is None

    def test_residual_shift(self, blob_file):
        path, vol = blob_file
        tx = _translation((3 * VOXEL[2] - 2.0, 0.0, 0.0))     # 2 um short in x
        p = fp.full_res_patch(path, 0, path, 1, tx, centre_um=(32, 40, 40),
                              size_um=(24, 40, 40))
        r = fp.residual_shift(p["ref"], p["mov"], p["voxel"], metric="correlation")
        assert abs(r["shift_um"][2] - 2.0) < 0.4
        assert abs(r["shift_um"][0]) < 0.4 and abs(r["shift_um"][1]) < 0.4
        assert r["metric_after"] <= r["metric_before"] and r["gain"] >= 0
        extent = np.array(p["ref"].shape) * np.array(p["voxel"])
        assert r["reliable"] and r["max_shift_um"] == extent.min() / 4.0
        # a cap below the true residual marks the result unreliable
        r2 = fp.residual_shift(p["ref"], p["mov"], p["voxel"], metric="correlation",
                               max_shift_um=1.0)
        assert not r2["reliable"]


# ----------------------------------------------------------------------------
# Local refinement, same polarity
# ----------------------------------------------------------------------------

class TestRefineLocalCorrelation:
    def test_recovers_shift(self):
        shape = (20, 40, 40)
        fixed_np = _blob_volume(shape, [(10, 20, 20), (6, 12, 28), (14, 28, 10)],
                                sigma=2.5)
        # moving = fixed shifted by +2 voxels in x -> moving(x + 2dx) = fixed(x)
        moving_np = np.roll(fixed_np, 2, axis=2)
        voxel = (2.0, 2.0, 2.0)
        fixed = fp.to_sitk(fixed_np, voxel)
        moving = fp.to_sitk(moving_np, voxel)
        roi = np.ones(shape, bool)
        identity = sitk.AffineTransform(3)
        tx, info = fp.refine_local(fixed, moving, identity, roi,
                                   model="rigid", metric="correlation",
                                   iterations=100, max_step_um=2.0,
                                   log=lambda *_: None)
        shift = np.array(tx.TransformPoint((0.0, 0.0, 0.0)))
        npt.assert_allclose(shift, (4.0, 0.0, 0.0), atol=0.5)
        assert info["rotation_deg"] < 1.0

    def test_unknown_metric(self):
        img = fp.to_sitk(np.zeros((4, 4, 4), np.float32), (1, 1, 1))
        with pytest.raises(ValueError, match="unknown metric"):
            fp.refine_local(img, img, sitk.AffineTransform(3),
                            np.ones((4, 4, 4), bool), metric="nope")
