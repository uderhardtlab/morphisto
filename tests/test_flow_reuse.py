"""
tests/test_flow_reuse.py
Network-output reuse for the hyperparameter grid (src/nuclei_segmentation.py):
stored flows are reused only for identical settings, and smoothing them
afterwards reproduces Cellpose's flow3D_smooth.  (Mask identity against full
Cellpose runs was verified on GPU: 4/4 combinations voxel-identical.)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import numpy.testing as npt
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import nuclei_segmentation as ns  # noqa: E402


def test_flows_reused_only_for_same_settings(tmp_path):
    rng = np.random.default_rng(0)
    dP = rng.random((3, 6, 16, 16)).astype(np.float32)
    cp = rng.random((6, 16, 16)).astype(np.float32)
    sig = ns.flow_signature(file="a.ims", channel=1, normalize={"lowhigh": [3.0, 65.0]},
                            diameter=0, anisotropy=2.6, shape=[6, 16, 16])
    path = ns.save_flows(tmp_path / ("a" + ns.GRID_FLOWS_SUFFIX), dP, cp, sig)
    got = ns.load_flows(path, sig)
    assert got is not None
    npt.assert_array_equal(got[0], dP)
    npt.assert_array_equal(got[1], cp)
    for changed in ({"channel": 2}, {"normalize": {"lowhigh": [3.0, 81.0]}},
                    {"anisotropy": 2.0}, {"file": "a_crop.ims"}):
        assert ns.load_flows(path, {**sig, **changed}) is None
    assert ns.load_flows(tmp_path / "missing.npz", sig) is None


def test_smooth_flows_is_cellpose_flow3d_smooth():
    dP = np.random.default_rng(1).random((3, 8, 20, 20)).astype(np.float32)
    npt.assert_allclose(ns.smooth_flows(dP, 2), gaussian_filter(dP, [0, 2, 2, 2]), rtol=1e-6)
    assert ns.smooth_flows(dP, 0) is dP


# ----------------------------------------------------------------------------
# Flow checkpoint of the main run: only resumed for the model and settings
# that produced it
# ----------------------------------------------------------------------------

PARAMS = {"method": "cpsam", "model_source": "cpsam", "custom_model_path": None,
          "diameter": 0, "anisotropy": 4.34, "do_3d": True, "flow3d_smooth": 0,
          "niter": 200, "flow_threshold": 0.4, "cellprob_threshold": -1.0,
          "min_size": 15, "batch_size": 8, "use_gpu": True}
NORM = {"lowhigh": [3.0, 8251.0]}


def _signature(params=None, normalize=NORM, file="a.ims"):
    return ns.inference_signature({**PARAMS, **(params or {})}, normalize, file, 0, (6, 16, 16))


def _checkpoint(tmp_path, signature=None):
    rng = np.random.default_rng(0)
    dP = rng.random((3, 6, 16, 16)).astype(np.float32)
    cp = rng.random((6, 16, 16)).astype(np.float32)
    path = tmp_path / "a_flows_checkpoint.npz"
    if signature is None:                              # written before signatures
        np.savez_compressed(str(path), dP=dP, cellprob=cp)
    else:
        ns.save_flows(path, dP, cp, signature, compress=True)
    return path


def test_checkpoint_of_another_model_is_not_resumed(tmp_path):
    path = _checkpoint(tmp_path, _signature({"model_source": "cpsam"}))
    ok, note = ns.checkpoint_status(path, _signature({"model_source": "cpsam_v2"}))
    assert not ok and "model_source: cpsam -> cpsam_v2" in note
    ok, note = ns.checkpoint_status(path, _signature({"model_source": "cpsam"}))
    assert ok and "can be skipped" in note
    assert ns.load_flows(path, _signature({"model_source": "cpsam"})) is not None


def test_checkpoint_follows_everything_that_shapes_the_flows(tmp_path):
    path = _checkpoint(tmp_path, _signature())
    for changed in ({"diameter": 17}, {"anisotropy": 2.6}, {"do_3d": False},
                    {"flow3d_smooth": 2}, {"method": "watershed"}):
        assert not ns.checkpoint_status(path, _signature(changed))[0], changed
    assert not ns.checkpoint_status(path, _signature(normalize={"lowhigh": [0.0, 5071.0]}))[0]
    assert not ns.checkpoint_status(path, _signature(file="b.ims"))[0]
    # mask computation works on the stored flows: its settings are free to change
    for free in ({"niter": 1000}, {"flow_threshold": 0.8}, {"cellprob_threshold": 0.0},
                 {"min_size": 100}, {"batch_size": 32}, {"use_gpu": False}):
        assert ns.checkpoint_status(path, _signature(free))[0], free


def test_checkpoint_without_settings_is_not_resumed(tmp_path):
    path = _checkpoint(tmp_path)
    ok, note = ns.checkpoint_status(path, _signature())
    assert not ok and "no record" in note
    ok, note = ns.checkpoint_status(tmp_path / "missing.npz", _signature())
    assert not ok and "No checkpoint" in note


def test_retrained_model_under_the_same_name_is_another_model(tmp_path):
    model = tmp_path / "nuclei_finetune"
    model.write_bytes(b"weights v1")
    custom = {"model_source": "custom", "custom_model_path": str(model)}
    path = _checkpoint(tmp_path, _signature(custom))
    assert ns.checkpoint_status(path, _signature(custom))[0]
    model.write_bytes(b"retrained weights v2")
    ok, note = ns.checkpoint_status(path, _signature(custom))
    assert not ok and "rewritten" in note


def test_unused_custom_model_path_does_not_matter(tmp_path):
    path = _checkpoint(tmp_path, _signature({"custom_model_path": "x/old_model"}))
    assert ns.checkpoint_status(path, _signature({"custom_model_path": "y/new_model"}))[0]
