"""
tests/test_morphology_autoencoder_v2.py
The autoencoder of notebook H v2 (src/morphology_pipeline_v2.py): the loss it
is trained with (BCE, or BCE plus each cell's soft Dice), the weights of the
epoch with the lowest held-out loss, the loss recorded with a saved network,
and cell grids prepared on threads at 96^3.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_info

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from morphology_config import create_default_config  # noqa: E402
from morphology_pipeline_v2 import (  # noqa: E402
    MorphologyPipeline,
    Voxel3DAutoencoder,
    map_cells,
)


def _trained(grids, loss=None, epochs=1, val_fraction=0.0, learning_rate=1e-3):
    """A pipeline whose small autoencoder (4-d) was trained on *grids*."""
    pipeline = MorphologyPipeline(create_default_config())
    pipeline.autoencoder_masks = np.asarray(grids, np.float32)
    options = {} if loss is None else {"loss": loss}
    pipeline.train_autoencoder(latent_dim=4, epochs=epochs, batch_size=2,
                               learning_rate=learning_rate, use_gpu=False,
                               val_fraction=val_fraction, **options)
    return pipeline


def _mirrored(octant):
    """A grid of twice the octant's edge, mirrored in every axis: each of its
    half turns is the grid itself."""
    grid = np.concatenate([octant[::-1], octant], axis=0)
    grid = np.concatenate([grid[:, ::-1], grid], axis=1)
    return np.concatenate([grid[:, :, ::-1], grid], axis=2)


def _objective(model, grids, loss):
    """The loss of *model* on *grids*, worked out here: the mean BCE over all
    voxels, plus for 'bce+dice' the mean over the cells of 1 - soft Dice."""
    target = torch.from_numpy(np.asarray(grids, np.float32)).unsqueeze(1)
    with torch.no_grad():
        prob = model.eval()(target)[0]
    value = F.binary_cross_entropy(prob, target).item()
    if loss == "bce+dice":
        overlap = (prob * target).flatten(1).sum(1)
        total = prob.flatten(1).sum(1) + target.flatten(1).sum(1)
        value += (1 - 2 * overlap / total).mean().item()
    return value


# --------------------------------------------------------------------------
# The loss: BCE, or BCE plus the soft Dice of each cell
# --------------------------------------------------------------------------

def test_an_unknown_loss_is_refused():
    grids = np.zeros((4, 16, 16, 16), np.float32)
    with pytest.raises(ValueError, match="bce\\+dice"):
        _trained(grids, loss="dice")


@pytest.mark.parametrize("loss", ["bce", "bce+dice"])
def test_the_held_out_loss_is_the_chosen_objective(loss):
    # Two of three cells held out, all three filled differently: a Dice taken
    # over the held-out voxels together, not per cell, misses by more than
    # the tolerance (the +1 smoothing of a soft Dice stays well within it)
    rng = np.random.default_rng(0)
    fill = np.array([0.02, 0.5, 0.95])[:, None, None, None]
    grids = (rng.random((3, 16, 16, 16)) < fill).astype(np.float32)
    pipeline = _trained(grids, loss=loss, val_fraction=0.67)
    held_out = pipeline.autoencoder_val_cells
    assert len(held_out) == 2
    expected = _objective(pipeline.autoencoder_model, grids[held_out], loss)
    assert pipeline.autoencoder_losses["val"][0] == pytest.approx(expected, rel=3e-3)


@pytest.mark.parametrize("loss", ["bce", "bce+dice"])
def test_the_network_is_trained_on_the_chosen_objective(loss):
    # Grids the half turns leave alone and a step size of 0: the training
    # loss of the one epoch is the objective of the unchanged network
    rng = np.random.default_rng(4)
    fill = np.array([0.02, 0.5, 0.95])[:, None, None, None]
    grids = np.stack([_mirrored(o) for o in rng.random((3, 8, 8, 8)) < fill])
    pipeline = _trained(grids, loss=loss, learning_rate=0.0)
    expected = _objective(pipeline.autoencoder_model, grids, loss)
    assert pipeline.autoencoder_losses["train"][0] == pytest.approx(expected, rel=3e-3)


def test_the_weights_of_the_epoch_with_the_lowest_held_out_loss_are_kept():
    # One cell empty, the other full: whichever is held out, learning the
    # other makes it worse epoch by epoch
    grids = np.stack([np.zeros((16, 16, 16)), np.ones((16, 16, 16))])
    pipeline = _trained(grids, epochs=5, val_fraction=0.5, learning_rate=1e-2)
    val = pipeline.autoencoder_losses["val"]
    assert min(val) < val[-1]                       # the held-out loss rose
    kept = _objective(pipeline.autoencoder_model,
                      grids[pipeline.autoencoder_val_cells], "bce")
    assert kept == pytest.approx(min(val), rel=1e-4)


# --------------------------------------------------------------------------
# The loss travels with a saved network
# --------------------------------------------------------------------------

def test_the_loss_is_saved_with_the_autoencoder_and_read_back(tmp_path):
    grids = (np.random.default_rng(1).random((4, 16, 16, 16)) > 0.7).astype(np.float32)
    trained = _trained(grids, loss="bce+dice")
    assert trained.autoencoder_config["loss"] == "bce+dice"
    path = trained.save_autoencoder(tmp_path / "autoencoder.pt")
    frozen = MorphologyPipeline(create_default_config())
    assert frozen.load_autoencoder(path)["loss"] == "bce+dice"
    assert frozen.autoencoder_config["loss"] == "bce+dice"


def test_an_autoencoder_saved_before_the_loss_was_recorded_loads_as_bce(tmp_path):
    grids = (np.random.default_rng(2).random((3, 16, 16, 16)) > 0.7).astype(np.float32)
    network = Voxel3DAutoencoder(latent_dim=4, input_size=16)
    path = tmp_path / "old_autoencoder.pt"
    torch.save({"state_dict": network.state_dict(), "latent_dim": 4,
                "input_size": 16, "aligned": True}, path)
    frozen = MorphologyPipeline(create_default_config())
    assert frozen.load_autoencoder(path)["loss"] == "bce"
    frozen.autoencoder_masks = grids
    assert frozen.encode_autoencoder(use_gpu=False).shape == (3, 4)


def test_a_shape_space_saved_before_the_loss_was_recorded_still_loads(tmp_path):
    rng = np.random.default_rng(3)
    pipeline = MorphologyPipeline(create_default_config())
    pipeline.spectral_features = rng.normal(size=(30, 6))
    pipeline.autoencoder_masks = (rng.random((30, 16, 16, 16)) > 0.7).astype(np.float32)
    pipeline.train_autoencoder(latent_dim=4, epochs=1, batch_size=8,
                               learning_rate=1e-3, use_gpu=False, val_fraction=0.0)
    pipeline.combine_features_balanced(3, use_spectral=True, use_autoencoder=True)
    pipeline.apply_pca(3)
    path = pipeline.save_shape_space(tmp_path / "space.pt")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    saved["autoencoder"].pop("loss", None)              # as written before
    torch.save(saved, path)
    space = MorphologyPipeline.load_shape_space(path)
    assert space["autoencoder"]["loss"] == "bce"
    np.testing.assert_allclose(pipeline.embed_in_shape_space(space, use_gpu=False),
                               pipeline.pca_features, atol=1e-6)


# --------------------------------------------------------------------------
# Steps on threads: BLAS single-threaded, 96^3 grids without a crash
# --------------------------------------------------------------------------

def test_steps_on_threads_run_blas_single_threaded():
    def blas_threads(_item):
        return [info["num_threads"] for info in threadpool_info()
                if info["user_api"] == "blas"]

    found = map_cells(blas_threads, list(range(4)), "BLAS threads")
    assert all(found) and {n for counts in found for n in counts} == {1}


_PREPARE_96_ON_THREADS = textwrap.dedent("""
    import faulthandler
    import sys
    import warnings
    faulthandler.enable()
    warnings.filterwarnings('ignore')
    import numpy as np
    sys.path.insert(0, sys.argv[1])
    from morphology_config import create_default_config
    from morphology_pipeline_v2 import MorphologyPipeline
    import shape_descriptors as sd

    spacing, size, n = (1.0, 0.5, 0.5), 96, 32
    z, y, x = np.meshgrid(*[np.arange(-10.0, 10.25, s) for s in spacing],
                          indexing='ij')
    semi = np.random.default_rng(0).uniform(3.0, 9.0, size=(n, 3))
    masks = [((z / a) ** 2 + (y / b) ** 2 + (x / c) ** 2 <= 1).astype(np.uint8)
             for a, b, c in semi]
    pipeline = MorphologyPipeline(create_default_config())
    pipeline.individual_masks = [(i + 1, m, None) for i, m in enumerate(masks)]
    pipeline.original_voxel_spacing = spacing
    grids = pipeline.prepare_masks_for_autoencoder(target_size=size, n_jobs=-1)
    assert grids.shape == (n, size, size, size)
    assert (grids.reshape(n, -1).max(axis=1) > 0.5).all(), 'a cell was left empty'
    serial = sd.canonical_grid(masks[5], spacing, size)
    assert np.abs(grids[5] - serial).max() < 1e-6, 'threads changed a grid'
""")


@pytest.mark.slow
def test_96_cubed_grids_are_prepared_on_threads():
    # canonical_grid's matmul of 96^3 points on 16 threads entered OpenBLAS
    # with threads of its own and killed the interpreter (access violation),
    # so the preparation runs in a child process and its exit code is read
    proc = subprocess.run([sys.executable, "-c", _PREPARE_96_ON_THREADS, str(SRC)],
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-3000:]
