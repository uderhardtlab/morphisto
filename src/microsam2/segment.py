"""
microsam2/segment.py
Automatic 3D instance segmentation with micro-sam 2, the table of the objects
found, and a comparison of models on the same volume.

The image embeddings (the encoder output, one per slice and tile) are the
expensive part; they are cached in a zarr store per file, channel, level,
crop and model, and the automatic segmentation, the propagation of clicks
and the micro-sam annotator all read the same store.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from microsam2.volume import Volume

Progress = Optional[Callable[[int, int], None]]

LM_MODELS: Dict[str, str] = {
    "hvit_t_cells": "light microscopy, tiny (fastest)",
    "hvit_s_cells": "light microscopy, small",
    "hvit_b_cells": "light microscopy, base",
    "hvit_l_cells": "light microscopy, large",
}
EM_MODELS: Dict[str, str] = {
    "hvit_s_em_mito": "EM mitochondria, small",
    "hvit_s_em_nuclei": "EM nuclei, small",
}
MODELS: Dict[str, str] = {**LM_MODELS, **EM_MODELS}
DEFAULT_MODEL = "hvit_b_cells"

ENGINES: Dict[str, str] = {
    "ais": "decoder + post-processing (fast)",
    "apg": "decoder prompts, propagated through Z (slower, often more accurate)",
}

# The post-processing parameters offered in the notebook; the others keep
# micro-sam's defaults for the model.
EXPOSED_PARAMETERS: Dict[str, Tuple[str, ...]] = {
    "ais": (
        "foreground_threshold",
        "density_threshold",
        "min_size",
        "sigma",
        "foreground_weight",
    ),
    "apg": ("foreground_threshold", "score_threshold", "max_overlap", "min_size"),
}

# Loaded models, at most one per kind ('segmenter', 'video'), kept across cells.
_models: Dict[Tuple[str, str], object] = {}


def default_parameters(model: str, engine: str) -> dict:
    """micro-sam's 3D defaults of the exposed parameters for a model and engine.

    Raises
    ------
    ValueError
        An engine other than 'ais' or 'apg'.
    """
    if engine == "ais":
        from micro_sam.v2.postprocessing import default_postprocessing

        full = default_postprocessing(model, mode="sparse", is_volume=True)
    elif engine == "apg":
        from micro_sam.v2.automatic_prompt_generation import default_prompt_generation

        full = default_prompt_generation(model, is_volume=True)
    else:
        raise ValueError(f"unknown engine '{engine}' (one of {', '.join(ENGINES)})")
    return {key: full[key] for key in EXPOSED_PARAMETERS[engine]}


def embedding_path(cache_dir: Path, vol: Volume, model: str) -> Path:
    """The zarr store of a volume's embeddings for a model."""
    return Path(cache_dir) / f"{vol.source.stem}_{vol.tag}_{model}.zarr"


def compute_embeddings(vol: Volume, predictor, path: Path, progress: Progress = None):
    """
    Encode every slice (and tile) of the volume, or open the cached store.

    Images wider than 768 px are tiled the way micro-sam tiles them by
    default (512 px tiles, 128 px overlap), so the automatic segmentation,
    the propagation and the annotator accept the same store.

    Parameters
    ----------
    vol : Volume
    predictor
        The SAM2 model (image or video predictor) that encodes.
    path : Path
        zarr store; reused when it matches the data and the model.
    progress : callable, optional
        ``progress(done, total)`` per encoded slice.

    Returns
    -------
    micro_sam.util.ImageEmbeddings
        Streams from *path*; call ``close()`` when done.
    """
    return embed(vol.data, predictor, path, progress=progress)


def embed(
    data: np.ndarray,
    predictor,
    save_path: Optional[Path] = None,
    norm_bounds: Optional[Tuple[float, float]] = None,
    progress: Progress = None,
):
    """
    Encode every slice (and tile) of a ``(z, y, x)`` array.

    Tiled as in :func:`compute_embeddings`.

    Parameters
    ----------
    data : np.ndarray
        ``(z, y, x)`` image.
    predictor
        The SAM2 model (image or video predictor) that encodes.
    save_path : Path, optional
        zarr store, reused when it matches the data and the model; without
        it the embeddings stay in memory.
    norm_bounds : tuple of float, optional
        ``(lower, upper)`` intensities mapped to 0 and 1, e.g. those of the
        whole volume a window comes from; micro-sam's percentiles of *data*
        when not given.
    progress : callable, optional
        ``progress(done, total)`` per encoded slice.

    Returns
    -------
    micro_sam.util.ImageEmbeddings
        Call ``close()`` when done.
    """
    from micro_sam.v2.util import precompute_image_embeddings, resolve_default_tiling

    store = None if save_path is None else str(save_path)
    if store is not None:
        Path(store).parent.mkdir(parents=True, exist_ok=True)
    tile, halo = resolve_default_tiling(data.shape, None, None, store)
    tiling = {}
    if tile is not None:
        tiling = dict(tile_shape=(data.shape[0], *tile), halo=(0, *halo))
    bounds = None
    if norm_bounds is not None:
        bounds = tuple(np.asarray(b, np.float32) for b in norm_bounds)
    pbar_init, pbar_update, finish = _micro_sam_progress(progress)
    embeddings = precompute_image_embeddings(
        predictor,
        data,
        save_path=store,
        ndim=3,
        lazy_loading=store is not None,
        verbose=progress is not None,
        norm_bounds=bounds,
        pbar_init=pbar_init if progress else None,
        pbar_update=pbar_update if progress else None,
        **tiling,
    )
    finish()  # a cached store reports no progress of its own
    return embeddings


def segment_volume(
    vol: Volume,
    model: str,
    engine: str,
    embedding_store: Path,
    params: Optional[dict] = None,
    progress: Progress = None,
) -> np.ndarray:
    """
    Automatic 3D instance segmentation of a volume.

    Parameters
    ----------
    vol : Volume
    model : str
        One of :data:`MODELS`.
    engine : str
        'ais' or 'apg'.
    embedding_store : Path
        zarr store of the embeddings, written on the first run.
    params : dict, optional
        Post-processing parameters; micro-sam's defaults where missing.
    progress : callable, optional
        ``progress(done, total)`` while the slices are encoded.

    Returns
    -------
    np.ndarray
        ``(z, y, x)`` uint32 labels, 0 = background.
    """
    from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation

    predictor, segmenter = _segmenter(model, engine)
    embeddings = compute_embeddings(
        vol, getattr(predictor, "model", predictor), embedding_store, progress
    )
    embeddings.close()
    labels = automatic_instance_segmentation(
        predictor,
        segmenter,
        input_path=vol.data,
        embedding_path=str(embedding_store),
        ndim=3,
        verbose=False,
        **(params or {}),
    )
    return np.asarray(labels, dtype=np.uint32)


def compare_models(
    vol: Volume,
    models: Iterable[str],
    engine: str,
    progress: Progress = None,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """
    Segment the same volume with several models at their default parameters.

    The embeddings are not cached, the models of the other steps are
    released first and each model before the next one loads, so GPU memory
    and timings are those of one model alone.

    Returns
    -------
    table : pd.DataFrame
        One row per model: seconds, objects, median volume, share of
        single-slice objects, GPU peak (GiB).
    labels : dict
        The labels per model.
    """
    import torch
    from micro_sam.v2.automatic_segmentation import (
        automatic_instance_segmentation,
        get_predictor_and_segmenter,
    )

    models = list(models)
    release_models()  # the GPU peak of each model alone
    rows, results = [], {}
    for i, model in enumerate(models):
        if progress:
            progress(i, len(models))
        predictor, segmenter = get_predictor_and_segmenter(
            model_type=model, segmentation_mode=engine, ndim=3
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        labels = automatic_instance_segmentation(
            predictor, segmenter, input_path=vol.data, ndim=3, verbose=False
        )
        seconds = time.perf_counter() - start
        results[model] = np.asarray(labels, dtype=np.uint32)
        table = object_table(results[model], vol.voxel_um)
        gpu = (
            torch.cuda.max_memory_allocated() / 2**30
            if torch.cuda.is_available()
            else np.nan
        )
        rows.append(
            dict(
                model=model,
                seconds=seconds,
                objects=len(table),
                median_volume_um3=(
                    table["volume_um3"].median() if len(table) else np.nan
                ),
                single_slice=(table["z_extent"] == 1).mean() if len(table) else np.nan,
                gpu_peak_gib=gpu,
            )
        )
        del predictor, segmenter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if progress:
        progress(len(models), len(models))
    return pd.DataFrame(rows), results


def object_table(
    labels: np.ndarray, voxel_um: Tuple[float, float, float]
) -> pd.DataFrame:
    """
    One row per object: size, volume, Z range, centroid, border contact.

    Columns: label, voxels, volume_um3, z_first, z_last, z_extent,
    centroid_z, centroid_y, centroid_x (voxels), touches_border.
    """
    from skimage.measure import regionprops_table

    columns = [
        "label",
        "voxels",
        "volume_um3",
        "z_first",
        "z_last",
        "z_extent",
        "centroid_z",
        "centroid_y",
        "centroid_x",
        "touches_border",
    ]
    if not labels.any():
        return pd.DataFrame(columns=columns)
    props = regionprops_table(labels, properties=("label", "area", "bbox", "centroid"))
    lo = np.stack([props[f"bbox-{i}"] for i in range(3)], axis=1)
    hi = np.stack([props[f"bbox-{i + 3}"] for i in range(3)], axis=1)
    border = (lo == 0).any(axis=1) | (hi == np.array(labels.shape)).any(axis=1)
    return pd.DataFrame(
        dict(
            label=props["label"],
            voxels=props["area"].astype(int),
            volume_um3=props["area"] * float(np.prod(voxel_um)),
            z_first=lo[:, 0],
            z_last=hi[:, 0] - 1,
            z_extent=hi[:, 0] - lo[:, 0],
            centroid_z=props["centroid-0"],
            centroid_y=props["centroid-1"],
            centroid_x=props["centroid-2"],
            touches_border=border,
        )
    )[columns]


def summary_line(table: pd.DataFrame, unit: str = "um") -> str:
    """Count, median volume, median Z extent and single-slice share in one line."""
    if table.empty:
        return "no objects"
    single = 100 * (table["z_extent"] == 1).mean()
    border = 100 * table["touches_border"].mean()
    volume = table["volume_um3"].median()
    return (
        f"{len(table)} objects | median volume {volume:.1f} {unit}^3"
        f" | z-extent median {table['z_extent'].median():.0f} slices"
        f" | single-slice {single:.0f}% | at the border {border:.0f}%"
    )


# ----------------------------------------------------------------------
# internals
# ----------------------------------------------------------------------
def cached_model(kind: str, name: str, load: Callable[[], object]) -> object:
    """
    A model kept across cells: loaded on first use, replaced when another
    model of the same kind is asked for (one per kind on the GPU).
    """
    key = (kind, name)
    if key not in _models:
        stale = [k for k in _models if k[0] == kind]
        for other in stale:
            del _models[other]
        if stale:
            _empty_cuda_cache()
        _models[key] = load()
    return _models[key]


def _segmenter(model: str, engine: str) -> tuple:
    """The predictor and segmenter of a model and engine."""
    from micro_sam.v2.automatic_segmentation import get_predictor_and_segmenter

    return cached_model(
        "segmenter",
        f"{model}/{engine}",
        lambda: get_predictor_and_segmenter(
            model_type=model, segmentation_mode=engine, ndim=3
        ),
    )


def _micro_sam_progress(progress: Progress) -> Tuple[Callable, Callable, Callable]:
    """
    micro-sam's ``pbar_init(total, description)`` and ``pbar_update(n)`` as
    ``progress(done, total)``, plus ``finish()`` that reports completion.
    """
    state = {"done": 0, "total": 1}

    def pbar_init(total: int, description: str = "") -> None:
        state["done"], state["total"] = 0, max(1, int(total or 1))
        if progress:
            progress(0, state["total"])

    def pbar_update(n: int = 1) -> None:
        state["done"] = min(state["total"], state["done"] + int(n))
        if progress:
            progress(state["done"], state["total"])

    def finish() -> None:
        if progress:
            progress(state["total"], state["total"])

    return pbar_init, pbar_update, finish


def release_models() -> List[str]:
    """Drop every cached model (frees GPU memory); returns what was held."""
    held = [f"{kind}: {name}" for kind, name in _models]
    _models.clear()
    _empty_cuda_cache()
    return held


def _empty_cuda_cache() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
