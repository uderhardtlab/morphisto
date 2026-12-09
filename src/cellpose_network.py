"""The Cellpose network pass notebooks F and G share, and its output saved
next to the image for either to reuse.

One pass of the network (cpsam by default; no masks, no flow following) over
up to three input volumes, stacked as its channels, gives every voxel a cell
probability and a flow toward the centre of its cell.  F turns them into
classifier markers (:mod:`classifier_cellpose`), G floods its watershed over
them (:mod:`watershed_inputs`).

Each input is scaled to 0..1 over the 1-99 percentile of its tissue.
``'2d'`` runs the network slice by slice in Z batches; ``'3d'`` runs
Cellpose's 3D mode (XY, ZY and ZX planes after stretching Z by the
anisotropy) on full-Z XY tiles sized to the RAM available, each voxel taken
from the tile it lies deepest in.

The output is saved in ``<image folder>/cellpose_network/`` with a signature
of everything it depends on -- file, inputs and their scaling, model, mode,
diameter, anisotropy, tile overlap -- and stands in for the network whenever
either notebook asks for the same.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import nuclei_segmentation as ns
from normalization import tissue_range

logger = logging.getLogger(__name__)

MAX_INPUTS = 3
BATCH_SIZE = 32                  # 256 px network tiles per GPU batch
# Overlap of Cellpose's own 256 px network tiles, as a fraction of the tile
# (Cellpose takes 0.05-0.5).  cpsam sees one tile at a time, so its output
# depends on where the tiles fall: on NA13, moving them changed the cell
# probability by 0.11 on average at Cellpose's default 0.1, by 0.05 at 0.5
# (each pixel then averaged over 2 tiles per axis).
TILE_OVERLAP = 0.5

# RAM of a network pass, measured with cpsam (2026-10-27, peak working set,
# about 10 % added): per voxel of a 2D batch; in 3D per voxel of the
# Z-stretched (and rescaled) stack Cellpose builds, per voxel of the tile
# itself, and a fixed part.  Measured: 2D 27 B; 3D 32 B + 67 B + 0.6 GB.
BYTES_PER_VOXEL_2D = 30
BYTES_PER_STRETCHED_VOXEL_3D = 35
BYTES_PER_TILE_VOXEL_3D = 75
FIXED_BYTES_3D = 1e9

# Share of the RAM available when the network pass starts that the pass may
# take, its output included; the rest stays free for other programs
RAM_SHARE = 0.75

# XY tiles of the 3D pass: the smallest (one network tile), and the overlap
# of neighbours -- half a network tile of context on either side of a seam
MIN_TILE = 256
OVERLAP = 128

OUTPUT_FOLDER = 'cellpose_network'


# ----------------------------------------------------------------------------
# Network input
# ----------------------------------------------------------------------------

def input_ranges(volumes: Sequence[np.ndarray]) -> List[Tuple[float, float]]:
    """Intensity range of each input over its whole volume: the 1-99
    percentile of its tissue (:func:`normalization.tissue_range`), so dim
    slices stay dim instead of being stretched one by one."""
    return [tissue_range(v) for v in volumes]


def network_input(volumes: Sequence[np.ndarray], ranges: Sequence[Tuple[float, float]],
                  index: Tuple[slice, ...]) -> np.ndarray:
    """Network input for ``volume[index]`` of every input.

    Each input is mapped to 0..1 over its range (as Cellpose's own
    normalization, without clipping); channels beyond the inputs stay zero.

    Returns
    -------
    np.ndarray
        ``(z, 3, y, x)`` float32.
    """
    if len(volumes) > MAX_INPUTS:
        raise ValueError(f'cpsam takes at most {MAX_INPUTS} input channels, '
                         f'got {len(volumes)}')
    first = volumes[0][index]
    out = np.zeros((first.shape[0], 3) + first.shape[1:], np.float32)
    for c, (vol, (low, high)) in enumerate(zip(volumes, ranges)):
        out[:, c] = (vol[index].astype(np.float32) - low) / max(high - low, 1e-12)
    return out


def file_anisotropy(path, spacing: Optional[Sequence[float]] = None) -> float:
    """Z step in XY pixels, to 3 decimals: from the voxel size of an IMS
    file, else from *spacing* (z, y, x um), else 1.  Both notebooks take it
    from the image, so their outputs can match."""
    vz = vy = None
    if path and str(path).lower().endswith('.ims'):
        try:
            from preprocessing import get_imaris_metadata

            meta = get_imaris_metadata(str(path))
            vz, vy = float(meta['z_spacing']), float(meta['y_spacing'])
        except Exception:                 # noqa: BLE001 - unreadable: the spacing given
            vz = vy = None
    if vz is None and spacing is not None:
        vz, vy = float(spacing[0]), float(spacing[1])
    return round(vz / vy, 3) if vz and vy else 1.0


# ----------------------------------------------------------------------------
# Network pass
# ----------------------------------------------------------------------------

def available_ram_gb() -> float:
    """RAM available on the machine now, in GB: free memory and what the
    system can reclaim from its file cache."""
    import psutil
    return psutil.virtual_memory().available / 1e9


def estimate_3d_bytes(tile_shape: Tuple[int, int, int], anisotropy: float,
                      diameter: float) -> float:
    """RAM of Cellpose's 3D pass over one ``(z, y, x)`` tile.

    Cellpose stretches Z by *anisotropy* and every axis by 30 / *diameter*
    (if set) and holds input and outputs of that stack at once.
    """
    nz, ny, nx = tile_shape
    scale = 30.0 / diameter if diameter > 0 else 1.0
    stretched = nz * anisotropy * ny * nx * scale ** 3
    return (BYTES_PER_STRETCHED_VOXEL_3D * stretched
            + BYTES_PER_TILE_VOXEL_3D * nz * ny * nx + FIXED_BYTES_3D)


def _crops(n: int, k: int) -> List[Tuple[int, int]]:
    """*k* equal crops covering ``[0, n)``, neighbours overlapping by
    :data:`OVERLAP` (a pixel or two more after rounding)."""
    size = min(n, -(-(n + (k - 1) * OVERLAP) // k))
    return ns._compute_1d_crops(n, size, OVERLAP)


def plan_tiles_3d(shape: Tuple[int, int, int], anisotropy: float, diameter: float,
                  budget_bytes: float) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Y and X crops of the full-Z tiles of the 3D pass.

    The tiling with the least area to process -- the fewest tiles, each just
    large enough -- whose tiles fit *budget_bytes*
    (:func:`estimate_3d_bytes`); tiles of at most :data:`MIN_TILE` when even
    those exceed it.
    """
    nz, ny, nx = shape
    most = [max(1, -(-(n - OVERLAP) // (MIN_TILE - OVERLAP))) for n in (ny, nx)]
    best, best_area = None, np.inf
    for ky in range(1, most[0] + 1):
        y_crops = _crops(ny, ky)
        ty = max(b - a for a, b in y_crops)
        for kx in range(1, most[1] + 1):
            x_crops = _crops(nx, kx)
            tx = max(b - a for a, b in x_crops)
            area = ky * ty * kx * tx
            if area < best_area and estimate_3d_bytes((nz, ty, tx), anisotropy,
                                                      diameter) <= budget_bytes:
                best, best_area = (y_crops, x_crops), area
    return best or (_crops(ny, most[0]), _crops(nx, most[1]))


def kept_spans(crops: Sequence[Tuple[int, int]], n: int) -> List[Tuple[int, int]]:
    """Part of each crop to keep: neighbours split their overlap in the
    middle, so every position is taken once, from the crop it lies deepest
    in."""
    cuts = [0] + [(nxt[0] + cur[1]) // 2 for cur, nxt in zip(crops, crops[1:])] + [n]
    return list(zip(cuts[:-1], cuts[1:]))


def run_network(model, volumes: Sequence[np.ndarray],
                ranges: Sequence[Tuple[float, float]], mode: str = '2d',
                diameter: float = 0.0, anisotropy: float = 1.0,
                budget_gb: float | None = None, batch_size: int = BATCH_SIZE,
                tile_overlap: float = TILE_OVERLAP,
                log: Callable[[str], None] = logger.info
                ) -> Tuple[np.ndarray, np.ndarray]:
    """Cell probability and flows of *model* over the stacked *volumes*.

    Progress shows as in notebook E: Cellpose logs at INFO while it runs
    (planes of each orientation, tqdm counts every 30 s), and *log* names
    each slice batch or tile when there are several.

    Parameters
    ----------
    model
        A loaded ``CellposeModel`` (see :func:`load_model`).
    volumes : sequence of np.ndarray
        One to three ``(Z, Y, X)`` input volumes of one shape.
    ranges : sequence of (low, high)
        Intensity range of each input (:func:`input_ranges`).
    mode : {'2d', '3d'}
        Slice by slice, or Cellpose's 3D mode on full-Z XY tiles.
    diameter : float
        Cell diameter in pixels the network rescales to 30; 0 keeps the size.
    anisotropy : float
        Z step in XY pixels (3D only).
    budget_gb : float, optional
        RAM for the network pass: sets the slices per call (2D) or the tile
        (3D).  None: :data:`RAM_SHARE` of the RAM available now, less the
        output arrays.
    batch_size : int
        Network tiles per GPU batch.
    tile_overlap : float
        Overlap of Cellpose's 256 px network tiles (fraction, 0.05-0.5),
        see :data:`TILE_OVERLAP`.
    log : callable
        Receives the RAM budget when read from the machine, the tile plan of
        the 3D pass and the batch or tile at hand.

    Returns
    -------
    cellprob : np.ndarray
        ``(Z, Y, X)`` float16, the network's cell probability (logit).
    flows : np.ndarray
        ``(2, Z, Y, X)`` float16 (Y, X) per slice in 2D, ``(3, Z, Y, X)``
        (Z, Y, X) in 3D, in XY pixel units.
    """
    nz, ny, nx = volumes[0].shape
    if mode not in ('2d', '3d'):
        raise ValueError(f"mode must be '2d' or '3d', got {mode!r}")
    n_flows = 2 if mode == '2d' else 3
    if budget_gb is None:
        available = available_ram_gb()
        output_gb = (1 + n_flows) * 2 * nz * ny * nx / 1e9    # float16 cellprob, flows
        budget_gb = max(0.0, RAM_SHARE * available - output_gb)
        log(f'RAM budget {budget_gb:.0f} GB: {RAM_SHARE:.0%} of the {available:.0f} GB '
            f'available, less {output_gb:.1f} GB for the output')
    budget = budget_gb * 1e9
    common = dict(diameter=diameter, normalize=False, compute_masks=False,
                  batch_size=batch_size, tile_overlap=tile_overlap)
    # Blocks: ((z, y, x) spans the network sees, (z, y, x) spans kept of it)
    if mode == '2d':
        step = int(max(1, min(nz, budget // (BYTES_PER_VOXEL_2D * ny * nx))))
        blocks = [(((z0, min(nz, z0 + step)), (0, ny), (0, nx)),) * 2
                  for z0 in range(0, nz, step)]
        names = [f'Slices {z0 + 1}-{z1} of {nz}' for ((z0, z1), _, _), _ in blocks]
        evaluate = functools.partial(model.eval, channel_axis=1, z_axis=None,
                                     do_3D=False, **common)
    else:
        y_crops, x_crops = plan_tiles_3d((nz, ny, nx), anisotropy, diameter, budget)
        blocks = [(((0, nz), yc, xc), ((0, nz), yk, xk))
                  for yc, yk in zip(y_crops, kept_spans(y_crops, ny))
                  for xc, xk in zip(x_crops, kept_spans(x_crops, nx))]
        ty, tx = y_crops[0][1] - y_crops[0][0], x_crops[0][1] - x_crops[0][0]
        log(f'3D pass: {len(y_crops)} x {len(x_crops)} XY tiles of {ty} x {tx} px')
        names = [f'Tile {k}/{len(blocks)}: Y {y0}-{y1}, X {x0}-{x1}'
                 for k, ((_, (y0, y1), (x0, x1)), _) in enumerate(blocks, 1)]
        evaluate = functools.partial(model.eval, channel_axis=1, z_axis=0, do_3D=True,
                                     anisotropy=anisotropy, **common)

    cellprob = np.empty((nz, ny, nx), np.float16)
    flows = np.empty((n_flows, nz, ny, nx), np.float16)
    for name, (crop, keep) in zip(names, blocks):
        if len(blocks) > 1:
            log(name)
        with _cellpose_info():
            _, out, _ = evaluate(network_input(volumes, ranges,
                                               tuple(slice(*s) for s in crop)))
        shape = tuple(b - a for a, b in crop)
        local = tuple(slice(k0 - c0, k1 - c0) for (c0, _), (k0, k1) in zip(crop, keep))
        kept = tuple(slice(*s) for s in keep)
        # Cellpose squeezes its output (a single slice loses its Z axis)
        cellprob[kept] = np.asarray(out[2]).reshape(shape)[local]
        flows[(slice(None),) + kept] = np.asarray(out[1]).reshape(
            (n_flows,) + shape)[(slice(None),) + local]
    return cellprob, flows


@contextlib.contextmanager
def _cellpose_info():
    """Cellpose's progress log (INFO) on for the duration, as in notebook E."""
    ns.cellpose_output()
    log = logging.getLogger('cellpose')
    level = log.level
    log.setLevel(logging.INFO)
    try:
        yield
    finally:
        log.setLevel(level)


@functools.lru_cache(maxsize=1)
def load_model(model: str = 'cpsam'):
    """A ``CellposeModel`` on the GPU if there is one: a pretrained name
    (``nuclei_segmentation.PRETRAINED_MODELS``) or the path of a fine-tuned
    model.  The last one loaded is kept."""
    from cellpose import core, models

    _, source, path = ns._resolve_model_spec(model)
    gpu = core.use_gpu()
    if not gpu:
        logger.warning('No GPU found: the Cellpose network runs on the CPU (very slow)')
    return models.CellposeModel(gpu=gpu, pretrained_model=path or source)


# ----------------------------------------------------------------------------
# Saved output
# ----------------------------------------------------------------------------

def output_path(source, inputs: Sequence[str], mode: str) -> Path:
    """``<image folder>/cellpose_network/<image>_cp<mode>_<inputs>.npz``."""
    source = Path(source).resolve()
    tag = re.sub(r'[^\w+.,-]+', '_', ','.join(inputs)).strip('_')
    return source.parent / OUTPUT_FOLDER / f'{source.stem}_cp{mode}_{tag}.npz'


def signature(source, inputs: Sequence[str], ranges: Sequence[Tuple[float, float]],
              shape: Sequence[int], mode: str, model: str = 'cpsam',
              diameter: float = 0.0, anisotropy: float = 1.0,
              tile_overlap: float = TILE_OVERLAP) -> Dict[str, Any]:
    """Everything the network output depends on (see :func:`network_output`),
    comparable across the notebooks: file and model paths resolved, so two
    spellings of one file are the same file."""
    _, model_source, custom_path = ns._resolve_model_spec(model)
    if custom_path:
        custom_path = str(Path(custom_path).resolve())
    return ns.flow_signature(
        file=str(Path(source).resolve()), inputs=list(inputs),
        ranges=[[float(low), float(high)] for low, high in ranges],
        model_source=model_source, custom_model_path=custom_path, mode=mode,
        diameter=float(diameter), anisotropy=float(anisotropy) if mode == '3d' else None,
        tile_overlap=float(tile_overlap), shape=[int(n) for n in shape])


def load_saved(source, inputs: Sequence[str], mode: str, signature: Dict[str, Any]
               ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """``(cellprob, flows)`` saved for *signature*, else None."""
    stored = ns.load_flows(output_path(source, inputs, mode), signature)
    return None if stored is None else (stored[1], stored[0])


def network_output(volumes: Dict[str, np.ndarray], source, mode: str = '2d',
                   model: str = 'cpsam', diameter: float = 0.0, anisotropy: float = 1.0,
                   budget_gb: float | None = None, tile_overlap: float = TILE_OVERLAP,
                   ranges: Optional[Sequence[Tuple[float, float]]] = None,
                   reuse: bool = True, loader: Callable[[str], Any] = None,
                   log: Callable[[str], None] = logger.info
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """Cell probability and flows of the network over *volumes*, saved next
    to the image and reused.

    With *reuse* the output saved for the same file, inputs, scaling, model
    and settings -- by either notebook -- stands in for the network, and a
    new output is saved (:func:`output_path`).  Without it nothing is read
    or saved: for inputs that are not just the file's channels (G's filled
    nuclear holes).

    Parameters
    ----------
    volumes : dict
        ``{input label: (Z, Y, X) volume}``, one to three, in channel order
        (labels as the ``Ch:`` entries, e.g. ``c2`` or ``c0+c3``).
    source : str or Path
        The image the inputs come from: the output is saved next to it, and
        its size and modification time are part of the signature.
    mode, diameter, anisotropy, budget_gb, tile_overlap
        See :func:`run_network`.
    model : str
        Pretrained name or fine-tuned model path.
    ranges : sequence of (low, high), optional
        Scaling of each input; :func:`input_ranges` of *volumes* by default.
    reuse : bool
        Read and save the output.
    loader : callable, optional
        ``loader(model) -> CellposeModel``; :func:`load_model` by default.
        Not called when the saved output matches.
    log : callable
        Receives the lines on the saved output and the pass (Cellpose's own
        progress goes to its log).

    Returns
    -------
    cellprob, flows : np.ndarray
        As :func:`run_network`, float16.
    """
    inputs, arrays = list(volumes), list(volumes.values())
    ranges = (input_ranges(arrays) if ranges is None
              else [(float(low), float(high)) for low, high in ranges])
    if reuse:
        sig = signature(source, inputs, ranges, arrays[0].shape, mode, model, diameter,
                        anisotropy, tile_overlap)
        path = output_path(source, inputs, mode)
        usable, note = ns.checkpoint_status(path, sig)
        log(note)
        stored = load_saved(source, inputs, mode, sig) if usable else None
        if stored is not None:
            return stored
    log(f'Loading model {model} ...')
    net = (loader or load_model)(model)
    cellprob, flows = run_network(net, arrays, ranges, mode, diameter, anisotropy,
                                  budget_gb=budget_gb, tile_overlap=tile_overlap, log=log)
    if reuse:
        path.parent.mkdir(parents=True, exist_ok=True)
        ns.save_flows(path, flows, cellprob, sig)
        log(f'Network output saved: {path}')
    return cellprob, flows
