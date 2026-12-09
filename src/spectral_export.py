"""
src/spectral_export.py
Write unmixed volumes to OME-TIFF with full channel metadata -- and notebook
B's export: the files it writes (:func:`export_paths`, :func:`export`), the
pipeline config (:func:`pipeline_config`, :func:`latest_pipeline`) and the
tuned pipeline on a whole file (:func:`run_batch`).
"""

from __future__ import annotations
import json
import shutil
import time
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple
from xml.etree.ElementTree import Element, SubElement, tostring
import numpy as np
import tifffile

# keys of the channel separation in the pipeline config (and the notebook)
SEPARATION_KEYS = ("labels", "mode", "ratio_thresh", "sam_thresh", "smooth_sigma",
                   "bright_pctl", "min_size")


def _build_ome_xml(
    path: Path,
    shape_mzyx: tuple[int, int, int, int],
    channel_names: list[str],
    voxel_um: list[float],
) -> str:
    """Build valid OME-XML with proper escaping via ElementTree."""
    M, Z, Y, X = shape_mzyx
    dz, dy, dx = voxel_um

    ome = Element("OME", xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06")
    image = SubElement(ome, "Image", ID="Image:0", Name=path.stem)
    pixels = SubElement(
        image, "Pixels",
        ID="Pixels:0", Type="float", DimensionOrder="XYZCT",
        SizeX=str(X), SizeY=str(Y), SizeZ=str(Z),
        SizeC=str(M), SizeT="1",
        PhysicalSizeX=str(dx), PhysicalSizeY=str(dy), PhysicalSizeZ=str(dz),
        PhysicalSizeXUnit="um", PhysicalSizeYUnit="um", PhysicalSizeZUnit="um",
    )
    for i, name in enumerate(channel_names):
        SubElement(
            pixels, "Channel",
            ID=f"Channel:0:{i}", Name=name, SamplesPerPixel="1",
        )
    SubElement(pixels, "TiffData")

    return '<?xml version="1.0" encoding="UTF-8"?>' + tostring(
        ome, encoding="unicode",
    )


def save_ometiff(
    data: np.ndarray,
    path: Path,
    channel_names: list[str],
    voxel_um: list[float],
) -> None:
    """
    Save (M, Z, Y, X) float32 array as OME-TIFF.

    Automatically uses BigTIFF when data exceeds 4 GB.

    Parameters
    ----------
    data : np.ndarray
        (M, Z, Y, X) unmixed volume.
    path : Path
        Output file path.
    channel_names : list[str]
        One name per fluorophore channel.
    voxel_um : list[float]
        [dz, dy, dx] in micrometres.
    """
    M, Z, Y, X = data.shape
    out = data[np.newaxis].astype(np.float32)  # (1, M, Z, Y, X) = TCZYX
    bigtiff = out.nbytes > 4e9

    ome_xml = _build_ome_xml(path, (M, Z, Y, X), channel_names, voxel_um)

    tifffile.imwrite(
        path, out,
        photometric="minisblack",
        metadata=None,
        description=ome_xml,
        compression="zlib",
        bigtiff=bigtiff,
    )
    size_gb = out.nbytes / 1e9
    fmt = "BigTIFF" if bigtiff else "TIFF"
    print(f"Saved {path.name}  ({size_gb:.2f} GB, {fmt}, zlib)")


# -- notebook B: the export ------------------------------------------------------

def export_paths(
    out_dir: Path,
    stem: str,
    addition: str = "",
    methods: Sequence[str] = (),
    export_method: Optional[str] = None,
    separated: bool = False,
    matrix: bool = False,
    config: bool = False,
    plots: bool = False,
) -> Dict[str, Path]:
    """The files of notebook B's export (*addition* before each extension,
    see ``morphisto_io.with_addition``): ``unmixed <method>``
    (``<stem>_unmixed_<method>.ome.tiff``) for each of *methods*,
    ``separated`` (``<stem>_unmixed_<export_method>_separated.ome.tiff``),
    ``matrix`` (``<stem>_mixing_matrix.npy``), ``config``
    (``<stem>_pipeline_config.json``) and ``plots`` (folder
    ``<stem>_qc_plots``) -- those switched on."""
    from morphisto_io import with_addition

    out_dir = Path(out_dir)
    names = {f"unmixed {m}": f"{stem}_unmixed_{m}.ome.tiff" for m in methods}
    if separated:
        names["separated"] = f"{stem}_unmixed_{export_method}_separated.ome.tiff"
    if matrix:
        names["matrix"] = f"{stem}_mixing_matrix.npy"
    if config:
        names["config"] = f"{stem}_pipeline_config.json"
    if plots:
        names["plots"] = f"{stem}_qc_plots"
    return {k: with_addition(out_dir / v, addition) for k, v in names.items()}


def pipeline_config(
    input_path,
    resolution_level: int,
    channel_names: Sequence[str],
    fluorophore_labels: Sequence[str],
    export_method: str,
    matrix: np.ndarray,
    voxel_um: Sequence[float],
    unmix_settings: Optional[Mapping] = None,
    separation: Optional[Mapping] = None,
) -> dict:
    """The pipeline config (``..._pipeline_config.json``): what the batch and
    a later run need to repeat the unmixing.

    *unmix_settings* -- ``wnnls_offset`` and ``tikhonov_alpha`` of the run;
    *separation* -- the channel separation applied (:data:`SEPARATION_KEYS`).
    Settings that are None are left out.
    """
    matrix = np.asarray(matrix)
    cfg = {
        "input": str(input_path),
        "resolution_level": int(resolution_level),
        "channel_names": list(channel_names),
        "fluorophore_labels": list(fluorophore_labels),
        "export_method": export_method,
        "matrix_shape": list(matrix.shape),
        "matrix_cond": round(float(np.linalg.cond(matrix)), 2),
        "voxel_um": [float(v) for v in voxel_um],
    }
    for key in ("wnnls_offset", "tikhonov_alpha"):
        if unmix_settings and unmix_settings.get(key) is not None:
            cfg[key] = float(unmix_settings[key])
    if separation:
        sep = {k: separation.get(k) for k in SEPARATION_KEYS}
        sep["labels"] = list(separation["labels"])
        cfg["channel_separation"] = sep
    return cfg


def export(
    paths: Mapping[str, Path],
    results: Mapping[str, np.ndarray],
    labels: Sequence[str],
    voxel_um: Sequence[float],
    separated: Optional[Tuple] = None,
    matrix: Optional[np.ndarray] = None,
    config: Optional[dict] = None,
    plots_dir: Optional[Path] = None,
) -> None:
    """Write the files *paths* names (keys of :func:`export_paths`).

    Parameters
    ----------
    results : dict
        ``{method: (M, Z, Y, X) unmixed volume}``.
    labels : list of str
        The fluorophores (channel names of the volumes).
    voxel_um : list of float
        ``[dz, dy, dx]``.
    separated : tuple, optional
        ``(method, (label_a, label_b), clean_a, clean_b)``: the volume of
        *method* with the two clean channels in place of A and B.
    matrix, config, plots_dir
        The mixing matrix, the pipeline config (:func:`pipeline_config`) and
        the folder whose PNGs ``plots`` copies.
    """
    labels = list(labels)
    for key, path in paths.items():
        path = Path(path)
        if key.startswith("unmixed "):
            save_ometiff(results[key[len("unmixed "):]], path, labels, voxel_um)
        elif key == "separated":
            method, (lbl_a, lbl_b), clean_a, clean_b = separated
            vol = np.array(results[method], copy=True)
            vol[labels.index(lbl_a)] = clean_a
            vol[labels.index(lbl_b)] = clean_b
            save_ometiff(vol, path, labels, voxel_um)
        elif key == "matrix":
            np.save(path, np.asarray(matrix))
        elif key == "config":
            path.write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
        elif key == "plots":
            pngs = (sorted(Path(plots_dir).glob("*.png"))
                    if plots_dir is not None and Path(plots_dir).is_dir() else [])
            if not pngs:
                print(f"No QC plots in {plots_dir}")
                continue
            path.mkdir(parents=True, exist_ok=True)
            for p in pngs:
                shutil.copy2(p, path / p.name)
            print(f"Copied {len(pngs)} QC plots to {path.name}/")
        else:
            raise KeyError(f"unknown export item {key!r}")


def latest_pipeline(folders: Sequence) -> Tuple[str, str]:
    """The newest pipeline config (``*_pipeline_config*.json``) of the first
    of *folders* that has one, and its mixing matrix (the same name with
    ``_mixing_matrix`` and ``.npy``; else the newest ``*_mixing_matrix*.npy``
    there).  ``('', '')`` when there is none."""
    def newest(folder: Path, pattern: str) -> Optional[Path]:
        hits = sorted(folder.glob(pattern), key=lambda p: p.stat().st_mtime)
        return hits[-1] if hits else None

    for folder in folders:
        folder = Path(folder)
        if not folder.is_dir():
            continue
        cfg = newest(folder, "*_pipeline_config*.json")
        if cfg is None:
            continue
        mat = cfg.with_name(cfg.name.replace("_pipeline_config", "_mixing_matrix")
                            ).with_suffix(".npy")
        if not mat.is_file():
            mat = newest(folder, "*_mixing_matrix*.npy")
        return str(cfg), (str(mat) if mat else "")
    return "", ""


# -- notebook B: the batch -----------------------------------------------------------

def run_batch(
    ims_path,
    paths: Mapping[str, Path],
    A: np.ndarray,
    method: str,
    labels: Sequence[str],
    level: int = 0,
    chunk_z: int = 16,
    unmix_settings: Optional[Mapping] = None,
    separation: Optional[Mapping] = None,
    voxel_um: Optional[Sequence[float]] = None,
) -> Dict[str, Path]:
    """The tuned pipeline on a whole IMS file: unmix it with *A* and *method*
    (``wnnls_offset`` / ``tikhonov_alpha`` of *unmix_settings*; the
    function's defaults when absent), apply the channel *separation* (keys
    :data:`SEPARATION_KEYS`) when given, and write *paths* (keys of
    :func:`export_paths`: ``unmixed <method>``, ``separated``).

    The voxel size is the file's; *voxel_um* stands in when the file has
    none.  Returns ``{label: path}`` of the files written.
    """
    import spectral_io
    import unmixing
    from morphisto_io import line

    ims_path = Path(ims_path)
    labels = list(labels)
    line("Loading", f"{ims_path.name}, level {level}")
    volume = spectral_io.load_dask(ims_path, level, chunk_z=chunk_z)
    meta = spectral_io.inspect(ims_path, level)
    C, Z, Y, X = volume.shape
    line("Volume", f"C={C}  Z={Z}  Y={Y}  X={X}  dtype={volume.dtype}")
    if C != A.shape[0]:
        raise ValueError(f"channel mismatch -- the volume has {C} channels, the mixing "
                         f"matrix expects {A.shape[0]}")
    settings = dict(unmix_settings or {})
    t0 = time.time()
    result = unmixing.run_method(
        volume, A, method, chunk_z=chunk_z,
        offset=settings.get("wnnls_offset", 10.0),
        alpha=settings.get("tikhonov_alpha", 0.01))
    line("Unmixed", f"{method} in {time.time() - t0:.1f} s: {result.shape} {result.dtype}")
    vox = (list(voxel_um) if voxel_um is not None and not meta.get("voxel_from_file", True)
           else meta["voxel_um"])

    written = {}
    key = f"unmixed {method}"
    save_ometiff(result, paths[key], labels, vox)
    written[key] = Path(paths[key])
    if separation is not None and "separated" in paths:
        lbl_a, lbl_b = separation["labels"]
        idx_a, idx_b = labels.index(lbl_a), labels.index(lbl_b)
        a_mask, _, _ = unmixing.separation_mask(
            result[idx_a], result[idx_b],
            **{k: separation[k] for k in SEPARATION_KEYS[1:] if separation.get(k) is not None})
        result_sep = result.copy()
        result_sep[idx_a][~a_mask] = 0
        result_sep[idx_b][a_mask] = 0
        save_ometiff(result_sep, paths["separated"], labels, vox)
        line("Separation", f"{lbl_a} / {lbl_b}: {a_mask.mean() * 100:.1f}% {lbl_a}-dominant")
        written["separated"] = Path(paths["separated"])
    return written
