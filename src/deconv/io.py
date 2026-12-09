"""Image I/O for IMS and TIFF files."""
from __future__ import annotations

import numpy as np
from pathlib import Path
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class VoxelSize:
    z_um: float
    y_um: float
    x_um: float

    def to_tuple(self) -> tuple[float, float, float]:
        return (self.z_um, self.y_um, self.x_um)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_image(
    path: str | Path,
    channel: int = 0,
    level: int = 0,
    voxel_override: VoxelSize | None = None,
) -> tuple[np.ndarray, VoxelSize]:
    """Load a single channel from an IMS or TIFF file.

    Parameters
    ----------
    path : str or Path
    channel : int
    level : int
        Pyramid level (IMS only).
    voxel_override : VoxelSize or None
        If provided, skip metadata parsing and use these values.

    Returns
    -------
    tuple[np.ndarray, VoxelSize]
        (ZYX float32 array, voxel size in microns)
    """
    path = Path(path)
    if path.suffix.lower() == ".ims":
        return _load_ims(path, channel, level)
    return _load_tiff(path, channel, voxel_override=voxel_override)


def list_channels(path: str | Path) -> list[dict]:
    """Return list of dicts with channel info: index, name, emission_nm."""
    path = Path(path)
    if path.suffix.lower() == ".ims":
        return _list_ims_channels(path)
    return _list_tiff_channels(path)


def save_tiff(
    array: np.ndarray,
    path: str | Path,
    voxel_size: VoxelSize,
    compress: bool = True,
    provenance: dict | None = None,
) -> None:
    """Save ZYX array as TIFF with calibrated voxel metadata.

    Parameters
    ----------
    array : np.ndarray
        ZYX volume to save.
    path : str or Path
        Output file path.
    voxel_size : VoxelSize
        Calibrated voxel dimensions in microns.
    compress : bool
        Use zlib compression if imagecodecs is available.
    provenance : dict or None
        If provided, serialized as JSON into the TIFF ImageJ metadata
        under the key ``deconv_provenance``, and also written as a
        companion ``.json`` sidecar file alongside the TIFF.
    """
    import json
    import tifffile

    path = Path(path)
    resolution = (1.0 / voxel_size.x_um, 1.0 / voxel_size.y_um)
    metadata: dict = {"spacing": voxel_size.z_um, "unit": "um", "axes": "ZYX"}

    if provenance is not None:
        metadata["deconv_provenance"] = json.dumps(
            provenance, indent=2, default=str, ensure_ascii=False,
        )

    comp = None
    if compress:
        try:
            # Test if compression works (imagecodecs may be missing)
            import tifffile as _tf
            _tf.TIFF.COMPRESSORS[8]  # DEFLATE
            comp = "zlib"
        except (KeyError, Exception):
            comp = None  # fall back to uncompressed

    tifffile.imwrite(
        str(path),
        array,
        imagej=True,
        bigtiff=array.nbytes > 2**31,
        resolution=resolution,
        metadata=metadata,
        compression=comp,
        photometric="minisblack",
    )
    logger.info(f"Saved {path} ({array.shape}, {array.dtype})")

    # Write companion JSON sidecar
    if provenance is not None:
        sidecar_path = path.with_suffix(".json")
        sidecar_path.write_text(
            json.dumps(provenance, indent=2, default=str, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.info(f"Wrote provenance sidecar: {sidecar_path}")


def export_name(input_path: str | Path = "", channel_name: str = "",
                custom: str = "") -> str:
    """Name (without extension) of notebook C's export: *custom* when given,
    else ``<input stem>_<channel>_deconv`` (``<input stem>_deconv`` without a
    channel name, ``deconvolved`` without an input)."""
    if str(custom).strip():
        return str(custom).strip()
    if not str(input_path).strip():
        return "deconvolved"
    stem = Path(str(input_path).strip()).stem
    if channel_name:
        return f"{stem}_{channel_name.replace(' ', '_').replace('/', '_')}_deconv"
    return f"{stem}_deconv"


def export_paths(out_dir: str | Path, name: str, addition: str = "") -> dict:
    """The files of notebook C's export: ``tiff`` (``<name>.tif``, *addition*
    before the extension, see ``morphisto_io.with_addition``) and its
    provenance ``sidecar`` (the same name, ``.json``), which
    :func:`save_tiff` writes next to it."""
    from morphisto_io import with_addition

    tif = with_addition(Path(out_dir) / f"{name}.tif", addition)
    return {"tiff": tif, "sidecar": tif.with_suffix(".json")}


# ---------------------------------------------------------------------------
# IMS helpers
# ---------------------------------------------------------------------------

def _parse_ims_float(val) -> float:
    if isinstance(val, bytes):
        return float(val.decode())
    if isinstance(val, np.ndarray):
        return float(b"".join(val.flat).decode().strip("\x00"))
    if isinstance(val, np.void):
        return float(val.tobytes().decode().strip("\x00"))
    return float(val)


def _load_ims(
    path: Path, channel: int, level: int,
) -> tuple[np.ndarray, VoxelSize]:
    import h5py

    with h5py.File(str(path), "r") as h5:
        ds_path = (
            f"DataSet/ResolutionLevel {level}/TimePoint 0/"
            f"Channel {channel}/Data"
        )
        data = h5[ds_path][:]

        info = h5["DataSetInfo"]["Image"].attrs
        x0 = _parse_ims_float(info.get("ExtMin0", b"0"))
        x1 = _parse_ims_float(info.get("ExtMax0", b"1"))
        y0 = _parse_ims_float(info.get("ExtMin1", b"0"))
        y1 = _parse_ims_float(info.get("ExtMax1", b"1"))
        z0 = _parse_ims_float(info.get("ExtMin2", b"0"))
        z1 = _parse_ims_float(info.get("ExtMax2", b"1"))

        # Logical dimensions from metadata (Imaris may pad the HDF5 array)
        _dec = lambda k, default: _parse_ims_float(info.get(k, default))
        log_nx = int(_dec("X", b"0")) or data.shape[2]
        log_ny = int(_dec("Y", b"0")) or data.shape[1]
        log_nz = int(_dec("Z", b"0")) or data.shape[0]

        # Crop HDF5 padding to logical dimensions
        if data.shape != (log_nz, log_ny, log_nx):
            logger.info(
                f"IMS padding: HDF5={data.shape} -> "
                f"logical=({log_nz}, {log_ny}, {log_nx})"
            )
            data = data[:log_nz, :log_ny, :log_nx]

        vs = VoxelSize(
            z_um=(z1 - z0) / max(log_nz, 1),
            y_um=(y1 - y0) / max(log_ny, 1),
            x_um=(x1 - x0) / max(log_nx, 1),
        )

    logger.info(
        f"IMS ch{channel} lvl{level}: {data.shape} {data.dtype} "
        f"voxel={vs.z_um:.3f}x{vs.y_um:.3f}x{vs.x_um:.3f}um"
    )
    return data.astype(np.float32), vs


def _list_ims_channels(path: Path) -> list[dict]:
    import h5py

    def _decode(v):
        if isinstance(v, bytes):
            return v.decode()
        if isinstance(v, np.ndarray):
            return b"".join(v.flat).decode().strip("\x00")
        if isinstance(v, np.void):
            return v.tobytes().decode().strip("\x00")
        return str(v)

    channels = []
    with h5py.File(str(path), "r") as h5:
        # Count channels from the dataset tree (reliable)
        tp0 = h5["DataSet"]["ResolutionLevel 0"]["TimePoint 0"]
        n_channels = len(
            [k for k in tp0.keys() if k.startswith("Channel")]
        )
        dsi = h5.get("DataSetInfo")

        for idx in range(n_channels):
            name = f"Channel {idx}"
            em_nm = 0.0
            if dsi is not None:
                key = f"Channel {idx}"
                ch_group = dsi.get(key)
                if ch_group is not None:
                    attrs = ch_group.attrs
                    name = _decode(attrs.get("Name", f"Channel {idx}"))
                    em_raw = attrs.get("LSMEmissionWavelength", b"0")
                    em_str = _decode(em_raw).strip()
                    em_nm = float(em_str) if em_str else 0.0
            channels.append({"index": idx, "name": name, "emission_nm": em_nm})
            idx += 1
    return channels


# ---------------------------------------------------------------------------
# TIFF helpers
# ---------------------------------------------------------------------------

def _load_tiff(
    path: Path, channel: int | None = 0,
    voxel_override: VoxelSize | None = None,
) -> tuple[np.ndarray, VoxelSize]:
    import tifffile

    if channel is None:
        channel = 0

    # imread handles BigTIFF, page-by-page, and edge cases better
    # than TiffFile.asarray()
    data = tifffile.imread(str(path))
    logger.info(f"tifffile.imread: shape={data.shape} dtype={data.dtype}")

    # Parse voxel size from metadata (unless overridden)
    if voxel_override is not None:
        vs = voxel_override
    else:
        try:
            with tifffile.TiffFile(str(path)) as tif:
                vs = _parse_tiff_voxel_size(tif)
        except Exception as exc:
            logger.warning(f"Could not parse TIFF metadata ({exc}), "
                           f"using 1.0 um default.")
            vs = VoxelSize(z_um=1.0, y_um=1.0, x_um=1.0)

    # Handle multi-channel: (C, Z, Y, X) or (Z, C, Y, X)
    if data.ndim == 4:
        if data.shape[0] <= data.shape[1]:
            data = data[channel]
        else:
            data = data[:, channel]
    elif data.ndim == 2:
        data = data[np.newaxis]  # single slice -> (1, Y, X)
    elif data.ndim != 3:
        raise ValueError(f"Expected 2-4D TIFF, got shape {data.shape}")

    return data.astype(np.float32), vs


def _parse_tiff_voxel_size(tif) -> VoxelSize:
    """Extract voxel size from TIFF metadata (ImageJ or OME)."""
    vx = vy = vz = 1.0

    # Z spacing from ImageJ metadata
    ij = getattr(tif, "imagej_metadata", None) or {}
    spacing_z = ij.get("spacing", None)
    if spacing_z is not None:
        vz = float(spacing_z)

    # XY resolution from the first accessible page's TIFF tags
    page = None
    try:
        if len(tif.pages) > 0:
            page = tif.pages[0]
    except (IndexError, TypeError):
        pass

    if page is not None:
        tags = page.tags
        xres_tag = tags.get("XResolution")
        yres_tag = tags.get("YResolution")
        unit_tag = tags.get("ResolutionUnit")

        if xres_tag is not None and yres_tag is not None:
            xr = xres_tag.value
            yr = yres_tag.value
            if isinstance(xr, tuple) and len(xr) == 2 and xr[0] > 0:
                vx = xr[1] / xr[0]
            elif isinstance(xr, (int, float)) and xr > 0:
                vx = 1.0 / xr
            if isinstance(yr, tuple) and len(yr) == 2 and yr[0] > 0:
                vy = yr[1] / yr[0]
            elif isinstance(yr, (int, float)) and yr > 0:
                vy = 1.0 / yr

            unit = unit_tag.value if unit_tag else 1
            if unit == 3:  # centimeters
                vx *= 1e4
                vy *= 1e4

    # Fallback: try OME metadata for XY
    if vx == 1.0 and vy == 1.0:
        try:
            ome = tif.ome_metadata
            if ome and "PhysicalSizeX" in str(ome):
                import xml.etree.ElementTree as ET
                root = ET.fromstring(ome)
                ns = root.tag.split("}")[0] + "}" if "}" in root.tag else ""
                px = root.find(f".//{ns}Pixels")
                if px is not None:
                    vx = float(px.get("PhysicalSizeX", 1.0))
                    vy = float(px.get("PhysicalSizeY", 1.0))
                    if spacing_z is None:
                        vz = float(px.get("PhysicalSizeZ", 1.0))
        except Exception:
            pass

    if vx == 1.0 and vy == 1.0 and vz == 1.0:
        logger.warning(
            "Could not parse voxel size from TIFF metadata; "
            "defaulting to 1.0 um for all axes."
        )

    return VoxelSize(z_um=vz, y_um=vy, x_um=vx)


def _list_tiff_channels(path: Path) -> list[dict]:
    import tifffile

    with tifffile.TiffFile(str(path)) as tif:
        # Read shape from metadata without loading the full array
        series = tif.series
        if series:
            shape = series[0].shape
        else:
            shape = tif.pages[0].shape

    if len(shape) == 4:
        n_ch = shape[0]
    elif len(shape) == 3:
        n_ch = 1
    else:
        n_ch = 1

    return [{"index": i, "name": f"Channel {i}", "emission_nm": 0.0}
            for i in range(n_ch)]


# ---------------------------------------------------------------------------
# .ims export (notebook C): every channel of the image, the deconvolved ones
# in their place
# ---------------------------------------------------------------------------

IMS_KIND = "MORPHISTO C_deconvolution ims"

# attributes of DataSetInfo/Channel <c> that ims_writer writes itself
_WRITER_CHANNEL_ATTRS = {"Name", "Description", "Color", "ColorMode",
                         "ColorOpacity", "ColorRange", "GammaCorrection"}


def ims_export_name(input_path: str | Path = "", custom: str = "") -> str:
    """Name (without extension) of notebook C's ``.ims`` export: *custom*
    when given, else ``<input stem>_deconv`` -- one file per image, not per
    channel: it holds every channel (``deconvolved`` without an input)."""
    return export_name(input_path, "", custom)


def ims_export_paths(out_dir: str | Path, name: str, addition: str = "") -> dict:
    """The files of notebook C's ``.ims`` export: the ``image``
    (``<name>.ims``, *addition* before the extension) and its ``provenance``
    (the same name, ``.json``: which channels are deconvolved, and how)."""
    from morphisto_io import with_addition

    ims = with_addition(Path(out_dir) / f"{name}.ims", addition)
    return {"image": ims, "provenance": ims.with_suffix(".json")}


def read_ims_provenance(path: str | Path) -> dict:
    """The provenance an ``.ims`` of this export carries next to it
    (``<name>.json``): ``{"source": file name, "channels": {"<index>":
    settings}}``; ``{}`` for any other file."""
    import json

    side = Path(path).with_suffix(".json")
    try:
        data = json.loads(side.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, dict) or data.get("kind") != IMS_KIND:
        return {}
    if not isinstance(data.get("channels"), dict):
        data["channels"] = {}
    return data


def _tiff_zyx_shape(path: Path) -> tuple[int, int, int]:
    """One channel's (Z, Y, X) of a TIFF, read from its header -- as
    :func:`_load_tiff` picks it."""
    import tifffile

    with tifffile.TiffFile(str(path)) as tif:
        shape = tuple(tif.series[0].shape) if tif.series else tuple(tif.pages[0].shape)
    if len(shape) == 4:
        return tuple(shape[1:]) if shape[0] <= shape[1] else (shape[0], shape[2], shape[3])
    if len(shape) == 2:
        return (1, *shape)
    return tuple(shape)


@dataclass
class ImsLayout:
    """What the ``.ims`` export takes the channels from: *path* (the input,
    or an earlier export of the same image) at pyramid *level*."""

    path: Path
    level: int
    shape_zyx: tuple[int, int, int]
    names: list
    colors: list
    descriptions: list
    voxel_um: list
    ext_min: list
    dtype: np.dtype
    deconvolved: dict          # {"<index>": settings} of channels deconvolved there

    @property
    def n_channels(self) -> int:
        return len(self.names)


def ims_layout(path: str | Path, level: int = 0,
               voxel_size: VoxelSize | None = None) -> ImsLayout:
    """The channels, size and geometry of *path* (an ``.ims`` at *level*, or a
    TIFF with *voxel_size*, the one the deconvolution used)."""
    import h5py

    path = Path(path)
    if path.suffix.lower() == ".ims":
        from ims_writer import _decode_attr, read_geometry

        geo = read_geometry(path, level)
        with h5py.File(str(path), "r") as h5:
            dtype = h5[f"DataSet/ResolutionLevel {level}/TimePoint 0/Channel 0/Data"].dtype
            descs = []
            for c in range(len(geo.channel_names)):
                grp = h5["DataSetInfo"].get(f"Channel {c}")
                d = (_decode_attr(grp.attrs["Description"]).strip()
                     if grp is not None and "Description" in grp.attrs else "")
                descs.append("" if d == "(description not specified)" else d)
        return ImsLayout(path, level, tuple(geo.shape_zyx), list(geo.channel_names),
                         list(geo.channel_colors), descs, list(geo.voxel_um),
                         list(geo.ext_min), np.dtype(dtype),
                         read_ims_provenance(path).get("channels", {}))
    import tifffile

    vs = voxel_size or _load_tiff_voxel(path)
    names = [c["name"] for c in _list_tiff_channels(path)]
    with tifffile.TiffFile(str(path)) as tif:
        dtype = tif.series[0].dtype if tif.series else tif.pages[0].dtype
    return ImsLayout(path, 0, _tiff_zyx_shape(path), names, [], [""] * len(names),
                     [vs.z_um, vs.y_um, vs.x_um], [0.0, 0.0, 0.0], np.dtype(dtype), {})


def _load_tiff_voxel(path: Path) -> VoxelSize:
    import tifffile

    with tifffile.TiffFile(str(path)) as tif:
        return _parse_tiff_voxel_size(tif)


def ims_base(out_path: str | Path, input_path: str | Path, level: int = 0,
             voxel_size: VoxelSize | None = None) -> ImsLayout:
    """Where the ``.ims`` export takes the other channels from: *out_path*
    when it exists and is an earlier export of the same image (made from a
    file of *input_path*'s name, same size and channels) -- the channels
    deconvolved there stay -- otherwise the input itself."""
    source = ims_layout(input_path, level, voxel_size)
    out_path = Path(out_path)
    if out_path.exists():
        prov = read_ims_provenance(out_path)
        if prov.get("source", "").lower() == Path(input_path).name.lower():
            try:
                earlier = ims_layout(out_path, 0)
            except Exception:                      # e.g. left by an interrupted run
                return source
            if (earlier.shape_zyx == source.shape_zyx
                    and earlier.n_channels == source.n_channels):
                return earlier
    return source


def fit_to_layout(result: np.ndarray, layout: ImsLayout) -> np.ndarray:
    """*result* as the export writes it into *layout*: the same (Z, Y, X) --
    a lower pyramid level may carry padding, cut off here; a crop cannot go
    in (ValueError saying what to do)."""
    shape = tuple(result.shape)
    want = tuple(layout.shape_zyx)
    if shape == want:
        return result
    if all(s >= w for s, w in zip(shape, want)) and layout.level > 0:
        return result[:want[0], :want[1], :want[2]]
    raise ValueError(
        f"the result {shape} is not the whole image {want}: restore the full image "
        f"(untick the crop in 1. LOAD DATA), deconvolve it, then export -- or export "
        f"the crop as TIFF")


def ims_dtype(want: str | np.dtype, layout: ImsLayout) -> np.dtype:
    """The ``.ims``'s data type: float32 when asked for or when the other
    channels are floats (nothing is cut), else uint16 (uint8 channels fit)."""
    if np.dtype(want) == np.float32 or layout.dtype.kind == "f":
        return np.dtype(np.float32)
    return np.dtype(np.uint16)


def ims_export_note(earlier: str | Path, input_path: str | Path, channel: int,
                    level: int = 0, voxel_size: VoxelSize | None = None,
                    out_path: str | Path | None = None) -> str:
    """One sentence for the export panel: what the ``.ims`` export writes to
    *out_path* (default *earlier*), building on *earlier* (the export's name
    without additions, see :func:`ims_base`)."""
    earlier = Path(earlier)
    target = Path(out_path) if out_path is not None else earlier
    base = ims_base(earlier, input_path, level, voxel_size)
    name = base.names[channel] if channel < base.n_channels else f"channel {channel}"
    if base.path == earlier and earlier != Path(input_path):
        done = [base.names[int(c)] for c in sorted(base.deconvolved, key=int)
                if int(c) < base.n_channels and int(c) != channel]
        kept = (f" -- {', '.join(done)} deconvolved there stay"
                f"{'s' if len(done) == 1 else ''}") if done else ""
        if target == earlier:
            return (f"{earlier.name} is an earlier export of this image: {name} goes in"
                    f"{kept}. Overwrite updates it; an addition to the name writes the "
                    f"updated file as a new one.")
        return (f"{earlier.name} is an earlier export of this image: {name} goes into a "
                f"copy of it, {target.name}{kept}.")
    if target.exists():
        return (f"{target.name} exists but is not an export of this image: "
                f"overwriting replaces it.")
    return (f"Every channel of {Path(input_path).name} ({base.n_channels}), {name} "
            f"deconvolved in its place.")


def _cast_block(block: np.ndarray, dtype: np.dtype) -> tuple[np.ndarray, int]:
    """*block* in *dtype* (rounded, clipped to its range) and the number of
    voxels clipped above it."""
    if dtype == np.float32:
        return block.astype(np.float32, copy=False), 0
    top = np.iinfo(dtype).max
    if block.dtype.kind == "f":
        block = np.rint(block)
    over = int(np.count_nonzero(block > top))
    return np.clip(block, 0, top).astype(dtype), over


def write_deconv_ims(
    out_path: str | Path,
    input_path: str | Path,
    channel: int,
    result: np.ndarray,
    *,
    level: int = 0,
    voxel_size: VoxelSize | None = None,
    dtype: str | np.dtype = np.uint16,
    provenance: dict | None = None,
    earlier: str | Path | None = None,
    progress=None,
) -> dict:
    """Write notebook C's ``.ims``: every channel of the image, channel
    *channel* replaced by *result* (its deconvolution, intensities as they
    are: same units as the other channels, rounded and clipped to the range
    of uint16 unless float32), and the provenance next to it (``.json``).

    The other channels come from :func:`ims_base`: an earlier export of the
    same image at *earlier* (default *out_path*; its deconvolved channels
    stay), else the input (*input_path* at pyramid *level*; a TIFF with
    *voxel_size*).  The file is
    written beside *out_path* first and replaces it only when complete.
    Channel names, colours and the input's other channel metadata (emission
    wavelength, ...) are kept; the deconvolved channels say so in their
    Imaris description.

    Returns ``{"clipped": voxels of *result* above uint16, "deconvolved":
    names, "base": the file the other channels came from, "dtype": str}``.
    """
    import json
    import os
    import time

    import h5py
    from ims_writer import ImsGeometry, write_ims_streamed

    out_path, input_path = Path(out_path), Path(input_path)
    base = ims_base(earlier if earlier is not None else out_path, input_path, level,
                    voxel_size)
    if not 0 <= channel < base.n_channels:
        raise ValueError(f"channel {channel} is not in {base.path.name} "
                         f"({base.n_channels} channels)")
    result = fit_to_layout(result, base)
    out_dtype = ims_dtype(dtype, base)
    nz, ny, nx = base.shape_zyx

    prov = dict(provenance or {})
    channels = {k: v for k, v in base.deconvolved.items() if int(k) != channel}
    channels[str(channel)] = prov
    iters = prov.get("n_iterations_run", "?")
    descs = list(base.descriptions)
    descs[channel] = (f"deconvolved by MORPHISTO C (Richardson-Lucy, {iters} iterations, "
                      f"PSF {prov.get('psf_source', '?')}, {time.strftime('%Y-%m-%d')})")

    geometry = ImsGeometry(shape_zyx=(nz, ny, nx), voxel_um=list(base.voxel_um),
                           ext_min=list(base.ext_min), channel_names=list(base.names),
                           channel_colors=list(base.colors))
    clipped = [0]
    is_ims = base.path.suffix.lower() == ".ims"
    h5 = h5py.File(str(base.path), "r") if is_ims else None
    cache: dict = {}

    def read_slab(c: int, z0: int, z1: int) -> np.ndarray:
        if c == channel:
            block, over = _cast_block(result[z0:z1], out_dtype)
            clipped[0] += over
            return block
        if h5 is not None:
            ds = h5[f"DataSet/ResolutionLevel {base.level}/TimePoint 0/Channel {c}/Data"]
            return _cast_block(ds[z0:z1, :ny, :nx], out_dtype)[0]
        if c not in cache:                   # a TIFF: one channel in memory at a time
            cache.clear()
            cache[c] = load_image(base.path, c, voxel_override=voxel_size)[0]
        return _cast_block(cache[c][z0:z1], out_dtype)[0]

    tmp = out_path.with_name(out_path.stem + ".part" + out_path.suffix)
    try:
        write_ims_streamed(tmp, (base.n_channels, nz, ny, nx), out_dtype, read_slab,
                           geometry, channel_descriptions=descs, progress=progress)
        if h5 is not None:                    # the input's other channel metadata
            with h5py.File(str(tmp), "r+") as dst:
                for c in range(base.n_channels):
                    src = h5["DataSetInfo"].get(f"Channel {c}")
                    if src is None:
                        continue
                    grp = dst["DataSetInfo"][f"Channel {c}"]
                    for key, val in src.attrs.items():
                        if key not in _WRITER_CHANNEL_ATTRS and key not in grp.attrs:
                            grp.attrs[key] = val
    except BaseException:
        if h5 is not None:
            h5.close()
        tmp.unlink(missing_ok=True)
        raise
    if h5 is not None:
        h5.close()
    os.replace(tmp, out_path)

    side = {
        "kind": IMS_KIND,
        "source": input_path.name,
        "source_path": str(input_path),
        "level": int(level),
        "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "dtype": out_dtype.name,
        "channel_names": list(base.names),
        "channels": dict(sorted(channels.items(), key=lambda kv: int(kv[0]))),
    }
    out_path.with_suffix(".json").write_text(
        json.dumps(side, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    logger.info(f"Saved {out_path} ({base.n_channels} channels, {out_dtype.name})")
    return {"clipped": clipped[0],
            "deconvolved": [base.names[int(k)] for k in side["channels"]],
            "base": base.path, "dtype": out_dtype.name}
