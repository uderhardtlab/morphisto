"""
src/alignment_io.py
What notebook A (``A_alignment.ipynb``) reads and writes around the
registration in ``ibex_aligner``:

- **Settings** -- the alignment settings of the whole-volume and the tile
  panel share ``src/A_alignment_defaults.json`` ('Set as default'); while it
  does not exist they come from the file of earlier versions
  (``notebooks/notebooks/ibex_shared_defaults.json``).
- **Inputs** -- :class:`PathList`: the paths listed in one widget (the moving
  rounds), remembered by :class:`morphisto_io.Remembered` like a file row.
- **Runs** -- a run writes into a folder of the results folder
  (``ibex_aligned/``, ``ibex_tile_aligned/``): :func:`ask_before_run` asks
  before it writes into one that holds results, :func:`log_to` keeps the
  run's log there, :func:`record_run` puts its files in the run record.
- **Export** -- a stitched IMS as one 16-bit TIFF per channel with the voxel
  size: :func:`ims_summary`, :func:`channel_paths`, :func:`export_channels`.
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

import morphisto_io as mio

_SRC = Path(__file__).resolve().parent
DEFAULTS_PATH = _SRC / 'A_alignment_defaults.json'
# where 'Set as default' wrote before (relative to the folder Jupyter ran in)
LEGACY_DEFAULTS = (_SRC.parent / 'notebooks' / 'notebooks' / 'ibex_shared_defaults.json',
                   _SRC.parent / 'notebooks' / 'ibex_shared_defaults.json')

WHOLE_VOLUME_DIR = 'ibex_aligned'       # in the results folder
TILES_DIR = 'ibex_tile_aligned'
CHANNELS_DIR = 'ims_channels'
LOG_NAME = 'ibex_alignment.log'
_LOGGERS = ('ibex_aligner', 'advanced_registration')


# ----------------------------------------------------------------------------
# Settings ('Set as default')
# ----------------------------------------------------------------------------

def defaults_source() -> Optional[Path]:
    """The settings file in use: ``src/A_alignment_defaults.json``, else the
    one of earlier versions; None when there is none."""
    for path in (DEFAULTS_PATH, *LEGACY_DEFAULTS):
        if path.is_file():
            return path
    return None


def read_defaults() -> Dict:
    path = defaults_source()
    if path is None:
        return {}
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def _plain(value):
    """*value* as JSON can store it (numpy scalars, tuples of them)."""
    if hasattr(value, 'item'):
        value = value.item()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def widget_values(widget_map: Mapping[str, object]) -> Dict:
    """``{key: value}`` of the widgets of *widget_map*, JSON-ready."""
    return {key: _plain(w.value) for key, w in widget_map.items()}


def apply_defaults(widget_map: Mapping[str, object]) -> Optional[Path]:
    """Put the saved settings into the widgets of *widget_map* (a value a
    widget does not take is skipped); returns the file read, or None."""
    values = read_defaults()
    for key, value in values.items():
        w = widget_map.get(key)
        if w is None:
            continue
        try:
            if isinstance(value, list) and hasattr(w, 'options'):
                for option in w.options:       # a Dropdown of lists ([4, 2])
                    option = option[1] if isinstance(option, tuple) else option
                    if option == value:
                        value = option
                        break
            w.value = value
        except Exception:
            pass                               # an option that no longer exists
    return defaults_source() if values else None


def save_defaults(widget_map: Mapping[str, object]) -> Path:
    """Store the settings of *widget_map* in ``src/A_alignment_defaults.json``;
    the keys only the other panel has keep their saved values."""
    data = read_defaults()
    data.update(widget_values(widget_map))
    DEFAULTS_PATH.write_text(json.dumps(data, indent=2), encoding='utf-8')
    return DEFAULTS_PATH


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------

class PathList:
    """The paths listed in a widget -- the lines of a Textarea (the moving
    rounds of a :func:`morphisto_widgets.multi_file_row`) or the options of a
    Select (the moving folders) -- as a list, so that
    :class:`morphisto_io.Remembered` stores them and brings them back like a
    file row: only paths that still exist, and only into an empty list."""

    def __init__(self, widget) -> None:
        self.widget = widget

    def _is_list(self) -> bool:
        return hasattr(self.widget, 'options')

    @property
    def value(self) -> List[str]:
        if self._is_list():
            return [str(o) for o in self.widget.options]
        return [ln.strip() for ln in str(self.widget.value).splitlines() if ln.strip()]

    @value.setter
    def value(self, paths) -> None:
        if self.value:                         # filled already: keep it
            return
        if isinstance(paths, str):
            paths = paths.splitlines()
        keep = [str(p).strip() for p in paths or ()
                if str(p).strip() and Path(str(p).strip()).exists()]
        if not keep:
            raise ValueError('none of the remembered paths exists')
        if self._is_list():
            self.widget.options = keep
        else:
            self.widget.value = '\n'.join(keep)
            self.widget._paths = keep          # as multi_file_row's Browse sets it


# ----------------------------------------------------------------------------
# Runs: the folder, the question, the log, the run record
# ----------------------------------------------------------------------------

def has_results(folder) -> bool:
    """True when *folder* holds files."""
    folder = Path(folder)
    return folder.is_dir() and any(p.is_file() for p in folder.iterdir())


def ask_before_run(folder, run: Callable[[Path], object], ask: 'mio.AskName',
                   suggestion: str = 'new') -> bool:
    """``run(folder)`` now when *folder* holds no results; otherwise *ask*
    asks: a folder with an addition to its name (``ibex_aligned_new``), the
    same folder (files of the same name are replaced) or nothing.  True when
    the run started now."""
    folder = Path(folder)
    paths = [folder] if has_results(folder) else []
    return mio.guarded_write(paths, lambda add: run(mio.with_addition(folder, add)),
                             ask, suggestion)


@contextlib.contextmanager
def log_to(folder, name: str = LOG_NAME):
    """The registration's log (``ibex_aligner``, ``advanced_registration``,
    from INFO) into *folder*/*name* while the block runs; warnings also on
    the screen when nothing else shows them.  Yields the log's path."""
    path = Path(folder) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, mode='w', encoding='utf-8')
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(name)s: %(message)s'))
    handlers = [handler]
    if not logging.getLogger().handlers:
        screen = logging.StreamHandler(sys.stderr)
        screen.setLevel(logging.WARNING)
        screen.setFormatter(logging.Formatter('%(levelname)s %(name)s: %(message)s'))
        handlers.append(screen)
    loggers = [logging.getLogger(n) for n in _LOGGERS]
    levels = [lg.level for lg in loggers]
    for lg in loggers:
        for h in handlers:
            lg.addHandler(h)
        if lg.getEffectiveLevel() > logging.INFO:
            lg.setLevel(logging.INFO)
    try:
        yield path
    finally:
        for lg, level in zip(loggers, levels):
            for h in handlers:
                lg.removeHandler(h)
            lg.setLevel(level)
        handler.close()


def record_run(what: str, folder, settings: Mapping, since: float) -> Dict[str, Path]:
    """Put the files a run wrote into *folder* (changed since *since*, a
    ``time.time()``) in the run record with *settings*; prints how many.
    Returns ``{name: path}``."""
    folder = Path(folder)
    files = {p.name: p for p in sorted(folder.iterdir())
             if p.is_file() and p.stat().st_mtime >= since - 1} if folder.is_dir() else {}
    seconds = time.time() - since
    rows = [{'label': f'{what}: {name}', 'path': str(p), 'bytes': p.stat().st_size}
            for name, p in files.items()]
    mio.record('export', files=rows, settings={'run': what, **dict(settings)},
               seconds=round(seconds, 1))
    import morphisto_widgets as mw
    mio.line('Written', f'{len(files)} file(s) in {mw.format_duration(seconds)} -> {folder}')
    return files


# ----------------------------------------------------------------------------
# Export: a stitched IMS as one TIFF per channel
# ----------------------------------------------------------------------------

def ims_summary(path, level: int) -> Dict:
    """What the export needs of the IMS *path* at pyramid *level*: channel
    names, logical and stored (HDF5, maybe padded) shape, data type, chunks,
    voxel size (z, y, x) in um."""
    from ibex_aligner.io.ims_reader import IMSReader

    path = Path(str(path).strip())
    if not str(path).strip() or str(path) == '.' or not path.is_file():
        raise FileNotFoundError(f'choose the stitched .ims first (Browse): {path}')
    with IMSReader(path) as reader:
        ds = reader._get_dataset(channel=0, level=level)
        vs = reader.voxel_size_at_level(level)
        return {'path': path, 'level': level,
                'names': [str(n) for n in reader.metadata.channel_names],
                'shape': tuple(reader.shape_at_level(level)),
                'stored_shape': tuple(reader.shape_at_level_internal(level)),
                'dtype': np.dtype(ds.dtype), 'chunks': ds.chunks,
                'voxel': (float(vs.z), float(vs.y), float(vs.x))}


def ims_summary_html(info: Mapping) -> str:
    """One line on the loaded IMS: channels, type, shape, voxel, size."""
    z, y, x = info['shape']
    vz, vy, vx = info['voxel']
    ch_bytes = int(np.prod(info['shape'])) * info['dtype'].itemsize
    pad = ''
    if info['stored_shape'] != info['shape']:
        sz, sy, sx = info['stored_shape']
        pad = f' | HDF5 padded: {sz}x{sy}x{sx} (will crop)'
    return (f"<b>{len(info['names'])} channels</b> | {info['dtype']} | "
            f"Level {info['level']}: {z}x{y}x{x} | Voxel: {vz:.3f} x {vy:.3f} x {vx:.3f} um | "
            f"~{ch_bytes / 1024**3:.1f} GB/ch | HDF5 chunks: {info['chunks']}{pad}")


def safe_channel_name(name: str) -> str:
    return (str(name).replace('/', '_').replace('\\', '_')
            .replace(':', '_').replace(' ', '_'))


def channel_paths(stitched: Mapping, selected: Sequence[int], addition: str = ''
                  ) -> Dict[str, Path]:
    """The TIFFs the export writes: ``{'Ch <i>: <name>': path}`` -- named
    ``<stem>_ch<i>_<name>.tif`` (+ *addition*) in ``ims_channels/`` of the
    results folder.  *stitched*: :func:`ims_summary` + ``out_dir``."""
    if not stitched:
        raise ValueError('load a stitched .ims first (Load metadata)')
    folder = Path(stitched['out_dir']) / CHANNELS_DIR
    stem = Path(stitched['path']).stem
    names = stitched['names']
    return {f'Ch {i}: {names[i]}': mio.with_addition(
                folder / f'{stem}_ch{i}_{safe_channel_name(names[i])}.tif', addition)
            for i in sorted(selected)}


def channel_index(label: str) -> int:
    """The channel of a :func:`channel_paths` label (``'Ch 3: CD45'`` -> 3)."""
    m = re.match(r'^Ch (\d+):', label)
    if m is None:
        raise ValueError(f'not a channel label: {label!r}')
    return int(m.group(1))


def export_channel(h5_path, ch_idx: int, level: int, out_path, voxel_zyx,
                   compress: bool, logical_shape) -> int:
    """One channel of the IMS as a 3D uint16 ImageJ TIFF with the voxel size.

    Float data are rescaled to 0..65535 over the channel's range (two
    passes); integer data are cast (wider types scaled to 16 bit).  Only the
    logical region is read -- HDF5 datasets may be padded to whole chunks.
    Peak memory: one channel.  Returns the bytes of the volume.
    """
    import h5py
    import tifffile
    from ibex_aligner.pipeline import imagej_calibration

    ds_path = f'DataSet/ResolutionLevel {level}/TimePoint 0/Channel {ch_idx}/Data'
    lz, ly, lx = logical_shape
    with h5py.File(h5_path, 'r') as h5:
        ds = h5[ds_path]
        native_dtype = ds.dtype
        chunk_z = ds.chunks[0] if ds.chunks else 1
        slab_z = max(chunk_z, 16)
        needs_rescale = not np.issubdtype(native_dtype, np.integer)

        if needs_rescale:                      # pass 1: the range
            g_min, g_max = np.float32(np.inf), np.float32(-np.inf)
            for z0 in range(0, lz, slab_z):
                slab = ds[z0:min(z0 + slab_z, lz), :ly, :lx]
                g_min = min(g_min, slab.min())
                g_max = max(g_max, slab.max())
            scale = np.float32(65535.0 / (g_max - g_min) if g_max > g_min else 0.0)
            offset = np.float32(g_min)

        vol = np.empty((lz, ly, lx), dtype=np.uint16)
        for z0 in range(0, lz, slab_z):        # pass 2: read and convert
            z1 = min(z0 + slab_z, lz)
            slab = ds[z0:z1, :ly, :lx]
            if needs_rescale:
                vol[z0:z1] = ((slab - offset) * scale).clip(0, 65535).astype(np.uint16)
            elif native_dtype != np.uint16:
                info = np.iinfo(native_dtype)
                if info.max > 65535:
                    vol[z0:z1] = (slab.astype(np.float32) / info.max * 65535).astype(np.uint16)
                else:
                    vol[z0:z1] = slab.astype(np.uint16)
            else:
                vol[z0:z1] = slab

    resolution, metadata = imagej_calibration(voxel_zyx, {'axes': 'ZYX'})
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(out_path), vol, imagej=True, resolution=resolution,
                     compression='zlib' if compress else None, metadata=metadata,
                     photometric='minisblack')
    return vol.nbytes


def export_channels(ims_path, paths: Mapping[str, object], level: int, compress: bool,
                    show_progress: bool = True) -> None:
    """Write the TIFFs of :func:`channel_paths` (*paths*, as the export panel
    passes them) from the IMS *ims_path* at pyramid *level*; a progress bar
    while it runs."""
    from ibex_aligner.io.ims_reader import IMSReader

    with IMSReader(ims_path) as reader:
        vs = reader.voxel_size_at_level(level)
        logical_shape = reader.shape_at_level(level)
    voxel = (vs.z, vs.y, vs.x)
    bar = None
    if show_progress:
        import morphisto_widgets as mw
        from IPython.display import display
        bar = mw.ProgressBar('Channels')
        display(bar.widget)
        bar.update(0, len(paths))
    try:
        for k, (label, path) in enumerate(paths.items()):
            export_channel(ims_path, channel_index(label), level, path, voxel, compress,
                           logical_shape)
            if bar is not None:
                bar.update(k + 1, len(paths))
    except Exception:
        if bar is not None:
            bar.fail()
        raise
