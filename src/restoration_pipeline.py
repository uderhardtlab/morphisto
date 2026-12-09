"""
src/restoration_pipeline.py
Recipes, previews, full-resolution checks and the streamed full run behind
``notebooks/X_image_restoration.ipynb``.

A :class:`Recipe` holds one chain of :mod:`restoration_ops` steps per channel
(channels without steps are copied unchanged) plus an output
:class:`Geometry` (flips, 90-degree rotation) applied to every channel.

Work flow:

1. :func:`fit_recipe` runs each channel's chain on a coarse pyramid level --
   the preview -- and fits every step that needs whole-volume statistics.
2. :func:`check_boxes` applies the fitted chain to small full-resolution
   boxes (scale effects show here, not on the preview).
3. :func:`commit` streams the full-resolution file through the same fitted
   chain, Z slab by Z slab with halos, into a new ``.ims``.  Each slab is cut
   into sub-blocks processed on a thread pool (SciPy's filters release the
   GIL, so this scales with the cores).

Coordinates follow ``fusion_pipeline``: micrometres in the source's level-0
anchored frame (the first full-resolution voxel centre at 0).  Flips and
rotation act on the output only, so every step -- including stripe
direction -- works in the acquisition frame.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np

import h5_chunks
import restoration_ops as ro
from ims_writer import ImsGeometry, read_geometry, write_ims_streamed

MAX_XY_HALO_VOX = 512      # reach of a check box beyond its edge, per side
LEVEL_CACHE_BYTES = 8e9    # whole preview levels kept in memory (all channels)


# ----------------------------------------------------------------------------
# Source
# ----------------------------------------------------------------------------

def _decode(v) -> str:
    if isinstance(v, bytes):
        return v.decode(errors='replace')
    if isinstance(v, np.ndarray):
        return b''.join(v.flat).decode(errors='replace').strip('\x00')
    return str(v)


# Slabs thinner than the source's chunks (16 planes against 64-deep chunks)
# would inflate every chunk once per slab: the whole chunk row is decoded on
# the first read instead and kept for the next ones, up to this size.
ROW_CACHE_BYTES = 24e9


# ----------------------------------------------------------------------------
# Channel arithmetic: channels computed from two others
# ----------------------------------------------------------------------------

# operation: (menu label, uses channel B)
OPERATIONS = {
    'subtract': ('A - B  (subtract)', True),
    'add': ('A + B  (add)', True),
    'multiply': ('A x B  (multiply)', True),
    'divide': ('A / B  (ratio; 0 where B is 0)', True),
    'max': ('max(A, B)', True),
    'min': ('min(A, B)', True),
    'mean': ('mean(A, B)', True),
    'scale': ('A only  (A x factor)', False),
}
DERIVED_COLOR = (1.0, 0.65, 0.25)              # Imaris colour of a computed channel


@dataclass
class DerivedChannel:
    """A channel computed voxel by voxel from channels *a* and *b* of the
    same file (earlier computed channels included): ``op(wa * A, wb * B)``
    in float32 -- ``scale`` is ``wa * A`` alone, ``divide`` gives 0 where
    the divisor is 0."""

    name: str
    a: int
    op: str = 'subtract'
    b: Optional[int] = None
    wa: float = 1.0
    wb: float = 1.0

    def __post_init__(self) -> None:
        if self.op not in OPERATIONS:
            raise ValueError(f'unknown operation {self.op!r}: one of {", ".join(OPERATIONS)}')
        if OPERATIONS[self.op][1] and self.b is None:
            raise ValueError(f'{self.op} needs a channel B')
        if not OPERATIONS[self.op][1]:
            self.b = None

    def operands(self) -> List[int]:
        return [int(self.a)] + ([int(self.b)] if self.b is not None else [])

    def describe(self, names: Sequence[str]) -> str:
        """``CD44 - 0.4 x Iba1``: the formula with the channels' names."""
        def term(c, w):
            return (f'{_num(w)} x ' if w != 1.0 else '') + names[c]
        a = term(self.a, self.wa)
        if self.op == 'scale':
            return a
        b = term(self.b, self.wb)
        sign = {'subtract': '-', 'add': '+', 'multiply': 'x', 'divide': '/'}.get(self.op)
        return f'{a} {sign} {b}' if sign else f'{self.op}({a}, {b})'

    def to_dict(self) -> Dict:
        return {'name': self.name, 'a': int(self.a), 'op': self.op,
                'b': None if self.b is None else int(self.b),
                'wa': float(self.wa), 'wb': float(self.wb)}

    @classmethod
    def from_dict(cls, d: Dict) -> 'DerivedChannel':
        return cls(str(d['name']), int(d['a']), d.get('op', 'subtract'),
                   None if d.get('b') is None else int(d['b']),
                   float(d.get('wa', 1.0)), float(d.get('wb', 1.0)))


def _num(v: float) -> str:
    return f'{v:g}'


def combine(a: np.ndarray, b: Optional[np.ndarray], d: DerivedChannel,
            n_workers: Optional[int] = None) -> np.ndarray:
    """``d``'s channel from the blocks *a* and *b* (float32, read-only),
    computed plane by plane on a thread pool (NumPy releases the GIL)."""
    out = np.zeros(a.shape, np.float32)
    wa, wb = np.float32(d.wa), np.float32(d.wb)

    def part(z0: int, z1: int) -> None:
        o = out[z0:z1]
        x = a[z0:z1].astype(np.float32)
        if wa != 1:
            x *= wa
        if d.op == 'scale':
            o[...] = x
            return
        y = b[z0:z1].astype(np.float32)
        if wb != 1:
            y *= wb
        if d.op == 'subtract':
            np.subtract(x, y, out=o)
        elif d.op == 'add':
            np.add(x, y, out=o)
        elif d.op == 'multiply':
            np.multiply(x, y, out=o)
        elif d.op == 'divide':
            np.divide(x, y, out=o, where=y != 0)      # stays 0 where y is 0
        elif d.op == 'max':
            np.maximum(x, y, out=o)
        elif d.op == 'min':
            np.minimum(x, y, out=o)
        else:                                          # mean
            np.add(x, y, out=o)
            o *= np.float32(0.5)

    n = len(a)
    parts = max(1, min(n_workers or min(32, os.cpu_count() or 1), n))
    bounds = np.linspace(0, n, parts + 1).astype(int)
    if parts == 1:
        part(0, n)
    else:
        with ThreadPoolExecutor(parts) as pool:
            list(pool.map(lambda k: part(bounds[k], bounds[k + 1]), range(parts)))
    out.flags.writeable = False
    return out


class ImsSource:
    """An ``.ims`` file: geometry, pyramid levels and box reads -- plus the
    channels computed from its channels (:attr:`derived`, channel arithmetic),
    numbered after the file's own and read like them, computed on demand."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.geometry = read_geometry(self.path)
        self.shape0 = tuple(int(v) for v in self.geometry.shape_zyx)
        self.voxel0 = tuple(float(v) for v in self.geometry.voxel_um)
        self.derived: List[DerivedChannel] = []
        with h5py.File(str(self.path), 'r') as f:
            tp = f['DataSet/ResolutionLevel 0/TimePoint 0']
            self.n_base = len([k for k in tp.keys() if k.startswith('Channel')])
            self.dtype = np.dtype(tp['Channel 0/Data'].dtype)
            chunks = tp['Channel 0/Data'].chunks
            self.chunk_depth0 = int(chunks[0]) if chunks else 1
            self.levels = []
            lvl = 0
            while f'DataSet/ResolutionLevel {lvl}' in f:
                grp = f[f'DataSet/ResolutionLevel {lvl}/TimePoint 0/Channel 0']
                shape = tuple(int(float(_decode(grp.attrs[f'ImageSize{a}']))) for a in 'ZYX')
                voxel = tuple(v0 * s0 / s for v0, s0, s in zip(self.voxel0, self.shape0, shape))
                origin = tuple((v - v0) / 2.0 for v, v0 in zip(voxel, self.voxel0))
                self.levels.append({'level': lvl, 'shape': shape, 'voxel_um': voxel,
                                    'origin_um': origin})
                lvl += 1
        names = list(self.geometry.channel_names or [])
        self._names = names + [f'Channel {c}' for c in range(len(names), self.n_base)]
        self._colors = list(self.geometry.channel_colors or [])
        self._level_cache: Dict[Tuple, np.ndarray] = {}
        self._rows: Dict[Tuple, Tuple] = {}       # key -> (z0, z1, decoded chunk rows)
        self._row_lock = threading.RLock()

    # channels: the file's, then the computed ones ---------------------------
    @property
    def n_channels(self) -> int:
        return self.n_base + len(self.derived)

    @property
    def channel_names(self) -> List[str]:
        return self._names + [d.name for d in self.derived]

    @property
    def channel_colors(self) -> List:
        if not self._colors and not self.derived:
            return []
        base = self._colors + [(1.0, 1.0, 1.0)] * (self.n_base - len(self._colors))
        return base[:self.n_base] + [DERIVED_COLOR] * len(self.derived)

    def is_derived(self, c: int) -> bool:
        return int(c) >= self.n_base

    def derived_of(self, c: int) -> DerivedChannel:
        return self.derived[int(c) - self.n_base]

    def _check(self, d: DerivedChannel, index: int) -> None:
        name = d.name.strip()
        if not name:
            raise ValueError('give the new channel a name')
        if name in self.channel_names[:index]:
            raise ValueError(f'a channel is called {name!r} already')
        for c in d.operands():
            if not 0 <= c < index:
                raise ValueError(f'channel {c} does not exist (yet) for {name!r}')

    def add_derived(self, d: DerivedChannel) -> int:
        """Add the computed channel *d*; its channel number."""
        d = DerivedChannel.from_dict({**d.to_dict(), 'name': d.name.strip()})
        self._check(d, self.n_channels)
        self.derived.append(d)
        return self.n_channels - 1

    def remove_derived(self, c: int) -> None:
        """Remove computed channel *c* (refused while another computed channel
        uses it); the later ones move down by one."""
        c = int(c)
        if not self.is_derived(c) or c >= self.n_channels:
            raise ValueError(f'channel {c} is not a computed channel')
        users = [d.name for d in self.derived if c in d.operands()]
        if users:
            raise ValueError(f'{self.channel_names[c]!r} is used by {", ".join(users)}: '
                             'remove those first')
        del self.derived[c - self.n_base]
        for d in self.derived:
            d.a = d.a - 1 if d.a > c else d.a
            if d.b is not None and d.b > c:
                d.b -= 1
        self._forget_derived()

    def set_derived(self, items: Sequence) -> None:
        """Replace the computed channels (``DerivedChannel`` or their dicts)."""
        old = self.derived
        self.derived = []
        try:
            for item in items:
                self.add_derived(item if isinstance(item, DerivedChannel)
                                 else DerivedChannel.from_dict(item))
        except ValueError:
            self.derived = old
            raise
        self._forget_derived()

    def _forget_derived(self) -> None:
        for key in [k for k in self._level_cache if k[0] == 'derived']:
            del self._level_cache[key]

    def describe(self) -> str:
        z, y, x = self.shape0
        vz, vy, vx = self.voxel0
        lv = ', '.join(f"L{d['level']} {d['shape'][0]}x{d['shape'][1]}x{d['shape'][2]}"
                       for d in self.levels)
        return (f'{self.path.name}: {self.n_channels} channel(s) '
                f'({", ".join(self.channel_names)}), {z} x {y} x {x} {self.dtype}, '
                f'voxel {vz:.3f} x {vy:.3f} x {vx:.3f} um\n  pyramid: {lv}')

    def preview_level(self, max_voxels: float = 150e6) -> int:
        """Finest level with at most *max_voxels* voxels per channel."""
        for d in self.levels:
            if math.prod(d['shape']) <= max_voxels:
                return d['level']
        return self.levels[-1]['level']

    def read_level(self, level: int, channel: int) -> np.ndarray:
        """A whole pyramid level of one channel (read-only).

        Kept in memory up to :data:`LEVEL_CACHE_BYTES`: every fit reads the
        preview level, and the gzip-compressed IMS read is single-threaded.
        A computed channel is made from its channels' cached levels.
        """
        if self.is_derived(channel):
            key = ('derived', int(level), int(channel))
        else:
            key = (int(level), int(channel))
        if key not in self._level_cache:
            if self.is_derived(channel):
                d = self.derived_of(channel)
                vol = combine(self.read_level(level, d.a),
                              None if d.b is None else self.read_level(level, d.b), d)
            else:
                vol = self.read(level, channel, *full_ranges(self, level))
            vol.flags.writeable = False
            size = sum(v.nbytes for v in self._level_cache.values())
            while self._level_cache and size + vol.nbytes > LEVEL_CACHE_BYTES:
                size -= self._level_cache.pop(next(iter(self._level_cache))).nbytes
            if vol.nbytes <= LEVEL_CACHE_BYTES:
                self._level_cache[key] = vol
            return vol
        return self._level_cache[key]

    def read(self, level: int, channel: int, zr: Tuple[int, int],
             yr: Tuple[int, int], xr: Tuple[int, int]) -> np.ndarray:
        """Raw block ``[z0:z1, y0:y1, x0:x1]`` of one level and channel
        (read-only).  Gzip chunks are inflated on all cores (:mod:`h5_chunks`);
        a read thinner than the chunks decodes their whole rows once and keeps
        them for the following reads (up to :data:`ROW_CACHE_BYTES`).  A
        computed channel is made from the same box of its channels."""
        if self.is_derived(channel):
            d = self.derived_of(channel)
            return combine(self.read(level, d.a, zr, yr, xr),
                           None if d.b is None else self.read(level, d.b, zr, yr, xr), d)
        key = (int(level), int(channel), tuple(yr), tuple(xr))
        with self._row_lock:
            row = self._rows.get(key)
            if row is not None and row[0] <= zr[0] and zr[1] <= row[1]:
                return row[2][zr[0] - row[0]:zr[1] - row[0]]
            with h5py.File(str(self.path), 'r') as f:
                d = f[f'DataSet/ResolutionLevel {level}/TimePoint 0/Channel {channel}/Data']
                cz = d.chunks[0] if d.chunks else 1
                za, zb = zr[0] // cz * cz, min(d.shape[0], -(-zr[1] // cz) * cz)
                plane = (yr[1] - yr[0]) * (xr[1] - xr[0]) * d.dtype.itemsize
                if (zb - za > zr[1] - zr[0] and (zb - za) * plane <= ROW_CACHE_BYTES
                        and h5_chunks.parallel_readable(d)):
                    # one row per channel a computed channel reads at once (A and
                    # B alternate slab by slab); older rows are freed first
                    self._rows.pop(key, None)
                    while len(self._rows) >= self.row_slots:
                        self._rows.pop(next(iter(self._rows)))
                    rows = h5_chunks.read(d, (slice(za, zb), slice(*yr), slice(*xr)))
                    rows.flags.writeable = False
                    self._rows[key] = (za, zb, rows)
                    return rows[zr[0] - za:zr[1] - za]
                block = h5_chunks.read(d, (slice(*zr), slice(*yr), slice(*xr)))
            block.flags.writeable = False
            return block

    @property
    def row_slots(self) -> int:
        """Decoded chunk rows kept at once: one, or one per channel the
        computed channels read."""
        if not self.derived:
            return 1
        return max(1, len({c for d in self.derived for c in self._base_operands(d)}))

    def _base_operands(self, d: DerivedChannel) -> set:
        out = set()
        for c in d.operands():
            out |= self._base_operands(self.derived_of(c)) if self.is_derived(c) else {c}
        return out

    def release(self) -> None:
        """Drop the decoded chunk rows kept by :meth:`read`."""
        with self._row_lock:
            self._rows = {}


# ----------------------------------------------------------------------------
# Recipe
# ----------------------------------------------------------------------------

@dataclass
class Geometry:
    """Output geometry: flips and rotation.

    ``rot90`` is the number of quarter turns counter-clockwise in XY (as seen
    with Y down, i.e. as napari shows the plane).
    """

    flip_z: bool = False
    flip_y: bool = False
    flip_x: bool = False
    rot90: int = 0

    def is_identity(self) -> bool:
        return not (self.flip_z or self.flip_y or self.flip_x) and self.rot90 % 4 == 0

    def to_dict(self) -> Dict:
        return {'flip_z': self.flip_z, 'flip_y': self.flip_y,
                'flip_x': self.flip_x, 'rot90': int(self.rot90) % 4}

    @classmethod
    def from_dict(cls, d: Dict) -> 'Geometry':
        return cls(bool(d.get('flip_z')), bool(d.get('flip_y')), bool(d.get('flip_x')),
                   int(d.get('rot90', 0)) % 4)

    def describe(self) -> str:
        parts = [f'flip {a}' for a, f in (('Z', self.flip_z), ('Y', self.flip_y),
                                           ('X', self.flip_x)) if f]
        if self.rot90 % 4:
            parts.append(f'rotate {90 * (self.rot90 % 4)} deg')
        return ', '.join(parts) or 'unchanged'


@dataclass
class Recipe:
    """Per-channel chains (missing / empty = channel copied unchanged), the
    source channels written (``channels``; ``None`` = all, others left out)
    and the restored channels whose unchanged original is written too, next
    to the restored one (``originals``); the channels computed from the
    file's channels (``derived``, :class:`DerivedChannel` dicts -- channel
    arithmetic, numbered after the file's own)."""

    chains: Dict[int, List[ro.Step]] = field(default_factory=dict)
    geometry: Geometry = field(default_factory=Geometry)
    output_dtype: str = 'source'          # source | uint8 | uint16 | float32
    channels: Optional[List[int]] = None
    originals: List[int] = field(default_factory=list)
    derived: List[Dict] = field(default_factory=list)

    def chain(self, c: int) -> List[ro.Step]:
        return self.chains.setdefault(int(c), [])

    def processed(self, c: int) -> bool:
        return bool(ro.active(self.chains.get(int(c), [])))

    def output_channels(self, n_channels: int) -> List[int]:
        """The source channels written, in source order, of a file with
        *n_channels* channels."""
        if self.channels is None:
            return list(range(n_channels))
        return sorted({int(c) for c in self.channels if 0 <= int(c) < n_channels})

    def output_plan(self, n_channels: int) -> List[Tuple[int, bool]]:
        """The channels of the output file in order, as ``(source channel,
        restored)``: a restored channel listed in :attr:`originals` comes
        twice, its unchanged original first."""
        plan = []
        for c in self.output_channels(n_channels):
            if self.processed(c) and c in self.originals:
                plan.append((c, False))
            plan.append((c, self.processed(c)))
        return plan

    def keeps_original(self, c: int) -> bool:
        """Channel *c* is written twice: unchanged and restored."""
        return self.processed(c) and int(c) in self.originals

    def made_for(self) -> int:
        """The channel this recipe was made for: the first channel it writes
        that has steps (else the first it writes), or (older recipes, all
        channels written) the first with steps."""
        if self.channels:
            return next((int(c) for c in self.channels if self.chains.get(int(c))),
                        int(self.channels[0]))
        return next((c for c in sorted(self.chains) if self.chains[c]), 0)

    def steps_channel(self, c: int) -> int:
        """The channel whose steps restore channel *c*: :meth:`made_for`, or
        *c* itself in an older recipe that has steps for it."""
        c = int(c)
        return c if self.channels is None and self.chains.get(c) else self.made_for()

    def for_channel(self, c: int) -> 'Recipe':
        """A copy restoring channel *c* alone with this recipe's steps (those
        of :meth:`steps_channel`), geometry and output type (no original
        kept: what else goes into a file is chosen when it is written)."""
        c = int(c)
        return Recipe({c: [ro.Step(st.op, dict(st.params), st.enabled)
                           for st in self.chains.get(self.steps_channel(c), [])]},
                      Geometry.from_dict(self.geometry.to_dict()), self.output_dtype, [c],
                      derived=[dict(x) for x in self.derived])

    def to_dict(self) -> Dict:
        return {'chains': {str(c): [s.to_dict() for s in ch] for c, ch in self.chains.items()},
                'geometry': self.geometry.to_dict(), 'output_dtype': self.output_dtype,
                'channels': None if self.channels is None else [int(c) for c in self.channels],
                'originals': [int(c) for c in self.originals],
                'derived': [dict(x) for x in self.derived]}

    @classmethod
    def from_dict(cls, d: Dict) -> 'Recipe':
        chans = d.get('channels')
        return cls({int(c): [ro.Step.from_dict(s) for s in ch]
                    for c, ch in d.get('chains', {}).items()},
                   Geometry.from_dict(d.get('geometry', {})), d.get('output_dtype', 'source'),
                   None if chans is None else [int(c) for c in chans],
                   [int(c) for c in d.get('originals', [])],
                   [DerivedChannel.from_dict(x).to_dict() for x in d.get('derived', [])])

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @classmethod
    def load(cls, path: str | Path) -> 'Recipe':
        return cls.from_dict(json.loads(Path(path).read_text()))


def output_dtype(recipe: Recipe, source: ImsSource) -> np.dtype:
    if recipe.output_dtype == 'source':
        return source.dtype if source.dtype in (np.uint8, np.uint16, np.float32) else np.dtype(np.uint16)
    return np.dtype(recipe.output_dtype)


def dtype_max(dtype: np.dtype) -> float:
    return float(np.iinfo(dtype).max) if np.issubdtype(dtype, np.integer) else 65535.0


OUTPUT_PCT = 99.99         # preview-result percentile mapped to the output maximum


def fit_output_scale(vol: np.ndarray, recipe: Recipe, source: ImsSource, c: int,
                     restored: bool = True) -> float:
    """Factor from source units to the output type of channel *c* (its
    unchanged original with ``restored=False``).

    Steps work in source units, so a 16-bit (or float) result written as
    8 bit would be clipped at 255: everything brighter saturates.  When the
    output integer type is narrower than the source (or the source is
    float), the :data:`OUTPUT_PCT` percentile of the preview result is
    mapped to the output maximum instead.  A chain ending in a contrast
    stretch has already been mapped (it targets the output range itself).
    """
    out = output_dtype(recipe, source)
    if not np.issubdtype(out, np.integer) or out == source.dtype:
        return 1.0
    if (np.issubdtype(source.dtype, np.integer)
            and np.iinfo(out).max >= np.iinfo(source.dtype).max):
        return 1.0                                   # widening: values fit as they are
    steps = ro.active(recipe.chain(c)) if restored else []
    if steps and steps[-1].op == 'rescale':
        return 1.0
    hi = ro._percentiles(vol, [OUTPUT_PCT])[0]
    return dtype_max(out) / hi if hi > 0 else 1.0


def output_bounds(fitted: 'Fitted', c: int) -> Tuple[float, float]:
    """The values of channel *c* that survive writing, in source units."""
    out = output_dtype(fitted.recipe, fitted.source)
    if not np.issubdtype(out, np.integer):
        return -np.inf, np.inf
    s = fitted.out_scale.get(c, 1.0)
    return float(np.iinfo(out).min) / s, float(np.iinfo(out).max) / s


def as_written(vol: np.ndarray, fitted: 'Fitted', c: int) -> np.ndarray:
    """*vol* (source units) clipped as writing clips it: previews show what
    the output file will contain."""
    lo, hi = output_bounds(fitted, c)
    return np.clip(vol, lo, hi) if np.isfinite(hi) else vol


def to_output(block: np.ndarray, fitted: 'Fitted', c: int, dtype: np.dtype,
              scale: Optional[float] = None) -> np.ndarray:
    """A processed block (source units) in the output type (*scale*: the
    factor to use instead of channel *c*'s fitted one)."""
    s = fitted.out_scale.get(c, 1.0) if scale is None else scale
    return cast(block * s if s != 1.0 else block, dtype)


def original_scale(fitted: 'Fitted', c: int) -> float:
    """Factor into the output type for channel *c*'s unchanged original
    (:func:`fit_output_scale` on the raw preview; the channel's own factor
    when it has no steps)."""
    if not fitted.recipe.processed(c):
        return fitted.out_scale.get(c, 1.0)
    if c not in fitted.orig_scale:
        raw = fitted.before.get(c)
        if raw is None:
            raw = fitted.source.read_level(fitted.level, c).astype(np.float32)
        fitted.orig_scale[c] = fit_output_scale(raw, fitted.recipe, fitted.source, c,
                                                restored=False)
    return fitted.orig_scale[c]


def _per_plane(fn: Callable[[np.ndarray], np.ndarray], block: np.ndarray, dtype: np.dtype,
               n_workers: Optional[int] = None) -> np.ndarray:
    """``fn`` applied plane by plane on a thread pool (NumPy releases the GIL
    in its loops), into a new array of *dtype*."""
    out = np.empty(block.shape, dtype)

    def one(z):
        out[z] = fn(block[z])

    with ThreadPoolExecutor(max(1, min(n_workers or 32, len(block)))) as pool:
        list(pool.map(one, range(len(block))))
    return out


def cast(block: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Clip and round a float block into *dtype*."""
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.rint(block), info.min, info.max).astype(dtype)
    return block.astype(dtype, copy=False)


def apply_geometry(block: np.ndarray, g: Geometry) -> np.ndarray:
    """Flips and rotation of an output block."""
    if g.flip_z:
        block = block[::-1]
    if g.flip_y:
        block = block[:, ::-1]
    if g.flip_x:
        block = block[:, :, ::-1]
    if g.rot90 % 4:
        block = np.rot90(block, k=g.rot90 % 4, axes=(1, 2))
    return np.ascontiguousarray(block)


# ----------------------------------------------------------------------------
# Index arithmetic
# ----------------------------------------------------------------------------

def full_ranges(source: ImsSource, level: int) -> List[Tuple[int, int]]:
    """Index ranges of the whole volume at *level*."""
    return [(0, n) for n in source.levels[level]['shape']]


def halo_vox(chain: Sequence[ro.Step], voxel_um: Sequence[float]) -> Tuple[int, int, int]:
    hz, hy, hx = ro.chain_halo_um(chain)
    return (int(np.ceil(hz / voxel_um[0])),
            min(MAX_XY_HALO_VOX, int(np.ceil(hy / voxel_um[1]))),
            min(MAX_XY_HALO_VOX, int(np.ceil(hx / voxel_um[2]))))


def _ctx(source: ImsSource, level: int, start: Sequence[int], shape: Sequence[int],
         out_max: float) -> ro.BlockContext:
    d = source.levels[level]
    origin = [o + v * s for o, v, s in zip(d['origin_um'], d['voxel_um'], start)]
    return ro.BlockContext.for_block(shape, d['voxel_um'], origin, out_max)


# ----------------------------------------------------------------------------
# Step summaries (what the report needs, a few hundred KB instead of a volume)
# ----------------------------------------------------------------------------

THUMB_PX = 512


def _thumb(img: np.ndarray, px: int = THUMB_PX) -> np.ndarray:
    f = max(1, int(np.ceil(max(img.shape) / px)))
    return np.ascontiguousarray(img[::f, ::f], np.float32)


def summarize(vol: np.ndarray, out_max: float,
              voxel_um: Sequence[float] = (1.0, 1.0, 1.0)) -> Dict:
    """Thumbnails, histogram and image-quality metrics of one volume.

    Metrics: percentiles; *background* (10th percentile); *noise* (wavelet
    estimate on the middle plane, robust to structure); *SNR* = (99th - 50th
    percentile) / noise; *contrast* = (p99 - p1) / (p99 + p1); *saturated* =
    fraction at or above the output maximum.
    """
    from skimage.restoration import estimate_sigma

    step = max(1, int(np.ceil((vol.size / 20e6) ** (1 / 3))))
    sample = vol[::step, ::step, ::step].ravel()
    p1, p10, p50, p99, p999 = np.percentile(sample, [1, 10, 50, 99, 99.9])
    hi = float(np.percentile(sample, 99.99))
    lo = float(sample.min())
    counts, edges = np.histogram(sample, bins=256, range=(lo, max(hi, lo + 1e-6)))
    mid = vol[vol.shape[0] // 2]
    try:
        noise = float(estimate_sigma(mid, channel_axis=None))
    except Exception:
        noise = float('nan')
    f_xz = max(1, int(np.ceil(vol.shape[2] / THUMB_PX)))
    return {
        'voxel_um': tuple(float(v) for v in voxel_um),
        'aspect_xz': float(voxel_um[0] / (voxel_um[2] * f_xz)),
        'mip_xy': _thumb(vol.max(axis=0)),
        'mid_xy': _thumb(mid),
        'mip_xz': np.ascontiguousarray(vol.max(axis=1)[:, ::f_xz], np.float32),
        'hist': (counts, edges),
        'metrics': {
            'mean': float(sample.mean()), 'p1': float(p1), 'p50': float(p50),
            'p99': float(p99), 'p99.9': float(p999), 'background': float(p10),
            'noise': noise,
            'snr': float((p99 - p50) / noise) if noise and noise > 0 else float('nan'),
            'contrast': float((p99 - p1) / (p99 + p1)) if (p99 + p1) else float('nan'),
            'saturated': float((sample >= out_max).mean()),
        },
    }


# ----------------------------------------------------------------------------
# Fit on the preview
# ----------------------------------------------------------------------------

def _is_z_param(name: str) -> bool:
    """A size parameter along Z (else along Y/X)."""
    return name.endswith('_z') or '_z_' in name or name.startswith('tile_z')


def scale_notes(chain: Sequence[ro.Step], voxel_um: Sequence[float]) -> List[str]:
    """Steps whose sizes are below the preview voxel: they act at full
    resolution but show (almost) nothing in the preview."""
    notes = []
    for i, st in enumerate(chain):
        if not st.enabled:
            continue
        spec, p = ro.OPS[st.op], st.full_params()
        for par in spec.params:
            if par.unit != 'um' or not p[par.name]:
                continue
            vox = voxel_um[0] if _is_z_param(par.name) else voxel_um[1]
            if 0 < float(p[par.name]) < vox:
                notes.append(f'step {i + 1} {spec.label}: {par.label} = {p[par.name]:g} um is '
                             f'below the preview voxel ({vox:.2g} um) -- little or no effect in '
                             'the preview; judge it in the full-resolution check')
    return notes


@dataclass
class Fitted:
    """A recipe fitted on one preview level of one source."""

    source: ImsSource
    recipe: Recipe
    level: int
    ranges: List[Tuple[int, int]]                  # preview index ranges
    states: Dict[int, List[Dict]] = field(default_factory=dict)
    before: Dict[int, np.ndarray] = field(default_factory=dict)   # preview volumes
    after: Dict[int, np.ndarray] = field(default_factory=dict)
    summaries: Dict[int, List[Dict]] = field(default_factory=dict)  # input + each step
    seconds: Dict[int, float] = field(default_factory=dict)
    notes: Dict[int, List[str]] = field(default_factory=dict)
    out_scale: Dict[int, float] = field(default_factory=dict)     # see fit_output_scale
    orig_scale: Dict[int, float] = field(default_factory=dict)    # see original_scale

    def merge(self, other: 'Fitted') -> None:
        """Take over the channels *other* fitted (same source and level)."""
        for name in ('states', 'before', 'after', 'summaries', 'seconds', 'notes',
                     'out_scale', 'orig_scale'):
            getattr(self, name).update(getattr(other, name))

    @property
    def voxel_um(self):
        return self.source.levels[self.level]['voxel_um']

    @property
    def origin_um(self):
        d = self.source.levels[self.level]
        return tuple(o + v * r[0] for o, v, r in zip(d['origin_um'], d['voxel_um'], self.ranges))


def fit_recipe(source: ImsSource, recipe: Recipe, level: int,
               channels: Optional[Sequence[int]] = None, keep_steps: bool = True,
               log: Optional[Callable[[str], None]] = None) -> Fitted:
    """Load the preview level, run and fit the chain of every channel in
    *channels* (default: the recipe's output channels).

    The preview volumes before and after are kept (napari shows them); with
    *keep_steps* every step also leaves a :func:`summarize` record for the
    report -- not a volume copy.
    """
    ranges = full_ranges(source, level)
    dtype = output_dtype(recipe, source)
    out_max = dtype_max(dtype)
    fitted = Fitted(source, recipe, level, ranges)
    for c in (recipe.output_channels(source.n_channels) if channels is None else channels):
        raw = source.read_level(level, c).astype(np.float32)
        fitted.before[c] = raw
        vox = source.levels[level]['voxel_um']
        fitted.summaries[c] = [summarize(raw, out_max, vox)] if keep_steps else []
        fitted.notes[c] = scale_notes(recipe.chain(c), vox)
        t0 = time.time()
        if recipe.processed(c):
            ctx = _ctx(source, level, [r[0] for r in ranges], raw.shape, out_max)
            on_step = ((lambda v: fitted.summaries[c].append(summarize(v, out_max, vox)))
                       if keep_steps else None)
            fitted.states[c], out = fit_chain_parallel(raw, recipe.chain(c), ctx, on_step)
        else:
            fitted.states[c], out = [], raw
        fitted.out_scale[c] = s = fit_output_scale(out, recipe, source, c)
        if s != 1.0:
            fitted.notes[c].append(
                f'written as {dtype}: source units x {s:.4g} (the {OUTPUT_PCT:g}th percentile '
                f'of the result becomes {out_max:g}; brighter voxels saturate) -- end the '
                'chain with a contrast stretch to set the mapping yourself')
        fitted.after[c] = as_written(out, fitted, c)
        if keep_steps and recipe.processed(c):          # the last step as written
            lo, hi = output_bounds(fitted, c)
            fitted.summaries[c][-1] = summarize(fitted.after[c], min(hi, out_max), vox)
        fitted.seconds[c] = time.time() - t0
        if log and recipe.processed(c):
            log(f'  ch{c} {source.channel_names[c]}: {len(fitted.states[c])} step(s) in '
                f'{fitted.seconds[c]:.1f}s')
    return fitted


def fit_chain_parallel(vol: np.ndarray, chain: Sequence[ro.Step], ctx: ro.BlockContext,
                       on_step: Optional[Callable[[np.ndarray], None]] = None
                       ) -> Tuple[List[Dict], np.ndarray]:
    """:func:`restoration_ops.fit_chain`, with each step's apply threaded over
    Z sub-blocks (fits always see the whole preview volume).  *on_step*
    receives the volume after each step; only the current one is held."""
    states = []
    cur = np.asarray(vol, np.float32)
    for s in ro.active(chain):
        spec, p = ro.OPS[s.op], s.full_params()
        state = spec.fit(cur, p, ctx) if spec.fit else {}
        cur = _apply_threaded(cur, [s], [state], ctx)
        states.append(state)
        if on_step is not None:
            on_step(cur)
    return states, cur


def _split_plan(shape: Sequence[int], halo: Sequence[int], n_workers: int,
                whole_planes: bool, min_core: int = 4) -> Tuple[int, int]:
    """Axis (0 = Z, 1 = Y) and number of parts for threading a block.

    Each part is processed with the halo on both sides, so its core is kept
    at least twice the halo deep (halo overhead <= 2x) -- a chain with a deep
    Z halo (CLAHE) is split in Y instead, unless it needs whole planes.
    """
    best = (0, 1)
    for axis in ((0,) if whole_planes else (0, 1)):
        core = max(min_core, 2 * int(halo[axis])) if halo[axis] else 1
        parts = max(1, min(n_workers, shape[axis] // core))
        if parts > best[1]:
            best = (axis, parts)
    return best


def _apply_threaded(vol: np.ndarray, chain: Sequence[ro.Step], states: Sequence[Dict],
                    ctx: ro.BlockContext, n_workers: Optional[int] = None,
                    min_planes: int = 4) -> np.ndarray:
    """Apply a fitted chain in sub-blocks on a thread pool, each sub-block
    read with the chain's halo from *vol* and trimmed back (see
    :func:`_split_plan` for the split axis)."""
    halo = halo_vox(chain, ctx.voxel_um)
    n_workers = n_workers or min(32, os.cpu_count() or 1)
    axis, n_parts = _split_plan(vol.shape, halo, n_workers, ro.chain_whole_planes(chain),
                                min_planes)
    if n_parts == 1:
        return ro.run_chain(vol, chain, states, ctx)
    n, h = vol.shape[axis], halo[axis]
    bounds = np.linspace(0, n, n_parts + 1).astype(int)

    def work(k):
        c0, c1 = bounds[k], bounds[k + 1]
        a, b = max(0, c0 - h), min(n, c1 + h)
        if axis == 0:
            sub = ro.BlockContext(ctx.voxel_um, ctx.z_um[a:b], ctx.y_um, ctx.x_um, ctx.out_max)
            return ro.run_chain(vol[a:b], chain, states, sub)[c0 - a:c1 - a]
        sub = ro.BlockContext(ctx.voxel_um, ctx.z_um, ctx.y_um[a:b], ctx.x_um, ctx.out_max)
        return ro.run_chain(vol[:, a:b], chain, states, sub)[:, c0 - a:c1 - a]

    with ThreadPoolExecutor(n_parts) as pool:
        return np.concatenate(list(pool.map(work, range(n_parts))), axis=axis)


# ----------------------------------------------------------------------------
# Full-resolution blocks
# ----------------------------------------------------------------------------

def process_block(fitted: Fitted, c: int, level: int, zr, yr, xr,
                  n_workers: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Raw and processed block ``zr x yr x xr`` of *level*, read with the
    chain's halo (where data exists) and trimmed."""
    source, chain = fitted.source, fitted.recipe.chain(c)
    d = source.levels[level]
    hz, hy, hx = halo_vox(chain, d['voxel_um']) if fitted.recipe.processed(c) else (0, 0, 0)
    rd = [(max(0, a - h), min(n, b + h)) for (a, b), h, n in
          zip((zr, yr, xr), (hz, hy, hx), d['shape'])]
    raw = source.read(level, c, *rd).astype(np.float32)
    trim = tuple(slice(a - ra, a - ra + (b - a)) for (a, b), (ra, _) in zip((zr, yr, xr), rd))
    if not fitted.recipe.processed(c):
        return raw[trim], raw[trim]
    out_max = dtype_max(output_dtype(fitted.recipe, source))
    ctx = _ctx(source, level, [r[0] for r in rd], raw.shape, out_max)
    out = _apply_threaded(raw, chain, fitted.states[c], ctx, n_workers)
    return raw[trim], out[trim]


def check_block(fitted: Fitted, c: int, level: int, zr, yr, xr) -> Tuple[np.ndarray, np.ndarray]:
    """:func:`process_block` with the result clipped as it will be written."""
    raw, out = process_block(fitted, c, level, zr, yr, xr)
    return raw, as_written(out, fitted, c)


CROP_PREVIEW_XY = 256


def crop_box(source: ImsSource, size_xy: int = CROP_PREVIEW_XY, size_z: int = 0,
             centre_um: Optional[Sequence[float]] = None) -> List[Tuple[int, int]]:
    """Full-resolution index ranges of a ``size_xy`` x ``size_xy`` x
    ``size_z`` box (``size_z`` 0 = all planes) around the image centre or
    *centre_um* (z, y, x, level-0 frame), shifted inwards at the edges."""
    d = source.levels[0]
    shape = d['shape']
    sizes = [int(size_z) if size_z and size_z > 0 else shape[0], int(size_xy), int(size_xy)]
    sizes = [max(1, min(s, n)) for s, n in zip(sizes, shape)]
    if centre_um is None:
        centre = [n / 2.0 for n in shape]
    else:
        centre = [(c - o) / v + 0.5 for c, o, v in zip(centre_um, d['origin_um'], d['voxel_um'])]
    out = []
    for c, s, n in zip(centre, sizes, shape):
        a = int(np.clip(round(c - s / 2.0), 0, n - s))
        out.append((a, a + s))
    return out


def preview_box(fitted: Fitted, c: int, ranges: Sequence[Tuple[int, int]],
                keep_steps: bool = True, level: int = 0,
                keep_volumes: bool = False) -> Dict:
    """A box at *level* (full resolution by default) through the chain fitted
    on the preview level -- exactly what the full run writes there -- with a
    :func:`summarize` record after every step (and, with *keep_volumes*, the
    box itself after every step, under ``'steps'``).

    The box is read once with the whole chain's halo; steps run one by one
    on that block and each summary covers the box itself.
    """
    source, recipe = fitted.source, fitted.recipe
    d = source.levels[level]
    rr = [tuple(r) for r in ranges]
    origin = [o + v * a for o, v, (a, _) in zip(d['origin_um'], d['voxel_um'], rr)]
    out_max = dtype_max(output_dtype(recipe, source))
    sat = min(output_bounds(fitted, c)[1], out_max)       # saturation level, source units
    if not recipe.processed(c):
        raw = source.read(level, c, *rr).astype(np.float32)
        sums = [summarize(raw, sat, d['voxel_um'])] if keep_steps else []
        return {'raw': raw, 'processed': as_written(raw, fitted, c), 'summaries': sums,
                'steps': [], 'voxel_um': d['voxel_um'], 'origin_um': origin}
    chain = recipe.chain(c)
    halo = halo_vox(chain, d['voxel_um'])
    rd = [(max(0, a - h), min(n, b + h)) for (a, b), h, n in zip(rr, halo, d['shape'])]
    block = source.read(level, c, *rd).astype(np.float32)
    trim = tuple(slice(a - ra, b - ra) for (a, b), (ra, _) in zip(rr, rd))
    ctx = _ctx(source, level, [r[0] for r in rd], block.shape, out_max)
    raw = block[trim].copy()
    sums = [summarize(raw, out_max, d['voxel_um'])] if keep_steps else []
    steps = []
    active = ro.active(chain)
    for k, (st, state) in enumerate(zip(active, fitted.states[c])):
        block = _apply_threaded(block, [st], [state], ctx)
        view = block[trim]
        if k == len(active) - 1:                   # the last step as written
            view = as_written(view, fitted, c)
        if keep_steps:
            sums.append(summarize(view, sat, d['voxel_um']))
        if keep_volumes:
            steps.append(view.copy())
    return {'raw': raw, 'processed': as_written(block[trim], fitted, c), 'summaries': sums,
            'steps': steps, 'voxel_um': d['voxel_um'], 'origin_um': origin}


def default_check_centres(fitted: Fitted) -> np.ndarray:
    """Centre of the volume plus two diagonal points, in um."""
    d0 = fitted.source.levels[0]
    r = full_ranges(fitted.source, 0)
    lo = np.array([o + v * a for o, v, (a, _) in zip(d0['origin_um'], d0['voxel_um'], r)])
    hi = np.array([o + v * (b - 1) for o, v, (_, b) in zip(d0['origin_um'], d0['voxel_um'], r)])
    mid = (lo + hi) / 2
    return np.array([mid, lo + 0.25 * (hi - lo), lo + 0.75 * (hi - lo)])


def check_boxes(fitted: Fitted, centres_um: Sequence[Sequence[float]],
                size_um: Sequence[float], channels: Optional[Sequence[int]] = None,
                level: int = 0) -> List[Dict]:
    """Raw / processed full-resolution boxes around *centres_um* (z, y, x)."""
    source = fitted.source
    d = source.levels[level]
    out = []
    if channels is None:
        channels = fitted.recipe.output_channels(source.n_channels)
    chans = [c for c in channels if fitted.recipe.processed(c)]
    for k, centre in enumerate(np.asarray(centres_um, float).reshape(-1, 3)):
        rngs = []
        for ctr, s, n, v, o in zip(centre, size_um, d['shape'], d['voxel_um'], d['origin_um']):
            i0 = int(np.clip(round((ctr - s / 2 - o) / v), 0, n - 1))
            i1 = int(np.clip(round((ctr + s / 2 - o) / v), i0 + 1, n))
            rngs.append((i0, i1))
        for c in chans:
            t0 = time.time()
            raw, proc = check_block(fitted, c, level, *rngs)
            out.append({'index': k + 1, 'channel': c, 'centre_um': [float(v) for v in centre],
                        'raw': raw, 'processed': proc, 'voxel_um': d['voxel_um'],
                        'origin_um': [o + v * a for o, v, (a, _) in
                                      zip(d['origin_um'], d['voxel_um'], rngs)],
                        'seconds': time.time() - t0})
    return out


# ----------------------------------------------------------------------------
# Commit
# ----------------------------------------------------------------------------

def output_geometry(source: ImsSource, recipe: Recipe) -> Tuple[Tuple[int, int, int], ImsGeometry]:
    """Output (Z, Y, X) shape and IMS geometry after rotation, with the names
    and colours of the output channels (:meth:`Recipe.output_plan`; a channel
    written twice: its original under its name, the restored one as
    ``<name> restored``)."""
    plan = recipe.output_plan(source.n_channels)
    names = [source.channel_names[c] + (' restored' if restored and recipe.keeps_original(c)
                                        else '') for c, restored in plan]
    colors = source.channel_colors
    shape = list(source.shape0)
    vz, vy, vx = source.voxel0
    g0 = source.geometry
    ext_min = list(g0.ext_min)                    # x, y, z
    if recipe.geometry.rot90 % 2:
        shape = [shape[0], shape[2], shape[1]]
        vy, vx = vx, vy
        ext_min = [ext_min[1], ext_min[0], ext_min[2]]
    ext_max = [ext_min[0] + shape[2] * vx, ext_min[1] + shape[1] * vy, ext_min[2] + shape[0] * vz]
    geom = ImsGeometry(shape_zyx=tuple(shape), voxel_um=[vz, vy, vx], ext_min=ext_min,
                       ext_max=ext_max, unit=g0.unit,
                       channel_names=names,
                       channel_colors=[colors[c] for c, _ in plan if c < len(colors)] or None)
    return tuple(shape), geom


IO_FACTOR = 2.0        # float32 copies outside the chain: raw read + cast output


def row_cache_bytes(source: ImsSource, slab_z: int) -> int:
    """Decoded source chunk rows :meth:`ImsSource.read` keeps while slabs of
    *slab_z* planes are read (none when slabs are as deep as the chunks)."""
    cz = source.chunk_depth0
    if slab_z % cz == 0:
        return 0
    rows = -(-slab_z // cz) * cz
    size = rows * source.shape0[1] * source.shape0[2] * source.dtype.itemsize
    return int(size) * source.row_slots if size <= ROW_CACHE_BYTES else 0


def memory_plan(source: ImsSource, recipe: Recipe, slab_z: Optional[int] = None,
                ram_fraction: float = 0.5) -> Dict:
    """Slab depth and peak-RAM estimate for :func:`commit`.

    Per slab: the slab plus its Z halo as float32, times the chain's
    working-memory factor (:attr:`restoration_ops.OpSpec.mem_factor`) plus
    :data:`IO_FACTOR`; the writer prefetches the next slab and keeps pyramid
    level 1 of the channel being written (1/8 of it, output dtype).  Slabs
    are made at least twice the largest halo deep, so halo re-reads cost at
    most 2x, and no deeper than *ram_fraction* of the available RAM allows
    (multiples of 16, the IMS chunk depth).
    """
    import psutil

    shape, _ = output_geometry(source, recipe)
    chains = [recipe.chain(c) for c in recipe.output_channels(source.n_channels)
              if recipe.processed(c)]
    halos = [halo_vox(ch, source.voxel0) for ch in chains] or [(0, 0, 0)]
    hz = max(h[0] for h in halos)
    plane = source.shape0[1] * source.shape0[2] * 4          # whole planes are read
    factor = max([ro.chain_mem_factor(ch) for ch in chains] or [0.0]) + IO_FACTOR
    itemsize = output_dtype(recipe, source).itemsize
    level1 = shape[0] * shape[1] * shape[2] * itemsize / 8
    avail = psutil.virtual_memory().available
    budget = ram_fraction * avail - level1

    def slab_bytes(z):
        # the slab being processed at full working memory, the prefetched one raw
        return (z + 2 * hz) * plane * (factor + IO_FACTOR)

    if slab_z is None:
        z = max(16, -(-2 * hz // 16) * 16)                  # >= 2 x halo
        while z < 256 and slab_bytes(z + 16) < min(budget, 24e9):
            z += 16
        slab_z = z
    rows = row_cache_bytes(source, slab_z)
    peak = slab_bytes(slab_z) + level1 + rows
    return {'slab_z': int(slab_z), 'halo_z': int(hz), 'peak_bytes': float(peak),
            'available_bytes': float(avail), 'level1_bytes': float(level1),
            'row_cache_bytes': float(rows),
            'halo_overhead': float((slab_z + 2 * hz) / slab_z),
            'fits': peak < 0.8 * avail}


def describe_memory_plan(plan: Dict) -> str:
    return (f"slabs of {plan['slab_z']} planes (Z halo {plan['halo_z']}, "
            f"{plan['halo_overhead']:.1f}x read/compute), peak RAM ~"
            f"{plan['peak_bytes'] / 1e9:.1f} GB of {plan['available_bytes'] / 1e9:.0f} GB "
            f"available (pyramid level 1: {plan['level1_bytes'] / 1e9:.1f} GB"
            + (f", source chunk rows: {plan['row_cache_bytes'] / 1e9:.1f} GB"
               if plan.get('row_cache_bytes') else '') + ')')


def _fmt(v: Any) -> str:
    if isinstance(v, bool) or not isinstance(v, (int, float, np.number)):
        return str(v)
    v = float(v)
    return f'{v:.0f}' if 1e3 <= abs(v) < 1e9 else f'{v:.4g}'


def _fitted_text(state: Dict) -> str:
    """The values a step fitted on the preview, one line: scalars and short
    lists as they are, long lists as their span, arrays by shape; tile and
    plane coordinates (``*_um``) left out."""
    parts = []
    for key, v in ro.public_state(state).items():
        if key.endswith('_um') and isinstance(v, list):
            continue
        if isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v):
            v = (' '.join(_fmt(x) for x in v) if len(v) <= 6
                 else f'{_fmt(min(v))} .. {_fmt(max(v))} ({len(v)} values)')
        parts.append(f'{key} {_fmt(v)}')
    return ', '.join(parts)


def describe_run(fitted: Fitted, out_path: Optional[str | Path] = None,
                 compute: Optional[str] = None) -> str:
    """What a full run will do, as text: input and output, then per channel
    every step in order with its parameters (sizes also in full-resolution
    voxels) and what it fitted on the preview, the conversion into the output
    type, the memory plan and the compute device.

    Parameters
    ----------
    fitted : Fitted
        The recipe fitted on the preview (the values the run will use).
    out_path : str or Path, optional
        Output ``.ims``.
    compute : str, optional
        Compute device description (``restoration_backend.describe()``).
    """
    source, recipe = fitted.source, fitted.recipe
    dtype = output_dtype(recipe, source)
    shape, _ = output_geometry(source, recipe)
    vox = source.voxel0
    d = source.levels[fitted.level]
    n = source.n_channels
    chans = recipe.output_channels(n)
    plan = recipe.output_plan(n)
    lines = [
        'RUN SUMMARY',
        f'input    {source.path.name}: {n} channel(s), ' + ' x '.join(map(str, source.shape0))
        + f' {source.dtype}, voxel ' + ' x '.join(f'{v:.4g}' for v in vox) + ' um',
        f"output   {out_path if out_path is not None else '(not chosen)'}",
        f'         {len(plan)} channel(s), ' + ' x '.join(map(str, shape)) + f' {dtype}, '
        'geometry: ' + recipe.geometry.describe(),
        f"fitted on preview level {fitted.level} ({' x '.join(map(str, d['shape']))}, voxel "
        + ' x '.join(f'{v:.3g}' for v in d['voxel_um']) + ' um)',
    ]
    for c in range(n):
        lines.append('')
        name = f'ch{c} {source.channel_names[c]}'
        if source.is_derived(c):                   # channel arithmetic: its formula
            name += f' (= {source.derived_of(c).describe(source.channel_names)})'
        chain = recipe.chain(c)
        if c not in chans:
            lines.append(f'{name}: not written')
            continue
        if not recipe.processed(c):
            lines.append(f'{name}: copied unchanged')
            continue
        if recipe.keeps_original(c):
            orig = source.channel_names[c]
            lines.append(f'{name}: {len(ro.active(chain))} step(s), written as '
                         f'"{orig} restored"; the original is kept as "{orig}" (copied '
                         'unchanged' + (f', x {_fmt(original_scale(fitted, c))}'
                                        if original_scale(fitted, c) != 1.0 else '') + ')')
        else:
            lines.append(f'{name}: {len(ro.active(chain))} step(s)')
        states = iter(fitted.states.get(c, []))
        for i, st in enumerate(chain, 1):
            spec, p = ro.OPS[st.op], st.full_params()
            if not st.enabled:
                lines.append(f'  {i}. {spec.label}  -- disabled')
                continue
            lines.append(f'  {i}. {spec.label}')
            params = []
            for par in spec.params:
                v = p[par.name]
                text = f'{par.label}: {_fmt(v)}' + (f' {par.unit}' if par.unit else '')
                if par.unit == 'um' and isinstance(v, (int, float)):
                    text += f' ({float(v) / vox[0 if _is_z_param(par.name) else 1]:.3g} vox)'
                params.append(text)
            if params:
                lines.append('       ' + ';  '.join(params))
            fit = _fitted_text(next(states, {}))
            if fit:
                lines.append(f'       fitted: {fit}')
        if np.issubdtype(dtype, np.integer):
            lo, hi = output_bounds(fitted, c)
            scale = fitted.out_scale.get(c, 1.0)
            lines.append(f'  written as {dtype}: values {_fmt(max(lo, 0.0))} .. {_fmt(hi)} '
                         f'-> {np.iinfo(dtype).min} .. {np.iinfo(dtype).max} (x {_fmt(scale)}), '
                         'clipped beyond')
    lines += ['', 'memory   ' + describe_memory_plan(memory_plan(source, recipe))]
    if compute:
        lines.append('compute  ' + compute)
    return '\n'.join(lines)


def commit(fitted: Fitted, out_path: str | Path, slab_z: Optional[int] = None,
           n_workers: Optional[int] = None,
           progress: Optional[Callable[[int, int], None]] = None,
           log: Optional[Callable[[str], None]] = None) -> Dict:
    """Stream the full-resolution source through the fitted recipe into a new
    ``.ims`` (the recipe's output channels; unprocessed ones copied, geometry
    applied to all).
    """
    source, recipe = fitted.source, fitted.recipe
    chans = recipe.output_plan(source.n_channels)  # output channel k = chans[k]
    if not chans:
        raise ValueError('no channel selected for writing')
    dtype = output_dtype(recipe, source)
    shape, geom = output_geometry(source, recipe)
    full = full_ranges(source, 0)
    zc = full[0][1]
    plan = memory_plan(fitted.source, fitted.recipe, slab_z)
    if not plan['fits']:
        raise MemoryError('not enough RAM for this run: ' + describe_memory_plan(plan)
                          + ' -- reduce Z-heavy steps (median Z, large Gaussians)')
    slab_z = plan['slab_z']
    originals = {c: original_scale(fitted, c) for c, restored in chans if not restored}
    t0 = time.time()

    def read_slab(k: int, z0: int, z1: int) -> np.ndarray:
        c, restored = chans[k]
        if recipe.geometry.flip_z:                 # output planes come from the far end
            z0, z1 = zc - z1, zc - z0
        if restored:
            _, block = process_block(fitted, c, 0, (z0, z1), full[1], full[2], n_workers)
            scale = None
        else:                                      # unchanged: no halo, no chain
            block = source.read(0, c, (z0, z1), full[1], full[2]).astype(np.float32)
            scale = originals[c]
        out = _per_plane(lambda b: to_output(b, fitted, c, dtype, scale), block, dtype,
                         n_workers)
        return apply_geometry(out, recipe.geometry)

    if log:
        log(f'writing {Path(out_path).name}: {len(chans)} x {shape[0]} x {shape[1]} x '
            f'{shape[2]} {dtype}, geometry: {recipe.geometry.describe()}')
        log('  ' + describe_memory_plan(plan))
    try:
        path = write_ims_streamed(out_path, (len(chans), *shape), dtype, read_slab,
                                  geom, build_pyramid=True, slab_z=slab_z, progress=progress)
    finally:
        source.release()
    seconds = time.time() - t0
    return {'output': Path(path), 'shape_zyx': shape, 'dtype': str(dtype),
            'seconds': seconds, 'size_bytes': Path(path).stat().st_size,
            'slab_z': slab_z, 'memory_plan': plan}


def batch(paths: Sequence[str | Path], recipe: Recipe, out_dir: str | Path,
          refit: bool = True, fitted_template: Optional[Fitted] = None,
          max_preview_voxels: float = 150e6, suffix: str = '_restored',
          report: Optional[Callable[[Fitted, Dict, Path], Path]] = None,
          log: Callable[[str], None] = print) -> List[Dict]:
    """Apply *recipe* to several files.

    With *refit* every file gets its own preview fit (percentiles, profiles
    and curves of that file); otherwise the states fitted on
    *fitted_template* are reused as they are.
    """
    results = []
    for k, p in enumerate(paths):
        p = Path(p)
        log(f'[{k + 1}/{len(paths)}] {p.name}')
        source = ImsSource(p)
        source.set_derived(recipe.derived)          # the recipe's channel arithmetic
        level = source.preview_level(max_preview_voxels)
        if refit or fitted_template is None:
            fitted = fit_recipe(source, recipe, level, keep_steps=report is not None, log=log)
        else:
            fitted = fit_recipe(source, recipe, level, keep_steps=False)
            fitted.states = {c: list(s) for c, s in fitted_template.states.items()}
            fitted.out_scale = dict(fitted_template.out_scale)
        out = Path(out_dir) / f'{p.stem}{suffix}.ims'
        res = commit(fitted, out, log=log)
        if report is not None:
            res['report'] = report(fitted, res, out.with_suffix('.html'))
        log(f'  -> {out.name} ({res["seconds"]:.0f}s)')
        results.append(res)
    return results
