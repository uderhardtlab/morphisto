"""
src/restoration_widgets.py
Widgets of ``notebooks/X_image_restoration.ipynb``: load, recipe builder,
preview, variants, full-resolution check, full run, batch.

All state lives in one :class:`RestorationSession`; each section is a small
panel class that reads and writes it.  Images are shown through HTML / Image
widgets (embedded PNGs) rather than plots in an Output area, which some
notebook frontends drop when a button callback draws them.

The session's :class:`Profile` names the notebook the panels serve: its
results folder, its saved defaults, its operations and its step names.
``X_confocal_restoration`` uses the panels too (:data:`CONFOCAL`, its recipe
part after CARE-iso).
"""

from __future__ import annotations

import html
import itertools
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import ipywidgets as widgets
import numpy as np
from IPython.display import display

import morphisto_widgets as mw
import restoration_backend as rb
import restoration_ops as ro
import restoration_pipeline as rp
import restoration_report as rr
from ims_writer import read_geometry

NB = 'X_image_restoration'
ADDITION = 'restored'          # outputs: <input stem>_<addition>.ims, addition editable
PREVIEW_MAX_VOXELS = 150e6     # default preview: finest level up to this many voxels
CROP_LAYER = 'crop centre'     # napari points layer: where the crop preview sits
CROP_BOX = 'crop box'          # napari labels layer: the crop's outline on the overview
_ST = {'description_width': '130px'}


def _lay(w='240px'):
    return widgets.Layout(width=w)


# ----------------------------------------------------------------------------
# Profiles: the notebook the panels serve
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Profile:
    """What differs between the notebooks that use these panels.

    Attributes
    ----------
    notebook : str
        Results folder ``<data folder>/<notebook>/`` (``workspace``).
    defaults : str
        Prefix of the saved widget defaults and of the per-operation defaults.
    ops : tuple of str
        Operations offered, by name; a loaded recipe drops the others.
    load_step, recipe_step : str
        How messages name the load and the recipe section.
    channel_step : str
        Where the channel menu is, when not in the load section.
    """

    notebook: str
    defaults: str
    ops: Tuple[str, ...]
    load_step: str = 'section 1'
    recipe_step: str = 'section 2'
    channel_step: str = ''

    @property
    def channel_where(self) -> str:
        """Where messages send the user to choose the channel."""
        return self.channel_step or self.load_step


IMAGE = Profile(NB, NB, tuple(ro.OPS))
# the pipeline's step D (after deconvolution, on the unmixed, deconvolved data):
# the same tool, its results in <data>/D_image_restoration
# (step defaults and 'Set as default' settings shared with X_image_restoration);
# its channel menu opens the recipe part (LoadPanel(channel_here=False))
C_IMAGE = Profile('D_image_restoration', NB, tuple(ro.OPS),
                  '1. LOAD DATA', '3. RECIPE AND PREVIEW', 'the Channel menu above')
CONFOCAL = Profile('X_confocal_restoration', 'X_confocal_recipe',      # after CARE-iso
                   tuple(op for op in ro.OPS if op != 'destripe'),     # light-sheet only
                   '7. RESTORED STACK', '8. RECIPE & PREVIEW')


# ----------------------------------------------------------------------------
# Per-operation defaults ('set as default' on a step)
# ----------------------------------------------------------------------------

def op_defaults_file(profile: Profile = IMAGE) -> Path:
    """Where *profile* keeps its per-operation defaults."""
    return mw._DEFAULTS_DIR / f'{profile.defaults}_op_defaults.json'


def load_op_defaults(profile: Profile = IMAGE) -> Dict[str, Dict]:
    """Saved parameter defaults per operation (``{op: {param: value}}``)."""
    try:
        return json.loads(op_defaults_file(profile).read_text())
    except (OSError, ValueError):
        return {}


def save_op_default(step: ro.Step, profile: Profile = IMAGE) -> Dict:
    """Store *step*'s parameters as the defaults of its operation."""
    names = {p.name for p in ro.OPS[step.op].params}
    params = {k: v for k, v in step.full_params().items() if k in names}
    data = load_op_defaults(profile)
    data[step.op] = params
    op_defaults_file(profile).write_text(json.dumps(data, indent=2))
    return params


def new_step(op: str, profile: Profile = IMAGE) -> ro.Step:
    """A step with the saved defaults of *op* (built-in values otherwise)."""
    names = {p.name for p in ro.OPS[op].params}
    saved = {k: v for k, v in load_op_defaults(profile).get(op, {}).items() if k in names}
    return ro.Step(op, saved)


# ----------------------------------------------------------------------------
# Output names: never replace a file without asking (shared: morphisto_io)
# ----------------------------------------------------------------------------

import morphisto_io as mio  # noqa: E402
from morphisto_io import (AskName, clean_addition, free_addition,  # noqa: E402,F401
                          with_addition)


def output_path(folder: Path, source: Path, addition: str) -> Path:
    """``<folder>/<source stem>_<addition>.ims``.  An addition with nothing
    left after :func:`clean_addition` becomes ``restored``: an output never
    takes the name of its input."""
    return Path(folder) / f'{Path(source).stem}_{clean_addition(addition) or ADDITION}.ims'


def channel_tag(names: Sequence[str], c: int) -> str:
    """Channel *c* as a file-name addition: its name, else ``ch<c>``."""
    return (clean_addition(names[c]) if c < len(names) else '') or f'ch{c}'


# ----------------------------------------------------------------------------
# Session
# ----------------------------------------------------------------------------

class RestorationSession:
    """Source, recipe, preview mode, results and the napari viewers.

    Two preview modes:

    - ``'level'``: the whole volume at a downsampled pyramid level
      (:attr:`level`), shown in the main viewer.
    - ``'crop'``: a full-resolution crop (:attr:`crop_xy` x :attr:`crop_xy`
      x :attr:`crop_z`, 0 = all planes) placed with a point on the overview
      in the main viewer; each step of the chain is shown in a separate crop
      viewer.  Fits still come from :attr:`level` -- the default level in
      this mode -- because they describe the whole volume.

    *profile* names the notebook served (:class:`Profile`).
    """

    def __init__(self, profile: Profile = IMAGE) -> None:
        self.profile = profile
        self.source: Optional[rp.ImsSource] = None
        self.recipe = rp.Recipe()
        self.mode = 'crop'                       # default preview: full-resolution crop
        self.level = 0                         # pyramid level fits are made on
        self.crop_xy = rp.CROP_PREVIEW_XY
        self.crop_z = 0                          # 0 = all planes
        self.fitted: Optional[rp.Fitted] = None
        self._fit_key = None                     # what self.fitted was fitted for
        self.checks: List[Dict] = []
        self.output_dir: Optional[Path] = None
        # display scale of napari layers and preview images: 'all' = every step
        # of a channel on one robust range spanning all of them, 'input' = the
        # input's range, 'auto' = each image stretched on its own
        self.display_scale = 'all'
        self.display_cmap = 'inferno'            # colour map of intensity layers / images
        self.display_gamma = 1.0                 # display gamma (< 1 lifts dim values)
        self.viewer = None                       # overview / level previews
        self.crop_viewer = None                  # full-resolution crop, step by step
        self.listeners = []                      # called after a new source loads
        self.channel_listeners = []              # called after the channel changes
        self.derived_listeners = []              # after a computed channel came or went

    @property
    def preview_crop(self) -> bool:
        return self.mode == 'crop'

    def require(self) -> rp.ImsSource:
        if self.source is None:
            raise RuntimeError(f'load an .ims file first ({self.profile.load_step})')
        return self.source

    @property
    def channel(self) -> int:
        """The source channel restored and written -- the only one in the
        output (0 before a file is loaded)."""
        if self.source is None:
            return 0
        chans = self.recipe.output_channels(self.source.n_channels)
        return chans[0] if chans else 0

    def set_channel(self, c: int) -> None:
        """Restore channel *c* with the current steps (they follow the channel)."""
        self.recipe = self.recipe.for_channel(c)
        self.channels_changed()

    def set_recipe(self, recipe: rp.Recipe) -> None:
        """Make *recipe* current on the channel chosen in section 1, whichever
        channel it was made for (:meth:`rp.Recipe.for_channel`); its computed
        channels (channel arithmetic) replace the file's."""
        src = self.require()
        mine = [d.to_dict() for d in src.derived]
        if recipe.derived and recipe.derived != mine:
            src.set_derived(recipe.derived)
        target = self.channel if self.channel < src.n_channels else 0
        self.recipe = recipe.for_channel(target)
        self.recipe.derived = [d.to_dict() for d in src.derived]
        if recipe.derived and recipe.derived != mine:
            self.derived_changed()
        self.channels_changed()

    def channels_changed(self) -> None:
        for fn in self.channel_listeners:
            fn()

    # channel arithmetic -------------------------------------------------------
    def _current(self) -> int:
        chans = self.recipe.channels or [0]
        return int(chans[0])

    def add_derived(self, d: rp.DerivedChannel) -> int:
        """Commit the computed channel *d*: a channel of the file from now on."""
        c = self.require().add_derived(d)
        self.derived_changed()
        return c

    def remove_derived(self, c: int) -> None:
        """Remove computed channel *c*; the recipe's channel follows the
        renumbering (channel 0 when it was *c*)."""
        src = self.require()
        cur = self._current()
        src.remove_derived(c)
        target = 0 if cur == c else cur - 1 if cur > c else cur
        if target != cur:
            self.recipe = self.recipe.for_channel(target)
        self.derived_changed()
        self.channels_changed()

    def derived_changed(self) -> None:
        """The recipe keeps the computed channels' definitions; panels renew
        their channel menus."""
        src = self.require()
        self.recipe.derived = [d.to_dict() for d in src.derived]
        if self._current() >= src.n_channels:
            self.recipe = self.recipe.for_channel(0)
            self.channels_changed()
        for fn in self.derived_listeners:
            fn()

    def fit(self, channels: Sequence[int], keep_steps: bool = False,
            log=None, recipe: Optional[rp.Recipe] = None) -> rp.Fitted:
        """*recipe* (default: the session's) fitted on the preview level for
        *channels*.

        Reused while level, output type and the chains are unchanged (with
        step summaries if *keep_steps*), channels it lacks fitted and added:
        crop previews, checks and the full run then skip the refit.
        """
        rec = self.recipe if recipe is None else recipe
        key = (self.level, rec.output_dtype,
               json.dumps({c: [st.to_dict() for st in rec.chain(c)]
                           for c in range(self.require().n_channels)}, sort_keys=True,
                          default=str))
        f = self.fitted
        if (f is not None and self._fit_key == key
                and (not keep_steps or all(f.summaries.get(c) for c in channels
                                           if c in f.states))):
            missing = [c for c in channels if c not in f.states]
            if missing:
                f.merge(rp.fit_recipe(self.source, rec, self.level, channels=missing,
                                      keep_steps=keep_steps, log=log))
            f.recipe = rec                       # geometry may have changed: not fitted
            return f
        self.fitted = rp.fit_recipe(self.source, rec, self.level, channels=list(channels),
                                    keep_steps=keep_steps, log=log)
        self._fit_key = key
        return self.fitted

    @property
    def recipes_dir(self) -> Path:
        return (self.output_dir or Path.cwd()) / 'recipes'

    # napari ------------------------------------------------------------------
    @staticmethod
    def _alive(v) -> bool:
        """False once the user has closed the viewer's window."""
        if v is None:
            return False
        try:
            return v.window is not None and v.window._qt_window.isVisible()
        except (AttributeError, RuntimeError):     # Qt object already deleted
            return False

    def viewer_(self):
        import napari

        if not self._alive(self.viewer):
            self.viewer = napari.Viewer(title='Image restoration')
        return self.viewer

    def crop_viewer_(self):
        import napari

        if not self._alive(self.crop_viewer):
            self.crop_viewer = napari.Viewer(title='Restoration: full-resolution crop')
        return self.crop_viewer

    def shared_limits(self, input_vol: np.ndarray, others=()):
        """The display range for a channel's layers in the current mode
        (``None`` = each layer auto-contrasted)."""
        if self.display_scale == 'auto':
            return None
        vols = [input_vol] + (list(others) if self.display_scale == 'all' else [])
        return rr.display_limits(vols)

    def _add(self, v, name, data, voxel, origin, colormap=None, visible=True,
             limits=None) -> None:
        """Add an image layer in the display colour map and gamma (unless a
        *colormap* is given).  *limits* (one range shared by all steps of a
        channel) are used as given; without them the layer shows its own
        robust range."""
        if limits is None:                     # auto: this layer's own robust range
            limits = rr.display_limits([data])
        if name in v.layers:
            v.layers.remove(name)
        layer = v.add_image(data, name=name, scale=voxel, translate=origin,
                            colormap=colormap or self.display_cmap,
                            contrast_limits=[float(limits[0]), float(limits[1])],
                            gamma=self.display_gamma, blending='additive', visible=visible)
        layer.metadata['restoration_display'] = colormap is None   # follows the settings

    def show(self, name: str, data: np.ndarray, voxel, origin, colormap=None,
             visible=True, limits=None) -> None:
        self._add(self.viewer_(), name, data, voxel, origin, colormap, visible, limits)

    def apply_display(self) -> None:
        """Push the colour map and gamma to every open layer that follows them,
        and to the images drawn from now on."""
        rr.set_display(self.display_cmap, self.display_gamma)
        for v in (self.viewer, self.crop_viewer):
            if not self._alive(v):
                continue
            for layer in v.layers:
                if layer.metadata.get('restoration_display'):
                    layer.colormap = self.display_cmap
                    layer.gamma = self.display_gamma

    def points(self, name: str) -> np.ndarray:
        v = self.viewer
        if not self._alive(v) or name not in v.layers:
            return np.empty((0, 3))
        return np.asarray(v.layers[name].data, float).reshape(-1, 3)

    def ensure_points(self, name: str, color: str):
        v = self.viewer_()
        if name not in v.layers:
            v.add_points(ndim=3, name=name, size=8, face_color=color,
                         out_of_slice_display=True)
        return v.layers[name]

    # crop --------------------------------------------------------------------
    def recipe_crop(self) -> 'Crop':
        """The recipe preview's crop: size from LOAD DATA's crop fields."""
        return Crop(CROP_LAYER, CROP_BOX, 'yellow', self.crop_xy, self.crop_z)

    def crop_ranges(self, crop: Optional['Crop'] = None):
        """Full-resolution ranges of *crop* (default: the recipe's) around the
        latest point of its centre layer (else the image centre)."""
        crop = crop or self.recipe_crop()
        src = self.require()
        pts = self.points(crop.layer)
        return rp.crop_box(src, crop.xy, crop.z, centre_um=pts[-1] if len(pts) else None)

    def crop_where(self, ranges, crop: Optional['Crop'] = None) -> str:
        crop = crop or self.recipe_crop()
        d = self.require().levels[0]
        mid = [o + v * (a + b - 1) / 2 for o, v, (a, b) in
               zip(d['origin_um'], d['voxel_um'], ranges)]
        src = 'your point' if len(self.points(crop.layer)) else 'the image centre'
        return f"{src} (z, y, x = {', '.join(f'{v:.0f}' for v in mid)} um)"

    def show_overview(self, channel: Optional[int] = None,
                      crop: Optional['Crop'] = None, on_move=None) -> None:
        """The channel (default: the recipe's) at the default level in the
        main viewer, the point layer that places *crop* (default: the
        recipe's) and the crop's outline following it; *on_move()* is called
        too when the point moves."""
        crop_of = (lambda: crop) if crop is not None else self.recipe_crop
        first = crop_of()
        src = self.require()
        lvl = src.preview_level(PREVIEW_MAX_VOXELS)
        d = src.levels[lvl]
        v = self.viewer_()
        for layer in [ly for ly in v.layers if ly.name.startswith('overview ch')]:
            v.layers.remove(layer)                         # an earlier channel
        c = self.channel if channel is None else int(channel)
        self._add(v, f'overview ch{c} {src.channel_names[c]}', src.read_level(lvl, c),
                  d['voxel_um'], d['origin_um'])
        pts = self.ensure_points(first.layer, first.color)
        if not getattr(pts, '_restoration_box_hooked', False):
            pts.events.data.connect(lambda _e: self.update_crop_box(crop_of()))
            pts._restoration_box_hooked = True
        if on_move is not None and not getattr(pts, '_restoration_move_hooked', False):
            pts.events.data.connect(lambda _e: on_move())
            pts._restoration_move_hooked = True
        self.update_crop_box(first)
        v.layers.selection.active = pts

    def update_crop_box(self, crop: Optional['Crop'] = None) -> None:
        """Outline of *crop* (default: the recipe's) on the overview."""
        crop = crop or self.recipe_crop()
        if self.source is None or not self._alive(self.viewer):
            return
        src = self.source
        lvl = src.preview_level(PREVIEW_MAX_VOXELS)
        d = src.levels[lvl]
        mask = np.zeros(d['shape'], np.uint8)
        sl = []
        for (a, b), n0, n in zip(self.crop_ranges(crop), src.shape0, d['shape']):
            f = n / n0
            sl.append(slice(int(np.floor(a * f)), max(int(np.floor(a * f)) + 1, int(np.ceil(b * f)))))
        mask[tuple(sl)] = 1
        v = self.viewer
        if crop.box in v.layers:
            v.layers[crop.box].data = mask
        else:
            v.add_labels(mask, name=crop.box, scale=d['voxel_um'], translate=d['origin_um'],
                         opacity=0.25)
        if crop.layer in v.layers:                         # keep the points on top
            v.layers.move(v.layers.index(crop.layer), len(v.layers))


@dataclass
class Crop:
    """A full-resolution crop: its size (XY pixels, Z planes, 0 = all) and
    the napari layers that place it on the overview (centre points, box)."""

    layer: str = CROP_LAYER
    box: str = CROP_BOX
    color: str = 'yellow'
    xy: int = rp.CROP_PREVIEW_XY
    z: int = 0


# ----------------------------------------------------------------------------
# 1. Load
# ----------------------------------------------------------------------------

class LoadPanel:
    """The input file, its channel and the preview mode.  *path*, when the
    file exists, is where the panel starts (CARE-iso's output), ahead of
    the saved default.  With *channel_here* False, :meth:`display` shows the
    file only and :meth:`display_channel` the channel and the recipe
    preview's settings, where the recipe part starts (D_image_restoration:
    after the channel arithmetic)."""

    def __init__(self, session: RestorationSession,
                 path: Optional[str | Path] = None, channel_here: bool = True) -> None:
        self.s = session
        self.channel_here = channel_here
        self.start = Path(path) if path and Path(path).is_file() else None
        self.w_path, self.row_path = mw.file_row('Input .ims:', filetypes=mw.IMS_TYPES)
        self.btn = mw.action_button('Load')
        self.w_mode = widgets.ToggleButtons(
            options=[('Downsampled level', 'level'), ('Full-resolution crop', 'crop')],
            value='crop', description='Preview:', style={'description_width': '130px'})
        self.w_level = widgets.Dropdown(options=[('-- load first --', 0)],
                                        description='Level:', style=_ST, layout=_lay('560px'))
        self.w_xy = widgets.BoundedIntText(value=rp.CROP_PREVIEW_XY, min=16, max=8192, step=16,
                                           description='Crop XY (px):', style=_ST,
                                           layout=_lay('240px'))
        self.w_z = widgets.BoundedIntText(value=0, min=0, max=100000, description='Crop Z (planes):',
                                          style=_ST, layout=_lay('240px'),
                                          tooltip='0 = all planes')
        self.w_channel = widgets.Dropdown(options=[('-- load first --', 0)],
                                          description='Channel:', style=_ST, layout=_lay('360px'))
        self.channel_note = widgets.HTML(
            '<span style="color:#666;font-size:12px">the channel the recipe restores; what the '
            'output gets of every channel is chosen in the table above Write</span>')
        self.crop_info = widgets.HTML()
        self.btn_overview = mw.action_button('Show overview to place the crop', style='info',
                                             width='280px')
        self.out = mw.output_area()
        self.btn.on_click(mw.handler(self.out, self.btn, busy='loading...')(self._load))
        self.btn_overview.on_click(mw.handler(self.out, self.btn_overview,
                                              busy='loading overview...')(self._overview))
        self.w_channel.observe(self._pick_channel, names='value')
        self.w_mode.observe(lambda _: self._sync(), names='value')
        self.w_level.observe(lambda _: self._sync(), names='value')
        for w in (self.w_xy, self.w_z):
            w.observe(lambda _: self._sync(crop_changed=True), names='value')
        mw.enable_when(self.w_mode, {self.w_level: lambda m: m == 'level',
                                     self.w_xy: lambda m: m == 'crop',
                                     self.w_z: lambda m: m == 'crop',
                                     self.btn_overview: lambda m: m == 'crop'})
        self.defaults = {'path': self.w_path, 'crop_xy': self.w_xy, 'crop_z': self.w_z}
        self._quiet = False
        session.channel_listeners.append(self._show_channel)
        session.derived_listeners.append(self._refresh_channels)

    def _channel_options(self):
        src = self.s.source
        return [(f'{c}: {n}' + (' (computed)' if src.is_derived(c) else ''), c)
                for c, n in enumerate(src.channel_names)]

    def _refresh_channels(self):
        """The channel menu with the computed channels (channel arithmetic)."""
        if self.s.source is None:
            return
        self._quiet = True                         # a new menu is no choice of the user's
        try:
            self.w_channel.options = self._channel_options()
            self.w_channel.value = self.s.channel
        finally:
            self._quiet = False

    def _pick_channel(self, change):
        if self._quiet:
            return
        if self.s.source is not None and change['new'] != self.s.channel:
            self.s.set_channel(change['new'])

    def _show_channel(self):
        """The channel the recipe restores."""
        if self.s.source is not None:
            self.w_channel.value = self.s.channel

    def _sync(self, crop_changed: bool = False):
        s = self.s
        s.mode = self.w_mode.value
        s.crop_xy, s.crop_z = int(self.w_xy.value), int(self.w_z.value)
        if s.source is None:
            return
        if s.mode == 'level':
            s.level = int(self.w_level.value)
            self.crop_info.value = ''
            return
        # fits describe the whole volume: they stay on the default level
        s.level = s.source.preview_level(PREVIEW_MAX_VOXELS)
        (z0, z1), (y0, y1), (x0, x1) = rp.crop_box(s.source, s.crop_xy, s.crop_z)
        nbytes = (z1 - z0) * (y1 - y0) * (x1 - x0) * 4
        size = f'{nbytes / 1e9:.2f} GB' if nbytes >= 1e9 else f'{nbytes / 1e6:.0f} MB'
        self.crop_info.value = (
            f'<span style="color:#666;font-size:12px">crop {y1 - y0} x {x1 - x0} px x '
            f'{z1 - z0} of {s.source.shape0[0]} planes at full resolution, {size} per '
            f'step and channel; fitted on level {s.level}. Place it with a point in the '
            f'"{CROP_LAYER}" layer of the overview.</span>')
        if crop_changed:
            s.update_crop_box()

    def _overview(self, _=None):
        self.s.show_overview()
        print(f'overview in napari -- click a point into "{CROP_LAYER}" to place the crop '
              f'(the box follows); Preview in {self.s.profile.recipe_step} opens the crop '
              'step by step in a second napari window')

    def _load(self, _=None):
        import workspace

        path = self.w_path.value.strip()
        if not path:
            print('choose an .ims file'); return
        keep = self.w_channel.value                # the next file: the same channel
        src = rp.ImsSource(path)
        self.s.source = src
        self.s.recipe = rp.Recipe()
        self.s.fitted, self.s._fit_key, self.s.checks = None, None, []
        self.w_channel.options = [(f'{c}: {n}', c) for c, n in enumerate(src.channel_names)]
        self.s.set_channel(keep if keep < src.n_channels else 0)
        workspace.setup_notebook(self.s.profile.notebook, path)
        self.s.output_dir = workspace.notebook_output_dir()
        mio.record('inputs', files={'image': path})            # the run record
        opts = []
        for d in src.levels:
            mvox = math.prod(d['shape']) / 1e6
            opts.append((f"L{d['level']}: {' x '.join(map(str, d['shape']))}, voxel "
                         + ' x '.join(f'{v:.2f}' for v in d['voxel_um'])
                         + f' um, {mvox:.0f} Mvox, {mvox * 4 / 1e3 * 2:.1f} GB per channel '
                           'previewed', d['level']))
        self.w_level.options = opts
        self.w_level.value = src.preview_level(PREVIEW_MAX_VOXELS)
        self.w_z.max = src.shape0[0]
        self._sync()
        print(src.describe())
        print(f'default preview level {self.w_level.value}; results go to {self.s.output_dir}')
        for fn in self.s.listeners:
            fn()

    def channel_box(self) -> widgets.VBox:
        """The channel the recipe restores and where its preview runs."""
        return widgets.VBox([widgets.HBox([self.w_channel, self.channel_note]), self.w_mode,
                             self.w_level, widgets.HBox([self.w_xy, self.w_z,
                                                         self.btn_overview]),
                             self.crop_info])

    def display_channel(self):
        """:meth:`channel_box` on its own, framed and titled (where the recipe
        part starts, set apart from the recipe below it)."""
        title = widgets.HTML(
            '<b>Channel and preview</b> <span style="color:#666;font-size:12px">-- the channel '
            'the recipe restores; where its preview runs (downsampled level, or a '
            'full-resolution crop placed on the overview)</span>')
        display(widgets.VBox([title, self.channel_box()], layout=widgets.Layout(
            border='1px solid #b8c4c6', border_radius='8px', padding='6px 12px 8px 12px',
            margin='4px 0 14px 0')))

    def display(self):
        name = self.s.profile.defaults + '_load'
        parts = [self.row_path, widgets.HBox([self.btn,
                                              mw.save_defaults_button(self.defaults, name)])]
        if self.channel_here:
            parts.append(self.channel_box())
        display(*parts, self.out)
        mw.load_defaults(self.defaults, name)
        if self.start is not None:
            self.w_path.value = str(self.start)


# ----------------------------------------------------------------------------
# Channel arithmetic (right after loading)
# ----------------------------------------------------------------------------

ARITH_LAYER = 'arithmetic: '                   # prefix of the preview's napari layers
ARITH_CROP_LAYER = 'arithmetic crop centre'    # its own crop: centre points and box,
ARITH_CROP_BOX = 'arithmetic crop box'         # apart from the recipe preview's
ARITH_NEW_COLOR, ARITH_B_COLOR = 'cyan', 'magenta'   # preview colours: new channel, B


class ArithmeticPanel:
    """A new channel from two channels of the file: channel A (x a factor),
    an operation and channel B (x a factor) picked from menus, previewed on a
    full-resolution crop (default) or the downsampled level, then named and
    committed -- a channel of the file from then on: in the channel menu of
    LOAD DATA (a recipe of its own), in the export table, in the recipe saved
    -- or discarded.  Computed channels are channels too, so they chain.

    Nothing is computed ahead: a committed channel is made from its channels
    whenever it is read -- the preview's crop or level, each slab of the full
    run -- on all cores (:func:`restoration_pipeline.combine`).
    """

    def __init__(self, session: RestorationSession) -> None:
        self.s = session
        none = [('-- load first --', 0)]
        self.w_a = widgets.Dropdown(options=none, description='Channel A:', style=_ST,
                                    layout=_lay('340px'))
        self.w_wa = widgets.FloatText(value=1.0, description='x', layout=_lay('120px'),
                                      style={'description_width': '14px'},
                                      tooltip='factor on channel A')
        self.w_op = widgets.Dropdown(options=[(label, op) for op, (label, _) in
                                              rp.OPERATIONS.items()],
                                     value='subtract', description='Operation:', style=_ST,
                                     layout=_lay('380px'))
        self.w_b = widgets.Dropdown(options=none, description='Channel B:', style=_ST,
                                    layout=_lay('340px'))
        self.w_wb = widgets.FloatText(value=1.0, description='x', layout=_lay('120px'),
                                      style={'description_width': '14px'},
                                      tooltip='factor on channel B')
        self.formula = widgets.HTML()
        self.w_where = widgets.ToggleButtons(
            options=[('Full-resolution crop', 'crop'), ('Downsampled level', 'level')],
            value='crop', description='Preview:', style=_ST,
            tooltips=['the crop placed in LOAD DATA (size and point there)',
                      'the whole volume at the preview level'])
        self.w_name = widgets.Text(description='Name:', placeholder='e.g. CD44 clean',
                                   style=_ST, layout=_lay('340px'))
        self.btn_crop = mw.action_button('Set crop', style='', width='110px',
                                         tooltip='channel A of the whole image, downsampled, '
                                                 'in napari: click the crop centre')
        # its own crop, apart from the recipe preview's
        self.crop = Crop(ARITH_CROP_LAYER, ARITH_CROP_BOX, 'orange', rp.CROP_PREVIEW_XY, 0)
        self.w_xy = widgets.BoundedIntText(value=rp.CROP_PREVIEW_XY, min=16, max=8192, step=16,
                                           description='Crop XY (px):', style=_ST,
                                           layout=_lay('240px'))
        self.w_z = widgets.BoundedIntText(value=0, min=0, max=100000,
                                          description='Crop Z (planes):', style=_ST,
                                          layout=_lay('240px'), tooltip='0 = all planes')
        self.crop_info = widgets.HTML()
        self.btn_preview = mw.action_button('Preview', style='info')
        self.btn_commit = mw.action_button('Commit', style='success')
        self.btn_discard = mw.action_button('Discard', style='warning')
        self.stats = widgets.HTML()
        self.listing = widgets.VBox()
        self.out = mw.output_area()
        self.pending: Optional[Dict] = None      # what the shown preview computed
        mw.enable_when(self.w_op, {self.w_b: lambda op: rp.OPERATIONS[op][1],
                                   self.w_wb: lambda op: rp.OPERATIONS[op][1]})
        mw.enable_when(self.w_where, {w: (lambda v: v == 'crop')
                                      for w in (self.btn_crop, self.w_xy, self.w_z)})
        for w in (self.w_a, self.w_wa, self.w_op, self.w_b, self.w_wb):
            w.observe(lambda _: self._show_formula(), names='value')
        self.w_where.observe(lambda _: self._show_crop(), names='value')
        for w in (self.w_xy, self.w_z):
            w.observe(lambda _: self._crop_size(), names='value')
        self.btn_crop.on_click(mw.handler(self.out, self.btn_crop,
                                          busy='loading...')(self.set_crop))
        self.btn_preview.on_click(mw.handler(self.out, self.btn_preview,
                                             busy='computing...')(self.preview))
        self.btn_commit.on_click(mw.handler(self.out, self.btn_commit)(self.commit))
        self.btn_discard.on_click(mw.handler(self.out, self.btn_discard)(self.discard))
        session.listeners.append(self.on_source)
        session.derived_listeners.append(self.refresh)
        self._sync_buttons()
        if session.source is not None:           # made after the file was loaded
            self.on_source()

    # what is defined ----------------------------------------------------------
    def definition(self) -> rp.DerivedChannel:
        needs_b = rp.OPERATIONS[self.w_op.value][1]
        return rp.DerivedChannel(self.w_name.value.strip() or 'new channel',
                                 int(self.w_a.value), self.w_op.value,
                                 int(self.w_b.value) if needs_b else None,
                                 float(self.w_wa.value), float(self.w_wb.value))

    @staticmethod
    def _key(d: rp.DerivedChannel) -> Dict:
        return {k: v for k, v in d.to_dict().items() if k != 'name'}

    def _show_formula(self) -> None:
        src = self.s.source
        if src is None:
            self.formula.value = ''
            return
        d = self.definition()
        self.formula.value = (f'<span style="font-size:13px">new channel = '
                              f'<b>{html.escape(d.describe(src.channel_names))}</b></span>')
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        ready = self.s.source is not None
        shown = (self.pending is not None and ready
                 and self.pending == self._key(self.definition()))
        self.btn_preview.disabled = not ready
        self.btn_commit.disabled = not shown
        self.btn_discard.disabled = self.pending is None
        self.btn_commit.tooltip = ('' if shown else
                                   'Preview first (and again after a change)')

    # menus ------------------------------------------------------------------------
    def on_source(self) -> None:
        self.pending = None
        self.stats.value = ''
        self.w_z.max = self.s.source.shape0[0]
        self.refresh(reset=True)
        self._show_crop()

    def refresh(self, reset: bool = False) -> None:
        """Channel menus (A = channel 0, B = channel 1 for a new file) and
        the list of committed channels."""
        src = self.s.source
        if src is None:
            return
        opts = [(f'{c}: {n}' + (' (computed)' if src.is_derived(c) else ''), c)
                for c, n in enumerate(src.channel_names)]
        for w, default in ((self.w_a, 0), (self.w_b, 1 if src.n_channels > 1 else 0)):
            valid = any(v == w.value for _, v in opts)
            keep = w.value if valid and not reset else default
            w.options = opts
            w.value = keep
        rows = []
        for c in range(src.n_base, src.n_channels):
            d = src.derived_of(c)
            btn = mw.action_button('Remove', style='', width='90px')
            btn.on_click(mw.handler(self.out, btn)(lambda _b, c=c: self.remove(c)))
            rows.append(widgets.HBox([widgets.HTML(
                f'<code>ch{c}</code> <b>{html.escape(d.name)}</b> = '
                f'{html.escape(d.describe(src.channel_names))}',
                layout=_lay('560px')), btn]))
        self.listing.children = ([widgets.HTML('<b>Committed channels</b> <span style='
                                               '"color:#666;font-size:12px">(computed when '
                                               'read; choose one in the Channel menu to give '
                                               'it a recipe)</span>')] + rows
                                 if rows else [])
        self._show_formula()

    # the crop ------------------------------------------------------------------------
    def _crop_size(self) -> None:
        self.crop.xy, self.crop.z = int(self.w_xy.value), int(self.w_z.value)
        self.s.update_crop_box(self.crop)
        self._show_crop()

    def _show_crop(self) -> None:
        """Where this panel's crop is (its own size and centre)."""
        s = self.s
        if s.source is None or self.w_where.value != 'crop':
            self.crop_info.value = ''
            return
        (z0, z1), (y0, y1), (x0, x1) = ranges = s.crop_ranges(self.crop)
        self.crop_info.value = (
            f'<span style="color:#666;font-size:12px">crop {y1 - y0} x {x1 - x0} px x '
            f'{z1 - z0} planes around {html.escape(s.crop_where(ranges, self.crop))} -- '
            f'<b>Set crop</b> shows the whole image to click its centre (its own, apart '
            f'from the recipe preview\'s)</span>')

    def set_crop(self, _=None) -> None:
        """Channel A of the whole image, downsampled, in napari, with the point
        layer that places this panel's crop and the crop's outline."""
        self.s.show_overview(channel=int(self.w_a.value), crop=self.crop,
                             on_move=self._show_crop)
        self._show_crop()
        mio.line('Crop', f'click a point into "{ARITH_CROP_LAYER}" in the napari overview -- '
                         'the orange box follows; then Preview')

    # actions ----------------------------------------------------------------------
    def _layers(self, v, keep=()) -> None:
        if self.s._alive(v):
            for layer in [ly for ly in v.layers if ly.name.startswith(ARITH_LAYER)
                          and ly.name not in keep]:
                v.layers.remove(layer)

    def preview(self, _=None) -> None:
        """The new channel (and A, B) on the crop or the level, in napari,
        with its value range and how it will be written."""
        s, src = self.s, self.s.require()
        d = self.definition()
        t0 = time.time()
        if self.w_where.value == 'crop':
            ranges = s.crop_ranges(self.crop)               # this panel's own crop
            a = src.read(0, d.a, *ranges)
            b = None if d.b is None else src.read(0, d.b, *ranges)
            d0 = src.levels[0]
            voxel = d0['voxel_um']
            origin = tuple(o + v * r[0] for o, v, r in zip(d0['origin_um'], voxel, ranges))
            viewer = s.crop_viewer_()
            where = f'crop at {s.crop_where(ranges, self.crop)}'
        else:
            level = src.preview_level(PREVIEW_MAX_VOXELS)   # the default preview level
            a = src.read_level(level, d.a)
            b = None if d.b is None else src.read_level(level, d.b)
            dl = src.levels[level]
            voxel, origin = dl['voxel_um'], dl['origin_um']
            viewer, where = s.viewer_(), f'level {level}'
        result = rp.combine(a, b, d)
        seconds = time.time() - t0
        names = src.channel_names
        # shown as the file will hold it: an integer type keeps nothing below 0
        # (and nothing above its maximum) -- so what is dark in the file is dark
        # here, instead of 0 sitting mid-range above the negative values
        dtype = rp.output_dtype(s.recipe, src)
        shown = result
        if np.issubdtype(dtype, np.integer):
            shown = np.clip(result, 0, float(np.iinfo(dtype).max))
        self._layers(viewer)
        # overlaid by default: channel B in magenta, the new channel in cyan
        # (white where both are bright); A hidden, in the display colour map
        s._add(viewer, f'{ARITH_LAYER}A {names[d.a]}', a, voxel, origin, visible=False)
        if b is not None:
            s._add(viewer, f'{ARITH_LAYER}B {names[d.b]}', b, voxel, origin,
                   colormap=ARITH_B_COLOR)
        s._add(viewer, f'{ARITH_LAYER}= {d.name}', shown, voxel, origin,
               colormap=ARITH_NEW_COLOR, limits=rr.display_limits([shown]))
        self.pending = self._key(d)
        self.stats.value = self._stats(result, dtype, where, seconds)
        self._sync_buttons()
        mio.line('Preview', f'{d.describe(names)} on the {where}: '
                            f'{" x ".join(map(str, result.shape))} in {seconds:.2f} s')

    @staticmethod
    def _stats(result: np.ndarray, dtype: np.dtype, where: str, seconds: float) -> str:
        """Value range (before writing) and what writing it as *dtype* does."""
        flat = np.asarray(result, np.float32).ravel()
        sample = flat[::max(1, flat.size // 4_000_000)]     # a few million values do
        lo, p1, p99, hi = (float(x) for x in np.percentile(sample, [0, 1, 99.9, 100]))
        neg = float((sample < 0).mean())
        notes = []
        if np.issubdtype(dtype, np.integer):
            top = float(np.iinfo(dtype).max)
            above = float((sample > top).mean())
            if neg > 0:
                notes.append(f'{100 * neg:.1f}% below 0 become 0 (shown so)')
            if above > 0:
                notes.append(f'{100 * above:.2f}% above {top:g} become {top:g}')
            if p99 < 50:
                notes.append('values this small lose their decimals as '
                             f'{dtype}: raise factor A (e.g. x 1000)')
        tail = (f' -- written as {dtype}: ' + '; '.join(notes)) if notes else ''
        color = '#b35c00' if notes else '#666'
        return (f'<span style="font-size:12px;color:{color}">{where}: values {lo:.4g} .. '
                f'{hi:.4g} (1% {p1:.4g}, 99.9% {p99:.4g}), {seconds:.2f} s'
                f'{html.escape(tail)}</span>')

    def commit(self, _=None) -> None:
        """Make the previewed channel a channel of the file, under its name."""
        if not self.w_name.value.strip():
            print('give the new channel a name first')
            return
        d = self.definition()
        if self.pending != self._key(d):
            print('the definition changed since the preview -- Preview again first')
            return
        src = self.s.require()
        c = self.s.add_derived(d)
        for v in (self.s.viewer, self.s.crop_viewer):
            self._layers(v)
        self.pending = None
        self.stats.value = ''
        self.w_name.value = ''
        mio.record('derived_channel', channel=c, name=d.name,
                   formula=d.describe(src.channel_names), definition=d.to_dict())
        mio.line('Committed', f'ch{c} {d.name} = {d.describe(src.channel_names)}')
        print(f'{mio.INDENT}choose it in the Channel menu to give it a recipe; '
              'the export table lists it')
        self._sync_buttons()

    def discard(self, _=None) -> None:
        """Throw the preview away."""
        for v in (self.s.viewer, self.s.crop_viewer):
            self._layers(v)
        self.pending = None
        self.stats.value = ''
        self._sync_buttons()
        print('preview discarded')

    def remove(self, c: int) -> None:
        name = self.s.require().channel_names[c]
        self.s.remove_derived(c)
        mio.record('derived_channel_removed', channel=c, name=name)
        mio.line('Removed', f'ch{c} {name}')

    def display(self) -> None:
        self.refresh()
        self._show_crop()
        display(widgets.HBox([self.w_a, self.w_wa]), self.w_op,
                widgets.HBox([self.w_b, self.w_wb]), self.formula,
                self.w_where, widgets.HBox([self.w_xy, self.w_z, self.btn_crop]),
                self.crop_info,
                self.btn_preview, self.stats,
                widgets.HBox([self.w_name, self.btn_commit, self.btn_discard]),
                self.listing, self.out)


# ----------------------------------------------------------------------------
# 2. Recipe builder
# ----------------------------------------------------------------------------

def _param_widget(par: ro.Param, value):
    desc = par.label + (f' ({par.unit})' if par.unit else '') + ':'
    # label as wide as its text: the line starts at the left edge instead of
    # behind a fixed, right-aligned label column
    kw = dict(description=desc, style={'description_width': 'initial'},
              layout=widgets.Layout(width='auto', margin='2px 16px 2px 0'))
    if par.kind == 'bool':
        w = widgets.Checkbox(value=bool(value), description=par.label, indent=False,
                             layout=widgets.Layout(width='auto', margin='2px 16px 2px 0'))
    elif par.kind == 'choice':
        w = widgets.Dropdown(options=par.choices, value=value, **kw)
    elif par.kind == 'int':
        w = widgets.BoundedIntText(value=int(value), min=int(par.lo), max=int(par.hi),
                                   step=int(par.step or 1), **kw)
    else:
        w = widgets.BoundedFloatText(value=float(value), min=par.lo, max=par.hi,
                                     step=par.step or 0.1, **kw)
    w.tooltip = par.help
    return w


class RecipePanel:
    """Step list of the channel chosen in section 1, geometry, output type,
    preview, variants."""

    def __init__(self, session: RestorationSession) -> None:
        self.s = session
        self.channel_info = widgets.HTML(
            f'<i>load a file first ({session.profile.load_step})</i>')
        ops = [(f'{o.category}: {o.label}' + (' (slow)' if o.slow else ''), name)
               for cat in ro.CATEGORIES for name, o in ro.OPS.items()
               if o.category == cat and name in session.profile.ops]
        self.w_op = widgets.Dropdown(options=ops, description='Operation:', style=_ST,
                                     layout=_lay('460px'))
        self.btn_add = mw.action_button('Add step', style='info')
        self.rows = widgets.VBox([])
        # geometry
        self.w_fz = widgets.Checkbox(description='Flip Z', indent=False, layout=_lay('90px'))
        self.w_fy = widgets.Checkbox(description='Flip Y', indent=False, layout=_lay('90px'))
        self.w_fx = widgets.Checkbox(description='Flip X', indent=False, layout=_lay('90px'))
        self.w_rot = widgets.Dropdown(options=[('no rotation', 0), ('90 deg', 1), ('180 deg', 2),
                                               ('270 deg', 3)], description='Rotate XY:',
                                      style={'description_width': '80px'}, layout=_lay('220px'))
        self.w_dtype = widgets.Dropdown(options=[('same as input', 'source'), ('uint16', 'uint16'),
                                                 ('uint8', 'uint8'), ('float32', 'float32')],
                                        description='Output type:', style=_ST, layout=_lay('300px'))
        # preview
        self.btn_preview = mw.action_button('Preview')
        self.w_scale = widgets.Dropdown(
            options=[('same scale for all steps', 'all'), ("input's scale", 'input'),
                     ('auto per image', 'auto')],
            value='all', description='Display scale:', style={'description_width': '90px'},
            layout=_lay('330px'),
            tooltip='How napari layers and preview images are scaled. Same scale: original and '
                    'every correction share one range, so brightness changes are visible.')
        self.w_scale.observe(lambda ch: setattr(self.s, 'display_scale', ch['new']),
                             names='value')
        self.w_cmap = widgets.Dropdown(options=list(rr.COLORMAPS), value='inferno',
                                       description='Colormap:', style={'description_width': '70px'},
                                       layout=_lay('190px'),
                                       tooltip='inferno / magma keep dim values distinguishable')
        self.w_gamma = widgets.BoundedFloatText(
            value=1.0, min=0.1, max=3.0, step=0.05, description='Display gamma:',
            style={'description_width': '100px'}, layout=_lay('190px'),
            tooltip='Display only: < 1 lifts dim intensities, > 1 darkens them; the data are '
                    'not changed')
        for w, attr in ((self.w_cmap, 'display_cmap'), (self.w_gamma, 'display_gamma')):
            w.observe(lambda ch, attr=attr: (setattr(self.s, attr, ch['new']),
                                             self.s.apply_display()), names='value')
        self.s.apply_display()
        self.summary = widgets.HTML()
        self.out = mw.output_area()
        # variants
        self.w_vname = mw.text_input('Variant name:', '', placeholder='e.g. bg30_clahe',
                                     width='320px')
        self.btn_vsave = mw.action_button('Save recipe', style='', width='130px')
        self.w_vlist = widgets.Dropdown(options=[('(none saved)', '')], description='Saved:',
                                        style={'description_width': '60px'}, layout=_lay('380px'))
        self.btn_vbrowse = widgets.Button(
            description='Browse...', icon='folder-open', layout=_lay('110px'),
            tooltip='Add a recipe .json from anywhere (other projects, the .recipe.json '
                    'written next to a restored .ims) to the list')
        self.extra_recipes: List[Path] = []      # browsed files, kept across refreshes
        self.btn_vload = mw.action_button('Load', style='', width='90px')
        self.btn_vcmp = mw.action_button('Compare in napari', style='info', width='170px')
        self.out_v = mw.output_area()

        self.btn_add.on_click(lambda _: self._add())
        for w in (self.w_fz, self.w_fy, self.w_fx, self.w_rot, self.w_dtype):
            w.observe(lambda _: self._sync_geometry(), names='value')
        self.btn_preview.on_click(mw.handler(self.out, self.btn_preview,
                                             busy='processing...')(self._preview))
        self.btn_vsave.on_click(mw.handler(self.out_v, self.btn_vsave)(self._save_variant))
        self.btn_vbrowse.on_click(mw.handler(self.out_v, self.btn_vbrowse)(self._browse_recipe))
        self.btn_vload.on_click(mw.handler(self.out_v, self.btn_vload)(self._load_variant))
        self.btn_vcmp.on_click(mw.handler(self.out_v, self.btn_vcmp,
                                          busy='processing...')(self._compare_variant))
        session.listeners.append(self.on_source)
        session.channel_listeners.append(self._show_channel)
        if session.source is not None:           # made after the file was loaded
            self.on_source()

    # source / recipe ---------------------------------------------------------
    def on_source(self):
        self._refresh_variants()
        self.set_recipe(self.s.recipe)

    def _show_channel(self):
        """The steps of the channel chosen in the channel menu."""
        c = self.s.channel
        self.channel_info.value = (f'<b>Channel {c}: {self.s.source.channel_names[c]}</b> '
                                   '<span style="color:#666">(another one: '
                                   f'{self.s.profile.channel_where})</span>')
        self.render()

    def set_recipe(self, recipe: rp.Recipe):
        # read everything first: each widget set below syncs all widgets into the
        # recipe, which would overwrite its output type with the dropdown's old one
        g, dtype = recipe.geometry, recipe.output_dtype
        if self.s.source is None:
            self.s.recipe = recipe
        else:
            self.s.set_recipe(recipe)            # on the channel chosen in section 1
        self.w_fz.value, self.w_fy.value, self.w_fx.value = g.flip_z, g.flip_y, g.flip_x
        self.w_rot.value = g.rot90 % 4
        self.w_dtype.value = dtype
        self._sync_geometry()
        self.render()

    @property
    def chain(self) -> List[ro.Step]:
        return self.s.recipe.chain(self.s.channel)

    def _add(self):
        self.chain.append(new_step(self.w_op.value, self.s.profile))
        self.render()

    def _set_default(self, i):
        st = self.chain[i]
        params = save_op_default(st, self.s.profile)
        with self.out:
            self.out.clear_output(wait=True)
            print(f'saved as default for "{ro.OPS[st.op].label}": '
                  + ', '.join(f'{k}={v}' for k, v in params.items()))

    def _move(self, i, d):
        ch = self.chain
        j = i + d
        if 0 <= j < len(ch):
            ch[i], ch[j] = ch[j], ch[i]
            self.render()

    def _remove(self, i):
        del self.chain[i]
        self.render()

    def render(self):
        rows = []
        for i, st in enumerate(self.chain):
            spec = ro.OPS[st.op]
            en = widgets.Checkbox(value=st.enabled, indent=False, layout=_lay('30px'))
            en.observe(lambda ch, st=st: setattr(st, 'enabled', ch['new']), names='value')
            head = widgets.HTML(f'<b>{i + 1}. {spec.label}</b> <span style="color:#888">'
                                f'{spec.category}{" &middot; slow" if spec.slow else ""}'
                                f'</span><br><span style="color:#888;font-size:11px">'
                                f'{spec.help}</span>', layout=_lay('460px'))
            btns = []
            for label, fn in (('up', lambda _, i=i: self._move(i, -1)),
                              ('down', lambda _, i=i: self._move(i, 1)),
                              ('remove', lambda _, i=i: self._remove(i))):
                b = widgets.Button(description=label, layout=_lay('70px'))
                b.on_click(fn)
                btns.append(b)
            b = widgets.Button(description='set as default', icon='save',
                               button_style='success', layout=_lay('130px'),
                               tooltip=f'Use these parameters whenever a "{spec.label}" step '
                                       'is added (all channels, later sessions too)')
            b.on_click(lambda _, i=i: self._set_default(i))
            btns.append(b)
            pws = []
            p = st.full_params()
            for par in spec.params:
                w = _param_widget(par, p[par.name])
                w.observe(lambda ch, st=st, name=par.name: st.params.__setitem__(name, ch['new']),
                          names='value')
                pws.append(w)
            notes = widgets.HTML(
                '<div style="color:#777; font-size:11px; line-height:1.35; margin:2px 0 0 0">'
                + '<br>'.join(f'<b>{par.label}</b>: {par.help}'
                              for par in spec.params if par.help) + '</div>')
            rows.append(widgets.VBox([widgets.HBox([en, head] + btns),
                                      widgets.HBox(pws, layout=widgets.Layout(
                                          flex_flow='row wrap', justify_content='flex-start')),
                                      notes],
                                     layout=widgets.Layout(border='1px solid #ddd',
                                                           padding='4px', margin='2px 0')))
        if not rows:
            rows = [widgets.HTML('<i>no steps: this channel is copied unchanged</i>')]
        self.rows.children = rows

    def _sync_geometry(self):
        self.s.recipe.geometry = rp.Geometry(self.w_fz.value, self.w_fy.value,
                                             self.w_fx.value, int(self.w_rot.value))
        self.s.recipe.output_dtype = self.w_dtype.value

    # preview -------------------------------------------------------------------
    def _preview(self, _=None):
        src = self.s.require()
        self._sync_geometry()
        c = self.s.channel
        t0 = time.time()
        if self.s.preview_crop:
            self._preview_crop(src, c, t0)
            return
        fitted = self.s.fit([c], keep_steps=True)
        name = src.channel_names[c]
        lim = self.s.shared_limits(fitted.before[c], [fitted.after[c]])   # one scale
        self.s.show(f'ch{c} {name} original', fitted.before[c], fitted.voxel_um,
                    fitted.origin_um, visible=False, limits=lim)
        self.s.show(f'ch{c} {name} processed', fitted.after[c], fitted.voxel_um,
                    fitted.origin_um, limits=lim)
        print(f'preview done in {time.time() - t0:.1f}s -- napari: "original" / "processed" '
              'layers (toggle the eye icons)')
        self._summary(fitted, c)

    def _preview_crop(self, src, c, t0):
        """The crop at full resolution after every step, in its own viewer."""
        fitted = self.s.fit([c])
        ranges = self.s.crop_ranges()
        where = self.s.crop_where(ranges)
        v = self.s.crop_viewer_()
        v.layers.clear()
        name = src.channel_names[c]
        box = rp.preview_box(fitted, c, ranges, keep_volumes=True)
        steps = ro.active(self.s.recipe.chain(c))
        layers = [(f'ch{c} {name}: input', box['raw'])] + [
            (f'ch{c} {name}: {i + 1}. {ro.OPS[st.op].label}', vol)
            for i, (st, vol) in enumerate(zip(steps, box['steps']))]
        lim = self.s.shared_limits(box['raw'], box['steps'])   # every step, one scale
        for k, (label, vol) in enumerate(layers):
            self.s._add(v, label, vol, box['voxel_um'], box['origin_um'],
                        visible=(k == len(layers) - 1), limits=lim)
        self._summary(fitted, c, box['summaries'], f'crop at {where}, full resolution')
        v.reset_view()
        print(f'crop at {where} done in {time.time() - t0:.1f}s (fitted on level '
              f'{self.s.level}) -- second napari window: one layer per step, the last one '
              'shown; toggle the eye icons to step through')

    def _summary(self, fitted: rp.Fitted, c: int, sums=None, where: str = 'preview'):
        sums = sums if sums is not None else (fitted.summaries.get(c) or [])
        if not sums:
            self.summary.value = ''
            return
        labels = ['input'] + [f'{i + 1}. {ro.OPS[st.op].label}'
                              for i, st in enumerate(ro.active(fitted.recipe.chain(c)))]
        labels = labels[:len(sums)]
        notes = ''.join(f'<p style="color:#b35c00">NOTE {n}</p>'
                        for n in fitted.notes.get(c, []))
        if where != 'preview':
            notes = ''      # sub-voxel notes concern the preview level only
        self.summary.value = ('<div style="text-align:left; margin:0">'
                              f'<b>Channel {c}: step by step ({where})</b>' + notes
                              + ('<p style="color:#666; font-size:12px">'
                                 + rr.SCALE_TEXT[self.s.display_scale] + '</p>')
                              + rr._gallery(sums, labels, scale=self.s.display_scale)
                              + rr._histograms(sums, labels)
                              + rr._metrics_table(sums, labels) + rr._fitted_plots(fitted, c)
                              + '</div>')

    # variants --------------------------------------------------------------------
    def _refresh_variants(self):
        d = self.s.recipes_dir
        files = sorted(d.glob('*.json')) if d.exists() else []
        opts = [(f.stem, str(f)) for f in files]
        opts += [(f'{f.stem}  ({f.parent.name})', str(f)) for f in self.extra_recipes
                 if f not in files]
        self.w_vlist.options = opts or [('(none saved)', '')]

    def _browse_recipe(self, _=None):
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        paths = filedialog.askopenfilenames(
            title='Select recipe files', initialdir=str(self.s.recipes_dir.parent),
            filetypes=[('Recipe', '*.json'), ('All files', '*.*')])
        root.destroy()
        if not paths:
            return
        for p in map(Path, paths):
            rp.Recipe.load(p)                    # not a recipe: fails here, not on Load
            if p not in self.extra_recipes:
                self.extra_recipes.append(p)
        self._refresh_variants()
        self.w_vlist.value = str(Path(paths[-1]))
        print(f'{len(paths)} recipe(s) added to the list -- Load or Compare')

    def _read_recipe(self, path: str) -> Tuple[rp.Recipe, str]:
        """A recipe file on the channel chosen in section 1, whichever channel
        it was made for, and where its steps come from; operations unknown
        or not offered here (:attr:`Profile.ops`) are dropped (with a
        message)."""
        saved = rp.Recipe.load(path)
        c = self.s.channel
        recipe = saved.for_channel(c)
        offered = self.s.profile.ops
        dropped = [st.op for st in recipe.chain(c) if st.op not in offered]
        if dropped:
            print(f'operation(s) {dropped} not available here: dropped')
            recipe.chains[c] = [st for st in recipe.chain(c) if st.op in offered]
        k = saved.steps_channel(c)
        return recipe, ('' if k == c else f' (made for channel {k})')

    def _save_variant(self, _=None):
        self.s.require()
        self._sync_geometry()
        name = self.w_vname.value.strip() or time.strftime('recipe_%Y%m%d_%H%M%S')
        path = self.s.recipe.for_channel(self.s.channel).save(
            self.s.recipes_dir / f'{name}.json')
        self._refresh_variants()
        self.w_vlist.value = str(path)
        print(f'saved {path}')

    def _load_variant(self, _=None):
        src = self.s.require()
        if not self.w_vlist.value:
            print('nothing saved yet'); return
        recipe, origin = self._read_recipe(self.w_vlist.value)
        self.set_recipe(recipe)
        c = self.s.channel
        print(f'loaded {Path(self.w_vlist.value).stem} on channel {c} '
              f'{src.channel_names[c]}{origin}')

    def _compare_variant(self, _=None):
        src = self.s.require()
        if not self.w_vlist.value:
            print('save a recipe first, then compare it with the current one'); return
        other, origin = self._read_recipe(self.w_vlist.value)
        other.geometry = self.s.recipe.geometry
        c = self.s.channel
        name = Path(self.w_vlist.value).stem
        if not other.processed(c):
            print(f'{name} has no active steps{origin}'); return
        fitted = rp.fit_recipe(src, other, self.s.level, channels=[c], keep_steps=False)
        if self.s.preview_crop:
            box = rp.preview_box(fitted, c, self.s.crop_ranges(), keep_steps=False)
            self.s._add(self.s.crop_viewer_(), f'ch{c} variant {name}', box['processed'],
                        box['voxel_um'], box['origin_um'], colormap='magenta',
                        limits=self.s.shared_limits(box['raw'], [box['processed']]))
        else:
            self.s.show(f'ch{c} variant {name}', fitted.after[c], fitted.voxel_um,
                        fitted.origin_um, colormap='magenta',
                        limits=self.s.shared_limits(fitted.before[c], [fitted.after[c]]))
        print(f'napari layer "ch{c} variant {name}" added -- compare with "processed"')

    def display(self):
        display(self.channel_info,
                widgets.HBox([self.w_op, self.btn_add]), self.rows,
                widgets.HTML('<b>Geometry</b> (applied when writing)'),
                widgets.HBox([self.w_fz, self.w_fy, self.w_fx, self.w_rot, self.w_dtype]),
                widgets.HBox([self.btn_preview, self.w_scale, self.w_cmap, self.w_gamma]),
                self.out,
                self.summary,
                widgets.HTML('<b>Variants</b>'),
                widgets.HBox([self.w_vname, self.btn_vsave]),
                widgets.HBox([self.w_vlist, self.btn_vbrowse, self.btn_vload,
                              self.btn_vcmp]), self.out_v)


# ----------------------------------------------------------------------------
# 3. Full-resolution check
# ----------------------------------------------------------------------------

class CheckPanel:
    def __init__(self, session: RestorationSession) -> None:
        self.s = session
        self.w_xy = widgets.FloatText(value=200.0, description='Box XY (um):', style=_ST,
                                      layout=_lay())
        self.w_z = widgets.FloatText(value=40.0, description='Box Z (um):', style=_ST,
                                     layout=_lay())
        self.btn = mw.action_button('Check')
        self.panel = widgets.HTML()
        self.out = mw.output_area()
        self.btn.on_click(mw.handler(self.out, self.btn, busy='checking...')(self._check))
        self.defaults = {'xy': self.w_xy, 'z': self.w_z}

    def _check(self, _=None):
        src = self.s.require()
        c = self.s.channel
        if not self.s.recipe.processed(c):
            print(f'channel {c} has no steps yet'); return
        fitted = self.s.fit([c])
        pts = self.s.points('pts_check')
        centres = pts if len(pts) else rp.default_check_centres(fitted)
        size = (self.w_z.value, self.w_xy.value, self.w_xy.value)
        t0 = time.time()
        boxes = rp.check_boxes(fitted, centres, size)
        self.s.checks = boxes
        for b in boxes:
            tag = f"check {b['index']} ch{b['channel']}"
            lim = self.s.shared_limits(b['raw'], [b['processed']])
            self.s.show(f'{tag} raw', b['raw'], b['voxel_um'], b['origin_um'], visible=False,
                        limits=lim)
            self.s.show(f'{tag} processed', b['processed'], b['voxel_um'], b['origin_um'],
                        limits=lim)
        self.s.ensure_points('pts_check', 'cyan')
        print(f'{len(boxes)} box(es) at full resolution in {time.time() - t0:.1f}s '
              f"({'pts_check layer' if len(pts) else 'centre + two diagonal points'}) -- "
              'zoom in on the "check" layers in napari; click points into pts_check '
              'to choose other places')
        self.panel.value = ('<div style="text-align:left; margin:0">'
                            + rr._checks(boxes, src.channel_names) + '</div>')

    def display(self):
        name = self.s.profile.defaults + '_check'
        display(widgets.HBox([self.w_xy, self.w_z, self.btn,
                              mw.save_defaults_button(self.defaults, name)]),
                self.out, self.panel)
        mw.load_defaults(self.defaults, name)


# ----------------------------------------------------------------------------
# 4. Full run
# ----------------------------------------------------------------------------

OUTPUT_CHOICES = [('Restored (replaces original)', 'restored'),
                  ('Restored + original', 'both'),
                  ('Original only', 'original'),
                  ('Leave out', 'drop')]


class ChannelTable:
    """What the output gets of every source channel: restored, restored next
    to its original, the original only, or nothing.

    The channel the recipe restores starts as *restored*, the others as
    *leave out* (the output then holds the restored channel alone).  Rows
    the user set keep their choice when the recipe moves to another channel;
    a new file starts over.  Restoring another channel applies the same
    steps, fitted on that channel's own preview.
    """

    def __init__(self, session: RestorationSession, on_change=None) -> None:
        self.s = session
        self.on_change = on_change
        self.box = widgets.VBox()
        self.dd: Dict[int, widgets.Dropdown] = {}
        self._notes: Dict[int, widgets.HTML] = {}
        self._touched: Dict[int, str] = {}           # rows the user set
        session.listeners.append(self.reset)         # a new file
        session.channel_listeners.append(self.build)  # the recipe moved to another channel
        session.derived_listeners.append(self.build)  # a computed channel came or went

    def default(self, c: int) -> str:
        return 'restored' if c == self.s.channel else 'drop'

    def action(self, c: int) -> str:
        return self.dd[c].value if c in self.dd else self.default(c)

    def reset(self) -> None:
        self._touched = {}
        self.build()

    def build(self) -> None:
        src = self.s.source
        if src is None:
            self.box.children = []
            return
        rows = [widgets.HTML('<b>Channels in the output</b> <span style="color:#666;'
                             'font-size:12px">(what is written of each channel of the '
                             'input)</span>')]
        self.dd, self._notes = {}, {}
        for c, name in enumerate(src.channel_names):
            dd = widgets.Dropdown(options=OUTPUT_CHOICES,
                                  value=self._touched.get(c, self.default(c)),
                                  layout=_lay('240px'))
            dd.observe(lambda ch, c=c: self._picked(c, ch['new']), names='value')
            label = widgets.HTML(f'<code>ch{c}</code> {html.escape(name)}',
                                 layout=_lay('260px'))
            self.dd[c], self._notes[c] = dd, widgets.HTML()
            rows.append(widgets.HBox([label, dd, self._notes[c]]))
        self.box.children = rows
        self._show_notes()

    def _picked(self, c: int, value: str) -> None:
        self._touched[c] = value
        self._show_notes()
        if self.on_change:
            self.on_change()

    def _show_notes(self) -> None:
        for c, note in self._notes.items():
            text, color = '', '#666'
            if c == self.s.channel:
                text = 'recipe channel (previewed)'
            elif self.action(c) in ('restored', 'both'):
                text, color = 'same steps, fitted on this channel -- not previewed', '#b35c00'
            note.value = f'<span style="color:{color};font-size:12px">{text}</span>'

    def recipe(self) -> rp.Recipe:
        """The session's recipe with the table's choices: the steps on every
        restored channel, the channels written and the originals kept."""
        s = self.s
        base = s.recipe.for_channel(s.channel)          # a copy: steps, geometry, type
        steps = base.chain(s.channel)
        chains, channels, originals = {}, [], []
        for c in range(s.require().n_channels):
            a = self.action(c)
            if a == 'drop':
                continue
            channels.append(c)
            if a in ('restored', 'both'):
                chains[c] = [ro.Step(st.op, dict(st.params), st.enabled) for st in steps]
            if a == 'both':
                originals.append(c)
        return rp.Recipe(chains, base.geometry, base.output_dtype, channels, originals,
                         [dict(x) for x in s.recipe.derived])


class RunPanel:
    def __init__(self, session: RestorationSession) -> None:
        self.s = session
        self.w_add = widgets.Text(value=ADDITION, description='Add to file name:', style=_ST,
                                  layout=_lay('380px'))
        self.html_name = widgets.HTML()
        self.w_device = widgets.Dropdown(options=[('auto (GPU where faster)', 'auto'),
                                                  ('GPU for every filter', 'gpu'),
                                                  ('CPU only', 'cpu')],
                                         description='Compute:', style=_ST, layout=_lay('380px'))
        self.btn_plan = mw.action_button('Summary', style='info', width='140px')
        self.btn_run = mw.render_button('Write restored .ims')
        self.out = mw.output_area()
        self.ask = AskName(self.out)
        self.table = ChannelTable(session, on_change=self.ask.hide)
        session.listeners.append(self.ask.hide)            # asked for another file
        session.channel_listeners.append(self.ask.hide)    # or channel
        session.listeners.append(self._show_name)
        self.w_add.observe(lambda _: self._show_name(), names='value')
        self.btn_plan.on_click(mw.handler(self.out, self.btn_plan)(self._plan))
        self.btn_run.on_click(mw.handler(self.out, self.btn_run, busy='writing...')(self._run))
        self.defaults = {'device': self.w_device, 'add': self.w_add}
        self._show_name()

    def _target(self) -> Path:
        src = self.s.require()
        return output_path(self.s.output_dir, src.path, self.w_add.value)

    def _show_name(self) -> None:
        """The output's name next to the addition, marked when it exists."""
        if self.s.source is None:
            self.html_name.value = ''
            return
        out = self._target()
        self.html_name.value = f'<code>{html.escape(out.name)}</code>' + (
            ' <span style="color:#b35c00">exists: Write asks</span>' if out.exists() else '')

    def _fitted(self, keep_steps: bool = False) -> Optional[rp.Fitted]:
        """The recipe with the table's choices, fitted for every channel
        written (None, and says so, when the table leaves out every one)."""
        src = self.s.require()
        rec = self.table.recipe()
        chans = rec.output_channels(src.n_channels)
        if not chans:
            print('every channel is set to "Leave out": nothing to write')
            return None
        return self.s.fit(chans, keep_steps=keep_steps, recipe=rec)

    def _plan(self, _=None):
        """What Write will do: every step with its parameters and fitted
        values, output, memory plan, compute device."""
        rb.set_device(self.w_device.value)
        fitted = self._fitted()
        if fitted is None:
            return
        print(rp.describe_run(fitted, self._target(), rb.describe()))
        if self._target().exists():
            print(f'\n{self._target().name} exists: Write asks for an addition to the name')

    def _run(self, _=None):
        """Write, unless the output exists: then ask (:class:`AskName`)."""
        src = self.s.require()
        if not self.table.recipe().output_channels(src.n_channels):
            print('every channel is set to "Leave out": nothing to write')
            return
        out = self._target()
        if not out.exists():
            self._write(out)
            return
        self.ask.ask([out], channel_tag(src.channel_names, self.s.channel),
                     lambda add: self._write(with_addition(out, add)))
        print(f'{out.name} exists: add to the name below, or overwrite it')

    def _write(self, out: Path) -> None:
        rb.set_device(self.w_device.value)
        # the channels as the table says, with step summaries for the report
        fitted = self._fitted(keep_steps=True)
        if fitted is None:
            return
        print(rp.describe_run(fitted, out, rb.describe()) + '\n')
        bar = mw.ProgressBar('Writing:')       # one step per slab, then per coarse level
        display(bar.widget)
        try:
            res = rp.commit(fitted, out, progress=bar.update)
        except BaseException:
            bar.fail()
            raise
        recipe = fitted.recipe.save(out.with_suffix('.recipe.json'))  # loads on any channel
        report = rr.build_report(fitted, out.with_suffix('.html'), res, self.s.checks)
        self._show_name()
        mio.line('Written', f"{out.name} in {mw.format_duration(res['seconds'])} "
                            f"-> {out.parent}")
        print(f'{mio.INDENT}{report.name} (report), {recipe.name} (recipe)')
        mio.record('export', files=mio.file_rows({'image': out, 'report': report,
                                                  'recipe': recipe}),
                   settings={'recipe': fitted.recipe.to_dict(),
                             'compute': self.w_device.value},
                   seconds=round(res['seconds'], 1))

    def display(self):
        name = self.s.profile.defaults + '_run'
        self.table.build()
        display(self.table.box, widgets.HBox([self.w_add, self.html_name]),
                widgets.HBox([self.w_device, self.btn_plan, self.btn_run,
                              mw.save_defaults_button(self.defaults, name)]),
                self.ask.box, self.out)
        mw.load_defaults(self.defaults, name)


# ----------------------------------------------------------------------------
# 5. Batch
# ----------------------------------------------------------------------------

class BatchPanel:
    def __init__(self, session: RestorationSession) -> None:
        self.s = session
        self.w_files, self.row_files = mw.multi_file_row('Input .ims files:',
                                                         filetypes=mw.IMS_TYPES)
        self.w_recipe, self.row_recipe = mw.file_row(
            'Recipe .json:', placeholder='blank = the current recipe',
            filetypes=[('Recipe', '*.json'), ('All files', '*.*')])
        self.w_dir, self.row_dir = mw.dir_row('Output folder:',
                                              placeholder='blank = next to each input')
        self.w_add = widgets.Text(value=ADDITION, description='Add to file name:', style=_ST,
                                  layout=_lay('380px'))
        self.html_name = widgets.HTML()
        self.w_add.observe(lambda _: self._show_name(), names='value')
        self._show_name()
        self.w_refit = widgets.Checkbox(value=True, indent=False, layout=_lay('520px'),
                                        description='Refit per file (each file\'s own '
                                                    'percentiles, profiles and curves)')
        self.btn = mw.render_button('Run batch')
        self.out = mw.output_area()
        self.ask = AskName(self.out)
        self.btn.on_click(mw.handler(self.out, self.btn, busy='running...')(self._run))

    def _run(self, _=None):
        """Run the batch, unless outputs exist: then ask (:class:`AskName`)."""
        paths = [Path(p) for p in getattr(self.w_files, '_paths', [])] or \
            [Path(p.strip()) for p in self.w_files.value.split(';') if p.strip()]
        if not paths:
            print('choose input files'); return
        if not self.w_refit.value and self.s.source is None:
            print('without refit, load a file and preview it first (its fit is reused)')
            return
        # the channel chosen in section 1; with no file loaded, the recipe's own
        if self.w_recipe.value.strip():
            saved = rp.Recipe.load(self.w_recipe.value.strip())
            c = self.s.channel if self.s.source is not None else saved.made_for()
            recipe = saved.for_channel(c)
        elif self.s.source is None:
            print(f'choose a recipe .json, or load a file in {self.s.profile.load_step}')
            return
        else:
            recipe, c = self.s.recipe.for_channel(self.s.channel), self.s.channel
        add = clean_addition(self.w_add.value) or ADDITION
        outs = [output_path(self._out_dir(p), p, add) for p in paths]
        if not any(o.exists() for o in outs):
            self._batch(paths, recipe, add)
            return
        self.ask.ask(outs, channel_tag(rp.ImsSource(paths[0]).channel_names, c),
                     lambda more: self._batch(paths, recipe, f'{add}_{more}' if more else add))
        print('outputs exist: add to their names below, or overwrite them')

    def _out_dir(self, p: Path) -> Path:
        return Path(self.w_dir.value.strip()) if self.w_dir.value.strip() else p.parent

    def _show_name(self) -> None:
        add = html.escape(clean_addition(self.w_add.value) or ADDITION)
        self.html_name.value = f'<code>&lt;input&gt;_{add}.ims</code>'

    def _batch(self, paths: Sequence[Path], recipe: rp.Recipe, addition: str) -> None:
        """Every file through *recipe*, outputs ``<stem>_<addition>.ims``."""
        c = recipe.made_for()
        print(f'channel {c} of each file, recipe steps: '
              + (', '.join(ro.OPS[st.op].label for st in ro.active(recipe.chain(c)))
                 or 'none (copied unchanged)'))
        template = None
        if not self.w_refit.value:
            template = rp.fit_recipe(self.s.source, recipe, self.s.level, keep_steps=False)
        for p in paths:
            rp.batch([p], recipe, self._out_dir(p), refit=self.w_refit.value,
                     fitted_template=template, suffix=f'_{addition}',
                     report=lambda f, res, path: rr.build_report(f, path, res), log=print)
        print(f'batch done: {len(paths)} file(s)')

    def display(self):
        display(self.row_files, self.row_recipe, self.row_dir,
                widgets.HBox([self.w_add, self.html_name]), self.w_refit, self.btn,
                self.ask.box, self.out)
