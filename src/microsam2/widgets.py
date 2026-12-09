"""
microsam2/widgets.py
Panels of notebook X_microsam2_segmentation: Load data, Automatic
segmentation, Model comparison, Export.  Each has a 'Set as default' button
that keeps its choices in ``src/X_microsam2_segmentation_<panel>_defaults.json``.
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import ipywidgets as widgets
from IPython.display import display

import morphisto_widgets as mw
from microsam2 import segment, volume

NOTEBOOK = "X_microsam2_segmentation"
_FILE_TYPES = [("Volumes", "*.ims *.tif *.tiff"), ("All files", "*.*")]
_WIDE = widgets.Layout(width="480px")

PARAMETER_HELP = {
    "foreground_threshold": "probability above which a voxel counts as object",
    "density_threshold": "AIS: seed convergence; higher = fewer, larger objects",
    "min_size": "objects with fewer voxels are dropped",
    "sigma": "smoothing of the decoder output before the seeds are found",
    "foreground_weight": "AIS: weight of foreground against boundary prediction",
    "score_threshold": "APG: predicted quality an object needs to be kept",
    "max_overlap": "APG: overlap above which the weaker of two objects is dropped",
}


def _title(text: str) -> widgets.HTML:
    return widgets.HTML(f'<b style="display:block; margin-top:8px;">{text}</b>')


def _note(html: str) -> widgets.HTML:
    return widgets.HTML(f'<span style="color:#888; font-size:11px;">{html}</span>')


def _path(text: str) -> Optional[Path]:
    """The path in a text box; quotes from Explorer's 'Copy as path' dropped."""
    text = text.strip().strip("\"'").strip()
    return Path(text) if text else None


def _restore(saved_widgets: dict, name: str) -> dict:
    """Saved defaults of a panel as plain values (empty when none are saved)."""
    values = {
        key: types.SimpleNamespace(value=w.value) for key, w in saved_widgets.items()
    }
    if not mw.load_defaults(values, f"{NOTEBOOK}_{name}"):
        return {}
    return {key: v.value for key, v in values.items()}


def progress_bar(description: str) -> Callable[[int, int], None]:
    """Show a progress bar here; returns its ``update(done, total)``."""
    bar = mw.ProgressBar(description)
    display(bar.widget)
    return bar.update


# ----------------------------------------------------------------------
# Load data
# ----------------------------------------------------------------------
@dataclass
class LoadInputs:
    """What the Load data panel chose."""

    path: Path
    channel: int
    level: int
    crop: Optional[volume.Crop]  # None: the whole level
    show_napari: bool


class LoadPanel:
    """
    File, channel, pyramid level and crop.

    Picking a file lists its channels and resolution levels; the crop
    sliders span the chosen level and reset when the level changes.

    Parameters
    ----------
    defaults : bool
        Fill the panel with the saved defaults.
    """

    def __init__(self, defaults: bool = True) -> None:
        self.file, file_row = mw.file_row(
            "File:", placeholder=".ims or ImageJ .tif stack", filetypes=_FILE_TYPES
        )
        self.file.continuous_update = False
        self.info = widgets.HTML()
        self.channel = widgets.Dropdown(
            options=[], description="Channel:", style=mw._style(), layout=_WIDE
        )
        self.level = widgets.Dropdown(
            options=[], description="Resolution:", style=mw._style(), layout=_WIDE
        )
        self.crop_z, self.crop_y, self.crop_x = (
            widgets.IntRangeSlider(
                value=(0, 0),
                min=0,
                max=0,
                description=f"Crop {axis}:",
                continuous_update=False,
                style=mw._style(),
                layout=_WIDE,
            )
            for axis in "zyx"
        )
        self.show_napari = widgets.Checkbox(
            value=True, description="Show in napari", indent=False
        )
        self._file_info: Optional[volume.FileInfo] = None
        self._saved = {
            "file": self.file,
            "channel": self.channel,
            "level": self.level,
            "show_napari": self.show_napari,
        }
        self.widget = widgets.VBox(
            [
                _title("Data"),
                file_row,
                self.info,
                self.channel,
                self.level,
                _note(
                    "Level 0 is full resolution; every further Imaris level halves "
                    "XY (and Z while it is thick). A coarser level or a crop makes "
                    "a first test fast."
                ),
                _title("Crop (voxels of the chosen level, ends included)"),
                self.crop_z,
                self.crop_y,
                self.crop_x,
                _title("Options"),
                self.show_napari,
                _note(f"Results go to {NOTEBOOK}/ in the folder of the file."),
                mw.save_defaults_button(self._saved, f"{NOTEBOOK}_load"),
            ]
        )
        self.file.observe(lambda _change: self._read_file(), names="value")
        self.level.observe(lambda _change: self._reset_crop(), names="value")
        if defaults:
            saved = _restore(self._saved, "load")
            if saved:
                self.file.value = str(saved["file"])
                for key in ("channel", "level", "show_napari"):
                    try:
                        self._saved[key].value = saved[key]
                    except Exception:  # a channel or level the file does not have
                        pass

    def display(self) -> None:
        """Show the panel."""
        display(self.widget)

    def _read_file(self) -> None:
        """Channels and levels of the picked file."""
        self._file_info = None
        path = _path(self.file.value)
        if path is None:
            self.info.value = ""
            return
        try:
            info = volume.file_info(path)
        except Exception as error:  # not a volume we can read
            self.channel.options, self.level.options = [], []
            self.info.value = _note(f"cannot read: {error}").value
            return
        self._file_info = info
        self.channel.options = [
            (f"{i}: {n}", i) for i, n in enumerate(info.channel_names)
        ]
        self.channel.value = 0
        self.level.options = [
            (
                f"{lv}: {z} x {y} x {x} voxels, "
                f"{dz:.3g} / {dy:.3g} / {dx:.3g} {info.unit}",
                lv,
            )
            for lv, ((z, y, x), (dz, dy, dx)) in enumerate(
                zip(info.level_shapes, info.level_voxels)
            )
        ]
        self.level.value = 0
        self._reset_crop()
        notes = [
            f"{info.dtype}, {len(info.channel_names)} channel(s), "
            f"{len(info.level_shapes)} level(s)"
        ]
        if info.n_timepoints > 1:
            notes.append(f"time series of {info.n_timepoints}: time point 0 is read")
        if all(abs(v - 1.0) < 1e-6 for v in info.level_voxels[0]):
            notes.append("voxel size 1 x 1 x 1: probably not calibrated")
        self.info.value = _note("; ".join(notes)).value

    def _reset_crop(self) -> None:
        """Crop sliders spanning the whole chosen level."""
        if self._file_info is None or self.level.value is None:
            return
        shape = self._file_info.level_shapes[self.level.value]
        for slider, n in zip((self.crop_z, self.crop_y, self.crop_x), shape):
            slider.max = max(slider.max, n - 1)
            slider.value = (0, n - 1)
            slider.max = n - 1

    def inputs(self) -> LoadInputs:
        """
        The panel's choices.

        Raises
        ------
        ValueError
            No readable file picked.
        """
        path = _path(self.file.value)
        if path is None or self._file_info is None or self._file_info.path != path:
            raise ValueError(f"Pick a readable .ims or .tif file (got: {path})")
        shape = self._file_info.level_shapes[self.level.value]
        crop = tuple(
            (int(lo), int(hi) + 1)
            for lo, hi in (self.crop_z.value, self.crop_y.value, self.crop_x.value)
        )
        whole = crop == tuple((0, n) for n in shape)
        return LoadInputs(
            path=path,
            channel=int(self.channel.value),
            level=int(self.level.value),
            crop=None if whole else crop,
            show_napari=bool(self.show_napari.value),
        )


# ----------------------------------------------------------------------
# Automatic segmentation
# ----------------------------------------------------------------------
@dataclass
class SegmentSettings:
    """What the Automatic segmentation panel chose."""

    model: str
    engine: str
    params: Dict[str, object]


class SegmentPanel:
    """Model, engine and the engine's post-processing (micro-sam's defaults)."""

    def __init__(self, defaults: bool = True) -> None:
        self.model = widgets.Dropdown(
            options=[
                (f"{name}  ({text})", name) for name, text in segment.MODELS.items()
            ],
            value=segment.DEFAULT_MODEL,
            description="Model:",
            style=mw._style(),
            layout=_WIDE,
        )
        self.engine = widgets.ToggleButtons(
            options=[("AIS", "ais"), ("APG", "apg")],
            value="ais",
            description="Engine:",
            tooltips=[segment.ENGINES["ais"], segment.ENGINES["apg"]],
            style=mw._style(),
        )
        self.reset = widgets.Button(
            description="Model defaults",
            layout=widgets.Layout(width="160px"),
            tooltip="micro-sam's defaults for this model and engine",
        )
        self.params_box = widgets.VBox([])
        self._params: Dict[str, widgets.ValueWidget] = {}
        self._saved = {"model": self.model, "engine": self.engine}
        self.widget = widgets.VBox(
            [
                _title("Model"),
                self.model,
                self.engine,
                _note(
                    "AIS: the decoder predicts foreground and object centres, a "
                    "watershed makes the 3D objects (fast). APG: the decoder "
                    "proposes one click per object and SAM2 propagates it through "
                    "Z (slower, often cleaner objects)."
                ),
                _title("Post-processing (3D)"),
                self.params_box,
                self.reset,
                mw.save_defaults_button(self._saved, f"{NOTEBOOK}_segment"),
            ]
        )
        if defaults:
            for key, value in _restore(self._saved, "segment").items():
                try:
                    self._saved[key].value = value
                except Exception:
                    pass
        self._rebuild_params()
        self.model.observe(lambda _change: self._rebuild_params(), names="value")
        self.engine.observe(lambda _change: self._rebuild_params(), names="value")
        self.reset.on_click(lambda _button: self._rebuild_params())

    def display(self) -> None:
        """Show the panel."""
        display(self.widget)

    def _rebuild_params(self) -> None:
        """One field per exposed parameter, at micro-sam's default."""
        self._params = {}
        for key, value in segment.default_parameters(
            self.model.value, self.engine.value
        ).items():
            kwargs = dict(
                value=value,
                description=f"{key}:",
                style=mw._style(),
                layout=widgets.Layout(width="300px"),
                tooltip=PARAMETER_HELP.get(key, ""),
            )
            if isinstance(value, bool):
                field = widgets.Checkbox(value=value, description=key, indent=False)
            elif isinstance(value, int):
                field = widgets.IntText(**kwargs)
            else:
                field = widgets.FloatText(**kwargs)
            self._params[key] = field
        self.params_box.children = [
            widgets.HBox([field, _note("&nbsp;" + PARAMETER_HELP.get(key, ""))])
            for key, field in self._params.items()
        ]

    def settings(self) -> SegmentSettings:
        """The panel's choices."""
        return SegmentSettings(
            model=self.model.value,
            engine=self.engine.value,
            params={key: field.value for key, field in self._params.items()},
        )


# ----------------------------------------------------------------------
# Model comparison
# ----------------------------------------------------------------------
@dataclass
class CompareSettings:
    """What the Model comparison panel chose."""

    models: List[str]
    engine: str
    size_xy: int  # 0: the whole loaded volume


class ComparePanel:
    """Models to compare, engine and the centre crop they run on."""

    def __init__(self, defaults: bool = True) -> None:
        self.models = widgets.SelectMultiple(
            options=[
                (f"{name}  ({text})", name) for name, text in segment.MODELS.items()
            ],
            value=tuple(segment.LM_MODELS),
            rows=6,
            description="Models:",
            style=mw._style(),
            layout=_WIDE,
        )
        self.engine = widgets.ToggleButtons(
            options=[("AIS", "ais"), ("APG", "apg")],
            value="ais",
            description="Engine:",
            style=mw._style(),
        )
        self.size_xy = widgets.BoundedIntText(
            value=512,
            min=0,
            max=16384,
            step=64,
            description="Centre crop (px):",
            style=mw._style(),
            layout=widgets.Layout(width="240px"),
        )
        self._saved = {
            "models": self.models,
            "engine": self.engine,
            "size_xy": self.size_xy,
        }
        self.widget = widgets.VBox(
            [
                self.models,
                _note(
                    "Ctrl+click to pick several. Each model runs at its own "
                    "default parameters; the first run of a model downloads it "
                    "(tiny ~150 MB to large ~900 MB)."
                ),
                self.engine,
                self.size_xy,
                _note(
                    "The central square of every slice of the loaded volume; "
                    "0 = all of it."
                ),
                mw.save_defaults_button(self._saved, f"{NOTEBOOK}_compare"),
            ]
        )
        if defaults:
            for key, value in _restore(self._saved, "compare").items():
                try:
                    self._saved[key].value = tuple(value) if key == "models" else value
                except Exception:
                    pass

    def display(self) -> None:
        """Show the panel."""
        display(self.widget)

    def settings(self) -> CompareSettings:
        """The panel's choices."""
        return CompareSettings(
            models=list(self.models.value),
            engine=self.engine.value,
            size_xy=int(self.size_xy.value),
        )


# ----------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------
@dataclass
class ExportSettings:
    """What the Export panel chose."""

    results: List[str]
    tiff: bool
    ims: bool
    csv: bool
    raw: bool


RESULTS = ("automatic", "prompted", "corrected")


class ExportPanel:
    """Which results, in which formats."""

    def __init__(self, defaults: bool = True) -> None:
        self.results = {
            name: widgets.Checkbox(
                value=True,
                description=name,
                indent=False,
                layout=widgets.Layout(width="140px"),
            )
            for name in RESULTS
        }
        self.tiff = widgets.Checkbox(
            value=True, description="ImageJ TIFF", indent=False
        )
        self.ims = widgets.Checkbox(value=True, description="Imaris .ims", indent=False)
        self.csv = widgets.Checkbox(
            value=True, description="Object table (CSV)", indent=False
        )
        self.raw = widgets.Checkbox(
            value=False, description="The loaded volume (TIFF)", indent=False
        )
        self._saved = {
            **{f"result_{k}": w for k, w in self.results.items()},
            "tiff": self.tiff,
            "ims": self.ims,
            "csv": self.csv,
            "raw": self.raw,
        }
        self.widget = widgets.VBox(
            [
                _title("Results (those that exist)"),
                widgets.HBox(list(self.results.values())),
                _title("Formats"),
                widgets.HBox([self.tiff, self.ims, self.csv]),
                self.raw,
                _note(
                    "The .ims lies at the position of the source; with a crop or "
                    "a coarser level, the loaded volume as TIFF matches the labels "
                    "voxel for voxel."
                ),
                mw.save_defaults_button(self._saved, f"{NOTEBOOK}_export"),
            ]
        )
        if defaults:
            for key, value in _restore(self._saved, "export").items():
                try:
                    self._saved[key].value = value
                except Exception:
                    pass

    def display(self) -> None:
        """Show the panel."""
        display(self.widget)

    def settings(self) -> ExportSettings:
        """The panel's choices."""
        return ExportSettings(
            results=[name for name, box in self.results.items() if box.value],
            tiff=bool(self.tiff.value),
            ims=bool(self.ims.value),
            csv=bool(self.csv.value),
            raw=bool(self.raw.value),
        )
