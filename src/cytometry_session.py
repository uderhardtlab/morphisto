"""Notebook I's session: a small JSON file with everything needed to build
the same napari setup again -- no volumes, they are on disk already.

- ``inputs``: the files (IMS, nuclei labels, classification, cell labels, H
  results); a session chosen in LOAD DATA fills them in
  (:func:`link_session_field`).
- ``mask``: the nucleus mask (channels, method, levels); the *Nucleus mask*
  box starts there (:func:`mask_start`).
- ``panel``: the gating box -- populations and gates, the plots, the tissue
  view, the drawn regions (:meth:`gating_panel.GatingPanel.state`).
- ``viewer``: napari's display -- per layer visibility, opacity, blending
  and, for images, colour map, contrast and gamma; the layer order; 2D / 3D,
  the plane and the camera (:func:`viewer_state`).

The measures are saved apart and reused, so the notebook run top to bottom
with a session is quick.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

log = logging.getLogger(__name__)

SESSION_VERSION = 1
INPUT_KEYS = ('ims', 'nuclei', 'classification', 'cells', 'g', 'dots')
_COMMON = ('visible', 'opacity', 'blending')


def plain(value: Any) -> Any:
    """JSON for numpy values, tuples and paths (``json.dumps(default=)``)."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (set, tuple)):
        return list(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'{type(value).__name__} is not JSON')


def write_session(path: Union[str, Path], state: Dict[str, Any]) -> Path:
    """The session (*state* with its version and time) as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(state, version=SESSION_VERSION,
                saved=datetime.now().isoformat(timespec='seconds'))
    path.write_text(json.dumps(data, indent=1, default=plain))
    return path


def read_session(path: Union[str, Path]) -> Dict[str, Any]:
    """A session saved before; one of a newer version is refused."""
    data = json.loads(Path(path).read_text())
    if data.get('version', 0) > SESSION_VERSION:
        raise ValueError(f'{Path(path).name}: a session of a newer version '
                         f'({data["version"]}) -- update the code')
    return data


def mask_start(session: Optional[Dict[str, Any]], default_channels: str
               ) -> Tuple[str, str, Optional[float]]:
    """Where the *Nucleus mask* box starts: the session's channels and
    method (a manual threshold with its value), else *default_channels* and
    Otsu."""
    mask = (session or {}).get('mask') or {}
    method = mask.get('method') or 'otsu'
    value = None
    if method == 'manual':
        levels = list((mask.get('levels') or {}).values())
        value = float(levels[0]) if levels and levels[0] is not None else None
    return mask.get('channels') or default_channels, method, value


def link_session_field(session_field: Any, fields: Dict[str, Any]) -> None:
    """Fill the input *fields* (``{key: text widget}``, keys of
    :data:`INPUT_KEYS`) from the session chosen in *session_field*."""

    def fill(*_: Any) -> None:
        text = session_field.value.strip()
        if not text or not Path(text).is_file():
            return
        try:
            inputs = read_session(text).get('inputs', {})
        except (OSError, ValueError) as error:
            log.warning('Session not read: %s', error)
            return
        for key, field in fields.items():
            if inputs.get(key) is not None:
                field.value = str(inputs[key])

    session_field.observe(fill, names='value')
    fill()


def viewer_state(viewer: Any) -> Dict[str, Any]:
    """napari's display: each layer's look, the layer order, 2D / 3D, the
    plane and the camera.  Helper layers (``_...``) are left out."""
    layers: Dict[str, Dict[str, Any]] = {}
    for layer in viewer.layers:
        if layer.name.startswith('_'):
            continue
        entry = {'visible': bool(layer.visible), 'opacity': float(layer.opacity),
                 'blending': str(layer.blending)}
        if type(layer).__name__ == 'Image':
            entry.update(colormap=layer.colormap.name,
                         contrast_limits=[float(v) for v in layer.contrast_limits],
                         gamma=float(layer.gamma))
        layers[layer.name] = entry
    camera = viewer.camera
    return {'layers': layers, 'order': list(layers),
            'dims': {'ndisplay': int(viewer.dims.ndisplay),
                     'current_step': [int(v) for v in viewer.dims.current_step]},
            'camera': {'center': [float(v) for v in camera.center],
                       'zoom': float(camera.zoom),
                       'angles': [float(v) for v in camera.angles],
                       'perspective': float(camera.perspective)}}


def apply_viewer_state(viewer: Any, state: Dict[str, Any]) -> List[str]:
    """napari's display from :func:`viewer_state`; what could not be done
    (a layer this session has not, a value napari refuses)."""
    problems: List[str] = []
    for name, entry in state.get('layers', {}).items():
        if name not in viewer.layers:
            problems.append(f"layer '{name}' not in the viewer")
            continue
        layer = viewer.layers[name]
        for key, value in entry.items():
            try:
                setattr(layer, key, tuple(value) if key == 'contrast_limits' else value)
            except Exception as error:                       # napari refuses it
                problems.append(f"layer '{name}': {key} -- {error}")
    names = [n for n in state.get('order', []) if n in viewer.layers]
    for target, name in enumerate(names):
        index = viewer.layers.index(name)
        if index != target:
            viewer.layers.move(index, target)
    dims = state.get('dims', {})
    try:
        if 'ndisplay' in dims:
            viewer.dims.ndisplay = int(dims['ndisplay'])
        if 'current_step' in dims:
            viewer.dims.current_step = tuple(int(v) for v in dims['current_step'])
    except Exception as error:
        problems.append(f'plane -- {error}')
    camera = state.get('camera', {})
    try:
        for key in ('angles', 'center', 'zoom', 'perspective'):
            if key in camera:
                value = camera[key]
                setattr(viewer.camera, key, tuple(value) if isinstance(value, list) else value)
    except Exception as error:
        problems.append(f'camera -- {error}')
    return problems
