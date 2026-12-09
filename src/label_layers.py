"""
src/label_layers.py
Versions of a label volume as napari labels layers -- Cellpose output,
refined, repaired: pick the one a step works on, export the one to keep.

Used by ``notebooks/morphisto/E_nuclear_segmentation.ipynb`` (EXPORT) and
``notebooks/morphisto/E+_repair_labels.ipynb`` (export of whole-image repairs,
``label_repair_panel.RepairedExport``).
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import ipywidgets as widgets
import numpy as np
import pandas as pd
import tifffile
from IPython.display import display

import morphisto_widgets as mw

# The repair widgets keep their edits in this layer
REPAIRED = 'Repaired Segmentation'

logger = logging.getLogger(__name__)


def labels_layer_names(viewer) -> List[str]:
    """Names of the viewer's labels layers (helper layers ``_...`` excluded)."""
    from napari.layers import Labels

    return [layer.name for layer in viewer.layers
            if isinstance(layer, Labels) and not layer.name.startswith('_')]


def labels_layer_picker(viewer, label: str,
                        prefer: Sequence[str] = (REPAIRED, 'Segmentation')
                        ) -> widgets.Dropdown:
    """Dropdown of the viewer's labels layers, kept in sync as layers come and go.

    Parameters
    ----------
    viewer : napari.Viewer
    label : str
        Dropdown description.
    prefer : sequence of str
        Layer chosen when the current choice disappears (first present wins;
        otherwise the newest layer).
    """
    picker = mw.dropdown(label, options=[])
    bind_layer_picker(picker, viewer, prefer)
    return picker


def bind_layer_picker(picker: widgets.Dropdown, viewer,
                      prefer: Sequence[str] = (REPAIRED, 'Segmentation'),
                      follow_new: bool = False) -> None:
    """Keep *picker* listing the labels layers of *viewer* (see
    :func:`labels_layer_picker`); for a picker made before the viewer, e.g.
    bound again at every load.  The layers of a viewer bound earlier are no
    longer followed.  *follow_new*: a layer that appears and stands before
    the current choice in *prefer* becomes the choice (a new refined or
    repaired version)."""
    def sync(event=None) -> None:
        if getattr(picker, '_bound_viewer', None) is not viewer:
            return                              # a later viewer took over
        names = labels_layer_names(viewer)
        current = picker.value
        picker.options = names
        new = getattr(getattr(event, 'value', None), 'name', None)
        if (follow_new and new in names and new in prefer
                and (current not in prefer
                     or list(prefer).index(new) < list(prefer).index(current))):
            picker.value = new
        elif current in names:
            picker.value = current
        else:
            picker.value = next((n for n in prefer if n in names),
                                names[-1] if names else None)

    picker._bound_viewer = viewer
    sync()
    viewer.layers.events.inserted.connect(sync)
    viewer.layers.events.removed.connect(sync)


def repair_note(viewer, name: str) -> str:
    """Warning when repairs would not go into the picked layer *name*.

    The repair widgets edit a copy held in 'Repaired Segmentation'; once that
    layer exists they continue in it, whichever layer is picked.
    """
    if name != REPAIRED and REPAIRED in viewer.layers:
        return (f"Note: a '{REPAIRED}' layer exists -- repairs continue in it, not "
                f"in '{name}'. Pick '{REPAIRED}' to continue those repairs, or "
                f"delete that layer to repair '{name}'.")
    return ''


def export_tag(layer_name: str) -> str:
    """File-name tag for a layer: 'repaired' for repairs, a slug otherwise."""
    if layer_name == REPAIRED:
        return 'repaired'
    return re.sub(r'[^a-z0-9]+', '-', layer_name.lower()).strip('-')


def export_paths(out_dir: Path, stem: str, layer_name: str, addition: str = '',
                 centroids: bool = True, stamp: Optional[str] = None) -> Dict[str, Path]:
    """The files an export of layer *layer_name* writes into *out_dir*.

    ``labels``: ``<stem>_<layer tag>_<YYYYMMDD_HHMMSS>.tif`` -- *addition* joins
    the tag (``<tag>-<addition>``), so every name still ends in the date and
    time later steps read --; ``centroids``: ``<labels stem>_centroids.csv``
    (when *centroids*); ``lineage``: ``<labels stem>_lineage.json``.
    *stamp* is the date and time (now).
    """
    from label_lineage import lineage_path

    tag = export_tag(layer_name)
    add = re.sub(r'[^A-Za-z0-9+-]+', '-', str(addition)).strip('-')
    if add:
        tag = f'{tag}-{add}'
    stamp = stamp or time.strftime('%Y%m%d_%H%M%S')
    path = Path(out_dir) / f'{stem}_{tag}_{stamp}.tif'
    paths = {'labels': path}
    if centroids:
        paths['centroids'] = path.with_name(f'{path.stem}_centroids.csv')
    paths['lineage'] = lineage_path(path)
    return paths


def save_labels_tiff(path: Path, labels: np.ndarray, scale: Sequence[float]) -> Path:
    """Write labels as an ImageJ uint16 TIFF with the voxel size (um)."""
    top = int(labels.max())
    if top > 65535:
        raise ValueError(f'Label ids go up to {top}; uint16 TIFF holds at most 65535')
    data = labels.astype(np.uint16, copy=False)
    tifffile.imwrite(
        str(path), data, imagej=True, bigtiff=data.nbytes > 2 ** 31,
        resolution=(1.0 / scale[2], 1.0 / scale[1]),
        metadata={'spacing': scale[0], 'unit': 'um', 'axes': 'ZYX'})
    return Path(path)


def label_centroids(labels: np.ndarray, scale: Sequence[float]) -> pd.DataFrame:
    """Centroid and volume of every label.

    Parameters
    ----------
    labels : np.ndarray
        Label volume ``(Z, Y, X)``; 0 is background.
    scale : sequence of float
        Voxel size ``(z, y, x)`` in um.

    Returns
    -------
    pd.DataFrame
        One row per label present: ``label``, centroid ``z, y, x`` (voxels) and
        ``z_um, y_um, x_um``, ``volume_voxels``, ``volume_um3``.
    """
    from skimage.measure import regionprops_table

    props = regionprops_table(labels, properties=('label', 'centroid', 'area'))
    table = pd.DataFrame({'label': props['label']})
    for i, axis in enumerate('zyx'):
        table[axis] = props[f'centroid-{i}']
    for axis, step in zip('zyx', scale):
        table[f'{axis}_um'] = table[axis] * step
    table['volume_voxels'] = props['area'].astype(np.int64)
    table['volume_um3'] = table['volume_voxels'] * float(np.prod(scale))
    return table


class ExportPanel:
    """Pick a labels layer and save it as TIFF in the notebook's results folder,
    optionally with a CSV of its centroids and volumes.

    Notebook E shows :attr:`w_layer` and :attr:`w_centroids` in its EXPORT
    step (``morphisto_io.ExportPanel``: :meth:`plan` names the files,
    :meth:`write` writes them); :meth:`display` shows a panel of its own.

    Parameters
    ----------
    viewer : napari.Viewer
    scale : sequence of float
        Voxel size ``(z, y, x)`` in um.
    stem : str
        File-name stem; the file is ``<stem>_<layer tag>_<timestamp>.tif``, the
        centroids ``..._centroids.csv`` next to it.
    """

    def __init__(self, viewer, scale: Sequence[float], stem: str) -> None:
        self.viewer, self.scale, self.stem = viewer, tuple(scale), stem
        self.w_layer = labels_layer_picker(viewer, 'Export:')
        self.w_centroids = mw.checkbox('Centroids (CSV)', True)
        self.w_centroids.tooltip = ('Also save label id, centroid (voxels and um) and '
                                    'volume of every label of the exported layer.')
        self.out = mw.output_area()
        button = mw.action_button('Export', style='success')
        button.on_click(mw.handler(self.out, button, busy='Saving...')(
            lambda _: self.export()))
        self.panel = widgets.VBox([
            widgets.HBox([self.w_layer, self.w_centroids, button]), self.out])
        self.labels: Optional[np.ndarray] = None
        self.path: Optional[Path] = None
        self.centroids_path: Optional[Path] = None
        self.root_path: Optional[Path] = None

    def plan(self, out_dir: Path, addition: str = '') -> Dict[str, Path]:
        """The files an export of the picked layer writes into *out_dir*
        (:func:`export_paths`, centroids when ticked)."""
        name = self.w_layer.value
        if not name:
            raise ValueError('No labels layer in the viewer -- run the segmentation '
                             'first')
        return export_paths(out_dir, self.stem, name, addition,
                            centroids=self.w_centroids.value)

    def export(self, out_dir: Optional[Path] = None,
               paths: Optional[Dict[str, Path]] = None) -> Path:
        """Save the picked layer; returns the file written.

        *paths* (:meth:`plan`): write exactly these -- ``labels``, and
        ``centroids`` when present; otherwise the files :meth:`plan` names in
        *out_dir* (default: the notebook's results folder).  The lineage
        goes beside the labels (``_lineage.json``).
        """
        name = self.w_layer.value
        if not name:
            raise ValueError('No labels layer in the viewer')
        labels = np.asarray(self.viewer.layers[name].data)
        if paths is None:
            if out_dir is None:
                import workspace
                out_dir = workspace.notebook_output_dir()
            paths = self.plan(out_dir)
        path = Path(paths['labels'])
        path.parent.mkdir(parents=True, exist_ok=True)
        save_labels_tiff(path, labels, self.scale)
        print(f"Labels     : '{name}' -- shape {labels.shape}, ids up to "
              f"{int(labels.max())}, {labels.size * 2 / 1024 ** 2:.0f} MB")
        self.centroids_path = None
        if paths.get('centroids'):
            table = label_centroids(labels, self.scale)
            self.centroids_path = Path(paths['centroids'])
            table.to_csv(self.centroids_path, index=False)
            print(f'Centroids  : {len(table)} labels')
        self.labels, self.path = labels, path
        self.root_path = self._record_lineage(name, labels, path)
        return path

    def write(self, paths: Dict[str, Path]) -> Dict[str, Path]:
        """Write exactly *paths* (:meth:`plan`); returns the further files
        written -- the automatic labels a repaired layer was copied from,
        saved once in the label ledger, with their lineage -- as
        ``{label: path}``."""
        self.export(paths=paths)
        if not self.root_path:
            return {}
        from label_lineage import lineage_path
        return {'ledger root': self.root_path,
                'ledger root lineage': lineage_path(self.root_path)}

    def export_settings(self) -> Dict[str, object]:
        """What the run record keeps of an export: layer, centroids, voxel size."""
        return {'layer': self.w_layer.value, 'centroids': bool(self.w_centroids.value),
                'voxel_um': list(self.scale)}

    def _record_lineage(self, name: str, labels: np.ndarray, path: Path) -> Optional[Path]:
        """Write the lineage of the exported file; a failure only logs a warning.

        A repaired layer points to the automatic labels it was copied from,
        saved once in the label ledger of the export's own workspace (the
        parent of E's results folder); any other layer is an automatic root.
        Returns that saved root when this export created it, else None.
        """
        try:
            import label_lineage

            top = int(labels.max()) if labels.size else 0
            if name != REPAIRED:
                label_lineage.write(path, 'E-auto', None, id_floor=top,
                                    sample=self.stem)
                return None
            source = self.viewer.layers[
                self.viewer.layers[name].metadata['repaired_from']]
            root_labels = np.asarray(source.data)
            folder = label_lineage.ledger_dir(label_lineage.sample_workspace(path))
            before = set(Path(folder).glob('*.tif')) if Path(folder).is_dir() else set()
            root = label_lineage.save_root(root_labels, sample=self.stem, folder=folder)
            floor = max(top, label_lineage.id_floor_of(root, root_labels))
            label_lineage.write(path, 'E-repair', root, id_floor=floor,
                                sample=self.stem)
            return None if Path(root) in before else Path(root)
        except Exception as error:
            logger.warning('lineage of %s not recorded: %s', path, error)
            return None

    def display(self) -> None:
        display(self.panel)
