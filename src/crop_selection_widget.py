"""
src/crop_selection_widget.py
Repair-crop list for Cellpose training: every crop grouped by the dataset it
came from, a checkbox to keep bad data out of training (persisted next to the
crops), a per-crop preview of the Z planes slice preparation would use (with
elastic augmentation on, the training crops' planes in between too), and any
crop -- raw intensities and masks -- in napari.

Used by the slice-preparation cell of ``notebooks/morphisto/E_nuclear_segmentation.ipynb``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional

import ipywidgets as widgets
import numpy as np
import tifffile
from IPython.display import display

import crop_split
import crop_training as ct

# Rows keep their natural height: widget boxes carry overflow:auto, which drops
# a flex item's minimum height to 0, so a height-capped group would squash its
# rows to fit instead of scrolling them.
_ROW = widgets.Layout(width='auto', flex='0 0 auto')


class CropSelector:
    """Crop list with include/exclude checkboxes and a slice preview.

    Parameters
    ----------
    crops_dir : Path
        Folder of ``*_img.tif`` / ``*_masks.tif`` repair crops.
    z_spacing, min_masks : ipywidgets.IntSlider
        The slice-preparation sliders; counts and the preview follow them.
    on_change : callable, optional
        Called after a crop is included or excluded, or a slider moves.
    z_scale : float
        Z voxel size relative to XY, for napari (default 2.6).

    The elastic-augmentation checkbox lives in a later notebook cell; pass it
    to :meth:`follow_augmentation` to count and preview the elastic planes.
    """

    def __init__(self, crops_dir: Path, z_spacing: widgets.IntSlider,
                 min_masks: widgets.IntSlider,
                 on_change: Optional[Callable[[], None]] = None,
                 z_scale: float = 2.6) -> None:
        self.crops_dir = Path(crops_dir)
        self.z_scale = z_scale
        self._viewer = None
        self.z_spacing = z_spacing
        self.min_masks = min_masks
        self.augment: Optional[widgets.Checkbox] = None
        self.on_change = on_change
        self._split: Dict[str, str] = {}
        self.rows: List[Dict] = ct.survey_repair_crops(self.crops_dir)
        self.excluded: Dict[str, str] = ct.load_excluded_crops(self.crops_dir)
        self.ranges = ct.crop_norm_ranges(self.rows, self.crops_dir)
        self.preview_norm = widgets.Dropdown(
            options=[('per-source range', 'per_source'),
                     ('per-slice [1, 99]', 'per_slice')],
            description='Normalize:', style={'description_width': '75px'},
            layout=widgets.Layout(width='260px'))
        self.preview_norm.observe(lambda _: self.show(self.preview_choice.value),
                                  names='value')
        self._boxes: Dict[str, widgets.Checkbox] = {}
        self._counts: Dict[str, widgets.HTML] = {}
        self.preview_choice = widgets.Dropdown(
            options=[(self._label(r), r['name']) for r in self.rows],
            description='Crop:', style={'description_width': '60px'},
            layout=widgets.Layout(width='560px'))
        self.preview_choice.observe(lambda ch: self.show(ch['new']), names='value')
        # The preview is a PNG in an Image widget, not a figure in an Output:
        # plots sent to an Output from a button callback do not reach every
        # notebook frontend (PyCharm drops them), a widget value update does.
        self.preview_note = widgets.HTML()
        self.preview_img = widgets.Image(format='png',
                                         layout=widgets.Layout(max_width='100%'))
        self.preview_napari = widgets.Button(
            description='napari', icon='external-link', layout=widgets.Layout(width='100px'),
            tooltip='Open this crop -- raw intensities and masks -- in napari')
        self.preview_napari.on_click(lambda _: self.open_in_napari(self.preview_choice.value))
        self.summary = widgets.HTML()
        self.panel = widgets.VBox([
            widgets.HTML('<b>Crops</b> <span style="color:#666; font-size:11px">'
                         'untick bad data to keep it out of training; the choice '
                         'is saved with the crops; <b>napari</b> opens a crop (raw '
                         'intensities and masks)</span>'),
            self._build_groups(),
            self.summary,
            widgets.HTML('<b>Slice preview</b> <span style="color:#666; font-size:11px">'
                         'what Cellpose will see (match the training Normalization), '
                         'mask outlines in yellow; green = used, blue = used elastically '
                         'deformed (augmentation on, training crops), red = too few '
                         'masks, grey = skipped by the Z spacing</span>'),
            widgets.HBox([self.preview_choice, self.preview_norm, self.preview_napari]),
            self.preview_note,
            self.preview_img,
        ])
        for w in (z_spacing, min_masks):
            w.observe(lambda _: self.refresh(), names='value')
        self.refresh()

    # ------------------------------------------------------------- layout
    @staticmethod
    def _flag(row: Dict) -> str:
        if row['mask_on_signal'] < 0.5:
            return f"masks on dark voxels ({row['mask_on_signal']:.0%} above background)"
        return ''

    def _label(self, row: Dict) -> str:
        flag = self._flag(row)
        return f"{row['name']}  [{row['source']}]" + (f'  CHECK: {flag}' if flag else '')

    def _build_groups(self) -> widgets.Accordion:
        groups: Dict[str, List[Dict]] = {}
        for r in self.rows:
            groups.setdefault(r['source'], []).append(r)
        children, titles = [], []
        for source, rows in sorted(groups.items()):
            lines = []
            for r in rows:
                box = widgets.Checkbox(value=r['name'] not in self.excluded,
                                       description=r['name'], indent=False,
                                       layout=widgets.Layout(width='420px'))
                box.observe(lambda ch, name=r['name']: self._toggle(name, ch['new']),
                            names='value')
                view = widgets.Button(description='view', layout=widgets.Layout(width='60px'))
                view.on_click(lambda _, name=r['name']: self.show(name))
                nap = widgets.Button(description='napari', layout=widgets.Layout(width='70px'),
                                     tooltip='Raw intensities and masks in napari')
                nap.on_click(lambda _, name=r['name']: self.open_in_napari(name))
                count = widgets.HTML(layout=widgets.Layout(width='120px'))
                flag = self._flag(r)
                note = widgets.HTML(f'<span style="color:#d62728; font-size:11px">'
                                    f'CHECK: {flag}</span>' if flag else '')
                self._boxes[r['name']] = box
                self._counts[r['name']] = count
                lines.append(widgets.HBox([box, count, view, nap, note], layout=_ROW))
            nuclei = float(np.median([r['nuclei'] for r in rows]))
            lo, hi = self.ranges[rows[0]['name']]['lowhigh']
            how = self.ranges[rows[0]['name']]['how']
            # a long group scrolls in place, keeping the preview below in reach
            children.append(widgets.VBox(lines, layout=widgets.Layout(
                max_height='280px', overflow='auto')))
            titles.append(f'{source}: {len(rows)} crops, nuclei median {nuclei:.2f}, '
                          f'range [{lo:.3g}, {hi:.3g}] ({how})')
        acc = widgets.Accordion(children=children)
        for i, t in enumerate(titles):
            acc.set_title(i, t)
        acc.selected_index = None
        return acc

    # ------------------------------------------------------------- state
    def _plan(self, row: Dict) -> List[str]:
        # test crops are never augmented
        augment = (self.augment is not None and self.augment.value
                   and self._split.get(row['name']) != 'test')
        return ct.plan_crop_slices(row['valid_per_z'], self.z_spacing.value,
                                   self.min_masks.value, augment=augment)

    def follow_augmentation(self, toggle: widgets.Checkbox) -> None:
        """Count and preview the elastic planes while *toggle* is on."""
        self.augment = toggle
        toggle.observe(lambda _: self.refresh(), names='value')
        self.refresh()

    def _toggle(self, name: str, use: bool) -> None:
        if self._syncing:
            return
        if use:
            self.excluded.pop(name, None)
        else:
            row = next(r for r in self.rows if r['name'] == name)
            self.excluded[name] = self._flag(row) or 'excluded by hand'
        ct.save_excluded_crops(self.crops_dir, self.excluded)
        self.refresh()

    _syncing = False

    @property
    def value(self) -> Dict[str, str]:
        """Excluded crops ``{name: reason}`` -- widget-style, so the notebook's
        'Set as default' button stores the selection with the sliders."""
        return dict(sorted(self.excluded.items()))

    @value.setter
    def value(self, excluded: Dict[str, str]) -> None:
        """Apply a stored selection (e.g. saved defaults): tick every crop
        not in *excluded*, untick the rest, and persist it for training."""
        self.excluded = dict(excluded or {})
        self._syncing = True
        try:
            for name, box in self._boxes.items():
                box.value = name not in self.excluded
        finally:
            self._syncing = False
        ct.save_excluded_crops(self.crops_dir, self.excluded)
        self.refresh()

    @property
    def included(self) -> List[Dict]:
        return [r for r in self.rows if r['name'] not in self.excluded]

    def refresh(self) -> None:
        """Per-crop slice counts and the totals for the current sliders."""
        self._split = crop_split.load_crop_split(self.crops_dir)
        total = total_elastic = 0
        for r in self.rows:
            plan = self._plan(r)
            n, n_elastic = plan.count('use'), plan.count('elastic')
            used = r['name'] not in self.excluded
            if used:
                total += n
                total_elastic += n_elastic
            color = '#2ca02c' if (n and used) else '#999999'
            count = f'{n} + {n_elastic} slices' if n_elastic else f'{n} slices'
            self._counts[r['name']].value = f'<span style="color:{color}">{count}</span>'
        n_inc = len(self.included)
        self.summary.value = (f'Using <b>{n_inc}</b> of {len(self.rows)} crops, '
                              f'<b>{total}</b> slices'
                              + (f' + <b>{total_elastic}</b> elastic' if total_elastic else '')
                              + (f' ({len(self.excluded)} excluded)' if self.excluded else ''))
        if self.on_change is not None:
            self.on_change()

    # ------------------------------------------------------------- preview
    _showing = False

    def show(self, name: str) -> None:
        """Preview one crop's Z planes as slice preparation would use them."""
        import io

        import matplotlib.pyplot as plt

        if self._showing:
            return
        self._showing = True
        try:
            self.preview_choice.value = name          # no re-entry: guarded
            row = next(r for r in self.rows if r['name'] == name)
            self.preview_note.value = f'<i>rendering {name} ...</i>'
            img = tifffile.imread(self.crops_dir / f'{name}_img.tif')
            masks = tifffile.imread(self.crops_dir / f'{name}_masks.tif')
            status = 'EXCLUDED' if name in self.excluded else 'included'
            per_source = self.preview_norm.value == 'per_source'
            lowhigh = self.ranges[name]['lowhigh'] if per_source else None
            fig = ct.show_crop_slices(img, masks, self._plan(row), lowhigh=lowhigh,
                                      title=f'{name} [{row["source"]}] -- {status}')
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=90)
            plt.close(fig)
            self.preview_img.value = buf.getvalue()
            flag = self._flag(row)
            self.preview_note.value = (
                f'<b>{name}</b> ({status})'
                + (f' <span style="color:#d62728">CHECK: {flag}</span>' if flag else ''))
        except Exception as exc:                  # callbacks swallow errors: show them
            self.preview_note.value = (f'<span style="color:#d62728">preview failed: '
                                       f'{type(exc).__name__}: {exc}</span>')
        finally:
            self._showing = False

    # ------------------------------------------------------------- napari
    def _napari_viewer(self):
        """The crop viewer: a napari window of its own, reused while open."""
        import napari

        try:
            alive = self._viewer is not None and self._viewer.window._qt_window.isVisible()
        except (AttributeError, RuntimeError):            # closed: Qt object gone
            alive = False
        if not alive:
            try:                                           # Qt event loop in a kernel
                from IPython import get_ipython
                if get_ipython() is not None:
                    get_ipython().run_line_magic('gui', 'qt')
            except Exception:                              # noqa: BLE001 - outside IPython
                pass
            self._viewer = napari.Viewer(title='Training crop')
        return self._viewer

    def open_in_napari(self, name: str) -> None:
        """One crop -- raw intensities and masks -- in napari, in a window of its
        own (the segmentation viewer is not touched).  The raw image is shown
        with the crop's training range (Normalize: per source), so a nucleus
        looks as Cellpose sees it; the view starts on a plane training uses."""
        try:
            row = next(r for r in self.rows if r['name'] == name)
            img = tifffile.imread(self.crops_dir / f'{name}_img.tif')
            masks = tifffile.imread(self.crops_dir / f'{name}_masks.tif')
            if self.preview_norm.value == 'per_source':
                lo, hi = self.ranges[name]['lowhigh']
            else:
                lo, hi = (float(v) for v in np.percentile(img, [1, 99]))
            hi = hi if hi > lo else lo + 1.0
            plan = self._plan(row)
            used = [z for z, s in enumerate(plan) if s == 'use']
            elastic = [z for z, s in enumerate(plan) if s == 'elastic']
            status = 'EXCLUDED' if name in self.excluded else 'included'
            viewer = self._napari_viewer()
            viewer.layers.clear()
            scale = (self.z_scale, 1.0, 1.0)
            viewer.add_image(img, name='raw', colormap='gray', contrast_limits=(lo, hi),
                             scale=scale)
            viewer.add_labels(masks, name='masks', opacity=0.5, scale=scale)
            viewer.title = f'Training crop {name} [{row["source"]}] -- {status}'
            viewer.text_overlay.visible = True
            viewer.text_overlay.text = (
                f'{name} ({status})\ntraining planes: '
                + (', '.join(str(z) for z in used) or 'none') + ' at the current Z spacing'
                + ('\nelastic planes: ' + ', '.join(str(z) for z in elastic)
                   if elastic else ''))
            viewer.dims.set_current_step(0, used[len(used) // 2] if used else img.shape[0] // 2)
            viewer.reset_view()
            self.preview_note.value = (f'<b>{name}</b> ({status}) opened in napari; training '
                                       f'planes {used or "none"}')
        except Exception as exc:                  # callbacks swallow errors: show them
            self.preview_note.value = (f'<span style="color:#d62728">napari failed: '
                                       f'{type(exc).__name__}: {exc}</span>')

    def display(self) -> None:
        display(self.panel)
