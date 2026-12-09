"""Normalization utilities for Cellpose segmentation."""

import json
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import ipywidgets as widgets
from IPython.display import display, clear_output


TISSUE_THRESHOLD = 2
TISSUE_PERCENTILES = (1.0, 99.0)
# Sidecar of a model trained on per-source normalized slices: inference
# computes the tissue range of the volume at hand, exactly as training did
# for each crop's source volume.
PER_VOLUME_TISSUE = {'method': 'tissue', 'percentiles': list(TISSUE_PERCENTILES),
                     'tissue_threshold': TISSUE_THRESHOLD}


def tissue_cutoff(image: np.ndarray, threshold: float = TISSUE_THRESHOLD,
                  max_samples: int = 10_000_000) -> float:
    """Intensity above which a voxel counts as tissue.

    Integer data: *threshold* grey levels -- the empty background of raw
    8/16-bit data sits within a few counts of zero.  Float data has no fixed
    scale (a deconvolved volume may span 0-6 or 0-500), so the same rule is
    applied to an 8-bit rendering of it: ``threshold / 255`` of its bright end
    (99.9th percentile).  A float volume's normalized result then does not
    depend on its scale.
    """
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.integer) or image.dtype == bool:
        return float(threshold)
    flat = image.ravel()
    bright = float(np.percentile(flat[:: max(1, flat.size // max_samples)], 99.9))
    return threshold / 255.0 * bright if bright > 0 else 0.0


def tissue_range(image: np.ndarray, threshold: float = TISSUE_THRESHOLD,
                 percentiles: Tuple[float, float] = TISSUE_PERCENTILES,
                 max_samples: int = 20_000_000) -> Tuple[float, float]:
    """Percentile range of the tissue voxels (:func:`tissue_cutoff`) of a volume.

    The 'tissue' normalization: the empty background of a large specimen
    cannot drag the range down, so a millimetre-scale volume and a small crop
    of it map a nucleus to similar values.  Volumes larger than
    *max_samples* voxels are sampled on a regular grid.

    Returns
    -------
    (low, high)
        ``(0, 1)`` when no voxel exceeds the threshold.
    """
    image = np.asarray(image)
    step = max(1, int(np.ceil((image.size / max_samples) ** (1 / image.ndim))))
    if step > 1:
        image = image[tuple(slice(None, None, step) for _ in range(image.ndim))]
    fg = image[image > tissue_cutoff(image, threshold)]
    if fg.size == 0:
        return 0.0, 1.0
    low, high = np.percentile(fg, percentiles)
    return float(low), float(high)


# ----------------------------------------------------------------------------
# Dataset range: one tissue range per dataset, shared by all its crops
# ----------------------------------------------------------------------------

DATASET_RANGE_SUFFIX = '_dataset_range.json'


def _ims_tissue_sample(path: Path, channel: int, threshold: float,
                       n_blocks: int = 32, max_samples: int = 20_000_000) -> np.ndarray:
    """Tissue voxels (:func:`tissue_cutoff`) sampled from full-resolution
    data: *n_blocks* chunk-aligned Z blocks spread evenly through the stack
    (each block costs one chunk row of decompression).  Brightness changes with
    depth, so the sample must cover the stack well: on a 900-plane brain stack
    8 blocks put the 99th percentile 20 % below 32 blocks.  Computed once per
    dataset.  Float data is sampled whole and thresholded afterwards, since its
    threshold depends on its bright end."""
    import h5py

    with h5py.File(str(path), 'r') as f:
        d = f[f'DataSet/ResolutionLevel 0/TimePoint 0/Channel {channel}/Data']
        grp = d.parent
        nz = int(float(b''.join(np.asarray(grp.attrs['ImageSizeZ']).ravel()).decode()))
        ny = int(float(b''.join(np.asarray(grp.attrs['ImageSizeY']).ravel()).decode()))
        nx = int(float(b''.join(np.asarray(grp.attrs['ImageSizeX']).ravel()).decode()))
        cz = (d.chunks or (16,))[0]
        starts = sorted({min(nz - 1, int(round(z / cz)) * cz)
                         for z in np.linspace(0, max(nz - cz, 0), n_blocks)})
        per_block = max(1, max_samples // max(len(starts), 1))
        integer = np.issubdtype(d.dtype, np.integer)
        parts = []
        for z0 in starts:
            block = d[z0:min(nz, z0 + cz), :ny, :nx]
            vals = block[block > threshold] if integer else block.ravel()
            parts.append(vals[::max(1, vals.size // per_block)].astype(np.float32))
    sample = np.concatenate(parts) if parts else np.empty(0, np.float32)
    return sample if integer else sample[sample > tissue_cutoff(sample, threshold)]


def _volume_dtype(path: Path, channel: int) -> np.dtype:
    """Data type of a volume file, read from its header (no voxel data)."""
    import h5py
    import tifffile

    suffix = path.suffix.lower()
    if suffix == '.ims':
        with h5py.File(str(path), 'r') as f:
            return f[f'DataSet/ResolutionLevel 0/TimePoint 0/Channel {channel}/Data'].dtype
    if suffix in ('.tif', '.tiff'):
        with tifffile.TiffFile(str(path)) as tf:
            return tf.series[0].dtype
    from preprocessing import _discover_3d_dataset
    with h5py.File(str(path), 'r') as f:
        return f[_discover_3d_dataset(f)].dtype


def dataset_range(original, channel: int, threshold: float = TISSUE_THRESHOLD,
                  percentiles: Tuple[float, float] = TISSUE_PERCENTILES,
                  recompute: bool = False,
                  volume: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Tissue range of a whole dataset, computed once and stored with it.

    *original* is the uncropped file (chosen by the user when a crop is
    loaded), so every crop of one dataset is normalized the same way.  The
    range is the tissue range of :func:`tissue_range` -- the 1st-99th
    percentile of voxels above :func:`tissue_cutoff` -- at full resolution,
    sampled from evenly spread Z blocks for ``.ims`` files.  It is saved next
    to the original as ``<stem>_dataset_range.json`` (one entry per channel
    and recipe; float data carries a ``_float`` key, its threshold being
    relative) and read back on later calls.  A caller already holding the
    whole volume of a tif / h5 *original* passes it as *volume*, so the file
    is not read a second time.

    Returns
    -------
    dict
        ``{'lowhigh': [low, high], 'original': str, 'channel': int,
        'threshold', 'percentiles', 'computed'}``.
    """
    import json
    import time

    original = Path(original)
    if not original.is_file():
        raise FileNotFoundError(f'original file not found: {original}')
    store = original.with_name(original.stem + DATASET_RANGE_SUFFIX)
    integer = np.issubdtype(_volume_dtype(original, channel), np.integer)
    key = (f'ch{channel}_t{threshold:g}_p{percentiles[0]:g}-{percentiles[1]:g}'
           + ('' if integer else '_float'))
    saved = {}
    if store.is_file():
        try:
            saved = json.loads(store.read_text())
        except (OSError, ValueError):
            saved = {}
    if key in saved and not recompute:
        return saved[key]
    if original.suffix.lower() == '.ims':
        fg = _ims_tissue_sample(original, channel, threshold)
    else:                                  # tif / h5: load the volume once
        if volume is None:
            from preprocessing import load_volume
            volume = load_volume(str(original), channel=channel)[0]
        vol = np.asarray(volume)
        fg = vol[vol > tissue_cutoff(vol, threshold)]
    if fg.size == 0:
        low, high = 0.0, 1.0
    else:
        low, high = (float(v) for v in np.percentile(fg, percentiles))
    entry = {'lowhigh': [low, high], 'original': str(original), 'channel': int(channel),
             'threshold': float(threshold), 'percentiles': list(percentiles),
             'computed': time.strftime('%Y-%m-%d %H:%M')}
    saved[key] = entry
    try:
        store.write_text(json.dumps(saved, indent=2))
    except OSError:
        pass                                # read-only data folder: still usable now
    return entry


def load_norm_sidecar(model_path: Optional[str]) -> Optional[Dict[str, Any]]:
    """
    Load the normalization sidecar written next to a fine-tuned model.

    Training saves '<model_stem>_norm.json' recording the fixed normalization
    used (e.g. {'lowhigh': [low, high]}). Loading it at inference lets prediction
    reuse the identical range.

    Parameters
    ----------
    model_path : str or None
        Path to a custom model .pt file.

    Returns
    -------
    dict or None
        The normalize dict (e.g. {'lowhigh': [low, high]}), the per-volume
        method (:data:`PER_VOLUME_TISSUE`) for a model trained on per-source
        normalized slices, or None if there is no model path or no valid
        sidecar.
    """
    if not model_path:
        return None
    sidecar = Path(model_path).with_name(Path(model_path).stem + '_norm.json')
    if not sidecar.exists():
        return None
    try:
        with open(sidecar) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    if data.get('method') == 'tissue':
        return {**PER_VOLUME_TISSUE, **data}
    lowhigh = data.get('lowhigh')
    if isinstance(lowhigh, (list, tuple)) and len(lowhigh) == 2:
        return {'lowhigh': [float(lowhigh[0]), float(lowhigh[1])]}
    return None


def compute_normalization_ranges(
    image: np.ndarray,
    tissue_threshold: int = 2,
    training_lowhigh: Optional[Tuple[float, float]] = None
) -> Dict[str, Dict[str, Any]]:
    """
    Compute all available normalization ranges for an image.

    Parameters
    ----------
    image : np.ndarray
        Input image (any dimension)
    tissue_threshold : int
        Threshold for tissue mask (pixels > threshold are foreground)
    training_lowhigh : tuple, optional
        (low, high) values from training if available

    Returns
    -------
    dict
        Dictionary with normalization options and their values
    """
    # Tissue-masked percentiles
    tissue_mask = image > tissue_cutoff(image, tissue_threshold)
    foreground_pixels = image[tissue_mask]

    if len(foreground_pixels) > 0:
        tissue_low = float(np.percentile(foreground_pixels, 1))
        tissue_high = float(np.percentile(foreground_pixels, 99))
        tissue_fraction = tissue_mask.mean()
    else:
        tissue_low, tissue_high = 0.0, 1.0
        tissue_fraction = 0.0

    # Whole-image percentiles (Cellpose default)
    cellpose_low = float(np.percentile(image, 1))
    cellpose_high = float(np.percentile(image, 99))

    ranges = {
        'cellpose': {
            'low': cellpose_low,
            'high': cellpose_high,
            'param': True,  # Let Cellpose handle it
            'description': 'Cellpose internal (1st/99th percentile)'
        },
        'tissue': {
            'low': tissue_low,
            'high': tissue_high,
            'param': {'lowhigh': [tissue_low, tissue_high]},
            'description': 'Tissue-masked (excludes background)',
            'foreground_fraction': tissue_fraction,
            'mask': tissue_mask
        },
        'fixed': {
            'low': 0.0,
            'high': 255.0,
            'param': {'lowhigh': [0.0, 255.0]},
            'description': 'Fixed range (manual)'
        }
    }

    if training_lowhigh is not None:
        ranges['training'] = {
            'low': training_lowhigh[0],
            'high': training_lowhigh[1],
            'param': {'lowhigh': list(training_lowhigh)},
            'description': 'From training crops'
        }

    return ranges


def apply_normalization(image: np.ndarray, low: float, high: float) -> np.ndarray:
    """
    Apply normalization to image.

    Parameters
    ----------
    image : np.ndarray
        Input image
    low : float
        Lower bound (maps to 0)
    high : float
        Upper bound (maps to 1)

    Returns
    -------
    np.ndarray
        Normalized image (float32)
    """
    img_float = image.astype(np.float32)
    normalized = (img_float - low) / (high - low + 1e-8)
    return normalized


class NormalizationSelector:
    """Interactive widget for selecting normalization mode."""

    def __init__(
        self,
        image: np.ndarray,
        training_lowhigh: Optional[Tuple[float, float]] = None,
        tissue_threshold: int = 2,
        napari_scale: Optional[tuple] = None,
        viewer_funcs: Optional[Dict] = None,
        model_path: Optional[str] = None,
        original_path: Optional[str] = None,
        channel: Optional[int] = None,
    ):
        """
        Initialize normalization selector.

        Parameters
        ----------
        image : np.ndarray
            Input image to normalize
        training_lowhigh : tuple, optional
            (low, high) from training
        tissue_threshold : int
            Threshold for tissue mask
        napari_scale : tuple, optional
            Scale for napari layers
        viewer_funcs : dict, optional
            Dict with 'get_viewer' and 'add_image_layer' functions
        model_path : str, optional
            Path to a custom model. If a '<model>_norm.json' sidecar exists, its
            saved range is offered as a 'Model' mode and selected by default, so
            inference reuses the exact normalization the model was trained with.
        original_path, channel : optional
            The uncropped original of the loaded data (the loaded file itself
            when it is not a crop) and its nuclei channel -- the original's
            own, which a single-channel crop need not share.  With them, the dataset
            range (:func:`dataset_range`, stored with the original) is offered
            as 'Dataset' and preselected, so every crop of a dataset is
            normalized identically.
        """
        self.image = image
        self.napari_scale = napari_scale
        self.viewer_funcs = viewer_funcs or {}

        # Compute all ranges
        self.ranges = compute_normalization_ranges(
            image, tissue_threshold, training_lowhigh
        )

        # If the selected model carries a normalization sidecar, offer it and
        # default to it (option: the user can still switch to any other mode).
        default_mode = 'tissue'
        model_norm = load_norm_sidecar(model_path)
        if model_norm is not None and model_norm.get('method') == 'tissue':
            # trained per source: this volume's own tissue range, same recipe
            low, high = tissue_range(image, model_norm['tissue_threshold'],
                                     tuple(model_norm['percentiles']))
            self.ranges['model'] = {
                'low': low,
                'high': high,
                'param': {'lowhigh': [low, high]},
                'description': f"Loaded volume range [{low:.1f}, {high:.1f}]",
                'detail': 'the per-volume recipe the model was trained with; changes with '
                          'the crop',
            }
            default_mode = 'model'
        elif model_norm is not None:
            low, high = model_norm['lowhigh']
            self.ranges['model'] = {
                'low': float(low),
                'high': float(high),
                'param': {'lowhigh': [float(low), float(high)]},
                'description': f"Model sidecar (fixed [{low:.0f}, {high:.0f}])",
            }
            default_mode = 'model'

        if original_path and channel is not None:
            info = dataset_range(original_path, int(channel), tissue_threshold)
            low, high = info['lowhigh']
            self.ranges['dataset'] = {
                'low': low,
                'high': high,
                'param': {'lowhigh': [low, high]},
                'description': f"Original dataset range [{low:.1f}, {high:.1f}]",
                'detail': (f"tissue p1-p99 of {Path(info['original']).name}"
                           + (f", channel {info['channel']}"
                              if Path(info['original']).suffix.lower() == '.ims' else '')
                           + ' -- the same for every crop of this dataset'),
            }
            default_mode = 'dataset'

        self.default_mode = default_mode

        # Current selection
        self.selected = {
            'mode': default_mode,
            'param': self.ranges[default_mode]['param']
        }

        # Build widgets
        self._build_widgets()

    def _build_widgets(self):
        """Create ipywidgets interface."""
        # Radio buttons for mode selection
        options = []
        if 'dataset' in self.ranges:
            options.append((self.ranges['dataset']['description'], 'dataset'))
        if 'model' in self.ranges:
            options.append((self.ranges['model']['description'], 'model'))
        options.extend([
            (self.ranges['cellpose']['description'], 'cellpose'),
            (self.ranges['tissue']['description'], 'tissue'),
        ])
        if 'training' in self.ranges:
            options.append((self.ranges['training']['description'], 'training'))
        options.append((self.ranges['fixed']['description'], 'fixed'))

        self.mode_widget = widgets.RadioButtons(
            options=options,
            value=self.default_mode,
            description='Mode:',
            style={'description_width': '50px'},
            layout=widgets.Layout(width='620px')
        )
        self.mode_detail = widgets.HTML(layout=widgets.Layout(margin='0 0 4px 54px'))

        # Fixed range inputs
        self.fixed_low = widgets.FloatText(
            value=0, description='Low:',
            layout=widgets.Layout(width='150px')
        )
        self.fixed_high = widgets.FloatText(
            value=255, description='High:',
            layout=widgets.Layout(width='150px')
        )
        self.fixed_box = widgets.HBox([self.fixed_low, self.fixed_high])

        # Output area
        self.output = widgets.Output()

        # Connect callbacks
        self.mode_widget.observe(self._on_mode_change, names='value')
        self.fixed_low.observe(self._on_fixed_change, names='value')
        self.fixed_high.observe(self._on_fixed_change, names='value')

    def _on_mode_change(self, change):
        """Handle mode selection change."""
        self._show_detail()
        self._update_preview()

    def _show_detail(self):
        detail = self.ranges.get(self.mode_widget.value, {}).get('detail', '')
        self.mode_detail.value = (f'<span style="color:#666; font-size:12px">{detail}</span>'
                                  if detail else '')

    def _on_fixed_change(self, change):
        """Handle fixed range change."""
        if self.mode_widget.value == 'fixed':
            self._update_preview()

    def _update_preview(self):
        """Update preview based on current selection."""
        mode = self.mode_widget.value

        with self.output:
            clear_output(wait=True)

            if mode == 'fixed':
                low, high = self.fixed_low.value, self.fixed_high.value
                if high <= low:
                    print('ERROR: High must be greater than Low')
                    return
                self.ranges['fixed']['low'] = low
                self.ranges['fixed']['high'] = high
                self.ranges['fixed']['param'] = {'lowhigh': [low, high]}

            r = self.ranges[mode]
            low, high = r['low'], r['high']

            # Update selection
            self.selected = {
                'mode': mode,
                'param': r['param']
            }

            # Print info
            print(f'{r["description"]}')
            print(f'  Range: [{low:.1f}, {high:.1f}]')

            if mode == 'tissue' and 'foreground_fraction' in r:
                print(f'  Foreground: {100*r["foreground_fraction"]:.1f}% of volume')

            # Compute normalized image
            normalized = apply_normalization(self.image, low, high)

            print(f'\nNormalized output:')
            print(f'  Range: [{normalized.min():.3f}, {normalized.max():.3f}]')
            print(f'  Mean: {normalized.mean():.3f}')
            print(f'  Pixels > 1: {(normalized > 1).sum():,}')

            # Update napari if available
            self._update_napari(normalized, mode)

    def _update_napari(self, normalized: np.ndarray, mode: str):
        """Update napari layers with explicit contrast limits."""
        if 'get_viewer' not in self.viewer_funcs:
            return

        try:
            viewer = self.viewer_funcs['get_viewer']()
            add_image = self.viewer_funcs.get('add_image_layer')

            # Set proper contrast limits on Original layer
            if 'Original' in viewer.layers:
                orig = viewer.layers['Original']
                lo = float(self.image.min())
                hi = float(self.image.max())
                if hi > lo:
                    orig.contrast_limits = [lo, hi]

            # Update or add normalized layer (clip to [0,1])
            clipped = np.clip(normalized, 0, 1)
            if 'Normalized Preview' in viewer.layers:
                layer = viewer.layers['Normalized Preview']
                layer.data = clipped
                layer.contrast_limits = [0, 1]
            elif add_image:
                add_image(
                    clipped, name='Normalized Preview',
                    colormap='magenta', scale=self.napari_scale, visible=True,
                    contrast_limits=[0, 1]
                )

            # Update tissue mask visibility
            if 'Tissue Mask' in viewer.layers:
                viewer.layers['Tissue Mask'].visible = (mode == 'tissue')
            elif mode == 'tissue' and 'mask' in self.ranges['tissue']:
                mask = self.ranges['tissue']['mask'].astype(np.uint8) * 255
                viewer.add_image(
                    mask, name='Tissue Mask',
                    colormap='green', scale=self.napari_scale,
                    blending='additive', opacity=0.5, visible=True
                )

            print('\nNapari updated')
        except Exception as e:
            print(f'\nNapari error: {e}')

    def display(self):
        """Display the widget interface."""
        # Print available ranges
        print('Available normalization ranges:')
        for key, r in self.ranges.items():
            if key != 'fixed':
                print(f'  {key}: [{r["low"]:.1f}, {r["high"]:.1f}]')
        print()

        display(widgets.VBox([self.mode_widget, self.mode_detail, self.fixed_box,
                              self.output]))
        self._show_detail()

        # Initial preview
        self._update_preview()

    def get_normalize_param(self):
        """Get the normalize parameter for Cellpose."""
        return self.selected['param']

    def get_selection(self) -> Dict[str, Any]:
        """Get full selection info."""
        return self.selected.copy()
