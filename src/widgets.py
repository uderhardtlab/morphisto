"""
Interactive widget controls for notebook-based configuration.

Provides ipywidgets dropdown menus and parameter controls for:
- File format selection
- Segmentation method selection
- Conditional parameter display
"""

from typing import Dict, Any, Callable, Optional
import ipywidgets as widgets
from IPython.display import display
from dataclasses import dataclass, field
from pathlib import Path
import os
import json

# Nuclei images notebook E reads
IMAGE_TYPES = [('Image files', '*.ims *.tif *.tiff *.h5 *.hdf5'), ('Imaris files', '*.ims'),
               ('TIFF files', '*.tif *.tiff'), ('HDF5 files', '*.h5 *.hdf5'),
               ('All files', '*.*')]


# The fine-tuned nuclei models (notebook E, 6. CELLPOSE TRAINING)
MODELS_DIR = Path(__file__).resolve().parents[1] / 'results' / 'repair_model' / 'models'


def newest_model(folder=MODELS_DIR) -> Optional[Path]:
    """The newest Cellpose model in *folder*: the files Cellpose saves (no
    extension) or .pt/.pth -- not the notes, normalization and epoch
    checkpoints beside them. None when there is none."""
    folder = Path(folder)
    if not folder.is_dir():
        return None
    models = [f for f in folder.iterdir()
              if f.is_file() and f.suffix.lower() in ('', '.pt', '.pth')
              and '_epoch_' not in f.name]
    return max(models, key=lambda f: f.stat().st_mtime, default=None)


class SegmentationWidgets:
    """
    Interactive widget controller for segmentation pipeline configuration.

    Provides dropdown menus for method selection and dynamically shows/hides
    relevant parameters based on selected methods.
    """

    def __init__(self, config):
        """
        Initialize widget controls bound to configuration object.

        Parameters
        ----------
        config : DualChannelPipelineConfig
            Configuration object to bind widgets to
        """
        self.config = config
        self.widgets: Dict[str, widgets.Widget] = {}
        self._callbacks: Dict[str, Callable] = {}
        self._channel_names: Dict[str, list] = {}   # .ims path -> channel names

        self._create_widgets()
        self._bind_callbacks()
        self.load_defaults()  # Load saved defaults if available

    def _create_widgets(self):
        """Create all interactive widget controls."""

        import morphisto_widgets as mw

        # The nuclei image of notebook E's LOAD DATA (Browse): sets the Imaris
        # or TIFF path below by its extension, the voxel size from an .ims
        self.widgets['image_path'], self.widgets['image_row'] = mw.file_row(
            'Image:', '', 'the nuclei image: .ims, .tif or .h5', IMAGE_TYPES)
        self.widgets['image_info'] = widgets.HTML(layout=widgets.Layout(margin='0 0 0 10px'))

        # File path widgets with browse buttons
        self.widgets['imaris_path'] = widgets.Text(
            value='',
            placeholder="Enter path to Imaris (.ims) file...",
            description='Imaris File:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='500px')
        )

        self.widgets['imaris_browse'] = widgets.Button(
            description='Browse...',
            layout=widgets.Layout(width='100px'),
            button_style='primary'
        )

        self.widgets['nuclei_tiff_path'] = widgets.Text(
            value='',
            placeholder="Enter path to nuclei TIFF file...",
            description='Nuclei TIFF:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='500px')
        )

        self.widgets['nuclei_tiff_browse'] = widgets.Button(
            description='Browse...',
            layout=widgets.Layout(width='100px'),
            button_style='primary'
        )

        self.widgets['cell_tiff_path'] = widgets.Text(
            value="",
            placeholder="Enter path to cell TIFF file...",
            description='Cell TIFF:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='500px')
        )

        self.widgets['cell_tiff_browse'] = widgets.Button(
            description='Browse...',
            layout=widgets.Layout(width='100px'),
            button_style='primary'
        )

        # Channel selectors for Imaris
        self.widgets['nuclei_channel'] = widgets.IntText(
            value=0,
            description='Nuclei Channel:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='250px')
        )

        self.widgets['cell_channel'] = widgets.IntText(
            value=4,
            description='Cell Channel:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='250px')
        )

        # Original (uncropped) file of a crop: the dataset normalization range
        # comes from it.  Its nuclei channel is its own -- a crop exported as
        # a single channel keeps the nuclei in channel 0 of a multi-channel
        # original.
        self.widgets['original_path'], self.widgets['original_row'] = mw.file_row(
            'Original:', '', 'optional -- only when the selected file is a crop',
            IMAGE_TYPES)
        self.widgets['original_channel'] = widgets.BoundedIntText(
            value=0, min=0, max=99, description='Nuclei channel:', disabled=True,
            tooltip='Channel holding the nuclei in the original (.ims only)',
            style={'description_width': '100px'}, layout=widgets.Layout(width='170px'))
        # name of the chosen channel beside each channel input
        self.widgets['nuclei_channel_hint'] = widgets.HTML(
            layout=widgets.Layout(margin='0 0 0 10px'))
        self.widgets['original_channel_hint'] = widgets.HTML(
            layout=widgets.Layout(margin='0 0 0 10px'))

        # Voxel resolution input (Z, Y, X in microns)
        self.widgets['voxel_z'] = widgets.FloatText(
            value=1.2,
            description='Voxel Z (umm):',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='250px')
        )

        self.widgets['voxel_y'] = widgets.FloatText(
            value=0.462,
            description='Voxel Y (umm):',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='250px')
        )

        self.widgets['voxel_x'] = widgets.FloatText(
            value=0.462,
            description='Voxel X (umm):',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='250px')
        )

        # Container for file input widgets (shown/hidden based on format)
        self.widgets['file_input_container'] = widgets.VBox([])

        # Batch processing widgets for Part 1
        self.widgets['batch_file_list'] = widgets.Textarea(
            value='',
            placeholder='Selected files will appear here...',
            description='Files:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='600px', height='150px'),
            disabled=True
        )

        self.widgets['batch_add_files'] = widgets.Button(
            description='Add Files...',
            layout=widgets.Layout(width='120px'),
            button_style='primary'
        )

        self.widgets['batch_clear_files'] = widgets.Button(
            description='Clear',
            layout=widgets.Layout(width='80px'),
            button_style='warning'
        )

        # Store batch file paths
        self._batch_files = []

        # Nuclei segmentation method
        self.widgets['nuclei_method'] = widgets.Dropdown(
            options=[
                ('Cellpose (Deep Learning)', 'cpsam'),
                ('Watershed (Classical)', 'watershed')
            ],
            value=self.config.nuclei_segmentation.method,
            description='Nuclei Method:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        # Nuclei model source (pretrained Cellpose-SAM variant vs custom)
        self.widgets['nuclei_model_source'] = widgets.RadioButtons(
            options=[
                ('Cellpose-SAM (cpsam)', 'cpsam'),
                ('Cellpose-SAM v2 (cpsam_v2, current default)', 'cpsam_v2'),
                ('Cellpose-DINO (cpdino)', 'cpdino'),
                ('Cellpose-DINO ViT-B (cpdino-vitb)', 'cpdino-vitb'),
                ('Custom Model', 'custom')
            ],
            value=self.config.nuclei_segmentation.model_source,
            description='Model:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        # Custom model path (hidden by default): the newest fine-tuned model
        newest = newest_model()
        default_model_path = str(newest) if newest else ''
        self.widgets['nuclei_custom_model_path'] = widgets.Text(
            value=self.config.nuclei_segmentation.custom_model_path or default_model_path,
            placeholder='Path to custom .pt model file...',
            description='Model Path:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='500px', display='none')
        )

        self.widgets['nuclei_custom_model_browse'] = widgets.Button(
            description='Browse...',
            layout=widgets.Layout(width='100px', display='none'),
            button_style='primary'
        )

        # Cellpose parameter widgets
        self.widgets['nuclei_flow_threshold'] = widgets.FloatSlider(
            value=self.config.nuclei_segmentation.flow_threshold,
            min=0.0,
            max=1.0,
            step=0.05,
            description='Flow Thresh:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px'),
            continuous_update=False
        )

        self.widgets['nuclei_cellprob_threshold'] = widgets.FloatSlider(
            value=self.config.nuclei_segmentation.cellprob_threshold,
            min=-6.0,
            max=6.0,
            step=0.5,
            description='CellProb:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px'),
            continuous_update=False
        )

        self.widgets['nuclei_batch_size'] = widgets.Dropdown(
            options=[8, 16, 32, 64, 128, 256],
            value=self.config.nuclei_segmentation.batch_size,
            description='Batch Size:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='250px')
        )

        self.widgets['nuclei_min_size'] = widgets.IntSlider(
            value=self.config.nuclei_segmentation.min_size,
            min=1,
            max=200,
            step=1,
            description='Min Size:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px'),
            continuous_update=False
        )

        self.widgets['nuclei_niter'] = widgets.IntSlider(
            value=self.config.nuclei_segmentation.niter,
            min=100,
            max=10000,
            step=100,
            description='Max Iter:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px'),
            continuous_update=False
        )

        self.widgets['flow3d_smooth'] = widgets.IntSlider(
            value=0,  # 0 = no smoothing (recommended)
            min=0,
            max=5,
            step=1,
            description='Flow3D Smooth:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px'),
            continuous_update=False
        )

        # Internal Cellpose tiling (bsize) - hidden, Cellpose handles automatically
        self.widgets['bsize'] = widgets.IntSlider(
            value=224,
            min=224,
            max=512,
            step=32,
            description='Internal tile:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px', display='none'),
            continuous_update=False
        )

        # Custom tiled inference (for fine-tuned models trained on small crops)
        self.widgets['use_tiled_inference'] = widgets.Checkbox(
            value=False,
            description='Tiled inference (per-tile normalization)',
            style={'description_width': 'initial'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['tile_size'] = widgets.IntSlider(
            value=1024,
            min=224,
            max=2048,
            step=32,
            description='Crop size:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px', display='none'),
            continuous_update=False,
            tooltip='XY crop size for tiling (224 matches training, larger = faster for CPSAM)'
        )

        self.widgets['tile_overlap'] = widgets.IntSlider(
            value=10,
            min=5,
            max=128,
            step=5,
            description='Overlap:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px', display='none'),
            continuous_update=False,
            tooltip='Minimal overlap (5-20px) recommended - CPSAM handles edges well'
        )

        self.widgets['tile_inner_margin'] = widgets.IntSlider(
            value=5,
            min=2,
            max=32,
            step=1,
            description='Inner margin:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px', display='none'),
            continuous_update=False,
            tooltip='Margin for centroid assignment (half of overlap)'
        )

        self.widgets['tile_stitch_mode'] = widgets.Dropdown(
            options=[
                ('Centroid (fast)', 'centroid'),
                ('Graph merge (robust)', 'graph')
            ],
            value='centroid',
            description='Stitch mode:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='300px', display='none')
        )

        self.widgets['tile_min_overlap'] = widgets.IntSlider(
            value=1,
            min=1,
            max=50,
            step=1,
            description='Min overlap px:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px', display='none'),
            continuous_update=False
        )

        # Intensity normalization for Cellpose
        self.widgets['norm_mode'] = widgets.Dropdown(
            options=[
                ('Internal (Cellpose default)', 'internal'),
                ('Fixed range', 'fixed'),
                ('From training crops', 'training')
            ],
            value='internal',
            description='Normalization:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='350px'),
            tooltip='Internal: per-image 1-99 percentile. Fixed/Training: consistent range across images.'
        )

        self.widgets['norm_low'] = widgets.FloatText(
            value=0.0,
            description='Low:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='250px', display='none'),
            tooltip='Low intensity value (p1 from training)'
        )

        self.widgets['norm_high'] = widgets.FloatText(
            value=65535.0,
            description='High:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='250px', display='none'),
            tooltip='High intensity value (p99 from training)'
        )

        self.widgets['norm_load_btn'] = widgets.Button(
            description='Load from training crops',
            button_style='info',
            layout=widgets.Layout(width='200px', display='none'),
            tooltip='Analyze training crops to get intensity range'
        )

        self.widgets['norm_status'] = widgets.HTML(
            value='',
            layout=widgets.Layout(display='none')
        )

        # Label smoothing (morphological) - applied after segmentation
        self.widgets['label_smooth'] = widgets.Checkbox(
            value=False,
            description='Smooth labels (morph open/close)',
            indent=False,
            style={'description_width': 'initial'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['label_smooth_radius'] = widgets.IntSlider(
            value=2,
            min=1,
            max=5,
            step=1,
            description='Smooth radius:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px'),
            continuous_update=False
        )

        # Show intermediate results (cellprobs, flows)
        self.widgets['show_intermediate'] = widgets.Checkbox(
            value=False,
            description='Show intermediate results (cellprobs, flows)',
            indent=False,
            style={'description_width': 'initial'},
            layout=widgets.Layout(width='400px'),
            tooltip='Display cell probability and flow fields in napari after segmentation'
        )

        # Cell segmentation method
        self.widgets['cell_method'] = widgets.Dropdown(
            options=[
                ('Watershed (Marker-based)', 'watershed'),
                ('Watershed Gradient', 'watershed_gradient'),
                ('Random Walker', 'random_walker'),
                ('Cellpose (Direct)', 'cellpose')
            ],
            value=self.config.cell_segmentation.method,
            description='Cell Method:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        # Nuclei threshold method (conditional on watershed)
        self.widgets['nuclei_threshold'] = widgets.Dropdown(
            options=[
                ('Otsu', 'otsu'),
                ('Li', 'li'),
                ('Triangle', 'triangle')
            ],
            value='otsu',
            description='Nuclei Threshold:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        # Cell boundary threshold method
        self.widgets['cell_threshold'] = widgets.Dropdown(
            options=[
                ('Otsu', 'otsu'),
                ('Li', 'li'),
                ('Triangle', 'triangle'),
                ('Yen', 'yen')
            ],
            value=self.config.cell_segmentation.mask_threshold_method,
            description='Cell Threshold:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        # GPU toggle
        self.widgets['use_gpu'] = widgets.Checkbox(
            value=self.config.nuclei_segmentation.use_gpu,
            description='Use GPU acceleration',
            indent=False,
            style={'description_width': 'initial'},
            layout=widgets.Layout(width='400px')
        )

        # Preprocessing normalization
        self.widgets['normalize'] = widgets.Checkbox(
            value=self.config.preprocessing.normalize,
            description='Normalize images',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        # Advanced parameters (sliders)
        # diameter=0 means auto-detect (None passed to Cellpose)
        self.widgets['nuclei_diameter'] = widgets.IntSlider(
            value=0,  # 0 = auto-detect (recommended, more memory efficient)
            min=0,
            max=100,
            step=5,
            description='Diameter (0=auto):',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px'),
            continuous_update=False
        )

        self.widgets['gaussian_sigma'] = widgets.FloatSlider(
            value=self.config.preprocessing.gaussian_sigma,
            min=0.0,
            max=5.0,
            step=0.1,
            description='Gaussian Sigma:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px'),
            continuous_update=False
        )

        self.widgets['resample_isotropic'] = widgets.Checkbox(
            value=False,  # Default OFF for speed - Cellpose handles anisotropy
            description='Resample to isotropic (slow)',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['downsample_xy'] = widgets.Dropdown(
            options=[
                ('Full resolution', 1),
                ('2x downsample (4x faster)', 2),
                ('4x downsample (16x faster)', 4)
            ],
            value=1,
            description='XY Downsample:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['compactness'] = widgets.FloatSlider(
            value=self.config.cell_segmentation.compactness,
            min=0.0,
            max=1.0,
            step=0.05,
            description='Compactness:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px'),
            continuous_update=False
        )

        self.widgets['beta'] = widgets.IntSlider(
            value=130,
            min=50,
            max=500,
            step=10,
            description='Beta (smoothness):',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px'),
            continuous_update=False
        )

        self.widgets['gradient_sigma'] = widgets.FloatSlider(
            value=self.config.cell_segmentation.gradient_sigma,
            min=0.5,
            max=5.0,
            step=0.5,
            description='Gradient Sigma:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px'),
            continuous_update=False
        )

        # Container for conditional parameters
        self.widgets['nuclei_params_container'] = widgets.VBox([])
        self.widgets['cell_params_container'] = widgets.VBox([])

    def _bind_callbacks(self):
        """Bind widget change callbacks to configuration updates."""

        # File browse button callbacks
        self.widgets['imaris_browse'].on_click(
            lambda b: self._browse_file(self.widgets['imaris_path'], '*.ims')
        )
        self.widgets['nuclei_tiff_browse'].on_click(
            lambda b: self._browse_file(self.widgets['nuclei_tiff_path'], '*.tif;*.tiff;*.h5;*.hdf5')
        )
        self.widgets['cell_tiff_browse'].on_click(
            lambda b: self._browse_file(self.widgets['cell_tiff_path'], '*.tif;*.tiff;*.h5;*.hdf5')
        )
        self.widgets['nuclei_custom_model_browse'].on_click(
            lambda b: self._browse_file(self.widgets['nuclei_custom_model_path'], '*.*')
        )

        # The image chosen in LOAD DATA
        self.widgets['image_path'].observe(self._on_image_path, names='value')

        # Nuclei channel of the selected file and of its original
        for key in ('imaris_path', 'nuclei_tiff_path', 'nuclei_channel',
                    'original_path', 'original_channel'):
            self.widgets[key].observe(lambda change: self._sync_channel_inputs(),
                                      names='value')

        # Batch file callbacks
        self.widgets['batch_add_files'].on_click(self._on_batch_add_files)
        self.widgets['batch_clear_files'].on_click(self._on_batch_clear_files)

        # Nuclei model source callback
        self.widgets['nuclei_model_source'].observe(
            self._on_nuclei_model_source_change, names='value'
        )

        # Voxel resolution callbacks
        self.widgets['voxel_z'].observe(
            self._on_voxel_resolution_change, names='value'
        )
        self.widgets['voxel_y'].observe(
            self._on_voxel_resolution_change, names='value'
        )
        self.widgets['voxel_x'].observe(
            self._on_voxel_resolution_change, names='value'
        )

        # Method selection callbacks
        self.widgets['nuclei_method'].observe(
            self._on_nuclei_method_change, names='value'
        )
        self.widgets['cell_method'].observe(
            self._on_cell_method_change, names='value'
        )

        # Direct config bindings
        self.widgets['use_gpu'].observe(
            lambda change: setattr(
                self.config.nuclei_segmentation, 'use_gpu', change['new']
            ),
            names='value'
        )

        self.widgets['normalize'].observe(
            lambda change: setattr(
                self.config.preprocessing, 'normalize', change['new']
            ),
            names='value'
        )

        self.widgets['nuclei_threshold'].observe(
            lambda change: setattr(
                self.config.nuclei_segmentation, 'threshold_method', change['new']
            ),
            names='value'
        )

        self.widgets['cell_threshold'].observe(
            lambda change: setattr(
                self.config.cell_segmentation, 'mask_threshold_method', change['new']
            ),
            names='value'
        )

        self.widgets['nuclei_diameter'].observe(
            lambda change: setattr(
                self.config.nuclei_segmentation, 'diameter', change['new']
            ),
            names='value'
        )

        self.widgets['nuclei_model_source'].observe(
            lambda change: setattr(
                self.config.nuclei_segmentation, 'model_source', change['new']
            ),
            names='value'
        )

        self.widgets['nuclei_custom_model_path'].observe(
            lambda change: setattr(
                self.config.nuclei_segmentation, 'custom_model_path', change['new'] or None
            ),
            names='value'
        )

        # Tiled inference toggle callback
        self.widgets['use_tiled_inference'].observe(
            self._on_tiled_inference_change, names='value'
        )

        # Stitch mode callback (show/hide IoU threshold)
        self.widgets['tile_stitch_mode'].observe(
            self._on_stitch_mode_change, names='value'
        )

        # Normalization mode callback
        self.widgets['norm_mode'].observe(
            self._on_norm_mode_change, names='value'
        )

        # Load from training crops button
        self.widgets['norm_load_btn'].on_click(self._on_load_training_norm)

        self.widgets['nuclei_flow_threshold'].observe(
            lambda change: setattr(
                self.config.nuclei_segmentation, 'flow_threshold', change['new']
            ),
            names='value'
        )

        self.widgets['nuclei_cellprob_threshold'].observe(
            lambda change: setattr(
                self.config.nuclei_segmentation, 'cellprob_threshold', change['new']
            ),
            names='value'
        )

        self.widgets['nuclei_batch_size'].observe(
            lambda change: setattr(
                self.config.nuclei_segmentation, 'batch_size', change['new']
            ),
            names='value'
        )

        self.widgets['nuclei_min_size'].observe(
            lambda change: setattr(
                self.config.nuclei_segmentation, 'min_size', change['new']
            ),
            names='value'
        )

        self.widgets['nuclei_niter'].observe(
            lambda change: setattr(
                self.config.nuclei_segmentation, 'niter', change['new']
            ),
            names='value'
        )

        self.widgets['gaussian_sigma'].observe(
            lambda change: setattr(
                self.config.preprocessing, 'gaussian_sigma', change['new']
            ),
            names='value'
        )

        self.widgets['compactness'].observe(
            lambda change: setattr(
                self.config.cell_segmentation, 'compactness', change['new']
            ),
            names='value'
        )

        self.widgets['beta'].observe(
            lambda change: setattr(
                self.config.cell_segmentation, 'beta', change['new']
            ),
            names='value'
        )

        self.widgets['gradient_sigma'].observe(
            lambda change: setattr(
                self.config.cell_segmentation, 'gradient_sigma', change['new']
            ),
            names='value'
        )

    def _browse_file(self, text_widget, file_filter):
        """
        Open file browser dialog and update text widget with selected path.

        Parameters
        ----------
        text_widget : widgets.Text
            Text widget to update with selected path
        file_filter : str
            File extension filter (e.g., '*.ims' or '*.tif;*.tiff')
        """
        try:
            import tkinter as tk
            from tkinter import filedialog

            # Create hidden root window
            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)

            # Get initial directory from current path
            current_path = text_widget.value
            if current_path and os.path.exists(os.path.dirname(current_path)):
                initial_dir = os.path.dirname(current_path)
            else:
                initial_dir = os.getcwd()

            # Parse file filter
            if ';' in file_filter:
                extensions = file_filter.split(';')
                filetypes = [('Image files', file_filter), ('All files', '*.*')]
            else:
                ext_name = file_filter.replace('*', '').replace('.', '').upper()
                filetypes = [(f'{ext_name} files', file_filter), ('All files', '*.*')]

            # Open file dialog
            filename = filedialog.askopenfilename(
                title='Select file',
                initialdir=initial_dir,
                filetypes=filetypes
            )

            # Update text widget if file was selected
            if filename:
                text_widget.value = filename

            # Clean up
            root.destroy()

        except ImportError:
            print("File browser requires tkinter. Please install: pip install tk")
        except Exception as e:
            print(f"Error opening file browser: {e}")

    def _on_batch_add_files(self, b):
        """Open multi-file browser and add selected files to batch list."""
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)

            # Accept IMS, TIFF, and HDF5 formats (auto-detected)
            filetypes = [
                ('All supported', '*.ims;*.tif;*.tiff;*.h5;*.hdf5'),
                ('Imaris files', '*.ims'),
                ('TIFF files', '*.tif;*.tiff'),
                ('HDF5 files', '*.h5;*.hdf5'),
                ('All files', '*.*')
            ]

            # Get initial directory
            if self._batch_files:
                initial_dir = os.path.dirname(self._batch_files[-1])
            elif self.widgets['imaris_path'].value:
                initial_dir = os.path.dirname(self.widgets['imaris_path'].value)
            else:
                initial_dir = os.getcwd()

            # Open multi-file dialog
            filenames = filedialog.askopenfilenames(
                title='Select files for batch processing',
                initialdir=initial_dir,
                filetypes=filetypes
            )

            # Add selected files (avoid duplicates)
            for f in filenames:
                if f and f not in self._batch_files:
                    self._batch_files.append(f)

            # Update display
            self._update_batch_file_display()

            root.destroy()

        except ImportError:
            print("File browser requires tkinter. Please install: pip install tk")
        except Exception as e:
            print(f"Error opening file browser: {e}")

    def _on_batch_clear_files(self, b):
        """Clear the batch file list."""
        self._batch_files = []
        self._update_batch_file_display()

    def _update_batch_file_display(self):
        """Update the batch file list display."""
        if self._batch_files:
            # Show just filenames with index
            lines = [f"{i+1}. {os.path.basename(f)}" for i, f in enumerate(self._batch_files)]
            self.widgets['batch_file_list'].value = '\n'.join(lines)
        else:
            self.widgets['batch_file_list'].value = ''

    def get_batch_files(self) -> list:
        """
        Get list of files for batch processing.

        Returns
        -------
        list
            List of file paths
        """
        return self._batch_files.copy()

    def _on_voxel_resolution_change(self, change):
        """Handle voxel resolution change."""
        anisotropy = self.widgets['voxel_z'].value / self.widgets['voxel_y'].value
        self.config.preprocessing.anisotropy = anisotropy
        self.config.nuclei_segmentation.anisotropy = anisotropy
        self.config.cell_segmentation.anisotropy = anisotropy

    def _on_nuclei_method_change(self, change):
        """Handle nuclei method selection change."""
        method = change['new']
        self.config.nuclei_segmentation.method = method
        self._update_nuclei_params_display(method)

    def _on_nuclei_model_source_change(self, change):
        """Handle nuclei model source selection change."""
        is_custom = change['new'] == 'custom'
        display_val = '' if is_custom else 'none'
        self.widgets['nuclei_custom_model_path'].layout.display = display_val
        self.widgets['nuclei_custom_model_browse'].layout.display = display_val

    def _on_tiled_inference_change(self, change):
        """Handle tiled inference toggle change."""
        use_tiled = change['new']
        display_val = '' if use_tiled else 'none'
        self.widgets['tile_size'].layout.display = display_val
        self.widgets['tile_overlap'].layout.display = display_val
        self.widgets['tile_stitch_mode'].layout.display = display_val
        # Show inner_margin only for centroid mode
        is_centroid = self.widgets['tile_stitch_mode'].value == 'centroid'
        self.widgets['tile_inner_margin'].layout.display = '' if (use_tiled and is_centroid) else 'none'
        # Show min_overlap only for graph mode
        is_graph = self.widgets['tile_stitch_mode'].value == 'graph'
        self.widgets['tile_min_overlap'].layout.display = '' if (use_tiled and is_graph) else 'none'

    def _on_stitch_mode_change(self, change):
        """Handle stitch mode change."""
        is_centroid = change['new'] == 'centroid'
        is_graph = change['new'] == 'graph'
        use_tiled = self.widgets['use_tiled_inference'].value
        self.widgets['tile_inner_margin'].layout.display = '' if (use_tiled and is_centroid) else 'none'
        self.widgets['tile_min_overlap'].layout.display = '' if (use_tiled and is_graph) else 'none'

    def _on_norm_mode_change(self, change):
        """Handle normalization mode change."""
        mode = change['new']
        show_fixed = mode in ('fixed', 'training')
        show_load = mode == 'training'

        self.widgets['norm_low'].layout.display = '' if show_fixed else 'none'
        self.widgets['norm_high'].layout.display = '' if show_fixed else 'none'
        self.widgets['norm_load_btn'].layout.display = '' if show_load else 'none'
        self.widgets['norm_status'].layout.display = '' if show_load else 'none'

    def _on_load_training_norm(self, btn):
        """Load normalization values from training crops."""
        from pathlib import Path
        try:
            from nuclei_segmentation import analyze_training_normalization

            # Find training crops directory
            repair_crops_dir = Path(__file__).resolve().parents[1] / 'results' / 'repair_training_crops'
            if not repair_crops_dir.exists():
                self.widgets['norm_status'].value = '<span style="color:red">No training crops found</span>'
                return

            n_crops = len(list(repair_crops_dir.glob('*_img.tif')))
            if n_crops == 0:
                self.widgets['norm_status'].value = '<span style="color:red">No *_img.tif files</span>'
                return

            self.widgets['norm_status'].value = f'<span style="color:blue">Analyzing {n_crops} crops...</span>'

            # Analyze
            stats = analyze_training_normalization(
                str(repair_crops_dir),
                low_percentile=1.0,
                high_percentile=99.0
            )

            # Update widgets
            self.widgets['norm_low'].value = stats['lowhigh'][0]
            self.widgets['norm_high'].value = stats['lowhigh'][1]
            self.widgets['norm_status'].value = (
                f'<span style="color:green">Loaded from {n_crops} crops</span>'
            )

        except Exception as e:
            self.widgets['norm_status'].value = f'<span style="color:red">Error: {str(e)[:50]}</span>'

    def _get_normalize_param(self):
        """Convert normalization widgets to Cellpose normalize parameter."""
        mode = self.widgets['norm_mode'].value
        if mode == 'internal':
            return True  # Default Cellpose per-image percentile
        elif mode in ('fixed', 'training'):
            low = self.widgets['norm_low'].value
            high = self.widgets['norm_high'].value
            return {'lowhigh': [low, high]}
        return True  # Fallback

    def _on_cell_method_change(self, change):
        """Handle cell method selection change."""
        method = change['new']
        self.config.cell_segmentation.method = method
        self._update_cell_params_display(method)

    def _update_file_input_display(self):
        """Show/hide file input widgets based on selected format."""
        input_mode = self.get_input_mode()

        if input_mode == 'imaris':
            file_widgets = [
                widgets.HBox([
                    self.widgets['imaris_path'],
                    self.widgets['imaris_browse']
                ]),
                widgets.HBox([
                    self.widgets['nuclei_channel'],
                    self.widgets['cell_channel']
                ])
            ]
        else:  # tiff
            file_widgets = [
                widgets.HBox([
                    self.widgets['nuclei_tiff_path'],
                    self.widgets['nuclei_tiff_browse']
                ]),
                widgets.HBox([
                    self.widgets['cell_tiff_path'],
                    self.widgets['cell_tiff_browse']
                ])
            ]

        self.widgets['file_input_container'].children = file_widgets

    def _update_nuclei_params_display(self, method: str):
        """Show/hide nuclei parameters based on selected method."""
        if method == 'cpsam':
            # Show model source first, then custom path row, then all Cellpose params
            is_custom = self.widgets['nuclei_model_source'].value == 'custom'
            display_val = '' if is_custom else 'none'
            self.widgets['nuclei_custom_model_path'].layout.display = display_val
            self.widgets['nuclei_custom_model_browse'].layout.display = display_val

            # Update normalization widget visibility
            norm_mode = self.widgets['norm_mode'].value
            show_fixed = norm_mode in ('fixed', 'training')
            show_load = norm_mode == 'training'
            self.widgets['norm_low'].layout.display = '' if show_fixed else 'none'
            self.widgets['norm_high'].layout.display = '' if show_fixed else 'none'
            self.widgets['norm_load_btn'].layout.display = '' if show_load else 'none'
            self.widgets['norm_status'].layout.display = '' if show_load else 'none'

            params = [
                self.widgets['nuclei_model_source'],
                widgets.HBox([
                    self.widgets['nuclei_custom_model_path'],
                    self.widgets['nuclei_custom_model_browse']
                ]),
                self.widgets['nuclei_diameter'],
                self.widgets['nuclei_flow_threshold'],
                self.widgets['nuclei_cellprob_threshold'],
                self.widgets['nuclei_batch_size'],
                self.widgets['nuclei_min_size'],
                self.widgets['nuclei_niter'],
                self.widgets['flow3d_smooth'],
                # Tiled inference is not offered in the UI (widgets stay
                # defined and hidden so the parameter set is unchanged).
                # Normalization lives in the preview cell (NormalizationSelector)
                # Post-processing
                self.widgets['label_smooth'],
                self.widgets['label_smooth_radius'],
                self.widgets['show_intermediate'],
                self.widgets['use_gpu']
            ]
        else:  # watershed
            params = [
                self.widgets['nuclei_threshold']
            ]

        self.widgets['nuclei_params_container'].children = params

    def _update_cell_params_display(self, method: str):
        """Show/hide cell parameters based on selected method."""
        common_params = [
            self.widgets['cell_threshold']
        ]

        if method == 'watershed':
            params = common_params + [self.widgets['compactness']]
        elif method == 'watershed_gradient':
            params = common_params + [self.widgets['gradient_sigma']]
        elif method == 'random_walker':
            params = [self.widgets['beta']]
        else:  # cellpose
            params = [self.widgets['nuclei_diameter']]

        self.widgets['cell_params_container'].children = params

    def display_controls(self):
        """Display all widget controls in organized sections."""

        # Initialize conditional displays
        self._update_nuclei_params_display(self.config.nuclei_segmentation.method)
        self._update_cell_params_display(self.config.cell_segmentation.method)
        self._update_file_input_display()

        # Section headers
        input_header = widgets.HTML(
            value="<h3>Input Configuration</h3>"
        )

        voxel_header = widgets.HTML(
            value="<h3>Voxel Resolution</h3>"
        )

        preprocessing_header = widgets.HTML(
            value="<h3>Preprocessing</h3>"
        )

        nuclei_header = widgets.HTML(
            value="<h3>Nuclei Segmentation</h3>"
        )

        cell_header = widgets.HTML(
            value="<h3>Cell Segmentation</h3>"
        )

        # Organize into sections
        input_section = widgets.VBox([
            input_header,
            self.widgets['file_input_container']
        ])

        voxel_section = widgets.VBox([
            voxel_header,
            widgets.HBox([
                self.widgets['voxel_z'],
                self.widgets['voxel_y'],
                self.widgets['voxel_x']
            ])
        ])

        preprocessing_section = widgets.VBox([
            preprocessing_header,
            self.widgets['normalize'],
            self.widgets['gaussian_sigma']
        ])

        nuclei_section = widgets.VBox([
            nuclei_header,
            self.widgets['nuclei_method'],
            self.widgets['nuclei_params_container']
        ])

        cell_section = widgets.VBox([
            cell_header,
            self.widgets['cell_method'],
            self.widgets['cell_params_container']
        ])

        # Main container
        main_container = widgets.VBox([
            input_section,
            voxel_section,
            preprocessing_section,
            nuclei_section,
            cell_section
        ])

        display(main_container)

    def get_input_mode(self) -> str:
        """
        Auto-detect input format based on file extension.

        Returns
        -------
        str
            'imaris' or 'tiff'
        """
        # Check batch files first
        if self._batch_files:
            first_file = self._batch_files[0]
            if first_file.lower().endswith('.ims'):
                return 'imaris'
            return 'tiff'
        # Check imaris path widget
        imaris_path = self.widgets['imaris_path'].value
        if imaris_path and imaris_path.lower().endswith('.ims'):
            return 'imaris'
        return 'tiff'

    def get_file_paths(self):
        """
        Get file paths based on selected input mode.

        Returns
        -------
        dict
            Dictionary with file paths and channels.  ``original_path`` and
            ``original_channel`` give the uncropped original of a crop and
            its nuclei channel ('' and 0 when there is none).
        """
        input_mode = self.get_input_mode()
        original_path = self.widgets['original_path'].value.strip()
        original = {
            'original_path': original_path,
            # channels exist in .ims files only (tif / h5 load as channel 0)
            'original_channel': (int(self.widgets['original_channel'].value)
                                 if original_path.lower().endswith('.ims') else 0),
        }

        if input_mode == 'imaris':
            return {
                'mode': 'imaris',
                'imaris_path': self.widgets['imaris_path'].value,
                'nuclei_channel': self.widgets['nuclei_channel'].value,
                'cell_channel': self.widgets['cell_channel'].value,
                **original,
            }
        else:
            return {
                'mode': 'tiff',
                'nuclei_path': self.widgets['nuclei_tiff_path'].value,
                'cell_path': self.widgets['cell_tiff_path'].value,
                **original,
            }

    def _channel_hint(self, path: str, channel: int) -> str:
        """HTML note naming *channel* of *path*: its name for an .ims file,
        a warning when the file has fewer channels, else why it is unused."""
        grey = "<span style='color:#888'>{}</span>"
        if not path:
            return ''
        if not path.lower().endswith('.ims'):
            return grey.format('not used -- only .ims files have channels')
        names = self._channel_names.get(path)
        if names is None:
            from preprocessing import get_imaris_metadata
            names = get_imaris_metadata(path).get('channel_names', [])
            if names:                                # unreadable / typed: ask again
                self._channel_names[path] = names
        if not names:
            return ''
        if channel >= len(names):
            return (f"<span style='color:#c33'>the file has {len(names)} "
                    f"channel{'s' if len(names) > 1 else ''} (0-{len(names) - 1})</span>")
        name = names[channel] or f'Channel {channel}'
        return grey.format(f'{name} ({len(names)} channels in the file)')

    def _sync_channel_inputs(self) -> None:
        """Name the chosen nuclei channel of the selected file and of its
        original; the original's channel input is enabled for .ims only."""
        files = self.get_file_paths()
        selected = files['imaris_path'] if files['mode'] == 'imaris' else files['nuclei_path']
        self.widgets['nuclei_channel_hint'].value = self._channel_hint(
            selected, int(self.widgets['nuclei_channel'].value))
        original = files['original_path']
        self.widgets['original_channel'].disabled = not original.lower().endswith('.ims')
        self.widgets['original_channel_hint'].value = self._channel_hint(
            original, int(self.widgets['original_channel'].value))

    def get_voxel_resolution(self):
        """
        Get voxel resolution values.

        Returns
        -------
        tuple
            (z, y, x) voxel sizes in microns
        """
        return (
            self.widgets['voxel_z'].value,
            self.widgets['voxel_y'].value,
            self.widgets['voxel_x'].value
        )

    def get_nuclei_params(self) -> dict:
        """
        Get nuclei segmentation parameters from widgets.

        Returns
        -------
        dict
            Dictionary with all nuclei segmentation parameters
        """
        return {
            'method': self.widgets['nuclei_method'].value,
            'model_source': self.widgets['nuclei_model_source'].value,
            'custom_model_path': self.widgets['nuclei_custom_model_path'].value or None,
            'diameter': self.widgets['nuclei_diameter'].value,
            'flow_threshold': self.widgets['nuclei_flow_threshold'].value,
            'cellprob_threshold': self.widgets['nuclei_cellprob_threshold'].value,
            'batch_size': self.widgets['nuclei_batch_size'].value,
            'min_size': self.widgets['nuclei_min_size'].value,
            'niter': self.widgets['nuclei_niter'].value,
            'flow3d_smooth': self.widgets['flow3d_smooth'].value,
            'bsize': self.widgets['bsize'].value,
            # Tiled inference parameters
            'use_tiled_inference': self.widgets['use_tiled_inference'].value,
            'use_cellpose_3d': True,  # Always use true 3D
            'tile_size': self.widgets['tile_size'].value,
            'tile_overlap': self.widgets['tile_overlap'].value,
            'tile_stitch_mode': self.widgets['tile_stitch_mode'].value,
            'tile_inner_margin': self.widgets['tile_inner_margin'].value,
            'tile_min_overlap': self.widgets['tile_min_overlap'].value,
            # Normalization
            'normalize': self._get_normalize_param(),
            # Post-processing
            'label_smooth': self.widgets['label_smooth'].value,
            'label_smooth_radius': self.widgets['label_smooth_radius'].value,
            'show_intermediate': self.widgets['show_intermediate'].value,
            'use_gpu': self.widgets['use_gpu'].value,
            'anisotropy': self.config.nuclei_segmentation.anisotropy,
            'do_3d': self.config.nuclei_segmentation.do_3d
        }

    def display_nuclei_params(self):
        """
        Display nuclei segmentation parameter widgets.

        Returns
        -------
        widgets.VBox
            Container with nuclei parameter widgets
        """
        self._update_nuclei_params_display(self.widgets['nuclei_method'].value)

        return widgets.VBox([
            widgets.HTML('<h4>Nuclei Segmentation Parameters</h4>'),
            self.widgets['nuclei_method'],
            self.widgets['nuclei_params_container']
        ])

    def _update_part1_file_input_display(self):
        """Show/hide Part 1 file input widgets based on selected format."""
        input_mode = self.get_input_mode()

        if input_mode == 'imaris':
            file_widgets = [
                widgets.HBox([
                    self.widgets['imaris_path'],
                    self.widgets['imaris_browse']
                ]),
                self.widgets['nuclei_channel']  # Only nuclei channel for Part 1
            ]
        else:  # tiff
            file_widgets = [
                widgets.HBox([
                    self.widgets['nuclei_tiff_path'],
                    self.widgets['nuclei_tiff_browse']
                ])
            ]

        self.widgets['part1_file_container'].children = file_widgets

    def display_part1_controls(self):
        """
        Display Part 1 file input controls with batch file selection.
        Supports selecting multiple files for sequential processing.
        """
        # Clear batch list when redisplaying
        self._batch_files = []
        self._update_batch_file_display()

        # Section headers
        input_header = widgets.HTML(value="<h3>Input: Nuclei Channel (Batch Processing)</h3>")
        voxel_header = widgets.HTML(value="<h3>Voxel Resolution</h3>")

        # Batch file selection section
        batch_buttons = widgets.HBox([
            self.widgets['batch_add_files'],
            self.widgets['batch_clear_files']
        ])

        # For IMS files, also need channel selector
        channel_note = widgets.HTML(
            value="<i>For IMS files: all files will use the same channel setting</i>",
            layout=widgets.Layout(margin='5px 0')
        )

        input_section = widgets.VBox([
            input_header,
            self.widgets['nuclei_channel'],  # Channel for IMS files
            channel_note,
            batch_buttons,
            self.widgets['batch_file_list']
        ])

        # Voxel section
        voxel_section = widgets.VBox([
            voxel_header,
            widgets.HBox([
                self.widgets['voxel_z'],
                self.widgets['voxel_y'],
                self.widgets['voxel_x']
            ])
        ])

        main_container = widgets.VBox([
            input_section,
            voxel_section
        ])

        display(main_container)

    def _on_image_path(self, change=None):
        """The image chosen in LOAD DATA: the Imaris or TIFF path by its
        extension and, for an .ims file, the voxel size and a note of its
        channels and size.  A new choice (*change*) clears the original: it
        belonged to the file chosen before."""
        path = self.widgets['image_path'].value.strip().strip('"')
        self._batch_files = [path] if path else []
        if change is not None:
            self.widgets['original_path'].value = ''
        info = self.widgets['image_info']
        info.value = ''
        ims = path.lower().endswith('.ims')
        # only the chosen file: none of an earlier choice stays behind
        self.widgets['imaris_path'].value = path if ims else ''
        self.widgets['nuclei_tiff_path'].value = '' if ims else path
        if not ims:
            return
        try:                 # voxel size from the metadata (else the values shown stay)
            from preprocessing import get_imaris_metadata
            meta = get_imaris_metadata(path)
        except Exception:
            return
        for axis in ('z', 'y', 'x'):
            if f'{axis}_spacing' in meta:
                self.widgets[f'voxel_{axis}'].value = round(meta[f'{axis}_spacing'], 4)
        info.value = (f"<span style='color:#666'>{meta.get('n_channels', '?')} channels, "
                      f"{meta.get('z_size', '?')} x {meta.get('y_size', '?')} x "
                      f"{meta.get('x_size', '?')} voxels</span>")

    def display_single_file_controls(self):
        """
        LOAD DATA of notebook E: the nuclei image and, for a crop, the
        original it was cut from -- each a file row (Browse) with its nuclei
        channel named beside it -- and the voxel size (read from an .ims
        file).

        Returns
        -------
        dict
            ``{key: widget}`` of the inputs, the image first (for
            ``morphisto_io.Remembered``: choosing the image clears the
            original, so the original must be filled after it).
        """
        self._on_image_path()                     # a re-run keeps the image chosen
        self._sync_channel_inputs()
        input_section = widgets.VBox([
            widgets.HBox([self.widgets['image_row'], self.widgets['image_info']]),
            widgets.HBox([self.widgets['nuclei_channel'], self.widgets['nuclei_channel_hint']]),
            widgets.HBox([self.widgets['original_row']],
                         layout=widgets.Layout(margin='10px 0 0 0')),
            widgets.HBox([self.widgets['original_channel'],
                          self.widgets['original_channel_hint']]),
            widgets.HTML("<i style='color:#666'>Original: optional, only needed when the "
                         "image is a crop -- choose the original it was cut from, so its "
                         "intensity range normalizes every crop alike, and its nuclei channel "
                         "(.ims). Leave empty otherwise.</i>"),
        ])
        voxel_section = widgets.VBox([
            widgets.HTML(value="<b>Voxel size</b> <span style='color:#666'>(read from an "
                               ".ims file; type it for others)</span>"),
            widgets.HBox([
                self.widgets['voxel_z'],
                self.widgets['voxel_y'],
                self.widgets['voxel_x']
            ])
        ])
        display(widgets.VBox([input_section, voxel_section]))
        return {'image': self.widgets['image_path'],
                'nuclei_channel': self.widgets['nuclei_channel'],
                'original': self.widgets['original_path'],
                'original_channel': self.widgets['original_channel'],
                'voxel_z': self.widgets['voxel_z'],
                'voxel_y': self.widgets['voxel_y'],
                'voxel_x': self.widgets['voxel_x']}

    def display_cellpose_params(self):
        """
        Display Cellpose segmentation parameters.
        Call this after data is loaded.
        """
        # Initialize nuclei params display
        self._update_nuclei_params_display('cpsam')
        self.widgets['nuclei_method'].value = 'cpsam'

        nuclei_header = widgets.HTML(value="<h3>Cellpose Parameters</h3>")

        params_section = widgets.VBox([
            nuclei_header,
            self.widgets['nuclei_params_container']
        ])

        display(params_section)

    def get_part1_file_info(self) -> dict:
        """
        Get file info for Part 1 (nuclei only).

        Returns
        -------
        dict
            Dictionary with mode and file path/channel info
        """
        input_mode = self.get_input_mode()

        if input_mode == 'imaris':
            return {
                'mode': 'imaris',
                'imaris_path': self.widgets['imaris_path'].value,
                'nuclei_channel': self.widgets['nuclei_channel'].value
            }
        else:
            return {
                'mode': 'tiff',
                'nuclei_path': self.widgets['nuclei_tiff_path'].value
            }

    def display_part2_controls(self):
        """
        Display Part 2 controls: file input, voxel resolution, nuclei labels path, cell segmentation.
        Does NOT show nuclei segmentation parameters.
        """
        # Initialize conditional displays
        self._update_cell_params_display(self.config.cell_segmentation.method)
        self._update_file_input_display()

        # Section headers
        input_header = widgets.HTML(value="<h3>Input Configuration</h3>")
        voxel_header = widgets.HTML(value="<h3>Voxel Resolution</h3>")
        preprocessing_header = widgets.HTML(value="<h3>Preprocessing</h3>")
        cell_header = widgets.HTML(value="<h3>Cell Segmentation (Seed-based Watershed)</h3>")

        # Input section
        input_section = widgets.VBox([
            input_header,
            self.widgets['file_input_container']
        ])

        # Voxel section
        voxel_section = widgets.VBox([
            voxel_header,
            widgets.HBox([
                self.widgets['voxel_z'],
                self.widgets['voxel_y'],
                self.widgets['voxel_x']
            ])
        ])

        # Preprocessing section
        preprocessing_section = widgets.VBox([
            preprocessing_header,
            self.widgets['normalize'],
            self.widgets['gaussian_sigma']
        ])

        # Cell section
        cell_section = widgets.VBox([
            cell_header,
            self.widgets['cell_method'],
            self.widgets['cell_params_container']
        ])

        main_container = widgets.VBox([
            input_section,
            voxel_section,
            preprocessing_section,
            cell_section
        ])

        display(main_container)

    def get_cell_params(self) -> dict:
        """
        Get cell segmentation parameters from widgets.

        Returns
        -------
        dict
            Dictionary with all cell segmentation parameters
        """
        return {
            'method': self.widgets['cell_method'].value,
            'mask_threshold_method': self.widgets['cell_threshold'].value,
            'compactness': self.widgets['compactness'].value,
            'beta': self.widgets['beta'].value,
            'gradient_sigma': self.widgets['gradient_sigma'].value,
            'anisotropy': self.config.cell_segmentation.anisotropy
        }

    def _get_defaults_path(self) -> Path:
        """Get path to defaults JSON file."""
        return Path(__file__).parent / "widget_defaults.json"

    def save_defaults(self) -> str:
        """
        Save current widget values as defaults to JSON file.

        Returns
        -------
        str
            Path to saved defaults file
        """
        defaults = {
            # Voxel resolution
            'voxel_z': self.widgets['voxel_z'].value,
            'voxel_y': self.widgets['voxel_y'].value,
            'voxel_x': self.widgets['voxel_x'].value,
            # Preprocessing
            'normalize': self.widgets['normalize'].value,
            'gaussian_sigma': self.widgets['gaussian_sigma'].value,
            # Nuclei segmentation
            'nuclei_method': self.widgets['nuclei_method'].value,
            'nuclei_model_source': self.widgets['nuclei_model_source'].value,
            'nuclei_diameter': self.widgets['nuclei_diameter'].value,
            'nuclei_flow_threshold': self.widgets['nuclei_flow_threshold'].value,
            'nuclei_cellprob_threshold': self.widgets['nuclei_cellprob_threshold'].value,
            'nuclei_batch_size': self.widgets['nuclei_batch_size'].value,
            'nuclei_min_size': self.widgets['nuclei_min_size'].value,
            'nuclei_niter': self.widgets['nuclei_niter'].value,
            'flow3d_smooth': self.widgets['flow3d_smooth'].value,
            'bsize': self.widgets['bsize'].value,
            # Tiled inference
            'use_tiled_inference': self.widgets['use_tiled_inference'].value,
            'use_cellpose_3d': True,  # Always use true 3D
            'tile_size': self.widgets['tile_size'].value,
            'tile_overlap': self.widgets['tile_overlap'].value,
            'tile_stitch_mode': self.widgets['tile_stitch_mode'].value,
            'tile_inner_margin': self.widgets['tile_inner_margin'].value,
            'tile_min_overlap': self.widgets['tile_min_overlap'].value,
            'label_smooth': self.widgets['label_smooth'].value,
            'label_smooth_radius': self.widgets['label_smooth_radius'].value,
            'use_gpu': self.widgets['use_gpu'].value,
            # Cell segmentation
            'cell_method': self.widgets['cell_method'].value,
            'cell_threshold': self.widgets['cell_threshold'].value,
            'compactness': self.widgets['compactness'].value,
            'beta': self.widgets['beta'].value,
            'gradient_sigma': self.widgets['gradient_sigma'].value,
        }

        defaults_path = self._get_defaults_path()
        with open(defaults_path, 'w') as f:
            json.dump(defaults, f, indent=2)

        return str(defaults_path)

    def load_defaults(self) -> bool:
        """
        Load widget values from defaults JSON file.

        Returns
        -------
        bool
            True if defaults were loaded, False if file not found
        """
        defaults_path = self._get_defaults_path()
        if not defaults_path.exists():
            return False

        with open(defaults_path, 'r') as f:
            defaults = json.load(f)

        # Apply defaults to widgets (silently skip missing keys)
        widget_keys = [
            'voxel_z', 'voxel_y', 'voxel_x',
            'normalize', 'gaussian_sigma',
            'nuclei_method', 'nuclei_model_source', 'nuclei_diameter',
            'nuclei_flow_threshold', 'nuclei_cellprob_threshold',
            'nuclei_batch_size', 'nuclei_min_size', 'nuclei_niter',
            'flow3d_smooth', 'bsize',
            # tiled-inference keys deliberately absent: the option has no UI,
            # so a saved True must not switch it on invisibly
            'label_smooth', 'label_smooth_radius', 'show_intermediate',
            'use_gpu',
            'cell_method', 'cell_threshold', 'compactness', 'beta',
            'gradient_sigma',
        ]

        for key in widget_keys:
            if key in defaults and key in self.widgets:
                self.widgets[key].value = defaults[key]

        return True

    def create_save_defaults_button(self) -> widgets.Button:
        """
        Create a button that saves current widget values as defaults.

        Returns
        -------
        widgets.Button
            Button widget
        """
        button = widgets.Button(
            description='Save as Defaults',
            icon='save',
            button_style='info',
            layout=widgets.Layout(width='150px')
        )

        output = widgets.Output()

        def on_save_click(b):
            with output:
                output.clear_output()
                path = self.save_defaults()
                print(f'Defaults saved to {path}')

        button.on_click(on_save_click)
        return widgets.VBox([button, output])


def create_file_path_widget(
    description: str,
    placeholder: str = "Enter file path...",
    button_description: str = "Browse"
) -> widgets.HBox:
    """
    Create a file path input widget with text box and browse button.

    Parameters
    ----------
    description : str
        Label for the widget
    placeholder : str
        Placeholder text for input box
    button_description : str
        Text on browse button

    Returns
    -------
    widgets.HBox
        Horizontal box containing label, text input, and button
    """
    label = widgets.Label(
        value=description,
        layout=widgets.Layout(width='150px')
    )

    text_input = widgets.Text(
        placeholder=placeholder,
        layout=widgets.Layout(width='400px')
    )

    browse_button = widgets.Button(
        description=button_description,
        layout=widgets.Layout(width='100px')
    )

    return widgets.HBox([label, text_input, browse_button])


def create_channel_selector(
    description: str,
    max_channels: int = 10
) -> widgets.Dropdown:
    """
    Create a channel index selector dropdown.

    Parameters
    ----------
    description : str
        Label for the widget
    max_channels : int
        Maximum number of channels to show

    Returns
    -------
    widgets.Dropdown
        Channel selection dropdown
    """
    return widgets.Dropdown(
        options=list(range(max_channels)),
        value=0,
        description=description,
        style={'description_width': '150px'},
        layout=widgets.Layout(width='300px')
    )


class TrainingWidgets:
    """
    Interactive widget controller for human-in-the-loop model training.

    Provides controls for:
    - Training parameters (epochs, learning rate)
    - Iteration management and history display
    - Workflow status tracking
    """

    def __init__(self, output_dir: Path):
        """
        Initialize training widgets.

        Parameters
        ----------
        output_dir : Path
            Base directory for saving training iterations
        """
        self.output_dir = Path(output_dir)
        self.widgets: Dict[str, widgets.Widget] = {}
        self._create_widgets()

    def _create_widgets(self):
        """Create all training parameter widgets."""

        # Training parameters
        # Cellpose can train for many iterations - up to 10000 for difficult cases
        self.widgets['n_epochs'] = widgets.IntSlider(
            value=100,
            min=10,
            max=10000,
            step=10,
            description='Epochs:',
            style={'description_width': '120px'},
            layout=widgets.Layout(width='400px'),
            continuous_update=False
        )

        self.widgets['learning_rate'] = widgets.FloatLogSlider(
            value=1e-5,
            min=-7,  # 1e-7
            max=-3,  # 1e-3
            step=0.5,
            description='Learning Rate:',
            style={'description_width': '120px'},
            layout=widgets.Layout(width='400px'),
            readout_format='.1e'
        )

        self.widgets['weight_decay'] = widgets.FloatSlider(
            value=0.1,
            min=0.0,
            max=0.5,
            step=0.05,
            description='Weight Decay:',
            style={'description_width': '120px'},
            layout=widgets.Layout(width='400px'),
            continuous_update=False
        )

        # Iteration info display
        self.widgets['iteration_status'] = widgets.HTML(
            value="<b>Current Iteration:</b> 0 (Initial)"
        )

        self.widgets['iteration_history'] = widgets.Textarea(
            value='',
            placeholder='No iterations yet...',
            description='History:',
            style={'description_width': '120px'},
            layout=widgets.Layout(width='600px', height='100px'),
            disabled=True
        )

        # Progress indicator
        self.widgets['progress'] = widgets.IntProgress(
            value=0,
            min=0,
            max=100,
            description='Training:',
            style={'description_width': '120px'},
            layout=widgets.Layout(width='400px', visibility='hidden')
        )

        # Notes field
        self.widgets['iteration_notes'] = widgets.Textarea(
            value='',
            placeholder='Optional notes about this iteration...',
            description='Notes:',
            style={'description_width': '120px'},
            layout=widgets.Layout(width='600px', height='60px')
        )

    def get_training_config(self):
        """
        Get training configuration from widget values.

        Returns
        -------
        TrainingConfig
            Configuration object with current widget values
        """
        from training_utils import TrainingConfig
        return TrainingConfig(
            learning_rate=self.widgets['learning_rate'].value,
            n_epochs=self.widgets['n_epochs'].value,
            weight_decay=self.widgets['weight_decay'].value,
            use_gpu=True
        )

    def display_controls(self):
        """Display training parameter controls."""
        header = widgets.HTML(value="<h3>Fine-Tuning Parameters</h3>")

        params_section = widgets.VBox([
            header,
            self.widgets['n_epochs'],
            self.widgets['learning_rate'],
            self.widgets['weight_decay'],
            self.widgets['iteration_notes']
        ])

        display(params_section)

    def update_iteration_display(self, iterations: list):
        """
        Update the iteration history display.

        Parameters
        ----------
        iterations : list
            List of TrainingIteration objects
        """
        if not iterations:
            self.widgets['iteration_status'].value = (
                "<b>Current Iteration:</b> 0 (Initial)"
            )
            self.widgets['iteration_history'].value = ''
            return

        latest = iterations[-1]
        self.widgets['iteration_status'].value = (
            f"<b>Current Iteration:</b> {latest.iteration_id} | "
            f"<b>Train Loss:</b> {latest.train_loss_final:.4f}"
        )

        history_lines = []
        for it in iterations:
            history_lines.append(
                f"[{it.iteration_id}] {it.timestamp[:16]} - "
                f"Loss: {it.train_loss_final:.4f}, "
                f"Images: {it.n_training_images}"
            )
        self.widgets['iteration_history'].value = '\n'.join(history_lines)

    def show_progress(self, visible: bool = True):
        """Show or hide the progress bar."""
        self.widgets['progress'].layout.visibility = 'visible' if visible else 'hidden'

    def set_progress(self, value: int, max_value: int = 100):
        """Update progress bar value."""
        self.widgets['progress'].max = max_value
        self.widgets['progress'].value = value


class SectionController:
    """
    Widget controller for showing/hiding notebook sections.

    Creates toggle buttons that control visibility of optional sections,
    making long notebooks easier to navigate.

    Usage
    -----
    In first notebook cell:
        from widgets import SectionController
        sections = SectionController()
        sections.display()

    In optional section cells:
        if not sections.is_visible('hyperopt'):
            print('Section hidden. Enable in controls above.')
        else:
            # ... run section code ...
    """

    # Define available sections with display names
    SECTIONS = {
        'hyperopt': {
            'name': '1.4.1 Hyperparameter Optimization',
            'default': False,
            'description': 'Grid search for optimal Cellpose parameters'
        },
        'finetuning': {
            'name': '1.5 Fine-Tuning (HITL)',
            'default': False,
            'description': 'Human-in-the-loop model training'
        },
        'part2': {
            'name': 'Part 2: Cell Segmentation',
            'default': True,
            'description': 'Segment cells using nuclei as seeds'
        },
    }

    def __init__(self, sections: dict = None):
        """
        Initialize section controller.

        Parameters
        ----------
        sections : dict, optional
            Override default sections. Keys are section IDs, values are dicts
            with 'name', 'default', and 'description'.
        """
        self.section_defs = sections or self.SECTIONS
        self.widgets = {}
        self._outputs = {}
        self._create_widgets()

    def _create_widgets(self):
        """Create toggle widgets for each section."""
        self.widgets['toggles'] = {}

        for section_id, section_info in self.section_defs.items():
            toggle = widgets.ToggleButton(
                value=section_info['default'],
                description=section_info['name'],
                tooltip=section_info['description'],
                icon='eye' if section_info['default'] else 'eye-slash',
                button_style='success' if section_info['default'] else '',
                layout=widgets.Layout(width='auto', min_width='200px')
            )

            # Update icon on toggle
            def make_observer(btn, sid):
                def observer(change):
                    btn.icon = 'eye' if change['new'] else 'eye-slash'
                    btn.button_style = 'success' if change['new'] else ''
                return observer

            toggle.observe(make_observer(toggle, section_id), names='value')
            self.widgets['toggles'][section_id] = toggle

        # Quick action buttons
        self.widgets['show_all'] = widgets.Button(
            description='Show All',
            icon='eye',
            button_style='info',
            layout=widgets.Layout(width='100px')
        )
        self.widgets['show_all'].on_click(self._show_all)

        self.widgets['hide_optional'] = widgets.Button(
            description='Hide Optional',
            icon='eye-slash',
            button_style='warning',
            layout=widgets.Layout(width='120px')
        )
        self.widgets['hide_optional'].on_click(self._hide_optional)

        # Status display
        self.widgets['status'] = widgets.HTML(value='')
        self._update_status()

    def _show_all(self, b):
        """Show all sections."""
        for toggle in self.widgets['toggles'].values():
            toggle.value = True
        self._update_status()

    def _hide_optional(self, b):
        """Hide optional sections (hyperopt, finetuning)."""
        for section_id, toggle in self.widgets['toggles'].items():
            if section_id in ['hyperopt', 'finetuning']:
                toggle.value = False
        self._update_status()

    def _update_status(self):
        """Update status display."""
        visible = [sid for sid, t in self.widgets['toggles'].items() if t.value]
        hidden = [sid for sid, t in self.widgets['toggles'].items() if not t.value]

        if hidden:
            hidden_names = [self.section_defs[s]['name'] for s in hidden]
            self.widgets['status'].value = (
                f'<span style="color: #888;">Hidden: {", ".join(hidden_names)}</span>'
            )
        else:
            self.widgets['status'].value = (
                '<span style="color: green;">All sections visible</span>'
            )

    def display(self):
        """Display the section controller widget."""
        header = widgets.HTML(
            '<h4 style="margin-bottom: 5px;">Section Visibility</h4>'
            '<p style="color: #666; margin-top: 0;">Toggle sections to show/hide</p>'
        )

        toggles = widgets.HBox(
            list(self.widgets['toggles'].values()),
            layout=widgets.Layout(flex_flow='row wrap', gap='5px')
        )

        buttons = widgets.HBox([
            self.widgets['show_all'],
            self.widgets['hide_optional']
        ])

        panel = widgets.VBox([
            header,
            toggles,
            buttons,
            self.widgets['status']
        ], layout=widgets.Layout(
            border='1px solid #ddd',
            padding='10px',
            margin='10px 0',
            border_radius='5px'
        ))

        display(panel)

    def is_visible(self, section_id: str) -> bool:
        """
        Check if a section is visible.

        Parameters
        ----------
        section_id : str
            Section identifier ('hyperopt', 'finetuning', 'part2')

        Returns
        -------
        bool
            True if section should be shown
        """
        if section_id not in self.widgets['toggles']:
            return True  # Unknown sections are visible by default
        return self.widgets['toggles'][section_id].value

    def skip_message(self, section_id: str) -> str:
        """
        Get a formatted skip message for hidden sections.

        Parameters
        ----------
        section_id : str
            Section identifier

        Returns
        -------
        str
            Message to display when section is skipped
        """
        section_name = self.section_defs.get(section_id, {}).get('name', section_id)
        return f'[Skipped] {section_name} - Enable in Section Visibility controls above'

    def gate(self, section_id: str) -> bool:
        """
        Gate function for section cells. Prints skip message if hidden.

        Usage:
            if not sections.gate('hyperopt'):
                raise StopExecution  # Or just return/pass

        Parameters
        ----------
        section_id : str
            Section identifier

        Returns
        -------
        bool
            True if section should execute, False if skipped
        """
        if self.is_visible(section_id):
            return True
        else:
            print(self.skip_message(section_id))
            return False


_MODEL_SIDECAR_SUFFIXES = {'.json', '.txt', '.png', '.csv', '.md', '.log', '.yaml'}


def find_cellpose_models(model_dir, min_bytes=1_000_000):
    """Fine-tuned Cellpose models in *model_dir*, newest first.

    Cellpose writes model weights WITHOUT a file extension (``nuclei_finetuned_
    20260803_1548``), so a ``*.pt`` glob finds nothing.  Every regular file that
    is not a small side-car (``_norm.json``, ``_notes.txt``, plots) counts.

    Parameters
    ----------
    model_dir : str or Path
        Directory to scan (non-recursive).  Missing -> empty list.
    min_bytes : int
        Files smaller than this are ignored (weights are hundreds of MB).

    Returns
    -------
    list of Path
        Sorted by modification time, most recent first.
    """
    model_dir = Path(model_dir) if model_dir else None
    if model_dir is None or not model_dir.is_dir():
        return []
    found = [
        f for f in model_dir.iterdir()
        if f.is_file()
        and f.suffix.lower() not in _MODEL_SIDECAR_SUFFIXES
        and f.stat().st_size >= min_bytes
    ]
    return sorted(found, key=lambda f: f.stat().st_mtime, reverse=True)


class ModelComparisonSelector:
    """
    Interactive picker for which models the comparison benchmark should run.

    Presents a checkbox per pretrained Cellpose-SAM variant, a checkbox per
    fine-tuned model found in *default_custom_dir* (see find_cellpose_models),
    and a text area for further custom model paths (one per line) with a file
    browser. Read the choice with get_selected(), which returns a list of
    specs accepted by nuclei_segmentation.compare_nuclei_models.
    """

    def __init__(self, default_pretrained=('cpsam', 'cpsam_v2'),
                 default_custom_dir=None):
        try:
            from nuclei_segmentation import PRETRAINED_MODELS
        except Exception:
            PRETRAINED_MODELS = ('cpsam', 'cpsam_v2', 'cpdino', 'cpdino-vitb')

        self._default_dir = default_custom_dir

        self.checks = {
            name: widgets.Checkbox(
                value=(name in default_pretrained),
                description=name,
                indent=False,
                layout=widgets.Layout(width='180px'),
            )
            for name in PRETRAINED_MODELS
        }

        # Fine-tuned models found in the default directory (no extension)
        self.local_models = {
            str(path): widgets.Checkbox(
                value=False,
                description=path.name,
                indent=False,
                layout=widgets.Layout(width='320px'),
            )
            for path in find_cellpose_models(default_custom_dir)
        }

        self.custom_paths = widgets.Textarea(
            value='',
            placeholder='Further model paths, one per line '
                        '(Cellpose models have no file extension)',
            description='Other:',
            style={'description_width': '80px'},
            layout=widgets.Layout(width='620px', height='60px'),
        )

        self.browse_btn = widgets.Button(
            description='Add file...',
            layout=widgets.Layout(width='120px'),
        )
        self.browse_btn.on_click(self._on_browse)

        local_rows = list(self.local_models.values())
        local_header = (
            f'<b>Fine-tuned models</b> in {default_custom_dir}'
            if local_rows else
            f'<b>Fine-tuned models</b>: none found in {default_custom_dir}'
        )
        self.box = widgets.VBox([
            widgets.HTML('<b>Pretrained models</b>'),
            widgets.HBox(list(self.checks.values())),
            widgets.HTML(local_header),
            widgets.VBox(local_rows),
            widgets.HTML('<b>Other custom models</b>'),
            widgets.HBox([self.custom_paths, self.browse_btn]),
        ])

    def _on_browse(self, _button):
        """Append file(s) chosen from a native dialog to the custom text area."""
        try:
            from tkinter import Tk, filedialog

            root = Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            paths = filedialog.askopenfilenames(
                title='Select custom model(s)',
                initialdir=self._default_dir or os.getcwd(),
                filetypes=[('All files (Cellpose models have no extension)', '*.*'),
                           ('PyTorch weights', '*.pt')],
            )
            root.destroy()
        except Exception as exc:  # noqa: BLE001
            print(f'File dialog unavailable: {exc}')
            return

        if paths:
            existing = self.custom_paths.value.strip()
            added = '\n'.join(paths)
            self.custom_paths.value = (
                f'{existing}\n{added}' if existing else added
            )

    def get_selected(self):
        """
        Return selected model specs.

        Returns
        -------
        list
            Pretrained names for ticked boxes, followed by each non-empty custom
            path line. Pass straight to compare_nuclei_models(model_names=...).
        """
        selected = [name for name, cb in self.checks.items() if cb.value]
        selected += [path for path, cb in self.local_models.items() if cb.value]
        for line in self.custom_paths.value.splitlines():
            path = line.strip().strip('"')
            if path and path not in selected:
                selected.append(path)
        return selected

    def display(self):
        """Render the selector."""
        from IPython.display import display as _display

        _display(self.box)
