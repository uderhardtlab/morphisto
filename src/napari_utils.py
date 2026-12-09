"""Napari viewer utilities for dual-channel 3D segmentation visualization."""

import numpy as np
from typing import Optional, Union, Any, Dict

try:
    import napari
    NAPARI_AVAILABLE = True
except ImportError:
    NAPARI_AVAILABLE = False
except Exception as e:
    print(f"WARNING: Napari import failed: {e}")
    NAPARI_AVAILABLE = False


class NapariViewer:
    """Manages napari viewer for dual-channel segmentation pipeline."""

    def __init__(self):
        self.viewer = None
        self.enabled = False

    def adopt_current(self) -> bool:
        """
        Re-attach to a live napari viewer if this instance lost its reference.

        importlib.reload(napari_utils) rebuilds the module singleton with
        viewer=None, orphaning the window that an earlier cell opened. napari
        still tracks it via napari.current_viewer(), so adopt that one instead
        of creating a duplicate.

        Returns
        -------
        bool
            True if a live viewer is now held.
        """
        if not NAPARI_AVAILABLE or self.viewer is not None:
            return self.viewer is not None
        try:
            current = napari.current_viewer()
            if current is None:
                return False
            _ = current.layers  # verify the Qt widget is still alive
        except Exception:
            return False
        self.viewer = current
        self.enabled = True
        return True

    def initialize(self, title: str = "Dual-Channel 3D Segmentation",
                   force_new: bool = False, verbose: bool = True) -> bool:
        """
        Initialize napari viewer.

        Parameters
        ----------
        title : str
            Window title for the napari viewer
        force_new : bool
            If True, close existing viewer and create fresh one
        verbose : bool
            Print the start-up steps and the viewer hints (warnings always)

        Returns
        -------
        success : bool
            True if viewer was successfully initialized
        """
        if not NAPARI_AVAILABLE:
            print("WARNING: Napari not available")
            print("  Install with: pip install napari[all] PyQt5")
            print("  Pipeline will continue without 3D visualization")
            return False

        # Re-attach to a live viewer if our reference was lost (e.g. reload),
        # so force_new closes that window instead of leaving a duplicate open.
        self.adopt_current()

        # Close existing viewer if force_new or if it's stale
        if self.viewer is not None:
            try:
                # Test if viewer is still valid
                _ = self.viewer.layers
                if not force_new:
                    return True  # Viewer exists and is valid
            except RuntimeError:
                pass  # Viewer is stale, will create new one

            # Suppress vispy/napari warnings during close
            import warnings
            import sys
            import io
            import logging
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # Suppress stderr + logging from vispy/napari during close
                old_stderr = sys.stderr
                sys.stderr = io.StringIO()
                _vispy_logger = logging.getLogger('vispy')
                _napari_logger = logging.getLogger('napari')
                _old_vispy_level = _vispy_logger.level
                _old_napari_level = _napari_logger.level
                _vispy_logger.setLevel(logging.CRITICAL)
                _napari_logger.setLevel(logging.CRITICAL)
                try:
                    self.viewer.close()
                except Exception:
                    pass
                # Process pending Qt events so async callbacks fire
                # while stderr is still suppressed
                try:
                    from qtpy.QtWidgets import QApplication
                    app = QApplication.instance()
                    if app is not None:
                        app.processEvents()
                except Exception:
                    pass
                finally:
                    sys.stderr = old_stderr
                    _vispy_logger.setLevel(_old_vispy_level)
                    _napari_logger.setLevel(_old_napari_level)
            self.viewer = None
            self.enabled = False

        say = print if verbose else (lambda *args, **kwargs: None)
        try:
            say("Initializing napari 3D viewer...")

            # Check if running in Jupyter/IPython
            try:
                from IPython import get_ipython
                ipython = get_ipython()
                in_notebook = ipython is not None
            except (ImportError, NameError):
                ipython = None
                in_notebook = False

            # Enable Qt event loop in Jupyter
            if in_notebook:
                try:
                    import os
                    os.environ['QT_API'] = 'pyqt5'
                    ipython.run_line_magic('gui', 'qt')
                    say("  Qt event loop enabled for Jupyter")
                except Exception as e:
                    print(f"  Note: Could not enable Qt integration: {e}")

            # Create viewer
            self.viewer = napari.Viewer(title=title, show=True)
            self.enabled = True

            say("Napari viewer initialized successfully")
            say("  Use the slider to navigate Z-slices")
            say("  Press '2' for 2D view, '3' for 3D view")
            say("  Use eye icons to toggle layer visibility")

            return True

        except Exception as e:
            print(f"WARNING: Failed to initialize napari: {e}")
            print("  Pipeline will continue without 3D visualization")
            self.viewer = None
            self.enabled = False
            return False

    def add_image(self, data: np.ndarray, name: str, colormap: str = 'gray',
                  opacity: float = 0.5, visible: bool = True,
                  scale: Optional[tuple] = None,
                  contrast_limits: Optional[list] = None) -> bool:
        """
        Add image layer to napari viewer.

        Parameters
        ----------
        data : np.ndarray
            Image data
        name : str
            Layer name
        colormap : str
            Colormap name ('gray', 'magenta', 'green', etc.)
        opacity : float
            Layer opacity (0-1)
        visible : bool
            Whether layer is initially visible
        scale : tuple, optional
            Voxel spacing (z, y, x). E.g., (2.6, 1.0, 1.0) for 2.6x z-anisotropy

        Returns
        -------
        success : bool
            True if layer was successfully added
        """
        if not self.enabled or self.viewer is None:
            return False

        try:
            # Remove existing layer with same name
            if name in [layer.name for layer in self.viewer.layers]:
                self.viewer.layers.remove(name)

            # Ensure data is contiguous and scale matches data dimensions
            data_contiguous = np.ascontiguousarray(data)

            # Validate/fix scale to match data dimensions
            if scale is not None:
                scale = tuple(float(s) for s in scale)
                if len(scale) != data_contiguous.ndim:
                    if len(scale) > data_contiguous.ndim:
                        scale = scale[-data_contiguous.ndim:]
                    else:
                        scale = (1.0,) * (data_contiguous.ndim - len(scale)) + scale

            kwargs = dict(
                name=name,
                colormap=colormap,
                opacity=opacity,
                visible=visible,
                scale=scale
            )
            if contrast_limits is not None:
                kwargs['contrast_limits'] = contrast_limits

            self.viewer.add_image(data_contiguous, **kwargs)

            print(f"  Added image layer: '{name}' (colormap={colormap})")
            return True

        except Exception as e:
            print(f"  WARNING: Failed to add image layer '{name}': {e}")
            return False

    def add_labels(self, data: np.ndarray, name: str, opacity: float = 0.7,
                   visible: bool = True, scale: Optional[tuple] = None) -> bool:
        """
        Add labels layer to napari viewer.

        Parameters
        ----------
        data : np.ndarray
            Label data
        name : str
            Layer name
        opacity : float
            Layer opacity (0-1)
        visible : bool
            Whether layer is initially visible
        scale : tuple, optional
            Voxel spacing (z, y, x). E.g., (2.6, 1.0, 1.0) for 2.6x z-anisotropy

        Returns
        -------
        success : bool
            True if layer was successfully added
        """
        if not self.enabled or self.viewer is None:
            return False

        try:
            # Remove existing layer with same name
            if name in [layer.name for layer in self.viewer.layers]:
                self.viewer.layers.remove(name)

            # Ensure data is contiguous and scale matches data dimensions
            data_contiguous = np.ascontiguousarray(data)

            # Validate/fix scale to match data dimensions
            if scale is not None:
                scale = tuple(float(s) for s in scale)
                if len(scale) != data_contiguous.ndim:
                    # Truncate or pad scale to match data ndim
                    if len(scale) > data_contiguous.ndim:
                        scale = scale[-data_contiguous.ndim:]
                    else:
                        scale = (1.0,) * (data_contiguous.ndim - len(scale)) + scale

            layer = self.viewer.add_labels(
                data_contiguous,
                name=name,
                opacity=opacity,
                visible=visible,
                scale=scale
            )
            # Set default brush size to 2 for precise editing
            layer.brush_size = 2

            # Workaround for napari thumbnail bug with 3D labels:
            # Disable thumbnail updates to prevent RuntimeError in _update_thumbnail
            if data_contiguous.ndim == 3:
                layer._update_thumbnail = lambda: None

            print(f"  Added labels layer: '{name}' ({data_contiguous.max()} objects)")
            return True

        except Exception as e:
            print(f"  WARNING: Failed to add labels layer '{name}': {e}")
            return False

    def add_points(self, data: Optional[np.ndarray] = None, name: str = 'Points',
                   size: float = 3.0, face_color: str = 'red', visible: bool = True,
                   scale: Optional[tuple] = None) -> bool:
        """
        Add points layer to napari viewer.

        Parameters
        ----------
        data : np.ndarray, optional
            Point coordinates, shape (N, ndim). If None, creates empty layer.
        name : str
            Layer name
        size : float
            Point size
        face_color : str
            Point color
        visible : bool
            Whether layer is initially visible
        scale : tuple, optional
            Voxel spacing (z, y, x). E.g., (2.6, 1.0, 1.0) for 2.6x z-anisotropy

        Returns
        -------
        success : bool
            True if layer was successfully added
        """
        if not self.enabled or self.viewer is None:
            return False

        try:
            # Remove existing layer with same name
            if name in [layer.name for layer in self.viewer.layers]:
                self.viewer.layers.remove(name)

            # Create empty array if no data provided
            if data is None:
                data = np.empty((0, 3))

            self.viewer.add_points(
                data,
                name=name,
                size=size,
                face_color=face_color,
                visible=visible,
                scale=scale
            )

            n_points = len(data) if data.size > 0 else 0
            print(f"  Added points layer: '{name}' ({n_points} points)")
            return True

        except Exception as e:
            print(f"  WARNING: Failed to add points layer '{name}': {e}")
            return False

    def toggle_layer_visibility(self, name: str, visible: Optional[bool] = None) -> bool:
        """
        Toggle or set layer visibility.

        Parameters
        ----------
        name : str
            Layer name
        visible : bool, optional
            Visibility state to set (None to toggle)

        Returns
        -------
        success : bool
            True if operation succeeded
        """
        if not self.enabled or self.viewer is None:
            return False

        try:
            layer_names = [layer.name for layer in self.viewer.layers]
            if name not in layer_names:
                return False

            layer = self.viewer.layers[name]

            if visible is None:
                layer.visible = not layer.visible
            else:
                layer.visible = visible

            return True

        except Exception as e:
            print(f"  WARNING: Failed to toggle layer '{name}': {e}")
            return False

    def show_final_results(self, final_layer_name: str = 'Final Segmentation') -> None:
        """
        Configure viewer to highlight final results.

        Parameters
        ----------
        final_layer_name : str
            Name of the final segmentation layer to highlight
        """
        if not self.enabled or self.viewer is None:
            return

        try:
            # Hide intermediate segmentation layers
            for layer in self.viewer.layers:
                if 'Segmentation' in layer.name or 'Labels' in layer.name:
                    layer.visible = False

            # Show final results
            if final_layer_name in [layer.name for layer in self.viewer.layers]:
                self.viewer.layers[final_layer_name].visible = True
                print(f"\nHighlighted final results: '{final_layer_name}'")

        except Exception as e:
            print(f"WARNING: Failed to configure final results view: {e}")

    def get_labels_layer_data(self, name: str) -> Optional[np.ndarray]:
        """
        Retrieve label data from a napari labels layer.

        Used to extract user-corrected segmentation masks after manual editing
        in the napari viewer using paint/erase tools.

        Parameters
        ----------
        name : str
            Name of the labels layer to retrieve

        Returns
        -------
        data : np.ndarray or None
            Label array from the layer, or None if layer not found
        """
        if not self.enabled or self.viewer is None:
            print("WARNING: Napari viewer not available")
            return None

        try:
            layer_names = [layer.name for layer in self.viewer.layers]
            if name not in layer_names:
                print(f"WARNING: Layer '{name}' not found")
                print(f"  Available layers: {layer_names}")
                return None

            layer = self.viewer.layers[name]

            # Verify it's a labels layer
            if not hasattr(layer, 'data') or layer._type_string != 'labels':
                print(f"WARNING: Layer '{name}' is not a labels layer")
                return None

            # Return a copy to avoid modifying the viewer's data
            return layer.data.copy()

        except Exception as e:
            print(f"WARNING: Failed to get labels from '{name}': {e}")
            return None

    def get_points_data(self, name: str) -> Optional[np.ndarray]:
        """
        Retrieve point data from a napari points layer.

        Used to get user-marked points (e.g., for selecting problem cells).

        Parameters
        ----------
        name : str
            Name of the points layer to retrieve

        Returns
        -------
        data : np.ndarray or None
            Point coordinates (N, 3), or None if layer not found
        """
        if not self.enabled or self.viewer is None:
            print("WARNING: Napari viewer not available")
            return None

        try:
            layer_names = [layer.name for layer in self.viewer.layers]
            if name not in layer_names:
                print(f"WARNING: Layer '{name}' not found")
                print(f"  Available layers: {layer_names}")
                return None

            layer = self.viewer.layers[name]

            # Verify it's a points layer
            if not hasattr(layer, 'data') or layer._type_string != 'points':
                print(f"WARNING: Layer '{name}' is not a points layer")
                return None

            # Return a copy
            return layer.data.copy()

        except Exception as e:
            print(f"WARNING: Failed to get points from '{name}': {e}")
            return None

    def get_layer_names(self, layer_type: Optional[str] = None) -> list:
        """
        Get names of all layers, optionally filtered by type.

        Parameters
        ----------
        layer_type : str, optional
            Filter by layer type: 'image', 'labels', 'points', or None for all

        Returns
        -------
        names : list of str
            Layer names matching the filter
        """
        if not self.enabled or self.viewer is None:
            return []

        try:
            names = []
            for layer in self.viewer.layers:
                if layer_type is None:
                    names.append(layer.name)
                elif layer._type_string == layer_type:
                    names.append(layer.name)
            return names

        except Exception as e:
            print(f"WARNING: Failed to get layer names: {e}")
            return []

    def refresh_labels_layer(self, name: str, data: np.ndarray) -> bool:
        """
        Update an existing labels layer with new data.

        Used to refresh display after re-segmentation with fine-tuned model.

        Parameters
        ----------
        name : str
            Name of the labels layer to update
        data : np.ndarray
            New label data

        Returns
        -------
        success : bool
            True if layer was updated successfully
        """
        if not self.enabled or self.viewer is None:
            return False

        try:
            layer_names = [layer.name for layer in self.viewer.layers]
            if name not in layer_names:
                print(f"WARNING: Layer '{name}' not found, creating new layer")
                return self.add_labels(data, name)

            layer = self.viewer.layers[name]

            if layer._type_string != 'labels':
                print(f"WARNING: Layer '{name}' is not a labels layer")
                return False

            layer.data = data
            print(f"  Updated labels layer: '{name}' ({data.max()} objects)")
            return True

        except Exception as e:
            print(f"WARNING: Failed to refresh labels layer '{name}': {e}")
            return False


# Global viewer instance
_viewer = NapariViewer()


def init_viewer(title: str = "Dual-Channel 3D Segmentation",
                force_new: bool = False, verbose: bool = True) -> bool:
    """
    Initialize the global napari viewer.

    Parameters
    ----------
    title : str
        Window title
    force_new : bool
        If True, close existing viewer and create fresh one
    verbose : bool
        Print the start-up steps and the viewer hints (warnings always)

    Returns
    -------
    success : bool
        True if successful
    """
    return _viewer.initialize(title, force_new=force_new, verbose=verbose)


def add_image_layer(data: np.ndarray, name: str, colormap: str = 'gray',
                    opacity: float = 0.5, visible: bool = True,
                    scale: Optional[tuple] = None,
                    contrast_limits: Optional[list] = None) -> bool:
    """Add image layer to viewer."""
    return _viewer.add_image(data, name, colormap, opacity, visible, scale,
                             contrast_limits)


def add_labels_layer(data: np.ndarray, name: str, opacity: float = 0.7,
                     visible: bool = True, scale: Optional[tuple] = None) -> bool:
    """Add labels layer to viewer."""
    return _viewer.add_labels(data, name, opacity, visible, scale)


def add_points_layer(data: Optional[np.ndarray] = None, name: str = 'Points',
                     size: float = 3.0, face_color: str = 'red',
                     visible: bool = True, scale: Optional[tuple] = None) -> bool:
    """Add points layer to viewer. Creates empty layer if data is None."""
    return _viewer.add_points(data, name, size, face_color, visible, scale)


def toggle_visibility(name: str, visible: Optional[bool] = None) -> bool:
    """Toggle or set layer visibility."""
    return _viewer.toggle_layer_visibility(name, visible)


def show_final(final_layer_name: str = 'Final Segmentation') -> None:
    """Highlight final results."""
    _viewer.show_final_results(final_layer_name)


def is_available() -> bool:
    """Check if napari is available and initialized."""
    # Re-attach to the live viewer if the singleton was reset by a reload.
    if _viewer.viewer is None:
        _viewer.adopt_current()
    if not _viewer.enabled or _viewer.viewer is None:
        return False
    # Check if the Qt backend is still alive
    try:
        # Accessing layers will fail if Qt widget was deleted
        _ = len(_viewer.viewer.layers)
        return True
    except RuntimeError as e:
        if 'C++' in str(e) and 'deleted' in str(e):
            # Qt widget was closed/deleted - reset viewer state
            _viewer.viewer = None
            print("Note: Napari viewer was closed. Create a new viewer.")
            return False
        raise


def calculate_napari_scales(anisotropy: float,
                            resample_to_isotropic: bool) -> tuple:
    """
    Calculate appropriate napari scales for raw and processed images.

    Parameters
    ----------
    anisotropy : float
        Z/XY voxel size ratio
    resample_to_isotropic : bool
        Whether isotropic resampling will be performed

    Returns
    -------
    raw_scale : tuple
        Scale for raw images (z, y, x)
    processed_scale : tuple
        Scale for processed/segmented images (z, y, x)
    """
    raw_scale = (anisotropy, 1.0, 1.0)
    processed_scale = (1.0, 1.0, 1.0) if resample_to_isotropic else raw_scale

    print(f"Napari scales configured:")
    print(f"  Raw images: {raw_scale}")
    print(f"  Processed/segmented: {processed_scale}")

    return raw_scale, processed_scale


def get_labels_layer_data(name: str) -> Optional[np.ndarray]:
    """
    Get label data from a napari labels layer.

    Parameters
    ----------
    name : str
        Name of the labels layer

    Returns
    -------
    data : np.ndarray or None
        Label array, or None if not found
    """
    return _viewer.get_labels_layer_data(name)


def get_layer_names(layer_type: Optional[str] = None) -> list:
    """
    Get names of layers in the viewer.

    Parameters
    ----------
    layer_type : str, optional
        Filter by type: 'image', 'labels', 'points'

    Returns
    -------
    names : list of str
        Layer names
    """
    return _viewer.get_layer_names(layer_type)


def refresh_labels_layer(name: str, data: np.ndarray) -> bool:
    """
    Update an existing labels layer with new data.

    Parameters
    ----------
    name : str
        Layer name
    data : np.ndarray
        New label data

    Returns
    -------
    success : bool
        True if updated successfully
    """
    return _viewer.refresh_labels_layer(name, data)


def get_points_data(name: str) -> Optional[np.ndarray]:
    """
    Get point coordinates from a napari points layer.

    Parameters
    ----------
    name : str
        Name of the points layer

    Returns
    -------
    data : np.ndarray or None
        Point coordinates (N, 3), or None if not found
    """
    return _viewer.get_points_data(name)


def get_viewer():
    """
    Get the napari viewer instance.

    Returns
    -------
    viewer : napari.Viewer or None
        The viewer instance, or None if not initialized or closed
    """
    if not is_available():
        return None
    return _viewer.viewer


# -----------------------------------------------------------------------------
# Gesture Control Integration
# -----------------------------------------------------------------------------

_gesture_controller = None


def enable_gesture_control(config=None):
    """
    Enable gesture control for the active napari viewer.

    Uses MediaPipe hand tracking to control camera pan, zoom, rotation,
    and Z-slice navigation through hand gestures.

    Parameters
    ----------
    config : GestureControlConfig, optional
        Configuration object. Uses defaults if not provided.

    Returns
    -------
    success : bool
        True if gesture control was enabled successfully

    Notes
    -----
    Requires: pip install mediapipe opencv-python

    Gesture Reference:
    - Open Palm: Pause/Resume tracking
    - Closed Fist: Reset view
    - Pointing Up: Z-slice navigation mode
    - Victory (V): Toggle 2D/3D view
    - Thumbs Up/Down: Cycle layer visibility
    """
    global _gesture_controller

    if not is_available():
        print("WARNING: napari viewer not available")
        return False

    try:
        from .gesture_control import GestureController, GestureControlConfig

        if config is None:
            config = GestureControlConfig()

        viewer = get_viewer()
        _gesture_controller = GestureController(viewer, config)
        success = _gesture_controller.start()

        if success:
            print("Gesture control enabled")
            print("  Open palm = Pause | Closed fist = Reset view")
            print("  Point up = Z-slice navigation")
            print("  Victory = Toggle 2D/3D")

        return success

    except ImportError as e:
        print(f"WARNING: Gesture control requires mediapipe: {e}")
        print("  Install with: pip install mediapipe opencv-python")
        return False
    except Exception as e:
        print(f"WARNING: Failed to enable gesture control: {e}")
        return False


def disable_gesture_control():
    """
    Stop and cleanup gesture control.
    """
    global _gesture_controller

    if _gesture_controller is not None:
        _gesture_controller.stop()
        _gesture_controller = None
        print("Gesture control disabled")


def get_gesture_controller():
    """
    Get the active gesture controller instance.

    Returns
    -------
    controller : GestureController or None
        The active controller, or None if not enabled
    """
    return _gesture_controller


def add_model_comparison_layers(image: np.ndarray,
                                results: Dict[str, Dict],
                                scale: Optional[tuple] = None,
                                title: str = 'Model Comparison',
                                force_new: bool = True) -> int:
    """
    Load a comparison crop and each model's labels into napari for overlay.

    The crop is added as a grayscale image; each successful model becomes its
    own Labels layer sharing the same scale, so they register spatially and can
    be toggled on and off to compare. The first model layer is shown, the rest
    are added hidden.

    Parameters
    ----------
    image : np.ndarray
        The crop passed to compare_nuclei_models, (Z, Y, X) or (Y, X).
    results : dict
        Output of nuclei_segmentation.compare_nuclei_models, mapping model name
        to {'labels', 'n_objects', 'seconds', 'error', ...}.
    scale : tuple, optional
        Per-axis voxel scale (e.g. napari_scale_raw). Applied to every layer.
    title : str
        Viewer window title.
    force_new : bool
        If True, open a fresh viewer rather than reusing the current one.

    Returns
    -------
    int
        Number of label layers added.
    """
    if not init_viewer(title=title, force_new=force_new):
        print("Napari not available; cannot load comparison layers.")
        return 0

    add_image_layer(image, name='Nuclei crop', colormap='gray',
                    opacity=1.0, visible=True, scale=scale)

    n_added = 0
    for name, result in results.items():
        labels = result.get('labels')
        if labels is None:
            print(f"  Skipping '{name}' (no labels: {result.get('error')})")
            continue
        layer_name = f"{name} ({result.get('n_objects', int(labels.max()))})"
        add_labels_layer(labels, name=layer_name, opacity=0.6,
                         visible=(n_added == 0), scale=scale)
        n_added += 1

    print(f"Loaded {n_added} label layer(s) into napari. "
          f"Toggle layer visibility to overlay/compare.")
    return n_added
