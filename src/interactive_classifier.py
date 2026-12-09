"""Interactive cell classifier for napari-based marker channel classification.

Classifies nuclear segmentation labels based on the signal of one or more
marker volumes (intensity channels and/or binary masks from other
channels): staining overlapping the nucleus and staining surrounding it.
Every marker contributes the same feature set (nuclear, ring and centroid-
sphere statistics, local background and contrast to it, and the signal in
the nucleus' own territory); with several markers the vectors are
concatenated and the feature names carry a ``<marker>:`` prefix.  Nucleus
shape features follow once, unprefixed.

Workflow:
1. Load nuclear labels + marker volume(s)
2. User selects positive/negative cells via keyboard (p/n/u)
3. Extract intensity features (nuclear + ring around nucleus)
4. Train RandomForestClassifier on user selections
5. Predict all remaining cells
6. Iterative refinement: review uncertain cells, retrain
7. Export classified labels
"""

import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, List, Any, Union
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from concurrent.futures import ThreadPoolExecutor
import json
import os
import threading
import tifffile

import centroid_spheres
import class_colors
import label_split
from channel_expression import ChannelSpec, load_specs, parse_channel_specs
from nucleus_territory import territory_map


def _parallel_unique_labels(labels: np.ndarray, n_workers: int = None) -> np.ndarray:
    """
    Find unique labels in parallel by chunking along Z axis.

    Much faster than np.unique for large 3D label arrays.
    """
    if n_workers is None:
        n_workers = min(os.cpu_count() or 8, labels.shape[0])

    # For small arrays, just use numpy
    if labels.size < 10_000_000 or labels.shape[0] < n_workers:
        unique = np.unique(labels)
        return unique[unique > 0]

    # Split along Z axis
    chunk_size = max(1, labels.shape[0] // n_workers)
    chunks = []
    for i in range(0, labels.shape[0], chunk_size):
        chunks.append(labels[i:i + chunk_size])

    def get_unique(chunk):
        return set(chunk.ravel())

    # Process chunks in parallel
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        unique_sets = list(executor.map(get_unique, chunks))

    # Merge all unique values
    all_unique = set().union(*unique_sets)
    all_unique.discard(0)  # Remove background

    return np.array(sorted(all_unique), dtype=labels.dtype)

try:
    import napari
    NAPARI_AVAILABLE = True
except ImportError:
    NAPARI_AVAILABLE = False

try:
    import ipywidgets as widgets
    from IPython.display import display
    WIDGETS_AVAILABLE = True
except ImportError:
    WIDGETS_AVAILABLE = False


# Class labels for annotations
CLASS_POSITIVE = 1
CLASS_NEGATIVE = 2
CLASS_UNASSIGNED = 0


@dataclass
class ClassifierConfig:
    """Configuration for interactive cell classifier."""
    ring_radius_um: float = 2.0
    background_um: float = 4.0  # Background shell: from the ring out by this much
    centroid_radius_um: float = 2.5  # Radius of the sphere at the centroid
    centroid_z_radius_um: Optional[float] = None  # Its radius along Z; None: round
    cell_view: str = 'labels'  # A cell in the viewer: 'labels' (mask) or 'spheres'
    feature_mode: str = 'ring'  # 'ring', 'centroid', or 'both'
    n_estimators: int = 100
    min_samples_per_class: int = 5
    uncertainty_threshold: float = 0.3
    random_state: int = 42


# Feature names for each mode
RING_FEATURES = [
    'nuc_mean', 'nuc_max', 'nuc_std', 'nuc_p25', 'nuc_p75',
    'ring_mean', 'ring_max', 'ring_std', 'ring_p25', 'ring_p75',
    'ring_area', 'ratio'
]

CENTROID_FEATURES = [
    'nuc_mean', 'nuc_max', 'nuc_std', 'nuc_p25', 'nuc_p75',
    'sphere_mean', 'sphere_max', 'sphere_std', 'sphere_p25', 'sphere_p75',
    'sphere_area', 'sphere_ratio'
]

# Signal statistics of the centroid sphere alone -- nothing from the mask
# outline; what 'Centroids' classifies on by default
SPHERE_STATS = ['sphere_mean', 'sphere_max', 'sphere_std', 'sphere_p25', 'sphere_p75']

# Region choices: what is measured -- the nucleus mask and a ring around it,
# the sphere at the centroid, or both
REGION_OPTIONS = [('Mask + ring', 'ring'), ('Sphere', 'centroid'), ('Both', 'both')]

# Cells shown as centroid spheres (config.cell_view == 'spheres'): outlines
# carrying the nucleus ids
SPHERES_LAYER = 'centroid_spheres'
# Sphere view: the class of every nucleus also on its mask, for inspection
NUCLEI_CLASSES_LAYER = 'nuclei_classes'
_CLASS_COLORS = {None: 'transparent', 0: 'transparent',
                 1: class_colors.POSITIVE_RGBA, 2: class_colors.NEGATIVE_RGBA}


def _class_colormap() -> 'DirectLabelColormap':
    """Class values (1 positive, 2 negative) in the class colours."""
    from napari.utils import DirectLabelColormap

    return DirectLabelColormap(color_dict=_CLASS_COLORS)

ALL_FEATURES = [
    'nuc_mean', 'nuc_max', 'nuc_std', 'nuc_p25', 'nuc_p75',
    'ring_mean', 'ring_max', 'ring_std', 'ring_p25', 'ring_p75',
    'ring_area', 'ratio',
    'sphere_mean', 'sphere_max', 'sphere_std', 'sphere_p25', 'sphere_p75',
    'sphere_area', 'sphere_ratio'
]

# Per marker, every mode: background level, nucleus and ring contrast to it
BACKGROUND_FEATURES = ['bg_level', 'bg_nuc_contrast', 'bg_ring_contrast']

# Per marker, every mode: the signal in the nucleus' own territory (voxels
# nearer to it than to any other nucleus) -- contrast to the background in
# shells from the nuclear surface, and how evenly it surrounds the nucleus
SHELL_EDGES_UM = (0.0, 1.0, 2.0, 3.0, 5.0)
TERRITORY_FEATURES = [f'shell_{a:g}_{b:g}um'
                      for a, b in zip(SHELL_EDGES_UM, SHELL_EDGES_UM[1:])]
TERRITORY_FEATURES += ['sector_coverage', 'polarity']
N_SECTORS = 8

# Once per nucleus, every mode (marker-independent)
SHAPE_FEATURES = ['shape_volume_um3', 'shape_major_um', 'shape_elongation',
                  'shape_flatness', 'shape_sphericity']


def feature_group(name: str) -> str:
    """'shape', 'background', 'territory' or 'region' (nuclear, ring and
    sphere statistics)."""
    base = name.split(':')[-1]
    if base in SHAPE_FEATURES:
        return 'shape'
    if base in BACKGROUND_FEATURES:
        return 'background'
    if base in TERRITORY_FEATURES:
        return 'territory'
    return 'region'


def _contrast(value: float, reference: float) -> float:
    """(value - reference) / (|value| + |reference|): -1..1, scale-free."""
    total = abs(value) + abs(reference)
    return (value - reference) / total if total > 0 else 0.0


def _sector_coverage(excess: np.ndarray, sector: np.ndarray) -> float:
    """Fraction of the occupied direction sectors whose mean *excess* is at
    least half the largest: 1 for an even surround, 0 without signal."""
    counts = np.bincount(sector, minlength=N_SECTORS)
    sums = np.bincount(sector, weights=excess, minlength=N_SECTORS)
    means = sums[counts > 0] / counts[counts > 0]
    if means.size == 0 or means.max() <= 0:
        return 0.0
    return float((means >= 0.5 * means.max()).mean())


def _polarity(excess: np.ndarray, unit: np.ndarray) -> float:
    """Length of the *excess*-weighted mean of the *unit* directions: 0 for
    an even surround (or no signal), 1 for all signal on one side."""
    total = excess.sum()
    return float(np.linalg.norm(excess @ unit) / total) if total > 0 else 0.0


class InteractiveCellClassifier:
    """Interactive classifier for cell phenotyping based on marker signal."""

    def __init__(
        self,
        viewer: 'napari.Viewer',
        labels: np.ndarray,
        marker: Union[np.ndarray, Dict[str, np.ndarray], List[np.ndarray]],
        voxel_spacing: Tuple[float, float, float],
        config: Optional[ClassifierConfig] = None,
        context_image: Optional[np.ndarray] = None
    ):
        """
        Initialize the interactive classifier.

        Parameters
        ----------
        viewer : napari.Viewer
            The napari viewer instance
        labels : np.ndarray
            Nuclear segmentation labels (3D)
        marker : np.ndarray, dict or list of np.ndarray
            Marker volume(s) shaped like *labels*: one array, a
            ``{name: array}`` mapping or a list.  Boolean masks are used as
            0/1 signals, so their statistics are coverage fractions.
        voxel_spacing : tuple
            Voxel spacing in microns (z, y, x)
        config : ClassifierConfig, optional
            Configuration parameters
        context_image : np.ndarray, optional
            Optional context image to display (e.g., nuclei channel)
        """
        self.viewer = viewer
        self.labels = labels
        self.markers = self._normalise_markers(marker, labels.shape)
        # First marker: display / single-marker compatibility
        self.marker = next(iter(self.markers.values()))
        self.voxel_spacing = voxel_spacing
        self.config = config or ClassifierConfig()
        self.context_image = context_image

        # Internal state
        self._annotations: Dict[int, int] = {}  # label_id -> class
        self._predictions: Dict[int, float] = {}  # label_id -> probability
        self._features_cache: Dict[int, np.ndarray] = {}
        self._classifier: Optional[RandomForestClassifier] = None
        self._scaler: Optional[StandardScaler] = None
        self._keybindings_active = False
        self._bbox_slices: Optional[List] = None  # Bounding boxes from find_objects
        self._all_nuclei_mask: Optional[np.ndarray] = None  # Pre-computed mask
        # (reach um, owner, distance) of the nucleus territories, built on demand
        self._territory_maps: Optional[Tuple[float, np.ndarray, np.ndarray]] = None
        self._territory_lock = threading.Lock()
        # ((radius, z radius), spheres painted with their nucleus ids), see
        # display_labels
        self._sphere_labels: Optional[Tuple[Tuple, np.ndarray]] = None
        # Blind test set (see classifier_test_set): never trained on
        self._test_ids: List[int] = []
        self._test_calls: Dict[int, int] = {}

        # Get all unique labels (excluding background) - parallel for speed
        self._all_labels = _parallel_unique_labels(labels).tolist()
        print(f"Found {len(self._all_labels)} cells to classify")

        # Compute label centroids for visualization
        self._centroids = self._compute_centroids()

        # Pre-compute bounding boxes for efficient feature extraction
        self._precompute_bounding_boxes()

    def forget_label(self, lid: int) -> None:
        """Remove all classifier state for a single label.

        Parameters
        ----------
        lid : int
            Label ID to forget.
        """
        self._annotations.pop(lid, None)
        self._predictions.pop(lid, None)
        self._centroids.pop(lid, None)
        for key in (lid, ('bg', lid), ('territory', lid), ('shape', lid)):
            self._features_cache.pop(key, None)
        if lid in self._all_labels:
            self._all_labels.remove(lid)
        getattr(self, '_test_calls', {}).pop(lid, None)
        if lid in getattr(self, '_test_ids', ()):
            self._test_ids.remove(lid)

    def get_label_class(self, lid: int) -> str:
        """Return the class string for a label.

        Parameters
        ----------
        lid : int
            Label ID.

        Returns
        -------
        cls : str
            ``'positive'``, ``'negative'``, or ``'unclassified'``.
        """
        if lid in self._annotations:
            return 'positive' if self._annotations[lid] == 1 else 'negative'
        if lid in self._predictions:
            return 'positive' if self._predictions[lid] >= 0.5 else 'negative'
        return 'unclassified'

    def reconcile_with_labels(
        self, labels: Optional[np.ndarray] = None
    ) -> set:
        """Synchronize classifier state with the current label volume.

        Removes annotations, predictions, centroids, and feature caches
        for labels that no longer exist.  Discovers labels that are new
        in the volume and registers them (unclassified).

        Parameters
        ----------
        labels : np.ndarray, optional
            If provided, ``self.labels`` is updated to this array first.

        Returns
        -------
        valid : set
            Set of label IDs currently present in the volume.
        """
        if labels is not None:
            self.labels = labels

        valid = set(
            _parallel_unique_labels(self.labels).tolist()
        )
        current = set(self._all_labels)

        # Prune dead labels
        dead = current - valid
        for lid in dead:
            self.forget_label(lid)

        # Register new labels
        new = valid - current
        if new:
            new_sorted = sorted(new)
            self._all_labels.extend(new_sorted)
            # Compute centroids for new labels within their bboxes
            com_list = ndimage.center_of_mass(
                self.labels > 0, self.labels, new_sorted
            )
            for lid, com in zip(new_sorted, com_list):
                self._centroids[int(lid)] = np.array(com)

        if dead or new:
            self._bbox_slices = None
            self._all_nuclei_mask = None
            self._territory_maps = None
            self._sphere_labels = None
            self._nuclei_class_lut = None

        return valid

    def save_checkpoint(self, checkpoint_dir) -> None:
        """Save current labels and classification state to disk.

        Parameters
        ----------
        checkpoint_dir : str or Path
            Directory where checkpoint files are written.
        """
        import pandas as pd
        from pathlib import Path

        ckpt_dir = Path(checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        np.save(ckpt_dir / '_checkpoint_nuclei.npy', self.labels)

        rows = []
        for lid in self._all_labels:
            ann = self._annotations.get(lid)
            prob = self._predictions.get(lid)
            rows.append({
                'label_id': lid,
                'class': (
                    'positive' if ann == 1
                    else ('negative' if ann == 2 else 'unclassified')
                ),
                'probability': (
                    prob if prob is not None
                    else (1.0 if ann == 1
                          else (0.0 if ann == 2 else None))
                ),
                'source': (
                    'annotation' if ann
                    else ('prediction' if prob is not None
                          else 'unclassified')
                ),
            })
        pd.DataFrame(rows).to_csv(
            ckpt_dir / '_checkpoint_classification.csv', index=False
        )
        print(
            f"Checkpoint saved: {len(self._all_labels)} labels"
        )

    def _precompute_bounding_boxes(self) -> None:
        """Pre-compute bounding boxes for all labels using find_objects."""
        print("Pre-computing bounding boxes...")
        self._bbox_slices = ndimage.find_objects(self.labels)
        # Pre-compute all nuclei mask (used for ring computation)
        self._all_nuclei_mask = self.labels > 0
        print(f"  Computed {len(self._bbox_slices)} bounding boxes")

    def setup_layers(self) -> None:
        """Add napari layers for visualization and interaction."""
        scale = self.voxel_spacing

        # Remove existing layers if present
        layer_names = ['context', 'marker', 'nuclei', SPHERES_LAYER, 'cell_mask',
                       'positive_points', 'negative_points', 'predictions',
                       NUCLEI_CLASSES_LAYER]
        for name in layer_names:
            if name in self.viewer.layers:
                self.viewer.layers.remove(name)

        # Marker layer is added by the notebook (as binary_mask and/or
        # intensity) -- setup_layers only adds nuclei + annotation layers.

        # Add nuclear labels (for reference, not for clicking)
        self.viewer.add_labels(
            self.labels,
            name='nuclei',
            scale=scale,
            opacity=0.3
        )
        # Cells as centroid spheres: outlines, so the signal inside stays
        # visible; points and picks go to them.  The masks stay, hidden.
        if self.config.cell_view == 'spheres':
            self.viewer.layers['nuclei'].visible = False
            spheres = self.viewer.add_labels(self.sphere_labels(), name=SPHERES_LAYER,
                                             scale=scale, opacity=0.8)
            spheres.contour = 1

        # Point layer for POSITIVE selections (red, the class colour)
        self._positive_points = self.viewer.add_points(
            np.empty((0, 3)),
            name='positive_points',
            scale=scale,
            size=3,
            face_color=np.array(class_colors.POSITIVE_RGBA),
            border_color='white',
            border_width=0.5,
            symbol='disc'
        )

        # Point layer for NEGATIVE selections (grey)
        self._negative_points = self.viewer.add_points(
            np.empty((0, 3)),
            name='negative_points',
            scale=scale,
            size=3,
            face_color=np.array(class_colors.NEGATIVE_RGBA),
            border_color='white',
            border_width=0.5,
            symbol='disc'
        )

        # Create empty predictions array
        predictions = np.zeros_like(self.labels, dtype=np.uint8)
        self.viewer.add_labels(
            predictions,
            name='predictions',
            scale=scale,
            opacity=0.5,
            visible=False,
            colormap=_class_colormap(),     # red positive, grey negative
        )
        self._nuclei_class_lut = None
        self._show_classes_on_nuclei(self._class_lut())

        # Setup keybindings
        self._setup_keybindings()

        print("\nLayers added to napari viewer:")
        print("  - context: Intensity channel")
        print("  - nuclei: Nuclear instance labels")
        print("  - positive_points: Add points for POSITIVE (red)")
        print("  - negative_points: Add points for NEGATIVE (grey)")
        print("\nWorkflow:")
        print("  1. Place points on nuclei, then re-run Sync + Train cells")
        print("  2. Predict, review, classify corrections")
        print("  3. Re-run Sync + Train to retrain with corrections")
        print("\nKeybindings: Q/W = Scroll Z slices")

    def _setup_keybindings(self) -> None:
        """Bind keyboard shortcuts for annotation and navigation."""
        if self._keybindings_active:
            return

        @self.viewer.bind_key('q', overwrite=True)
        def scroll_z_down(viewer):
            """Scroll Z down (towards slice 0)."""
            dims = viewer.dims
            current_z = dims.current_step[0]
            if current_z > 0:
                new_step = list(dims.current_step)
                new_step[0] = current_z - 1
                dims.current_step = tuple(new_step)

        @self.viewer.bind_key('w', overwrite=True)
        def scroll_z_up(viewer):
            """Scroll Z up (towards last slice)."""
            dims = viewer.dims
            current_z = dims.current_step[0]
            max_z = dims.range[0][1] - 1
            if current_z < max_z:
                new_step = list(dims.current_step)
                new_step[0] = current_z + 1
                dims.current_step = tuple(new_step)

        self._keybindings_active = True

    def _compute_centroids(self) -> Dict[int, np.ndarray]:
        """Compute centroid for each label using single-pass algorithm."""
        # Use ndimage.center_of_mass for all labels at once - much faster
        com_list = ndimage.center_of_mass(
            np.ones_like(self.labels),
            labels=self.labels,
            index=self._all_labels
        )
        centroids = {
            int(label_id): np.array(com)
            for label_id, com in zip(self._all_labels, com_list)
        }
        return centroids

    def _ring_mask(self, nucleus: np.ndarray, occupied: np.ndarray) -> np.ndarray:
        """Ring around *nucleus*: the voxels within the ring ellipsoid of it
        that no nucleus (*occupied*) covers.

        The ellipsoid has the ring radius rounded to whole voxels per axis (at
        least 1).  The distance transform weights axis i by L / r_i, with L the
        least common multiple of the radii: the ellipsoid becomes the ball of
        radius L and every squared distance an integer, so the boundary is
        exact.  Same mask as dilating with the ellipsoid, ~13x faster.
        """
        radii = [max(1, int(round(self.config.ring_radius_um / v)))
                 for v in self.voxel_spacing]
        unit = int(np.lcm.reduce(radii))
        dist = ndimage.distance_transform_edt(
            ~nucleus, sampling=[unit / r for r in radii])
        return (dist <= unit) & ~occupied

    # ------------------------------------------------------------------
    # Markers and feature names
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise_markers(marker, shape) -> Dict[str, np.ndarray]:
        """Coerce the *marker* argument to an ordered ``{name: array}``."""
        if isinstance(marker, dict):
            items = list(marker.items())
        elif isinstance(marker, np.ndarray):
            items = [('marker', marker)]
        else:
            items = [(f'marker{i}', m) for i, m in enumerate(marker)]
        if not items:
            raise ValueError("At least one marker volume is required")
        out: Dict[str, np.ndarray] = {}
        for name, arr in items:
            arr = np.asarray(arr)
            if arr.shape != tuple(shape):
                raise ValueError(
                    f"Marker '{name}' shape {arr.shape} != labels shape {tuple(shape)}")
            if arr.dtype == bool:
                arr = arr.astype(np.float32)
            out[str(name)] = arr
        return out

    @property
    def marker_names(self) -> List[str]:
        return list(self.markers.keys())

    def feature_names(self, feature_mode: str = None) -> List[str]:
        """Feature names for *feature_mode*, in extraction order.

        Per marker the region statistics of the mode, then the background and
        territory features; the shape features close the list.  One marker keeps the
        plain names (``nuc_mean`` ...) so sessions saved before multi-marker
        support still load; several markers get ``<marker>:<feature>`` names,
        marker-major.
        """
        mode = feature_mode or self.config.feature_mode
        if mode == 'ring':
            base = RING_FEATURES
        elif mode == 'centroid':
            base = CENTROID_FEATURES
        else:
            base = RING_FEATURES + CENTROID_FEATURES[5:]
        per_marker = base + BACKGROUND_FEATURES + TERRITORY_FEATURES
        if len(self.markers) == 1:
            return per_marker + SHAPE_FEATURES
        return [f'{m}:{f}' for m in self.markers for f in per_marker] + SHAPE_FEATURES

    @staticmethod
    def _stats(values: np.ndarray) -> List[float]:
        """mean, max, std, p25, p75 (zeros for an empty region)."""
        if values.size == 0:
            return [0.0] * 5
        p25, p75 = np.percentile(values, [25, 75])
        return [float(values.mean()), float(values.max()), float(values.std()),
                float(p25), float(p75)]

    def _region_features(self, region, nucleus_mask: np.ndarray,
                         outer_mask: np.ndarray) -> np.ndarray:
        """Per marker: nucleus stats (5), outer stats (5), outer voxel count,
        outer/nucleus mean ratio -- 12 values, concatenated marker-major.

        *region* is the slice tuple both masks are defined on.
        """
        feats: List[float] = []
        for arr in self.markers.values():
            local = arr[region]
            nuc = self._stats(local[nucleus_mask])
            outer_values = local[outer_mask]
            outer = self._stats(outer_values)
            feats += nuc + outer + [float(outer_values.size),
                                    outer[0] / (nuc[0] + 1e-6)]
        return np.array(feats)

    def _compute_features(self, label_id: int) -> np.ndarray:
        """
        Compute nuclear + ring features for a cell (bounding-box optimised).

        Per marker: nuclear mean/max/std/p25/p75, ring mean/max/std/p25/p75,
        ring voxel count and ring_mean / nuclear_mean.

        Returns
        -------
        features : np.ndarray
            Feature vector (12 * n_markers), see :meth:`feature_names`.
        """
        if label_id in self._features_cache:
            return self._features_cache[label_id]
        region, nucleus = self._nucleus_region(label_id, self.config.ring_radius_um)
        ring = self._ring_mask(nucleus, self._all_nuclei_mask[region])
        features = self._region_features(region, nucleus, ring)
        self._features_cache[label_id] = features
        return features

    def _compute_centroid_sphere_features(self, label_id: int) -> np.ndarray:
        """
        Compute nuclear + centroid-sphere features for a cell.

        Per marker: nuclear mean/max/std/p25/p75, sphere mean/max/std/p25/
        p75, sphere voxel count and sphere_mean / nuclear_mean.

        Returns
        -------
        features : np.ndarray
            Feature vector (12 * n_markers).
        """
        n_feat = 12 * len(self.markers)
        if label_id not in self._centroids:
            return np.zeros(n_feat)
        region, sphere_mask = self._sphere_region(label_id)
        nucleus_mask = self.labels[region] == label_id
        return self._region_features(region, nucleus_mask, sphere_mask)

    def _sphere_region(self, label_id: int) -> Tuple[Tuple[slice, ...], np.ndarray]:
        """Sphere of ``config.centroid_radius_um`` around the voxel nearest to
        the centroid, in um whatever the anisotropy -- stretched along Z to
        ``config.centroid_z_radius_um`` if set; centre voxel always
        included.  Returns the bounding box and the mask in it."""
        region, distance = centroid_spheres.sphere_distance(
            self._centroids[label_id], self.voxel_spacing, self.config.centroid_radius_um,
            self.config.centroid_z_radius_um, self.labels.shape)
        return region, centroid_spheres.inside(distance)

    def _nucleus_region(self, label_id: int,
                        pad_um: float) -> Tuple[Tuple[slice, ...], np.ndarray]:
        """Bounding box of *label_id* grown by *pad_um* (+1 voxel) and the
        nucleus mask in it; the whole volume if the label has no box."""
        if self._bbox_slices is None:
            self._precompute_bounding_boxes()
        idx = label_id - 1
        if 0 <= idx < len(self._bbox_slices) and self._bbox_slices[idx] is not None:
            pad = [max(1, int(round(pad_um / v))) + 1 for v in self.voxel_spacing]
            region = tuple(slice(max(0, b.start - p), min(n, b.stop + p))
                           for b, p, n in zip(self._bbox_slices[idx], pad,
                                              self.labels.shape))
        else:
            region = (slice(None),) * 3
        return region, self.labels[region] == label_id

    def _background_features(self, label_id: int) -> np.ndarray:
        """Per marker: background level, nucleus and ring contrast to it.

        Background is the 25th percentile of the marker in a shell from the
        ring radius out by ``config.background_um``, outside every nucleus --
        the dimmer surroundings, so stained neighbours barely raise it.
        Contrast is (mean - background) / (|mean| + |background|), -1..1 and
        independent of the intensity scale.  Distances are exact Euclidean
        um (anisotropy included); an empty shell gives background 0, an empty
        ring contrast 0.

        Returns
        -------
        np.ndarray
            Shape ``(n_markers, 3)``, columns as :data:`BACKGROUND_FEATURES`.
        """
        key = ('bg', label_id)
        if key in self._features_cache:
            return self._features_cache[key]
        ring_um = self.config.ring_radius_um
        outer_um = ring_um + self.config.background_um
        region, nucleus = self._nucleus_region(label_id, outer_um)
        # um from the nearest voxel of this nucleus
        dist = ndimage.distance_transform_edt(~nucleus, sampling=self.voxel_spacing)
        free = ~self._all_nuclei_mask[region]
        ring = free & (dist <= ring_um)
        shell = free & (dist > ring_um) & (dist <= outer_um)
        rows = []
        for arr in self.markers.values():
            local = arr[region]
            shell_values = local[shell]
            level = float(np.percentile(shell_values, 25)) if shell_values.size else 0.0
            nuc_mean = float(local[nucleus].mean())
            ring_contrast = _contrast(float(local[ring].mean()), level) if ring.any() else 0.0
            rows.append([level, _contrast(nuc_mean, level), ring_contrast])
        features = np.array(rows)
        self._features_cache[key] = features
        return features

    def _territory(self) -> Tuple[np.ndarray, np.ndarray]:
        """Owner and distance maps of the nucleus territories (see
        :func:`nucleus_territory.territory_map`): built once, kept until the
        labels change."""
        reach = max(SHELL_EDGES_UM[-1], self.config.ring_radius_um)
        with self.__dict__.setdefault('_territory_lock', threading.Lock()):
            maps = getattr(self, '_territory_maps', None)
            if maps is None or maps[0] < reach:
                print(f"Computing nucleus territories (up to {reach:g} um) ...")
                owner, distance = territory_map(self.labels, self.voxel_spacing, reach)
                self._territory_maps = maps = (reach, owner, distance)
        return maps[1], maps[2]

    def _territory_features(self, label_id: int) -> np.ndarray:
        """Per marker: the signal in the nucleus' own territory.

        The territory is every voxel nearer to this nucleus than to any other
        (Voronoi in um), so a neighbour's cytoplasm no longer counts as this
        cell's.  Columns as :data:`TERRITORY_FEATURES`:

        * ``shell_<a>_<b>um`` -- contrast of the territory between a and b um
          from the nuclear surface to the background level (as
          ``bg_ring_contrast``); 0 where the shell is empty.
        * ``sector_coverage`` -- the territory within the ring radius, split
          into 8 directions around the nucleus (in XY): fraction of directions
          whose mean signal above background is at least half the strongest.
          1 when the signal surrounds the nucleus, low for one bright side.
        * ``polarity`` -- length of the mean direction (3D, um) of that signal
          above background: 0 for an even surround, 1 for one side only.

        Returns
        -------
        np.ndarray
            Shape ``(n_markers, len(TERRITORY_FEATURES))``.
        """
        key = ('territory', label_id)
        if key in self._features_cache:
            return self._features_cache[key]
        owner, distance = self._territory()
        ring_um = self.config.ring_radius_um
        region, nucleus = self._nucleus_region(label_id, max(SHELL_EDGES_UM[-1], ring_um))
        own = owner[region] == label_id
        dist = distance[region]
        shells = [own & (dist > lo) & (dist <= hi)
                  for lo, hi in zip(SHELL_EDGES_UM, SHELL_EDGES_UM[1:])]
        ring = own & (dist > 0) & (dist <= ring_um)
        offsets = ((np.argwhere(ring) - np.argwhere(nucleus).mean(axis=0))
                   * np.asarray(self.voxel_spacing, float))
        angle = np.arctan2(offsets[:, 1], offsets[:, 2])           # in XY
        sector = (angle / (2 * np.pi) * N_SECTORS).astype(int) % N_SECTORS
        unit = offsets / np.maximum(np.linalg.norm(offsets, axis=1, keepdims=True), 1e-9)
        levels = self._background_features(label_id)[:, 0]
        rows = []
        for arr, level in zip(self.markers.values(), levels):
            local = arr[region]
            row = [_contrast(float(local[s].mean()), level) if s.any() else 0.0
                   for s in shells]
            excess = np.maximum(local[ring].astype(float) - level, 0.0)
            rows.append(row + [_sector_coverage(excess, sector), _polarity(excess, unit)])
        features = np.array(rows)
        self._features_cache[key] = features
        return features

    def _shape_features(self, label_id: int) -> np.ndarray:
        """Nucleus shape in um, see :data:`SHAPE_FEATURES`.

        Axes are the full lengths of the ellipsoid with the same second
        moments (voxel extent included, so a one-plane nucleus has a
        thickness); elongation = longest / middle axis, flatness = middle /
        shortest.  Sphericity = pi^(1/3) (6 V)^(2/3) / A with A the voxel-face
        surface -- 1 for a sphere in the limit, lower for irregular shapes;
        staircase surfaces make all values lower, so compare, do not read
        absolutely.  The shortest axis is usually Z, at the coarsest sampling.
        """
        key = ('shape', label_id)
        if key in self._features_cache:
            return self._features_cache[key]
        _, nucleus = self._nucleus_region(label_id, 0.0)
        spacing = np.asarray(self.voxel_spacing, float)
        coords = np.argwhere(nucleus) * spacing
        centred = coords - coords.mean(axis=0)
        moments = centred.T @ centred / len(coords) + np.diag(spacing ** 2 / 12)
        major, mid, minor = np.sqrt(20 * np.linalg.eigvalsh(moments))[::-1]
        volume = len(coords) * spacing.prod()
        padded = np.pad(nucleus, 1)
        face_area = spacing.prod() / spacing          # face normal to each axis
        area = sum(np.count_nonzero(np.diff(padded, axis=a)) * face_area[a]
                   for a in range(3))
        sphericity = np.pi ** (1 / 3) * (6 * volume) ** (2 / 3) / area
        features = np.array([volume, major, major / mid, mid / minor, sphericity])
        self._features_cache[key] = features
        return features

    def get_features_for_training(
        self,
        label_ids: List[int],
        feature_mode: str = None,
        selected_features: List[str] = None
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Get feature matrix for training with selected features.

        Uses ThreadPoolExecutor for parallel extraction when many labels
        are requested.

        Parameters
        ----------
        label_ids : list
            Label IDs to extract features for
        feature_mode : str, optional
            'ring', 'centroid', or 'both'. Defaults to config setting.
        selected_features : list, optional
            List of feature names to include. If None, uses all for mode.

        Returns
        -------
        X : np.ndarray
            Feature matrix (n_samples, n_features)
        feature_names : list
            Names of features in order
        """
        mode = feature_mode or self.config.feature_mode
        n_m = len(self.markers)

        # Feature names (mode-dependent, same for all labels); only the groups
        # with a wanted feature are computed, the others are zero-filled
        names = self.feature_names(mode)
        wanted = names if selected_features is None else [
            f for f in selected_features if f in names]
        groups = {feature_group(f) for f in wanted}
        n_extra = len(BACKGROUND_FEATURES) + len(TERRITORY_FEATURES)
        n_region = (len(names) - len(SHAPE_FEATURES)) // n_m - n_extra
        if 'territory' in groups:
            self._territory()                   # once, before the worker threads

        def _region(label_id):
            if mode == 'ring':
                return self._compute_features(label_id).reshape(n_m, 12)
            elif mode == 'centroid':
                return self._compute_centroid_sphere_features(
                    label_id).reshape(n_m, 12)
            else:  # 'both': per marker ring (12) + sphere without the
                   # duplicated nuclear block (7), marker-major
                ring_feat = self._compute_features(label_id).reshape(n_m, 12)
                sphere_feat = self._compute_centroid_sphere_features(
                    label_id).reshape(n_m, 12)
                return np.concatenate([ring_feat, sphere_feat[:, 5:]], axis=1)

        def _extract_one(label_id):
            region = (_region(label_id) if 'region' in groups
                      else np.zeros((n_m, n_region)))
            background = (self._background_features(label_id) if 'background' in groups
                          else np.zeros((n_m, len(BACKGROUND_FEATURES))))
            territory = (self._territory_features(label_id) if 'territory' in groups
                         else np.zeros((n_m, len(TERRITORY_FEATURES))))
            shape = (self._shape_features(label_id) if 'shape' in groups
                     else np.zeros(len(SHAPE_FEATURES)))
            per_marker = np.concatenate([region, background, territory], axis=1).ravel()
            return np.concatenate([per_marker, shape])

        # Parallel extraction for batches, serial for small sets
        if len(label_ids) > 16:
            n_workers = min(os.cpu_count() or 8, len(label_ids))
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                all_features = list(ex.map(_extract_one, label_ids))
        else:
            all_features = [_extract_one(lid) for lid in label_ids]

        X = np.array(all_features)

        # Filter to selected features if specified
        if selected_features is not None:
            X = X[:, [names.index(f) for f in wanted]]
            names = wanted

        return X, names

    def sync_points(self) -> None:
        """
        Sync point layers into annotations, preserving existing ones.

        Point-layer annotations override existing entries for the same
        label.  Annotations from manual review (ShapeReviewer, etc.)
        are preserved for labels not covered by a point.
        """
        pos_layer = self.viewer.layers['positive_points']
        neg_layer = self.viewer.layers['negative_points']

        n_from_points = 0

        # A point counts for the cell under it -- its mask, or its sphere when
        # cells are shown as spheres; negative points are read last and win
        for layer, cls in ((pos_layer, CLASS_POSITIVE), (neg_layer, CLASS_NEGATIVE)):
            for label_id in self._labels_at(layer.data):
                if label_id > 0:
                    self._annotations[int(label_id)] = cls
                    n_from_points += 1

        n_total = len(self._annotations)
        n_review = n_total - n_from_points
        n_pos = sum(1 for v in self._annotations.values() if v == CLASS_POSITIVE)
        n_neg = n_total - n_pos
        print(f"Annotations: {n_pos} positive, {n_neg} negative "
              f"({n_from_points} from points, {n_review} from review)")

    def train(
        self,
        feature_mode: str = None,
        selected_features: List[str] = None
    ) -> bool:
        """
        Train the classifier on user annotations.

        Cells of the blind test set are left out, whatever their annotation;
        with calls on it, the model is scored on them afterwards.  The nuclei
        of earlier samples' training pools (``_training_pools``, see
        :mod:`training_pool`) are added, on this sample's scale; they count
        towards the samples needed per class.

        Parameters
        ----------
        feature_mode : str, optional
            'ring', 'centroid', or 'both'. Defaults to config setting.
        selected_features : list, optional
            List of feature names to use. If None, uses all for mode.

        Returns
        -------
        success : bool
            True if training succeeded
        """
        # Ensure bounding boxes are computed (needed for fast feature extraction)
        if self._bbox_slices is None:
            self._precompute_bounding_boxes()

        held_out = set(getattr(self, '_test_ids', ()))
        pool = {lid: c for lid, c in self._annotations.items() if lid not in held_out}
        n_pos = sum(1 for c in pool.values() if c == CLASS_POSITIVE)
        n_neg = sum(1 for c in pool.values() if c == CLASS_NEGATIVE)

        earlier = getattr(self, '_training_pools', None) or []
        earlier_pos = sum(p['classes'].count('positive') for p in earlier)
        earlier_neg = sum(p['classes'].count('negative') for p in earlier)

        print(f"\nTraining classifier...")
        print(f"  Positive samples: {n_pos}")
        print(f"  Negative samples: {n_neg}")
        if earlier:
            print(f"  Earlier samples: {earlier_pos} positive, {earlier_neg} negative "
                  f"({', '.join(p['sample'] for p in earlier)})")
        if held_out:
            print(f"  Held out (blind test set): {len(held_out)}")

        if n_pos + earlier_pos < self.config.min_samples_per_class:
            print(f"  ERROR: Need at least {self.config.min_samples_per_class} positive samples")
            return False
        if n_neg + earlier_neg < self.config.min_samples_per_class:
            print(f"  ERROR: Need at least {self.config.min_samples_per_class} negative samples")
            return False

        # Store training settings for predict
        self._training_feature_mode = feature_mode or self.config.feature_mode
        self._training_selected_features = selected_features

        print(f"  Feature mode: {self._training_feature_mode}")
        if selected_features:
            print(f"  Selected features: {selected_features}")

        # Collect training data using flexible feature extraction
        label_ids = list(pool)
        y = np.array([1 if pool[l] == CLASS_POSITIVE else 0 for l in label_ids])

        if label_ids:
            X, feature_names = self.get_features_for_training(
                label_ids,
                feature_mode=self._training_feature_mode,
                selected_features=selected_features
            )
        else:                                   # trained on earlier samples alone
            feature_names = list(selected_features or
                                 self.feature_names(self._training_feature_mode))
            X = np.empty((0, len(feature_names)))
        if earlier:
            from training_pool import pooled_rows
            X_earlier, y_earlier = pooled_rows(self, earlier, feature_names)
            X, y = np.vstack([X, X_earlier]), np.concatenate([y, y_earlier])

        # Store feature names for later use; predict and saved models use the
        # explicit names, so features added later never change their columns
        self._training_feature_names = feature_names
        self._training_selected_features = feature_names

        # Scale features
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X)

        # Train classifier
        self._classifier = RandomForestClassifier(
            n_estimators=self.config.n_estimators,
            random_state=self.config.random_state,
            n_jobs=-1
        )
        self._classifier.fit(X_scaled, y)

        # Print feature importance
        importances = self._classifier.feature_importances_
        sorted_idx = np.argsort(importances)[::-1]

        print("\nFeature importance:")
        for i in sorted_idx[:5]:
            print(f"  {feature_names[i]}: {importances[i]:.3f}")

        print("\nTraining complete!")
        self._trained_held_out = held_out           # cells this model never saw
        if getattr(self, '_test_calls', None):
            from classifier_test_set import evaluate     # imports this module
            report = evaluate(self)
            if report is not None:
                print('\n' + report.summary())
        return True

    def predict(self, threshold: float = 0.5, n_workers: int = 32) -> int:
        """
        Predict classes for all unannotated cells using parallel processing.

        Parameters
        ----------
        threshold : float
            Probability threshold for positive class
        n_workers : int
            Number of parallel workers for feature extraction

        Returns
        -------
        n_predicted : int
            Number of cells predicted
        """
        if self._classifier is None:
            print("ERROR: Must train classifier first")
            return 0

        # Ensure bounding boxes are computed
        if self._bbox_slices is None:
            self._precompute_bounding_boxes()

        # Get labels to predict (not already annotated)
        to_predict = [l for l in self._all_labels if l not in self._annotations]

        if len(to_predict) == 0:
            print("All cells already annotated")
            return 0

        print(f"\nPredicting {len(to_predict)} cells...")
        print(f"  Feature mode: {getattr(self, '_training_feature_mode', 'ring')}")

        # Get feature extraction settings from training
        feature_mode = getattr(self, '_training_feature_mode', 'ring')
        selected_features = getattr(self, '_training_selected_features', None)

        try:
            from tqdm import tqdm
            use_tqdm = True
        except ImportError:
            use_tqdm = False

        # Limit workers based on workload
        actual_workers = min(n_workers, len(to_predict), os.cpu_count() or 8)

        def extract_single(label_id: int) -> Tuple[int, np.ndarray]:
            """Extract features for a single label using training settings."""
            features, _ = self.get_features_for_training(
                [label_id],
                feature_mode=feature_mode,
                selected_features=selected_features
            )
            return label_id, features[0]

        print(f"  Extracting features with {actual_workers} workers...")

        with ThreadPoolExecutor(max_workers=actual_workers) as executor:
            if use_tqdm:
                results = list(tqdm(
                    executor.map(extract_single, to_predict),
                    total=len(to_predict),
                    desc="  Extracting"
                ))
            else:
                results = list(executor.map(extract_single, to_predict))

        # Collect features in order
        feature_dict = {label_id: features for label_id, features in results}
        X = np.array([feature_dict[l] for l in to_predict])

        # Scale and predict
        X_scaled = self._scaler.transform(X)
        probabilities = self._classifier.predict_proba(X_scaled)[:, 1]

        # Store predictions
        self._predictions = {}
        for label_id, prob in zip(to_predict, probabilities):
            self._predictions[label_id] = prob

        # Update predictions layer
        self._update_predictions_layer(threshold)

        # Summary
        n_pos = sum(1 for p in probabilities if p >= threshold)
        n_neg = len(probabilities) - n_pos
        print(f"  Predicted: {n_pos} positive, {n_neg} negative")

        # Show predictions layer
        if self.viewer is not None and 'predictions' in self.viewer.layers:
            self.viewer.layers['predictions'].visible = True

        return len(to_predict)

    def delete_labels(
        self,
        label_ids: Union[int, List[int]],
        threshold: float = 0.5,
    ) -> int:
        """Delete labels from the volume and all classifier state.

        Sets label voxels to zero (background) and removes all bookkeeping.

        Parameters
        ----------
        label_ids : int or list of int
            Label ID(s) to delete.
        threshold : float
            Threshold used to refresh the predictions layer.

        Returns
        -------
        n_deleted : int
            Number of labels actually deleted.
        """
        if isinstance(label_ids, (int, np.integer)):
            label_ids = [label_ids]

        to_delete = [lid for lid in label_ids if lid in self._all_labels]
        if not to_delete:
            return 0
        regions = [self._nucleus_region(lid, 0.0)[0] for lid in to_delete]

        # LUT remap to zero
        max_label = int(self.labels.max())
        lut = np.arange(max_label + 1, dtype=self.labels.dtype)
        for lid in to_delete:
            lut[lid] = 0
        np.take(lut, self.labels, out=self.labels)

        # Update napari layer
        if self.viewer is not None and 'nuclei' in self.viewer.layers:
            self.viewer.layers['nuclei'].data = self.labels
            self.viewer.layers['nuclei'].refresh()

        # Clean classifier state; the neighbours' rings, backgrounds and
        # territories now reach into the freed voxels
        for lid in to_delete:
            self.forget_label(lid)
        for region in regions:
            forget_features_near(self, region)

        # Invalidate caches
        self._bbox_slices = None
        self._all_nuclei_mask = None
        self._territory_maps = None
        self._sphere_labels = None
        self._nuclei_class_lut = None

        self._update_predictions_layer(threshold)
        return len(to_delete)

    def assign_class(
        self,
        label_ids: Union[int, List[int]],
        positive: bool = True,
        threshold: float = 0.5,
    ) -> None:
        """
        Manually assign labels to positive or negative class.

        Overrides any existing prediction or annotation for these labels.
        Updates the predictions layer without rerunning the classifier.

        Parameters
        ----------
        label_ids : int or list of int
            Label ID(s) to assign.
        positive : bool
            True for positive class, False for negative.
        threshold : float
            Threshold used to refresh the predictions layer.
        """
        if isinstance(label_ids, (int, np.integer)):
            label_ids = [label_ids]

        cls = CLASS_POSITIVE if positive else CLASS_NEGATIVE
        known = set(self._all_labels)
        assigned = []
        for lid in label_ids:
            if lid not in known:
                print(f"  Label {lid} not found, skipping")
                continue
            self._annotations[lid] = cls
            # Remove from predictions so annotation takes precedence
            self._predictions.pop(lid, None)
            assigned.append(lid)

        self._move_points(assigned, cls)
        self._update_predictions_layer(threshold)
        n = len(label_ids)
        tag = "positive" if positive else "negative"
        print(f"Assigned {n} label(s) as {tag}")

    def _labels_at(self, points: np.ndarray) -> np.ndarray:
        """Cell under each point (data coordinates) as shown in the viewer
        (:meth:`display_labels`); 0 outside the volume."""
        shown = self.display_labels()
        idx = np.round(np.asarray(points, float).reshape(-1, 3)).astype(int)
        inside = np.all((idx >= 0) & (idx < shown.shape), axis=1)
        ids = np.zeros(len(idx), shown.dtype)
        ids[inside] = shown[tuple(idx[inside].T)]
        return ids

    def _move_points(self, label_ids: List[int], cls: Optional[int]) -> None:
        """Keep the point layers in step with a manual decision: points on
        *label_ids* leave both layers, and each label gets one point at its
        centroid on the layer of *cls* (none for None) -- otherwise
        :meth:`sync_points` would bring the old class back from a point."""
        if (not label_ids or self.viewer is None
                or 'positive_points' not in self.viewer.layers):
            return
        added = np.array([self._centroids[lid] for lid in label_ids
                          if lid in self._centroids], float).reshape(-1, 3)
        for layer_cls, name in ((CLASS_POSITIVE, 'positive_points'),
                                (CLASS_NEGATIVE, 'negative_points')):
            layer = self.viewer.layers[name]
            points = np.asarray(layer.data, float).reshape(-1, 3)
            points = points[~np.isin(self._labels_at(points), label_ids)]
            if layer_cls == cls:
                points = np.concatenate([points, added])
            layer.data = points

    def _update_predictions_layer(self, threshold: float = 0.5) -> None:
        """Update the predictions layer using vectorized operations."""
        if self.viewer is None:          # headless use (tests, batch scripts)
            return
        if 'predictions' not in self.viewer.layers:
            return

        # Apply lookup table (vectorized, much faster than per-label masking)
        lut = self._class_lut(threshold)
        shown = self.display_labels()
        predictions = lut[shown]

        self.viewer.layers['predictions'].data = predictions
        # also a layer made before: napari 0.5 ignored the colour dict it got
        self.viewer.layers['predictions'].colormap = _class_colormap()
        if (SPHERES_LAYER in self.viewer.layers
                and self.viewer.layers[SPHERES_LAYER].data is not shown):
            self.viewer.layers[SPHERES_LAYER].data = shown   # new size or labels
        self._show_classes_on_nuclei(lut)

    def _class_lut(self, threshold: float = 0.5) -> np.ndarray:
        """label id -> class (1 positive, 2 negative, 0 unclassified):
        annotations, else predictions at *threshold*."""
        max_label = int(self.labels.max())
        lut = np.zeros(max_label + 1, dtype=np.uint8)
        for label_id, class_label in self._annotations.items():
            if label_id <= max_label:
                lut[label_id] = class_label
        for label_id, prob in self._predictions.items():
            if label_id not in self._annotations and label_id <= max_label:
                lut[label_id] = CLASS_POSITIVE if prob >= threshold else CLASS_NEGATIVE
        return lut

    def _show_classes_on_nuclei(self, lut: np.ndarray) -> None:
        """Sphere view: the class of every nucleus also on its mask
        (outlines, red positive, grey negative), to judge a sphere's class
        against the whole nucleus.  Redrawn only where a class changed;
        in full after the labels changed (``_nuclei_class_lut`` reset)."""
        if self.viewer is None or self.config.cell_view != 'spheres':
            return
        previous = getattr(self, '_nuclei_class_lut', None)
        self._nuclei_class_lut = lut.copy()
        if NUCLEI_CLASSES_LAYER not in self.viewer.layers:
            active = self.viewer.layers.selection.active
            layer = self.viewer.add_labels(
                lut[self.labels], name=NUCLEI_CLASSES_LAYER, scale=self.voxel_spacing,
                opacity=0.9, colormap=_class_colormap())
            layer.contour = 1
            self.viewer.layers.selection.active = active     # keep user's layer
            return
        layer = self.viewer.layers[NUCLEI_CLASSES_LAYER]
        changed = (None if previous is None or previous.shape != lut.shape
                   else np.flatnonzero(previous != lut))
        if changed is None or len(changed) > 64 or layer.data.shape != self.labels.shape:
            layer.data = lut[self.labels]
            return
        if not len(changed):
            return
        if self._bbox_slices is None:
            self._precompute_bounding_boxes()
        for lid in changed.tolist():
            if lid - 1 < len(self._bbox_slices) and self._bbox_slices[lid - 1] is not None:
                box = self._bbox_slices[lid - 1]
                layer.data[box][self.labels[box] == lid] = lut[lid]
        layer.refresh()

    def display_labels(self) -> np.ndarray:
        """What a cell is in the viewer (``config.cell_view``): its nucleus
        mask, or the sphere at its centroid (:meth:`sphere_labels`).  Points,
        picks, class layers and highlights all use it; ids are the same."""
        return self.sphere_labels() if self.config.cell_view == 'spheres' else self.labels

    def sphere_labels(self) -> np.ndarray:
        """Every nucleus as the sphere at its centroid, carrying its id;
        where spheres overlap, a voxel belongs to the nearest centre (in
        sphere radii), so a click always means one cell.  Painted once per
        sphere size and labels state."""
        key = (self.config.centroid_radius_um, self.config.centroid_z_radius_um)
        cached = getattr(self, '_sphere_labels', None)
        if cached is None or cached[0] != key:
            centroids = {lid: self._centroids[lid] for lid in self._all_labels
                         if lid in self._centroids}
            spheres = centroid_spheres.paint_spheres(
                self.labels.shape, centroids, self.voxel_spacing, *key,
                dtype=self.labels.dtype)
            self._sphere_labels = cached = (key, spheres)
        return cached[1]

    def show_uncertain(self, margin: float = 0.2) -> List[int]:
        """
        Highlight cells with uncertain predictions.

        Parameters
        ----------
        margin : float
            Distance from 0.5 to consider uncertain
            (e.g., 0.2 means 0.3-0.7 range)

        Returns
        -------
        uncertain_ids : list
            Label IDs of uncertain cells
        """
        if not self._predictions:
            print("No predictions yet. Run predict() first.")
            return []

        uncertain = [
            label_id for label_id, prob in self._predictions.items()
            if abs(prob - 0.5) < margin
        ]

        print(f"\nFound {len(uncertain)} uncertain cells (prob {0.5-margin:.1f}-{0.5+margin:.1f})")

        if len(uncertain) > 0:
            # Create points at uncertain cell centroids
            points = []
            for label_id in uncertain:
                if label_id in self._centroids:
                    centroid = self._centroids[label_id]
                    # Scale to physical coordinates
                    points.append(centroid * self.voxel_spacing)

            if points and self.viewer is not None:
                if 'uncertain' in self.viewer.layers:
                    self.viewer.layers.remove('uncertain')

                self.viewer.add_points(
                    np.array(points),
                    name='uncertain',
                    face_color='yellow',
                    edge_color='black',
                    size=3,
                    symbol='ring'
                )
                print("  Yellow rings mark uncertain cells")
                print("  Navigate to them and press p/n to annotate")

        return uncertain

    def get_results(self) -> pd.DataFrame:
        """
        Get classification results as a DataFrame.

        Returns
        -------
        results : pd.DataFrame
            Results with label, class, probability, and features
        """
        rows = []
        feature_names = [
            'nuc_mean', 'nuc_max', 'nuc_std', 'nuc_p25', 'nuc_p75',
            'ring_mean', 'ring_max', 'ring_std', 'ring_p25', 'ring_p75',
            'ring_area', 'ratio'
        ]

        splits = getattr(self, '_split_from', {})
        for label_id in self._all_labels:
            row = {'label_id': label_id}
            # Id in the loaded labels of a nucleus split in review, else 0
            row['split_from'] = splits.get(label_id, 0)

            # Class
            if label_id in self._annotations:
                row['source'] = 'annotation'
                row['class'] = 'positive' if self._annotations[label_id] == CLASS_POSITIVE else 'negative'
                row['probability'] = 1.0 if self._annotations[label_id] == CLASS_POSITIVE else 0.0
            elif label_id in self._predictions:
                row['source'] = 'prediction'
                row['probability'] = self._predictions[label_id]
                row['class'] = 'positive' if row['probability'] >= 0.5 else 'negative'
            else:
                row['source'] = 'unclassified'
                row['class'] = 'unknown'
                row['probability'] = np.nan

            # Centroid
            if label_id in self._centroids:
                centroid = self._centroids[label_id]
                row['centroid_z'] = centroid[0]
                row['centroid_y'] = centroid[1]
                row['centroid_x'] = centroid[2]

            # Features
            features = self._compute_features(label_id)
            for name, value in zip(feature_names, features):
                row[name] = value

            rows.append(row)

        return pd.DataFrame(rows)

    def save_model(self, path: Path) -> None:
        """
        Save trained classifier model to disk.

        Saves the RandomForest classifier, scaler, annotations,
        feature settings, and config for later reloading.

        Parameters
        ----------
        path : Path
            Output file path (.joblib recommended)
        """
        import joblib

        if self._classifier is None:
            print("ERROR: No trained model to save")
            return

        path = Path(path)
        joblib.dump(self.session_data(), path)
        print(f"Model saved: {path}")
        print(f"  Annotations: {len(self._annotations)}")
        print(f"  Predictions: {len(self._predictions)}")

    def session_data(self) -> Dict[str, Any]:
        """Everything a saved session holds: model, annotations, predictions,
        feature choice, markers, blind test set, split nuclei (original ids
        and placed centres) and config -- the dict :meth:`restore_session`
        takes."""
        splits = dict(getattr(self, '_split_from', {}))
        return {
            'split_from': splits,
            'centres': {lid: self._centroids[lid].tolist() for lid in splits
                        if lid in self._centroids},
            'classifier': self._classifier,
            'scaler': self._scaler,
            'annotations': self._annotations,
            'predictions': self._predictions,
            'feature_mode': getattr(self, '_training_feature_mode', 'ring'),
            'selected_features': getattr(self, '_training_selected_features', None),
            'marker_names': self.marker_names,
            'test_ids': list(getattr(self, '_test_ids', [])),
            'test_calls': dict(getattr(self, '_test_calls', {})),
            'training_pools': [p['path'] for p in getattr(self, '_training_pools', None)
                               or []],
            'config': {
                'ring_radius_um': self.config.ring_radius_um,
                'background_um': self.config.background_um,
                'centroid_radius_um': self.config.centroid_radius_um,
                'centroid_z_radius_um': self.config.centroid_z_radius_um,
                'n_estimators': self.config.n_estimators,
                'uncertainty_threshold': self.config.uncertainty_threshold,
            }
        }

    def restore_session(self, session: Dict[str, Any]) -> str:
        """Restore a session saved by :meth:`session_data`.

        A session saved with other markers -- the composite alone, say, now
        loaded together with its single channels -- keeps its annotations,
        predictions and blind test set, and its feature choice is carried
        over (see :meth:`carry_over_features`).  The model is not: it knows
        only the old markers, so the next training starts afresh on all.

        Parameters
        ----------
        session : dict
            From :meth:`session_data` (a loaded ``*_classifier.joblib``).

        Returns
        -------
        str
            What was restored, one line per fact.
        """
        from classifier_test_set import restore as restore_test_set  # imports us

        saved_markers = session.get('marker_names')
        selected = session['selected_features']
        if saved_markers is None:          # saved before markers were recorded
            same = selected is None or set(selected) <= set(self.feature_names('both'))
        else:
            same = list(saved_markers) == self.marker_names

        cfg = session['config']
        if 'centroid_radius_um' in cfg:
            sphere = (cfg['centroid_radius_um'], cfg.get('centroid_z_radius_um'))
            sphere_changed = False
        else:
            # Saved before 2026-10-26 with the radius in voxels: the same
            # ellipsoid in um, exact while X and Y spacing agree -- otherwise
            # a model trained on its sphere features cannot be reused
            vz, vy, vx = self.voxel_spacing
            sphere = (cfg['centroid_radius_px'] * vy, cfg['centroid_radius_px'] * vz)
            sphere_changed = (vy != vx and session['feature_mode'] != 'ring' and (
                selected is None or any(f.split(':')[-1].startswith('sphere_')
                                        for f in selected)))
        radii = (cfg['ring_radius_um'], cfg.get('background_um', self.config.background_um),
                 *sphere)
        if radii != (self.config.ring_radius_um, self.config.background_um,
                     self.config.centroid_radius_um, self.config.centroid_z_radius_um):
            self._features_cache.clear()
        (self.config.ring_radius_um, self.config.background_um,
         self.config.centroid_radius_um, self.config.centroid_z_radius_um) = radii
        self.config.n_estimators = cfg['n_estimators']
        self.config.uncertainty_threshold = cfg['uncertainty_threshold']

        self._annotations = session['annotations']
        self._predictions = session.get('predictions', {})
        # Split nuclei keep the centres placed for them (labels exported then)
        present = set(self._all_labels)
        self._split_from = {lid: original for lid, original
                            in session.get('split_from', {}).items() if lid in present}
        for lid, centre in session.get('centres', {}).items():
            if lid in present:
                self._centroids[lid] = np.asarray(centre, float)
        self._sphere_labels = None
        self._training_feature_mode = self.config.feature_mode = session['feature_mode']
        self._trained_held_out = set()     # unknown: no test score until retrained
        restore_test_set(self, session)
        if same and not sphere_changed:
            self._classifier, self._scaler = session['classifier'], session['scaler']
        else:
            self._classifier = self._scaler = None
        self._training_selected_features = (
            selected if same else self.carry_over_features(selected,
                                                           list(saved_markers or [])))
        from training_pool import load_pool
        pools = session.get('training_pools') or []
        self._training_pools = [load_pool(path) for path in pools if Path(path).is_file()]

        lines = [f"Session: {len(self._annotations)} annotations, "
                 f"{len(self._predictions)} predictions"]
        if self._test_ids:
            lines.append(f"Blind test set: {len(self._test_calls)} of "
                         f"{len(self._test_ids)} called")
        if not same:
            lines.append(f"Saved with markers {saved_markers or '(not recorded)'}, "
                         f"loaded {self.marker_names}: feature choice carried over, "
                         "model not -- retrain (Run classifier) to use every marker")
        if sphere_changed:
            lines.append(f"Saved with the centroid sphere in voxels "
                         f"({cfg['centroid_radius_px']} px), which X and Y spacing "
                         "that differ turn into another shape: model not restored "
                         "-- retrain (Run classifier)")
        return '\n'.join(lines)

    def carry_over_features(self, selected: Optional[List[str]],
                             saved_markers: List[str]) -> Optional[List[str]]:
        """A feature choice made with *saved_markers*, for the markers loaded now.

        A marker of both keeps its choice; a new marker gets every feature
        chosen for any saved one (the composite's choice for its channels);
        shape features carry over as they are.  None (all) stays None.
        """
        if selected is None:
            return None
        plain = saved_markers[0] if len(saved_markers) == 1 else ''
        chosen: Dict[str, set] = {}
        for name in selected:
            marker, _, base = name.rpartition(':')
            chosen.setdefault(marker or plain, set()).add(base)
        any_marker = set().union(*chosen.values())

        def keep(name: str) -> bool:
            marker, _, base = name.rpartition(':')
            marker = marker or self.marker_names[0]
            if feature_group(base) == 'shape' or marker not in saved_markers:
                return base in any_marker
            return base in chosen.get(marker, set())

        return [f for f in self.feature_names('both') if keep(f)]

    def load_model(self, path: Path) -> bool:
        """
        Load a previously saved classifier model.

        Parameters
        ----------
        path : Path
            Path to saved model file (.joblib)

        Returns
        -------
        success : bool
            True if model loaded successfully
        """
        import joblib

        path = Path(path)
        if not path.exists():
            print(f"ERROR: Model file not found: {path}")
            return False

        print(f"Model loaded: {path}")
        print(self.restore_session(joblib.load(path)))

        # Sync annotation points to napari layers
        self._sync_annotations_to_points()

        return True

    def _sync_annotations_to_points(self) -> None:
        """Sync loaded annotations back to napari point layers."""
        if self.viewer is None or 'positive_points' not in self.viewer.layers:
            return

        pos_coords = []
        neg_coords = []

        for label_id, cls in self._annotations.items():
            if label_id in self._centroids:
                coord = self._centroids[label_id]
                if cls == CLASS_POSITIVE:
                    pos_coords.append(coord)
                elif cls == CLASS_NEGATIVE:
                    neg_coords.append(coord)

        if pos_coords:
            self.viewer.layers['positive_points'].data = np.array(pos_coords)
        if neg_coords:
            self.viewer.layers['negative_points'].data = np.array(neg_coords)

        print(f"  Synced {len(pos_coords)} positive, {len(neg_coords)} negative points")

    def export_classified_labels(self, output_path: Path) -> None:
        """
        Export classified labels as a TIFF file.

        Positive cells get label values 1-N,
        Negative cells get label values N+1 to M.

        Parameters
        ----------
        output_path : Path
            Output TIFF file path
        """
        output_path = Path(output_path)
        positive_labels, negative_labels = self.classified_label_ids()

        # Build lookup table: old_label -> new_label
        max_label = int(self.labels.max())
        lut = np.zeros(max_label + 1, dtype=np.uint16)

        # Assign positive labels (1 to N)
        for new_id, old_id in enumerate(positive_labels, start=1):
            if old_id <= max_label:
                lut[old_id] = new_id

        # Assign negative labels (N+1 to M)
        offset = len(positive_labels)
        for new_id, old_id in enumerate(negative_labels, start=1):
            if old_id <= max_label:
                lut[old_id] = offset + new_id

        # Apply lookup table (vectorized)
        output = lut[self.labels]

        # Save
        tifffile.imwrite(str(output_path), output)

        print(f"\nExported classified labels to: {output_path}")
        print(f"  Positive cells: labels 1-{len(positive_labels)}")
        print(f"  Negative cells: labels {offset+1}-{offset+len(negative_labels)}")

    def classified_label_ids(self, threshold: float = 0.5
                             ) -> Tuple[List[int], List[int]]:
        """Split all classified labels into ``(positive, negative)`` id lists.

        Annotations take precedence over predictions; a predicted label is
        positive when its probability is at least *threshold*.  Labels
        without annotation or prediction are in neither list.
        """
        positive, negative = [], []
        for label_id in self._all_labels:
            if label_id in self._annotations:
                is_pos = self._annotations[label_id] == CLASS_POSITIVE
            elif label_id in self._predictions:
                is_pos = self._predictions[label_id] >= threshold
            else:
                continue
            (positive if is_pos else negative).append(label_id)
        return positive, negative

    def export_class_labels(self, positive_path: Path, negative_path: Path,
                            spheres: bool = False) -> Tuple[int, int]:
        """Export positive and negative nuclei as two separate label TIFFs.

        Unlike :meth:`export_classified_labels`, the ORIGINAL label ids are
        kept in both files, so a nucleus has the same id in the positive
        file, the negative file (whichever it falls in), the repaired label
        stack and the classification CSV.  With *spheres* the cells are the
        centroid spheres (:meth:`sphere_labels`) instead of the masks.

        Returns
        -------
        (n_positive, n_negative) : tuple of int
        """
        positive_labels, negative_labels = self.classified_label_ids()
        source = self.sphere_labels() if spheres else self.labels
        max_label = int(self.labels.max())
        for path, ids in ((positive_path, positive_labels),
                          (negative_path, negative_labels)):
            keep = np.zeros(max_label + 1, dtype=bool)
            keep[[i for i in ids if i <= max_label]] = True
            output = np.where(keep[source], source, 0).astype(np.uint16)
            tifffile.imwrite(str(Path(path)), output)
            print(f"Exported {len(ids)} labels to: {path}")
        return len(positive_labels), len(negative_labels)

    def get_annotation_status(self) -> Dict[str, int]:
        """Get current annotation counts."""
        n_pos = sum(1 for c in self._annotations.values() if c == CLASS_POSITIVE)
        n_neg = sum(1 for c in self._annotations.values() if c == CLASS_NEGATIVE)
        return {
            'positive': n_pos,
            'negative': n_neg,
            'total': n_pos + n_neg,
            'remaining': len(self._all_labels) - n_pos - n_neg
        }


def parse_channel_list(text: Union[str, int]) -> List[int]:
    """Every channel a ``Ch:`` field reads: ``"1, c0+c3"`` -> ``[1, 0, 3]``;
    blank -> ``[0]``.  See :mod:`channel_expression` for the entries."""
    chans = [c for spec in parse_channel_specs(text) for c in spec.channels]
    return list(dict.fromkeys(chans))   # de-duplicate, keep order


def load_volume(path: Union[str, Path], channel: int = 0) -> np.ndarray:
    """One volume: the whole stack of a TIFF, or *channel* of an IMS file."""
    from preprocessing import load_tiff_stack, load_imaris_stack

    path = Path(path)
    if path.suffix.lower() == '.ims':
        print(f"  Loading: {path.name} [c{channel}]")
        data, _ = load_imaris_stack(path, channel=channel)
    else:
        print(f"  Loading: {path.name}")
        data, _ = load_tiff_stack(path)
    print(f"    shape={data.shape}, dtype={data.dtype}")
    return data


def load_markers(path: Optional[Union[str, Path]], specs: List[ChannelSpec],
                 kind: str) -> Dict[str, np.ndarray]:
    """Marker volumes for the entries of a ``Ch:`` field.

    Parameters
    ----------
    path : str or Path or None
        Marker file; None or empty gives no markers.
    specs : list of ChannelSpec
        Entries of the ``Ch:`` field (channels or channel expressions).
    kind : str
        ``'mask'`` (boolean volumes, > 0) or ``'intensity'``.

    Returns
    -------
    dict
        ``{f'{kind}_{label}': volume}``, e.g. ``intensity_c1`` or
        ``intensity_c0+c1+c7``.  Each channel is read once.
    """
    if not path:
        return {}
    binary = kind == 'mask'
    volumes = load_specs(specs, lambda ch: load_volume(path, ch), binary=binary)
    markers = {}
    for label, vol in volumes.items():
        name = f'{kind}_{label}'
        if binary:
            print(f"    {name} foreground: {vol.mean() * 100:.1f}%")
        markers[name] = vol
    return markers


_CHANNEL_FIELD_TOOLTIP = (
    'Comma-separated; one marker per entry: a channel (1) or an expression '
    'over channels c<N> -- c0+c1+c7, 0.5*c2-c4, max(c0,c1), mean(c0,c1,c7). '
    'c0+c2+c3, 0, 2, 3 = the composite and each of its channels'
)


_IMAGE_FILE_TYPES = [('Image files', '*.tif *.tiff *.ims'), ('TIFF files', '*.tif *.tiff'),
                     ('Imaris files', '*.ims'), ('All files', '*.*')]
_VOXEL_KEYS = ('voxel_z', 'voxel_y', 'voxel_x')
_VOXEL_TYPED = ('<span style="color:#666">um -- typed; an .ims file above fills it '
                'from its metadata</span>')


class ClassifierWidgets:
    """Widget interface for interactive classifier in Jupyter notebooks."""

    def __init__(self):
        """Initialize widget controls."""
        if not WIDGETS_AVAILABLE:
            raise ImportError("ipywidgets required. Install with: pip install ipywidgets")

        self.widgets: Dict[str, widgets.Widget] = {}
        self._create_widgets()

    def _file_field(self, key: str, label: str, placeholder: str) -> None:
        """``<key>_path`` (text) and ``<key>_browse`` (button): a
        ``morphisto_widgets.file_row``; an ``.ims`` file chosen there fills
        the voxel size from its metadata."""
        import morphisto_widgets as mw

        text, row = mw.file_row(label, '', placeholder, _IMAGE_FILE_TYPES, width='540px')
        text.style.description_width = '140px'
        text.observe(lambda change: self.fill_voxel_size(change['new']), names='value')
        self.widgets[f'{key}_path'] = text
        self.widgets[f'{key}_browse'] = row.children[1]

    def _create_widgets(self) -> None:
        """Create all widget controls."""

        # === Labels ===
        self._file_field('labels', 'Nuclei labels:', 'Path to nuclear labels (TIFF or IMS)...')

        # === Original nucleus channel (optional): shown for inspection and
        # correction, not measured ===
        self._file_field(
            'nuclei', 'Nuclei intensities:',
            '(Optional) Original nucleus channel, for inspection (TIFF or IMS)...')
        self.widgets['nuclei_channel'] = widgets.Text(
            value='0',
            placeholder='5 or c0+c5',
            description='Ch:',
            style={'description_width': '30px'},
            layout=widgets.Layout(width='220px'),
            tooltip='The nucleus channel (5) or an expression over channels (c0+c5)'
        )

        # === Binary mask (optional) ===
        self._file_field('mask', 'Binary cell mask:',
                         '(Optional) Binary cell mask (TIFF or IMS)...')
        self.widgets['mask_channel'] = widgets.Text(
            value='0',
            placeholder='0 or 1, c0+c7',
            description='Ch:',
            style={'description_width': '30px'},
            layout=widgets.Layout(width='220px'),
            tooltip=_CHANNEL_FIELD_TOOLTIP
        )

        # === Intensity channel (optional) ===
        self._file_field('intensity', 'Cell intensities:',
                         '(Optional) Intensity / membrane channel (TIFF or IMS)...')
        self.widgets['intensity_channel'] = widgets.Text(
            value='0',
            placeholder='0 or c0+c2+c3, 0, 2, 3',
            description='Ch:',
            style={'description_width': '30px'},
            layout=widgets.Layout(width='220px'),
            tooltip=_CHANNEL_FIELD_TOOLTIP
        )

        # What a cell is while annotating and reviewing: its mask, or a
        # sphere at its centroid (easier to judge); results belong to the
        # label ids either way.  The sphere is also the one measured.
        self.widgets['cell_view'] = widgets.ToggleButtons(
            options=[('Labels', 'labels'), ('Centroid spheres', 'spheres')],
            value='labels',
            description='Show cells as:',
            style={'description_width': '100px'},
            tooltips=['Annotate and review the nucleus masks',
                      'Annotate and review a sphere at each nucleus centroid'])
        self.widgets['sphere_radius'] = widgets.FloatText(
            value=ClassifierConfig.centroid_radius_um, description='Sphere (um):',
            style={'description_width': '100px'}, layout=widgets.Layout(width='180px'))
        self.widgets['sphere_z_radius'] = widgets.FloatText(
            value=ClassifierConfig.centroid_radius_um, description='Z (um):',
            style={'description_width': '50px'}, layout=widgets.Layout(width='130px'))
        self.widgets['sphere_round'] = widgets.Checkbox(
            value=True, description='Round', indent=False,
            layout=widgets.Layout(width='80px'))

        def grey_out(_=None) -> None:
            no_sphere = self.widgets['cell_view'].value == 'labels'
            self.widgets['sphere_radius'].disabled = no_sphere
            self.widgets['sphere_round'].disabled = no_sphere
            self.widgets['sphere_z_radius'].disabled = (
                no_sphere or self.widgets['sphere_round'].value)

        for name in ('cell_view', 'sphere_round'):
            self.widgets[name].observe(grey_out, names='value')
        grey_out()

        # Voxel spacing: from the metadata of an .ims file chosen above, else
        # typed (TIFF files do not record it); editable either way
        self.widgets['voxel_z'] = widgets.FloatText(
            value=2.0,
            description='Voxel Z:',
            style={'description_width': '100px'},
            layout=widgets.Layout(width='180px')
        )

        self.widgets['voxel_y'] = widgets.FloatText(
            value=0.461,
            description='Voxel Y:',
            style={'description_width': '100px'},
            layout=widgets.Layout(width='180px')
        )

        self.widgets['voxel_x'] = widgets.FloatText(
            value=0.461,
            description='Voxel X:',
            style={'description_width': '100px'},
            layout=widgets.Layout(width='180px')
        )

        self.widgets['voxel_note'] = widgets.HTML(_VOXEL_TYPED)
        self._filling_voxel = False

        def typed(_=None) -> None:
            if not self._filling_voxel:
                self.widgets['voxel_note'].value = _VOXEL_TYPED

        for key in _VOXEL_KEYS:
            self.widgets[key].observe(typed, names='value')

        # Status display
        self.widgets['status'] = widgets.HTML(
            value='<b>Status:</b> Ready to load data'
        )

    def fill_voxel_size(self, path) -> Optional[Tuple[float, float, float]]:
        """Voxel Z / Y / X from the metadata of *path* when it is an ``.ims``
        file that records them (the fields stay editable); None otherwise."""
        import html

        from morphology_inputs import file_voxel_spacing

        spacing = file_voxel_spacing(path)
        if spacing is None:
            return None
        self._filling_voxel = True
        try:
            for key, value in zip(_VOXEL_KEYS, spacing):
                self.widgets[key].value = float(value)
        finally:
            self._filling_voxel = False
        self.widgets['voxel_note'].value = (
            f'<span style="color:#666">um, from {html.escape(Path(path).name)}</span>')
        return spacing

    def input_fields(self) -> Dict[str, widgets.Widget]:
        """The fields a later session starts from (``morphisto_io.Remembered``);
        the voxel size first, so that of an ``.ims`` file filled in after it wins."""
        keys = (*_VOXEL_KEYS, 'cell_view', 'sphere_radius', 'sphere_z_radius',
                'sphere_round', 'labels_path', 'nuclei_path', 'nuclei_channel',
                'mask_path', 'mask_channel', 'intensity_path', 'intensity_channel')
        return {key: self.widgets[key] for key in keys}

    def start(self, notebook: str, workspace_dir=None):
        """Fill the fields: the nuclei labels with notebook E's newest export
        in *workspace_dir* (``E_nuclear_segmentation/*.tif``), every field
        still blank -- and the ``Ch:`` fields still at channel 0 -- with the
        last load's values.

        Returns
        -------
        morphisto_io.Remembered
            ``.save()`` it once a load succeeded.
        """
        import morphisto_io as mio
        import morphisto_widgets as mw

        if workspace_dir and not self.widgets['labels_path'].value.strip():
            self.widgets['labels_path'].value = mw.latest_file(
                Path(workspace_dir) / 'E_nuclear_segmentation', '*.tif')
        channels = [self.widgets[f'{k}_channel'] for k in ('nuclei', 'mask', 'intensity')]
        untouched = [w for w in channels if w.value.strip() == '0']
        for w in untouched:                  # blank: Remembered fills only blank text
            w.value = ''
        remembered = mio.Remembered(notebook, self.input_fields())
        remembered.fill()
        for w in untouched:
            if not w.value.strip():
                w.value = '0'
        return remembered

    def display_file_selection(self) -> None:
        """Display the fields: a row per file (Browse, ``Ch:``), the cell
        view, the voxel size and the status."""
        w = self.widgets
        rows = [widgets.HBox([w['labels_path'], w['labels_browse']])]
        rows += [widgets.HBox([w[f'{k}_path'], w[f'{k}_browse'], w[f'{k}_channel']])
                 for k in ('nuclei', 'mask', 'intensity')]
        container = widgets.VBox([
            *rows,
            widgets.HBox([w['cell_view'], w['sphere_radius'], w['sphere_z_radius'],
                          w['sphere_round']]),
            widgets.HBox([w['voxel_z'], w['voxel_y'], w['voxel_x'], w['voxel_note']]),
            w['status'],
        ])
        display(container)

    def get_file_paths(self) -> Dict[str, Any]:
        """Get file paths and parameters from widgets.

        ``mask_specs`` / ``intensity_specs`` hold one
        :class:`~channel_expression.ChannelSpec` per comma-separated entry
        of the ``Ch:`` fields (a channel or an expression such as
        ``c0+c1+c7``).  ``mask_channels`` / ``intensity_channels`` list
        every channel the entries read; ``mask_channel`` /
        ``intensity_channel`` keep the first one for older cells.
        ``nuclei_path`` / ``nuclei_specs``: the original nucleus channel,
        shown for inspection only.
        """
        mask_specs = parse_channel_specs(self.widgets['mask_channel'].value)
        int_specs = parse_channel_specs(self.widgets['intensity_channel'].value)
        mask_ch = parse_channel_list(self.widgets['mask_channel'].value)
        int_ch = parse_channel_list(self.widgets['intensity_channel'].value)
        return {
            'labels_path': self.widgets['labels_path'].value,
            'nuclei_path': self.widgets['nuclei_path'].value or None,
            'nuclei_specs': parse_channel_specs(self.widgets['nuclei_channel'].value),
            'mask_path': self.widgets['mask_path'].value or None,
            'intensity_path': self.widgets['intensity_path'].value or None,
            'mask_channel': mask_ch[0],
            'intensity_channel': int_ch[0],
            'mask_specs': mask_specs,
            'intensity_specs': int_specs,
            'mask_channels': mask_ch,
            'intensity_channels': int_ch,
            'cell_view': self.widgets['cell_view'].value,
            'centroid_radius_um': self.widgets['sphere_radius'].value,
            'centroid_z_radius_um': (None if self.widgets['sphere_round'].value
                                     else self.widgets['sphere_z_radius'].value),
            'voxel_spacing': (
                self.widgets['voxel_z'].value,
                self.widgets['voxel_y'].value,
                self.widgets['voxel_x'].value
            )
        }

    def update_status(self, message: str, color: str = 'black') -> None:
        """Update status display."""
        self.widgets['status'].value = f'<b style="color:{color}">Status:</b> {message}'


def load_classifier_data(
    labels_path: str,
    marker_path: str,
    context_path: Optional[str] = None,
    marker_channel: int = 0,
    context_channel: int = 0
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Load data for the classifier, auto-detecting file format.

    Parameters
    ----------
    labels_path : str
        Path to nuclear labels (TIFF or IMS)
    marker_path : str
        Path to marker channel (TIFF or IMS)
    context_path : str, optional
        Path to context image (TIFF or IMS)
    marker_channel : int
        Channel index for marker if IMS
    context_channel : int
        Channel index for context if IMS

    Returns
    -------
    labels : np.ndarray
        Nuclear segmentation labels
    marker : np.ndarray
        Marker channel image
    context : np.ndarray or None
        Context image if provided
    """
    from preprocessing import load_tiff_stack, load_imaris_stack

    # Load labels (auto-detect format)
    labels_path = Path(labels_path)
    print(f"Loading labels: {labels_path}")

    if labels_path.suffix.lower() == '.ims':
        labels, _ = load_imaris_stack(labels_path, channel=0)
    else:
        labels, _ = load_tiff_stack(labels_path)
    labels = labels.astype(np.int32)

    # Load marker (auto-detect format)
    marker_path = Path(marker_path)
    print(f"Loading marker: {marker_path}")

    if marker_path.suffix.lower() == '.ims':
        marker, _ = load_imaris_stack(marker_path, channel=marker_channel)
    else:
        marker, _ = load_tiff_stack(marker_path)

    # Load context if provided
    context = None
    if context_path:
        context_path = Path(context_path)
        print(f"Loading context: {context_path}")

        if context_path.suffix.lower() == '.ims':
            context, _ = load_imaris_stack(context_path, channel=context_channel)
        else:
            context, _ = load_tiff_stack(context_path)

    return labels, marker, context


def load_single_ims_data(
    ims_path: str,
    nuclei_channel: int = 0,
    cells_channel: int = 1,
    intensity_channel: int = 2
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Load nuclei labels, cell labels, and intensity from a single IMS file.

    Parameters
    ----------
    ims_path : str
        Path to IMS file containing all channels
    nuclei_channel : int
        Channel index for nuclei labels
    cells_channel : int
        Channel index for cell labels
    intensity_channel : int
        Channel index for intensity context (-1 to skip)

    Returns
    -------
    nuclei_labels : np.ndarray
        Nuclear segmentation labels (int32)
    cell_labels : np.ndarray
        Cell segmentation labels (int32)
    intensity : np.ndarray or None
        Intensity image for context
    """
    from preprocessing import load_imaris_stack

    ims_path = Path(ims_path)
    print(f"Loading from single IMS: {ims_path}")

    if not ims_path.exists():
        raise FileNotFoundError(f"IMS file not found: {ims_path}")

    # Load nuclei labels
    print(f"  Loading nuclei labels (channel {nuclei_channel})...")
    nuclei_labels, _ = load_imaris_stack(ims_path, channel=nuclei_channel)
    nuclei_labels = nuclei_labels.astype(np.int32)
    print(f"    Shape: {nuclei_labels.shape}, unique labels: {len(np.unique(nuclei_labels)) - 1}")

    # Load cell labels
    print(f"  Loading cell labels (channel {cells_channel})...")
    cell_labels, _ = load_imaris_stack(ims_path, channel=cells_channel)
    cell_labels = cell_labels.astype(np.int32)
    print(f"    Shape: {cell_labels.shape}, unique labels: {len(np.unique(cell_labels)) - 1}")

    # Load intensity if requested
    intensity = None
    if intensity_channel >= 0:
        print(f"  Loading intensity (channel {intensity_channel})...")
        intensity, _ = load_imaris_stack(ims_path, channel=intensity_channel)
        print(f"    Shape: {intensity.shape}, dtype: {intensity.dtype}")

    return nuclei_labels, cell_labels, intensity


def forget_features_near(classifier: InteractiveCellClassifier,
                         region: Tuple[slice, ...]) -> None:
    """Drop the cached ring, background and territory features of every
    nucleus near *region* (a box of the volume) after its labels changed.

    Near: within reach of features that look beyond the nucleus -- the
    background shell (ring + background um), or twice the territory reach
    (two nuclei share the voxels between them).  Shape and the nucleus'
    own voxels do not depend on the neighbours; farther nuclei keep their
    cache, so a retrain after an edit measures only what changed.
    """
    cfg = classifier.config
    territory_um = max(SHELL_EDGES_UM[-1], cfg.ring_radius_um)
    reach_um = max(cfg.ring_radius_um + cfg.background_um, 2 * territory_um)
    box = tuple(slice(max(0, s.start - int(np.ceil(reach_um / v))),
                      min(n, s.stop + int(np.ceil(reach_um / v))))
                for s, v, n in zip(region, classifier.voxel_spacing,
                                   classifier.labels.shape))
    near = np.unique(classifier.labels[box])
    for lid in near[near > 0].tolist():
        for key in (lid, ('bg', lid), ('territory', lid)):
            classifier._features_cache.pop(key, None)


def split_label(
    classifier: InteractiveCellClassifier,
    label_id: int,
    centres: Any,
    positive: List[bool],
    cut: str = 'neck',
    threshold: float = 0.5,
) -> List[int]:
    """Replace an undersegmented nucleus of *classifier* by one label per
    placed centre.

    Its voxels are divided among the centres (:func:`label_split.split_mask`:
    along the neck, or to the nearest centre); nothing outside it changes.
    Each piece gets a new id above the largest, its sphere at the centre
    as placed (not its centre of mass) and the class given for it -- a
    decision like Positive / Negative in review, with its point.  The
    original's class, prediction, cached features and points go; a
    blind-test nucleus passes the test set to its pieces, their classes
    as the calls.  Labels, spheres and predictions change in place, so
    the viewer and every later cell see the pieces; ``_split_from`` keeps
    the original id (that of the loaded labels) for the export.

    A module function rather than a method: notebook cells reload this
    module, and a classifier created before the reload keeps its old class.

    Parameters
    ----------
    classifier : InteractiveCellClassifier
    label_id : int
        The nucleus to split.
    centres : array-like, shape (n, 3)
        Voxel coordinates (z, y, x) inside the label, at least two.
    positive : list of bool
        Class of each piece, in the order of *centres*.
    cut : str
        ``'neck'`` or ``'nearest'``.
    threshold : float
        Threshold used to refresh the predictions layer.

    Returns
    -------
    list of int
        The new ids, in the order of *centres*.

    Raises
    ------
    ValueError
        Unknown label, not one class per centre, no free label id, or
        centres the split refuses (see :func:`label_split.split_mask`).
        Nothing changes then.
    """
    if label_id not in classifier._all_labels:
        raise ValueError(f'Label {label_id} is not one of the nuclei')
    centres = np.asarray(centres, float).reshape(-1, 3)
    if len(positive) != len(centres):
        raise ValueError('Give one class per centre')
    region, mask = classifier._nucleus_region(label_id, 0.0)
    offset = np.array([s.start for s in region])
    pieces = label_split.split_mask(mask, centres - offset, classifier.voxel_spacing,
                                    cut)
    first = max(int(classifier.labels.max()), max(classifier._all_labels),
                int(getattr(classifier, 'id_floor', 0))) + 1
    new_ids = list(range(first, first + len(centres)))
    if new_ids[-1] > np.iinfo(classifier.labels.dtype).max:
        raise ValueError(f'No free label id for {len(new_ids)} pieces in '
                         f'{classifier.labels.dtype} labels')

    classifier._move_points([label_id], None)        # its points, while it is shown
    box = classifier.labels[region]
    for piece, new_id in enumerate(new_ids, 1):
        box[pieces == piece] = new_id
    in_test_set = label_id in getattr(classifier, '_test_ids', ())
    splits = classifier.__dict__.setdefault('_split_from', {})
    original = splits.pop(label_id, label_id)
    classifier.forget_label(label_id)
    classes = [CLASS_POSITIVE if p else CLASS_NEGATIVE for p in positive]
    for new_id, centre, cls in zip(new_ids, centres, classes):
        classifier._all_labels.append(new_id)
        classifier._centroids[new_id] = centre.copy()
        classifier._annotations[new_id] = cls
        splits[new_id] = original
        if in_test_set:
            classifier._test_ids.append(new_id)
            classifier._test_calls[new_id] = cls

    # New boxes, spheres and territory owners.  The nuclei cover the same
    # voxels, so the neighbours' features stay valid
    classifier._bbox_slices = None
    classifier._territory_maps = None
    classifier._sphere_labels = None
    classifier._nuclei_class_lut = None

    for cls in (CLASS_POSITIVE, CLASS_NEGATIVE):
        classifier._move_points([i for i, c in zip(new_ids, classes) if c == cls], cls)
    if classifier.viewer is not None and 'nuclei' in classifier.viewer.layers:
        classifier.viewer.layers['nuclei'].data = classifier.labels
        classifier.viewer.layers['nuclei'].refresh()
    classifier._update_predictions_layer(threshold)
    return new_ids


def retrain_and_predict(classifier: InteractiveCellClassifier,
                        threshold: float = 0.5) -> bool:
    """Train again on the whole annotation pool, then predict the rest.

    Uses the feature mode and features of the last ``train()`` call, so
    decisions made during review (``assign_class``) are added to the pool
    without revisiting the training cells.  Cached features are reused.

    A module function rather than a method: notebook cells reload this
    module, and a classifier created before the reload keeps its old class.

    Returns
    -------
    bool
        False if the classifier was never trained or training failed.
    """
    mode = getattr(classifier, '_training_feature_mode', None)
    if mode is None:
        print("ERROR: Train once first (run the classifier cell)")
        return False
    if not classifier.train(
            feature_mode=mode,
            selected_features=getattr(classifier, '_training_selected_features', None)):
        return False
    classifier.predict(threshold=threshold)
    return True


HAND_SOURCES = ('annotation', 'F review')


def load_classes_csv(classifier: 'InteractiveCellClassifier',
                     csv_path: Union[str, Path]) -> str:
    """Restore class assignments from an exported classification CSV.

    Rows whose ``source`` is in ``HAND_SOURCES`` (F annotations and G's hand
    classes) become annotations; all other rows become predictions.

    Parameters
    ----------
    classifier : InteractiveCellClassifier
        Receives the annotations and predictions (previous ones are cleared).
    csv_path : str or Path
        CSV with at least ``label_id`` and ``class`` columns.

    Returns
    -------
    str
        Summary message.
    """
    df = pd.read_csv(csv_path)
    required = {'label_id', 'class'}
    if not required.issubset(df.columns):
        raise ValueError(f'CSV missing columns: {required - set(df.columns)}')

    has_prob = 'probability' in df.columns
    has_source = 'source' in df.columns
    valid_labels = set(classifier._all_labels)

    classifier._annotations.clear()
    classifier._predictions.clear()

    n_ann, n_pred, n_skip = 0, 0, 0
    for _, row in df.iterrows():
        lid = int(row['label_id'])
        if lid not in valid_labels:
            n_skip += 1
            continue

        cls = str(row['class']).strip().lower()
        if cls not in ('positive', 'negative'):
            continue

        is_annotation = (has_source
                         and str(row.get('source', '')).strip() in HAND_SOURCES)

        if is_annotation:
            classifier._annotations[lid] = (
                CLASS_POSITIVE if cls == 'positive' else CLASS_NEGATIVE
            )
            n_ann += 1
        else:
            if has_prob and not pd.isna(row['probability']):
                prob = float(row['probability'])
            else:
                prob = 1.0 if cls == 'positive' else 0.0
            classifier._predictions[lid] = prob
            n_pred += 1

    msg = f"Loaded CSV: {n_ann} annotations, {n_pred} predictions"
    if n_skip:
        msg += f", {n_skip} skipped (not in current labels)"
    return msg


def pool_changes(annotations: Dict[int, int], trained: Dict[int, int]) -> int:
    """Annotations that are new or changed relative to the *trained* pool."""
    return sum(1 for lid, cls in annotations.items() if trained.get(lid) != cls)


# Checkbox columns per marker: title, name prefixes
_FEATURE_COLUMNS = (('Nuclear (overlap)', ('nuc_',)),
                    ('Ring (surrounding)', ('ring_', 'ratio')),
                    ('Centroid sphere', ('sphere_',)),
                    ('Background', ('bg_',)),
                    ('Territory (own)', ('shell_', 'sector_', 'polarity')))


def feature_checkboxes(
    classifier: InteractiveCellClassifier,
    selected: Optional[List[str]] = None,
) -> Tuple['widgets.VBox', Dict[str, 'widgets.Checkbox']]:
    """Checkbox grid of every feature: one row per marker (nuclear, ring,
    sphere, background and territory columns), then one row of nucleus-shape
    features.

    Parameters
    ----------
    classifier : InteractiveCellClassifier
    selected : list of str, optional
        Features to tick (e.g. those of the last training); by default all
        except shape and territory -- ticked on purpose and checked on the
        blind test set (neither improved the NA13 classification).

    Returns
    -------
    grid : widgets.VBox
    boxes : dict
        ``{feature name: Checkbox}`` in :meth:`feature_names` ('both') order.
    """
    names = classifier.feature_names('both')
    ticked = set(default_features(classifier, 'ring') if selected is None else selected)
    boxes = {f: widgets.Checkbox(
        value=f in ticked,
        description=f.split(':')[-1], indent=False,
        layout=widgets.Layout(width='150px')) for f in names}
    rows = []
    for m in classifier.marker_names:
        mine = [f for f in names if feature_group(f) != 'shape'
                and (':' not in f or f.split(':')[0] == m)]
        cols = [widgets.VBox([widgets.HTML(f'<b>{title}</b>')] +
                             [boxes[f] for f in mine
                              if f.split(':')[-1].startswith(prefixes)])
                for title, prefixes in _FEATURE_COLUMNS]
        rows.append(widgets.VBox([widgets.HTML(f'<h4>{m}</h4>'), widgets.HBox(cols)]))
    shape = [boxes[f] for f in names if feature_group(f) == 'shape']
    rows.append(widgets.VBox([widgets.HTML('<h4>Nucleus shape (all markers)</h4>'),
                              widgets.HBox(shape, layout=widgets.Layout(flex_flow='row wrap'))]))
    return widgets.VBox(rows), boxes


# Training settings of the notebook ('Set up training') per region, next to
# the other <notebook>_defaults.json files
TRAINING_DEFAULTS_PATH = Path(__file__).parent / 'E_training_defaults.json'


def default_features(classifier: InteractiveCellClassifier, mode: str) -> List[str]:
    """Features ticked when nothing else is known: for 'centroid' the sphere
    signal alone (:data:`SPHERE_STATS`, nothing from the mask outline),
    otherwise all but the opt-in shape and territory groups."""
    names = classifier.feature_names('both')
    if mode == 'centroid':
        return [f for f in names if f.split(':')[-1] in SPHERE_STATS]
    return [f for f in names if feature_group(f) not in ('shape', 'territory')]


def _saved_defaults(path: Path) -> Dict[str, Dict[str, Any]]:
    """``{region: settings}`` saved with 'Set as default'."""
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


def training_settings(classifier: InteractiveCellClassifier, region: str,
                      path: Path = TRAINING_DEFAULTS_PATH) -> Dict[str, Any]:
    """The settings the training panel shows for *region*: those of the last
    training (or loaded session) if it used this region, else the defaults
    saved for it, else the current radii and :func:`default_features`.

    Returns
    -------
    dict
        ``ring_radius``, ``background``, ``centroid_radius``,
        ``centroid_z_radius`` (um, None for a round sphere) and ``selected``
        (feature names).
    """
    cfg = classifier.config
    current = {'ring_radius': cfg.ring_radius_um, 'background': cfg.background_um,
               'centroid_radius': cfg.centroid_radius_um,
               'centroid_z_radius': cfg.centroid_z_radius_um}
    own = getattr(classifier, '_training_selected_features', None)
    if getattr(classifier, '_training_feature_mode', None) == region and own is not None:
        return {**current, 'selected': list(own)}
    saved = _saved_defaults(path).get(region)
    if saved:
        return {**{key: saved[key] for key in current},
                'selected': classifier.carry_over_features(saved['selected_features'],
                                                           saved['marker_names'])}
    return {**current, 'selected': default_features(classifier, region)}


def save_training_defaults(classifier: InteractiveCellClassifier,
                           settings: Dict[str, Any],
                           path: Path = TRAINING_DEFAULTS_PATH) -> Path:
    """Store the panel's settings as the defaults of its region: radii and
    the ticked features with the markers they were ticked for.  Other
    regions' defaults are kept.

    Parameters
    ----------
    classifier : InteractiveCellClassifier
    settings : dict
        The widgets from :func:`training_panel`.
    path : Path

    Returns
    -------
    Path
        The file written.
    """
    path = Path(path)
    data = _saved_defaults(path)
    data[settings['feature_mode'].value] = {
        'ring_radius': settings['ring_radius'].value,
        'background': settings['background'].value,
        'centroid_radius': settings['centroid_radius'].value,
        'centroid_z_radius': _z_radius(settings),
        'marker_names': classifier.marker_names,
        'selected_features': [f for f, box in settings['feature_checkboxes'].items()
                              if box.value],
    }
    path.write_text(json.dumps(data, indent=2))
    return path


def training_defaults_button(classifier: InteractiveCellClassifier,
                             settings: Dict[str, Any],
                             path: Path = TRAINING_DEFAULTS_PATH) -> 'widgets.HBox':
    """'Set as default' button for the training settings, with a status line;
    see :func:`save_training_defaults`."""
    button = widgets.Button(description='Set as default', button_style='success',
                            icon='save', layout=widgets.Layout(width='160px'),
                            tooltip='Start every new classification of this region '
                                    'with these settings')
    status = widgets.HTML('')

    def _save(_):
        written = save_training_defaults(classifier, settings, path)
        region = {mode: label for label, mode in REGION_OPTIONS}[
            settings['feature_mode'].value]
        status.value = f'Saved as default for {region}: {written.name}'

    button.on_click(_save)
    return widgets.HBox([button, status])


def training_panel(classifier: InteractiveCellClassifier,
                   path: Path = TRAINING_DEFAULTS_PATH
                   ) -> Tuple['widgets.VBox', Dict[str, Any]]:
    """The 'Set up training' panel: region, ring, background and sphere radii
    (um), a checkbox per feature and 'Set as default'.

    Opens with the region chosen when loading the data (``config.feature_mode``)
    and its settings (see :func:`training_settings`).  Switching the region
    ticks that region's features.  The sphere is round unless 'Round' is
    unticked, then its Z radius is set apart (the 5-voxel sphere of older
    sessions was 2.3 um across but 10 um along Z on NA13).  Sphere settings
    are greyed out for 'Mask + ring' unless the cells are shown as spheres,
    whose size they also set.

    Returns
    -------
    panel : widgets.VBox
    settings : dict
        ``feature_mode``, ``ring_radius``, ``background``, ``centroid_radius``,
        ``centroid_z_radius``, ``sphere_round``, ``feature_checkboxes`` and
        ``pools`` (the training pools of earlier samples to train on as well,
        :class:`training_pool.PoolPicker`) -- see :func:`apply_training_settings`.
    """
    slider = dict(style={'description_width': '120px'},
                  layout=widgets.Layout(width='350px'))
    region = widgets.ToggleButtons(options=REGION_OPTIONS,
                                   value=classifier.config.feature_mode,
                                   description='Region:', button_style='info',
                                   style={'description_width': '60px'})
    ring = widgets.FloatSlider(min=0.5, max=10.0, step=0.5,
                               description='Ring radius (um):', **slider)
    background = widgets.FloatSlider(min=1.0, max=10.0, step=0.5,
                                     description='Background (um):', **slider)
    sphere = widgets.FloatSlider(min=0.5, max=10.0, step=0.25,
                                 description='Sphere radius (um):', **slider)
    z_radius = widgets.FloatSlider(min=0.5, max=20.0, step=0.25,
                                   description='Sphere Z radius (um):', **slider)
    round_sphere = widgets.Checkbox(description='Round', indent=False,
                                    layout=widgets.Layout(width='90px'))
    grid, boxes = feature_checkboxes(classifier, [])
    from training_pool import PoolPicker
    pools = PoolPicker()
    pools.pools = list(getattr(classifier, '_training_pools', None) or [])
    pools.add([])                                       # lists those of the session
    settings = {'feature_mode': region, 'ring_radius': ring, 'background': background,
                'centroid_radius': sphere, 'centroid_z_radius': z_radius,
                'sphere_round': round_sphere, 'feature_checkboxes': boxes,
                'pools': pools}

    def grey_out(_=None) -> None:
        no_sphere = region.value == 'ring' and classifier.config.cell_view != 'spheres'
        sphere.disabled = round_sphere.disabled = no_sphere
        z_radius.disabled = no_sphere or round_sphere.value
        if round_sphere.value:
            z_radius.value = sphere.value          # shows the round sphere's Z

    def show(mode: str, radii: bool) -> None:
        values = training_settings(classifier, mode, path)
        if radii:
            ring.value, background.value = values['ring_radius'], values['background']
            sphere.value = values['centroid_radius']
            round_sphere.value = values['centroid_z_radius'] is None
            z_radius.value = values['centroid_z_radius'] or values['centroid_radius']
        chosen = set(values['selected'])
        for name, box in boxes.items():
            box.value = name in chosen
        grey_out()

    show(region.value, radii=True)
    region.observe(lambda change: show(change['new'], radii=False), names='value')
    round_sphere.observe(grey_out, names='value')
    sphere.observe(grey_out, names='value')
    panel = widgets.VBox([
        widgets.HTML('<h4>Feature Extraction Settings</h4>'), region,
        widgets.VBox([ring, background, sphere,
                      widgets.HBox([z_radius, round_sphere])]),
        widgets.HTML('<h4>Select Features for Training</h4>'), grid, pools.widget,
        training_defaults_button(classifier, settings, path)])
    return panel, settings


def _z_radius(settings: Dict[str, Any]) -> Optional[float]:
    """The sphere's Z radius set in the panel; None while 'Round'."""
    return None if settings['sphere_round'].value else settings['centroid_z_radius'].value


def apply_training_settings(classifier: InteractiveCellClassifier,
                            settings: Dict[str, Any]) -> Tuple[str, List[str]]:
    """Put the panel's region and radii into ``classifier.config`` (so the
    panel reopens with them) and its earlier samples' training pools into
    the classifier; return what to train on.

    Parameters
    ----------
    classifier : InteractiveCellClassifier
    settings : dict
        The widgets from :func:`training_panel`.

    Returns
    -------
    mode : str
        'ring', 'centroid' or 'both'.
    selected : list of str
        The ticked features that exist in *mode*, in feature order.
    """
    cfg = classifier.config
    sphere = (cfg.centroid_radius_um, cfg.centroid_z_radius_um)
    cfg.feature_mode = mode = settings['feature_mode'].value
    cfg.ring_radius_um = settings['ring_radius'].value
    cfg.background_um = settings['background'].value
    cfg.centroid_radius_um = settings['centroid_radius'].value
    cfg.centroid_z_radius_um = _z_radius(settings)
    if cfg.cell_view == 'spheres' and sphere != (cfg.centroid_radius_um,
                                                 cfg.centroid_z_radius_um):
        classifier._update_predictions_layer()          # the spheres shown
    if 'pools' in settings:
        classifier._training_pools = list(settings['pools'].pools)
    boxes = settings['feature_checkboxes']
    return mode, [f for f in classifier.feature_names(mode) if boxes[f].value]


# The cell under review: outlined in yellow, a yellow ring well around it,
# on top of every layer -- as in every review of notebooks F and G
import review_highlight  # noqa: E402
from review_highlight import HIGHLIGHT_LAYER  # noqa: E402
from review_highlight import RING_LAYER as HIGHLIGHT_RING_LAYER  # noqa: E402,F401
# Split in review: the centres placed for the pieces, and the pieces they
# make (the controls are shared with notebook G's Seeds box)
from split_controls import (SPLIT_CENTRES_LAYER, SPLIT_PREVIEW_LAYER,  # noqa: E402
                            SplitControls)
from split_controls import SPLIT_COLORS as _SPLIT_COLORS  # noqa: E402,F401
from split_controls import UNDIVIDED as _UNDIVIDED  # noqa: E402,F401
from split_controls import piece_colormap as _piece_colormap  # noqa: E402,F401


def show_cell(classifier: InteractiveCellClassifier, label_id: int,
              zoom: float = 2.0, move: bool = True) -> None:
    """Centre the viewer on *label_id* and outline it in yellow, with a
    yellow ring around it (:mod:`review_highlight`); with ``move=False``
    only the outline (for a cell the user clicked on).  In the sphere view
    its sphere is outlined."""
    viewer, clf = classifier.viewer, classifier
    if move and label_id in clf._centroids:
        z, y, x = clf._centroids[label_id]
        scale = clf.voxel_spacing
        viewer.dims.set_point(0, z * scale[0])              # world coordinates
        viewer.camera.center = (0, y * scale[1], x * scale[2])
        viewer.camera.zoom = zoom
    centre = clf._centroids.get(label_id)
    if clf.config.cell_view == 'spheres' and centre is not None:
        bbox, sphere = clf._sphere_region(label_id)
        review_highlight.show_mask(viewer, bbox, sphere, clf.voxel_spacing, centre=centre)
        return
    if (clf._bbox_slices is None or label_id > len(clf._bbox_slices)
            or clf._bbox_slices[label_id - 1] is None):
        clf._precompute_bounding_boxes()                   # invalidated by edits
    review_highlight.show_labels(viewer, clf.labels, [label_id], clf._bbox_slices,
                                 clf.voxel_spacing, centre=centre)


def hide_cell_highlight(viewer) -> None:
    """Hide the outline and ring of :func:`show_cell`."""
    review_highlight.hide(viewer)


class UncertainCellNavigator:
    """
    Napari dock widget for navigating through uncertain cells.

    Shows cells with prediction probability near 0.5 (configurable margin)
    and allows stepping through them for manual review.  Any other cell --
    annotated, predicted or unclassified -- can be picked in the viewer
    ("Pick any cell": napari's picker on the cells' layer) and decided the
    same way.  Every decision joins the training pool; "Retrain + predict"
    retrains on the pool at any time.  The cell under review is shown in
    yellow.  "Split" replaces an undersegmented cell by one cell per centre
    placed in the viewer, each with its class (see
    :func:`split_label`).
    """

    _HIGHLIGHT_LAYER = HIGHLIGHT_LAYER

    def __init__(
        self,
        classifier: InteractiveCellClassifier,
        prob_margin: float = 0.2,
        zoom: float = 2.0
    ):
        """
        Initialize the navigator.

        Parameters
        ----------
        classifier : InteractiveCellClassifier
            The classifier instance with predictions
        prob_margin : float
            Cells with probability in [0.5-margin, 0.5+margin] are uncertain
        zoom : float
            Zoom level when navigating to cells
        """
        from qtpy.QtWidgets import (
            QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
            QLabel, QDoubleSpinBox, QSpinBox
        )
        from qtpy.QtCore import Qt

        self.classifier = classifier
        self.viewer = classifier.viewer
        self.prob_margin = prob_margin
        self.zoom = zoom
        review_highlight.remove_old_layers(self.viewer)   # boxes, crosshairs of before

        self._uncertain_cells = []  # List of (label_id, probability)
        self._current_idx = 0
        self._picked: Optional[int] = None     # cell clicked in the viewer
        self._showing_list = False             # the list's current cell is shown
        # Pool the classifier was last trained on (the navigator is created
        # right after training), to count decisions not yet trained on
        self._trained_pool = dict(classifier._annotations)

        # Build widget
        self.widget = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)

        # Title
        title = QLabel("Uncertain Cell Review")
        title.setStyleSheet("font-weight: bold; font-size: 14px;")
        layout.addWidget(title)

        # Status label
        self._status_label = QLabel("No predictions yet")
        self._status_label.setWordWrap(True)
        layout.addWidget(self._status_label)

        # Current cell info
        self._info_label = QLabel("")
        self._info_label.setStyleSheet("font-size: 12px; color: #666;")
        layout.addWidget(self._info_label)

        # Navigation buttons
        nav_layout = QHBoxLayout()

        self._prev_btn = QPushButton("<< Prev")
        self._prev_btn.clicked.connect(self._go_prev)
        nav_layout.addWidget(self._prev_btn)

        self._next_btn = QPushButton("Next >>")
        self._next_btn.clicked.connect(self._go_next)
        nav_layout.addWidget(self._next_btn)

        layout.addLayout(nav_layout)

        # Any cell, not only the listed ones: napari's picker on the layer
        # that shows the cells ('nuclei', or the centroid spheres)
        self._pick_layer = (SPHERES_LAYER if SPHERES_LAYER in self.viewer.layers
                            else 'nuclei')
        self._pick_btn = QPushButton("Pick any cell")
        self._pick_btn.setToolTip(
            f"Click a cell in the viewer (picker on the '{self._pick_layer}' layer)\n"
            "-- annotated, predicted or unclassified. Positive / Negative /\n"
            "Delete then apply to it; Prev / Next return to the list."
        )
        self._pick_btn.clicked.connect(self._enter_pick_mode)
        layout.addWidget(self._pick_btn)
        if self._pick_layer in self.viewer.layers:
            cells = self.viewer.layers[self._pick_layer]
            cells.events.selected_label.connect(self._on_pick)
            cells.selected_label = 0    # napari reports a pick only as a change

        # Assign buttons
        assign_layout = QHBoxLayout()

        self._pos_btn = QPushButton("Positive")
        self._pos_btn.setStyleSheet(class_colors.POSITIVE_BUTTON)
        self._pos_btn.clicked.connect(lambda: self._assign_current(True))
        assign_layout.addWidget(self._pos_btn)

        self._neg_btn = QPushButton("Negative")
        self._neg_btn.setStyleSheet(class_colors.NEGATIVE_BUTTON)
        self._neg_btn.clicked.connect(lambda: self._assign_current(False))
        assign_layout.addWidget(self._neg_btn)

        self._del_btn = QPushButton("Delete")
        self._del_btn.setStyleSheet(
            "background-color: #880E4F; color: white; font-weight: bold;"
        )
        self._del_btn.clicked.connect(self._delete_current)
        assign_layout.addWidget(self._del_btn)

        self._split_btn = QPushButton("Split")
        self._split_btn.setToolTip(
            "Two or more nuclei segmented as one: place a centre for each\n"
            "and give it its class; the cell is replaced by one per centre."
        )
        self._split_btn.clicked.connect(self._start_split)
        assign_layout.addWidget(self._split_btn)

        layout.addLayout(assign_layout)
        self._split = SplitControls(self.viewer, classifier.voxel_spacing,
                                    self._split_applied, self._split_cancelled)
        self._split_box = self._split.box
        layout.addWidget(self._split_box)

        # Training pool: review decisions join it; retrain at any time
        self._pool_label = QLabel("")
        self._pool_label.setWordWrap(True)
        layout.addWidget(self._pool_label)

        self._retrain_btn = QPushButton("Retrain + predict")
        self._retrain_btn.setToolTip(
            "Train again on the whole pool (initial points + decisions made\n"
            "here) with the features of the last training, predict the\n"
            "remaining cells and rebuild this list."
        )
        self._retrain_btn.clicked.connect(self._retrain)
        layout.addWidget(self._retrain_btn)

        # Margin control
        margin_layout = QHBoxLayout()
        margin_layout.addWidget(QLabel("Prob margin:"))

        self._margin_spin = QDoubleSpinBox()
        self._margin_spin.setRange(0.01, 0.5)
        self._margin_spin.setSingleStep(0.02)
        self._margin_spin.setDecimals(2)
        self._margin_spin.setValue(prob_margin)
        self._margin_spin.valueChanged.connect(self._on_margin_changed)
        margin_layout.addWidget(self._margin_spin)

        layout.addLayout(margin_layout)

        # Batch assign: accept the classifier's call for everything outside margin
        self._batch_label = QLabel("")
        self._batch_label.setWordWrap(True)
        self._batch_label.setStyleSheet("font-size: 11px; color: #888;")
        layout.addWidget(self._batch_label)

        batch_btn = QPushButton("Accept all outside margin")
        batch_btn.setToolTip(
            "Auto-assign cells with probability outside the margin band.\n"
            "Only the cells inside the margin remain for manual review."
        )
        batch_btn.clicked.connect(self._batch_accept)
        layout.addWidget(batch_btn)

        # Refresh button
        refresh_btn = QPushButton("Refresh List")
        refresh_btn.clicked.connect(self.update)
        layout.addWidget(refresh_btn)

        layout.addStretch()
        self.widget.setLayout(layout)

        # Initial update
        self.update()

    def update(self):
        """Refresh the list of uncertain cells from current predictions."""
        if self._splitting is not None:
            self._end_split()                  # a new list: the split is dropped
        self.prob_margin = self._margin_spin.value()
        self._picked = None
        self._update_pool_label()

        if not self.classifier._predictions:
            self._uncertain_cells = []
            self._status_label.setText("No predictions yet. Run predict() first.")
            self._info_label.setText("")
            self._update_buttons()
            return

        # Find uncertain cells
        low = 0.5 - self.prob_margin
        high = 0.5 + self.prob_margin

        uncertain = []
        for label_id, prob in self.classifier._predictions.items():
            if low <= prob <= high:
                uncertain.append((label_id, prob))

        # Sort by probability (closest to 0.5 first)
        uncertain.sort(key=lambda x: abs(x[1] - 0.5))

        self._uncertain_cells = uncertain
        self._current_idx = 0

        # Count cells outside margin (candidates for batch accept)
        n_auto_pos = sum(1 for _, p in self.classifier._predictions.items()
                         if p > high and _ not in self.classifier._annotations)
        n_auto_neg = sum(1 for _, p in self.classifier._predictions.items()
                         if p < low and _ not in self.classifier._annotations)

        self._status_label.setText(
            f"{len(uncertain)} cells to review  (prob {low:.2f} - {high:.2f})\n"
            f"{n_auto_pos + n_auto_neg} confident  ({n_auto_pos} pos, {n_auto_neg} neg)"
        )
        self._batch_label.setText(
            f"\"Accept all\" will lock in {n_auto_pos} positive + {n_auto_neg} negative"
        )

        self._update_display()

    def _update_display(self):
        """Update the info label and navigate to current cell."""
        self._showing_list = bool(self._uncertain_cells)
        self._update_buttons()

        if not self._uncertain_cells:
            self._info_label.setText("")
            self._hide_highlight()
            return

        label_id, prob = self._uncertain_cells[self._current_idx]
        self._info_label.setText(
            f"Cell {self._current_idx + 1}/{len(self._uncertain_cells)}\n"
            f"Label: {label_id}  |  Prob: {prob:.3f}"
        )

        self._goto_cell(label_id)

    def _goto_cell(self, label_id: int):
        """Navigate viewer to the specified cell and show it in yellow."""
        show_cell(self.classifier, label_id, self.zoom)

    def _hide_highlight(self):
        hide_cell_highlight(self.viewer)

    def _back_to_list(self) -> bool:
        """From a picked cell back to the list's current cell; True if so."""
        if self._picked is None and self._showing_list:
            return False
        self._picked = None
        self._update_display()
        return True

    def _go_prev(self):
        """Navigate to previous uncertain cell."""
        if not self._back_to_list() and self._current_idx > 0:
            self._current_idx -= 1
            self._update_display()

    def _go_next(self):
        """Navigate to next uncertain cell."""
        if (not self._back_to_list()
                and self._current_idx < len(self._uncertain_cells) - 1):
            self._current_idx += 1
            self._update_display()

    def _enter_pick_mode(self):
        """Picker on the cells' layer: each click selects a cell."""
        layer = self.viewer.layers[self._pick_layer]
        layer.mode = 'pick'
        self.viewer.layers.selection.active = layer
        layer.selected_label = 0        # so even the same cell is a change

    def _on_pick(self, event=None):
        """A cell picked in the viewer becomes the one under review."""
        layer = self.viewer.layers[self._pick_layer]
        label_id = int(layer.selected_label)
        if (label_id <= 0 or label_id not in self.classifier._all_labels
                or self._splitting is not None):
            return
        try:
            self._picked = label_id
            self._showing_list = False
            show_cell(self.classifier, label_id, move=False)
            self._info_label.setText(
                f"Picked: label {label_id}  |  {self._describe(label_id)}")
            self._update_buttons()
        except RuntimeError:            # panel closed: stop listening
            layer.events.selected_label.disconnect(self._on_pick)
            return
        layer.selected_label = 0        # the next click is a change, even here

    def _describe(self, label_id: int) -> str:
        """Current class of *label_id* and where it comes from."""
        clf = self.classifier
        if label_id in clf._annotations:
            cls = clf._annotations[label_id]
            text = f"annotated {'positive' if cls == CLASS_POSITIVE else 'negative'}"
        elif label_id in clf._predictions:
            prob = clf._predictions[label_id]
            text = (f"predicted {'positive' if prob >= 0.5 else 'negative'} "
                    f"(prob {prob:.3f})")
        else:
            text = "unclassified"
        if label_id in getattr(clf, '_test_ids', ()):
            text += "  |  blind test cell, never trained on"
        return text

    def _target(self) -> Optional[int]:
        """The picked cell, else the list's current cell while it is shown."""
        if self._picked is not None:
            return self._picked
        if self._showing_list and self._uncertain_cells:
            return self._uncertain_cells[self._current_idx][0]
        return None

    def _assign_current(self, positive: bool):
        """Assign the cell under review; the list moves on to its next one."""
        label_id = self._target()
        if label_id is None:
            return
        self.classifier.assign_class(label_id, positive=positive)
        self._after_decision(
            label_id, f"Label {label_id} -> {'positive' if positive else 'negative'}")

    def _after_decision(self, label_id: int, done: str) -> None:
        """Drop *label_id* from the list.  After a picked cell the view stays
        where it is (pick the next one); after a listed cell the next one of
        the list is shown."""
        was_picked = self._picked is not None
        self._picked = None
        listed = [lid for lid, _ in self._uncertain_cells]
        if label_id in listed:
            i = listed.index(label_id)
            self._uncertain_cells.pop(i)
            if i < self._current_idx:
                self._current_idx -= 1
        if self._current_idx >= len(self._uncertain_cells):
            self._current_idx = max(0, len(self._uncertain_cells) - 1)

        self._status_label.setText(
            f"{done}  |  {len(self._uncertain_cells)} uncertain cells remaining")
        self._update_pool_label()
        if was_picked:
            self._showing_list = False
            self._hide_highlight()
            self._info_label.setText(
                f"{done}. Pick the next cell, or Prev / Next for the list.")
            self._update_buttons()
        else:
            self._update_display()

    def _update_pool_label(self):
        """Show the training pool and how much of it is not yet trained on."""
        status = self.classifier.get_annotation_status()
        n_new = pool_changes(self.classifier._annotations, self._trained_pool)
        text = (f"Training pool: {status['positive']} pos / "
                f"{status['negative']} neg")
        if n_new:
            text += f"\n{n_new} new since last training"
        self._pool_label.setText(text)

    def _retrain(self):
        """Retrain on the pool, predict, rebuild the list (keeps the margin)."""
        from qtpy.QtWidgets import QApplication

        self._status_label.setText("Retraining and predicting ...")
        self._retrain_btn.setEnabled(False)
        QApplication.processEvents()
        try:
            ok = retrain_and_predict(self.classifier)
        finally:
            self._retrain_btn.setEnabled(True)
        if not ok:
            self._status_label.setText(
                "Retraining failed -- see the notebook output")
            return
        self._trained_pool = dict(self.classifier._annotations)
        self.update()

    def _delete_current(self):
        """Delete the cell under review from the volume."""
        label_id = self._target()
        if label_id is None:
            return
        self.classifier.delete_labels(label_id)
        self._after_decision(label_id, f"Deleted {label_id}")

    # -- Split ---------------------------------------------------------------

    # -- split (the controls: split_controls.SplitControls) ---------------
    @property
    def _splitting(self) -> Optional[int]:
        """The cell whose centres are being placed, None when not splitting."""
        split = self.__dict__.get('_split')
        return None if split is None else split.label_id

    _split_pos_btn = property(lambda self: self._split.pos_btn)
    _split_neg_btn = property(lambda self: self._split.neg_btn)
    _neck_btn = property(lambda self: self._split.neck_btn)
    _nearest_btn = property(lambda self: self._split.nearest_btn)
    _apply_split_btn = property(lambda self: self._split.apply_btn)
    _cancel_split_btn = property(lambda self: self._split.cancel_btn)
    _split_status = property(lambda self: self._split.status)

    def _start_split(self):
        """Place centres for the cell under review: its voxels are shown as
        the pieces the centres would make, a points layer takes the clicks."""
        label_id = self._target()
        if label_id is None:
            return
        self._end_split()
        region, mask = self.classifier._nucleus_region(label_id, 0.0)
        self._hide_highlight()
        self._split.start(label_id, region, mask)
        self._update_buttons()

    def _split_applied(self, centres: np.ndarray, positive: List[bool],
                       cut: str) -> Optional[str]:
        """Replace the cell by the pieces; the list moves on as after a decision."""
        label_id = self._splitting
        try:
            new_ids = split_label(self.classifier, label_id, centres, positive, cut=cut)
        except ValueError as error:
            return str(error)
        self._end_split()
        n_pos = sum(positive)
        self._after_decision(
            label_id, f"Label {label_id} split into {', '.join(map(str, new_ids))} "
                      f"({n_pos} pos, {len(new_ids) - n_pos} neg)")
        return None

    def _apply_split(self):
        self._split.apply()

    def _split_cancelled(self):
        """The centres are dropped; the cell stays under review."""
        self._update_buttons()
        label_id = self._target()
        if label_id is not None:
            show_cell(self.classifier, label_id, move=False)

    def _cancel_split(self):
        self._split.cancel()

    def _end_split(self):
        self._split.end()
        self._update_buttons()

    def _update_buttons(self):
        """Enable/disable buttons based on position; while centres are being
        placed for a split, only the split panel acts."""
        free = self._splitting is None
        has_cells = len(self._uncertain_cells) > 0 and free
        in_list = self._showing_list and self._picked is None
        self._prev_btn.setEnabled(has_cells and (not in_list or self._current_idx > 0))
        self._next_btn.setEnabled(
            has_cells and (not in_list
                           or self._current_idx < len(self._uncertain_cells) - 1))
        has_target = self._target() is not None and free
        for button in (self._pos_btn, self._neg_btn, self._del_btn, self._split_btn):
            button.setEnabled(has_target)
        self._pick_btn.setEnabled(free)

    def _batch_accept(self):
        """Auto-assign all predictions outside the uncertainty margin."""
        low = 0.5 - self.prob_margin
        high = 0.5 + self.prob_margin

        to_pos = []
        to_neg = []
        for label_id, prob in list(self.classifier._predictions.items()):
            if label_id in self.classifier._annotations:
                continue
            if prob > high:
                to_pos.append(label_id)
            elif prob < low:
                to_neg.append(label_id)

        if to_pos:
            self.classifier.assign_class(to_pos, positive=True)
        if to_neg:
            self.classifier.assign_class(to_neg, positive=False)

        self._status_label.setText(
            f"Accepted {len(to_pos)} positive + {len(to_neg)} negative\n"
            f"{len(self._uncertain_cells)} cells remain for manual review"
        )
        self._batch_label.setText("")
        self._update_pool_label()

    def _on_margin_changed(self, value: float):
        """Handle margin spinbox change."""
        self.prob_margin = value
        self.update()

    def add_to_viewer(self, area: str = 'right') -> 'QWidget':
        """
        Add the widget to the napari viewer.

        Parameters
        ----------
        area : str
            Dock area ('left', 'right', 'bottom')

        Returns
        -------
        widget : QWidget
            The docked widget
        """
        self.viewer.window.add_dock_widget(
            self.widget,
            name='Uncertain Cells',
            area=area
        )
        return self.widget
