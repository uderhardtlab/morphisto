"""Crop-based training data generation.

Allows selecting individual masks, creating 224x224 crops around them
(including connected masks for Z-range), and repairing them one-by-one
in separate napari instances to minimize RAM usage.

Output: Repaired crops saved as training pairs (img + masks).
"""

import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Set
from dataclasses import dataclass, field
import tifffile
from scipy import ndimage
import json


@dataclass
class CropSpec:
    """Specification for a single repair crop."""
    crop_id: int
    primary_label: int
    connected_labels: List[int]
    z_min: int
    z_max: int
    y_min: int
    y_max: int
    x_min: int
    x_max: int

    @property
    def all_labels(self) -> List[int]:
        """All labels in this crop."""
        return [self.primary_label] + self.connected_labels

    @property
    def shape(self) -> Tuple[int, int, int]:
        """Shape of the crop (Z, Y, X)."""
        return (self.z_max - self.z_min, self.y_max - self.y_min, self.x_max - self.x_min)

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            'crop_id': self.crop_id,
            'primary_label': self.primary_label,
            'connected_labels': self.connected_labels,
            'z_min': self.z_min, 'z_max': self.z_max,
            'y_min': self.y_min, 'y_max': self.y_max,
            'x_min': self.x_min, 'x_max': self.x_max
        }

    @classmethod
    def from_dict(cls, d: dict) -> 'CropSpec':
        """Create from dictionary."""
        return cls(**d)


@dataclass
class CropRepairSession:
    """Manages a crop-based repair session."""
    crops: List[CropSpec] = field(default_factory=list)
    current_idx: int = 0
    temp_dir: Optional[Path] = None
    image_path: Optional[Path] = None
    labels_path: Optional[Path] = None
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)

    @property
    def current_crop(self) -> Optional[CropSpec]:
        """Get current crop spec."""
        if 0 <= self.current_idx < len(self.crops):
            return self.crops[self.current_idx]
        return None

    @property
    def is_complete(self) -> bool:
        """Check if all crops have been processed."""
        return self.current_idx >= len(self.crops)

    @property
    def progress(self) -> str:
        """Progress string."""
        if len(self.crops) == 0:
            return "0/0"
        return f"{min(self.current_idx + 1, len(self.crops))}/{len(self.crops)}"

    def save_state(self):
        """Save session state to temp directory."""
        if self.temp_dir is None:
            return
        state_path = self.temp_dir / 'session_state.json'
        state = {
            'current_idx': self.current_idx,
            'crops': [c.to_dict() for c in self.crops],
            'image_path': str(self.image_path) if self.image_path else None,
            'labels_path': str(self.labels_path) if self.labels_path else None,
            'scale': list(self.scale)
        }
        with open(state_path, 'w') as f:
            json.dump(state, f, indent=2)

    @classmethod
    def load_state(cls, temp_dir: Path) -> Optional['CropRepairSession']:
        """Load session state from temp directory."""
        state_path = temp_dir / 'session_state.json'
        if not state_path.exists():
            return None
        with open(state_path) as f:
            state = json.load(f)
        session = cls(
            crops=[CropSpec.from_dict(c) for c in state['crops']],
            current_idx=state['current_idx'],
            temp_dir=temp_dir,
            image_path=Path(state['image_path']) if state['image_path'] else None,
            labels_path=Path(state['labels_path']) if state['labels_path'] else None,
            scale=tuple(state['scale'])
        )
        return session


def find_connected_labels(labels: np.ndarray, target_label: int,
                          connectivity: int = 1) -> Set[int]:
    """
    Find all labels directly connected to target_label.

    Parameters
    ----------
    labels : np.ndarray
        3D label array.
    target_label : int
        The label to find connections for.
    connectivity : int
        1 = face-connected (6-connectivity)
        2 = edge-connected (18-connectivity)
        3 = corner-connected (26-connectivity)

    Returns
    -------
    Set[int]
        Set of connected label IDs (excluding background and target).
    """
    target_mask = labels == target_label
    if not target_mask.any():
        return set()

    if connectivity == 1:
        struct = ndimage.generate_binary_structure(3, 1)
    elif connectivity == 2:
        struct = ndimage.generate_binary_structure(3, 2)
    else:
        struct = ndimage.generate_binary_structure(3, 3)

    dilated = ndimage.binary_dilation(target_mask, structure=struct)
    boundary = dilated & ~target_mask
    neighbor_labels = np.unique(labels[boundary])

    return set(neighbor_labels) - {0, target_label}


def compute_crop_spec(labels: np.ndarray, primary_label: int, crop_id: int,
                      crop_size: int = 224, include_connected: bool = True,
                      connectivity: int = 1,
                      z_margin: int = 0) -> Optional[CropSpec]:
    """
    Compute crop specification for a single label.

    Parameters
    ----------
    labels : np.ndarray
        3D label array.
    primary_label : int
        The label to create crop around.
    crop_id : int
        ID for this crop.
    crop_size : int
        XY size of crop (default 224).
    include_connected : bool
        If True, include connected labels in Z-range calculation.
    connectivity : int
        Connectivity for finding connected labels (1-3).
    z_margin : int
        Slices added above and below the Z-range, clipped to the volume.

    Returns
    -------
    CropSpec or None
        Crop specification, or None if label not found.
    """
    if not np.any(labels == primary_label):
        return None

    if include_connected:
        connected = list(find_connected_labels(labels, primary_label, connectivity))
    else:
        connected = []

    # Compute Z-range from primary + connected labels
    all_labels = [primary_label] + connected
    combined_mask = np.isin(labels, all_labels)

    z_coords = np.where(combined_mask.any(axis=(1, 2)))[0]
    if len(z_coords) == 0:
        return None
    z_min, z_max = int(z_coords.min()), int(z_coords.max()) + 1
    z_min = max(0, z_min - z_margin)
    z_max = min(labels.shape[0], z_max + z_margin)

    # Find XY center of PRIMARY label
    primary_mask = labels == primary_label
    yx_coords = np.where(primary_mask.any(axis=0))
    if len(yx_coords[0]) == 0:
        return None

    y_center = (yx_coords[0].min() + yx_coords[0].max()) // 2
    x_center = (yx_coords[1].min() + yx_coords[1].max()) // 2

    # Compute crop bounds
    half = crop_size // 2
    y_min = max(0, y_center - half)
    y_max = min(labels.shape[1], y_center + half)
    x_min = max(0, x_center - half)
    x_max = min(labels.shape[2], x_center + half)

    # Adjust if near edges
    if y_max - y_min < crop_size:
        if y_min == 0:
            y_max = min(labels.shape[1], crop_size)
        else:
            y_min = max(0, labels.shape[1] - crop_size)
    if x_max - x_min < crop_size:
        if x_min == 0:
            x_max = min(labels.shape[2], crop_size)
        else:
            x_min = max(0, labels.shape[2] - crop_size)

    return CropSpec(
        crop_id=crop_id,
        primary_label=int(primary_label),
        connected_labels=[int(l) for l in connected],
        z_min=int(z_min), z_max=int(z_max),
        y_min=int(y_min), y_max=int(y_max),
        x_min=int(x_min), x_max=int(x_max)
    )


def generate_crop_specs(labels: np.ndarray, selected_labels: List[int],
                        crop_size: int = 224, include_connected: bool = True,
                        connectivity: int = 1,
                        z_margin: int = 0) -> List[CropSpec]:
    """Generate crop specifications for multiple selected labels."""
    specs = []
    for i, label_id in enumerate(selected_labels):
        spec = compute_crop_spec(
            labels, label_id, crop_id=i,
            crop_size=crop_size,
            include_connected=include_connected,
            connectivity=connectivity,
            z_margin=z_margin
        )
        if spec is not None:
            specs.append(spec)
    return specs


def extract_crop(image: np.ndarray, labels: np.ndarray,
                 spec: CropSpec) -> Tuple[np.ndarray, np.ndarray]:
    """Extract image and label crops according to spec."""
    z0, z1 = spec.z_min, spec.z_max
    y0, y1 = spec.y_min, spec.y_max
    x0, x1 = spec.x_min, spec.x_max

    if image.ndim == 4:
        img_crop = image[z0:z1, :, y0:y1, x0:x1].copy()
    else:
        img_crop = image[z0:z1, y0:y1, x0:x1].copy()

    lbl_crop = labels[z0:z1, y0:y1, x0:x1].copy()
    return img_crop, lbl_crop


def merge_crop_back(original_labels: np.ndarray, repaired_crop: np.ndarray,
                    spec: CropSpec) -> np.ndarray:
    """Merge repaired crop back into original labels."""
    result = original_labels.copy()
    z0, z1 = spec.z_min, spec.z_max
    y0, y1 = spec.y_min, spec.y_max
    x0, x1 = spec.x_min, spec.x_max
    result[z0:z1, y0:y1, x0:x1] = repaired_crop
    return result


def save_crop_to_temp(image_crop: np.ndarray, labels_crop: np.ndarray,
                      spec: CropSpec, temp_dir: Path) -> Tuple[Path, Path]:
    """Save crop to temporary directory."""
    temp_dir.mkdir(parents=True, exist_ok=True)

    img_path = temp_dir / f"crop_{spec.crop_id:03d}_img.tif"
    lbl_path = temp_dir / f"crop_{spec.crop_id:03d}_labels.tif"

    tifffile.imwrite(str(img_path), image_crop)
    tifffile.imwrite(str(lbl_path), labels_crop.astype(np.uint16))

    return img_path, lbl_path


def load_crop_from_temp(spec: CropSpec, temp_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load crop from temporary directory."""
    img_path = temp_dir / f"crop_{spec.crop_id:03d}_img.tif"
    lbl_path = temp_dir / f"crop_{spec.crop_id:03d}_labels.tif"

    image_crop = tifffile.imread(str(img_path))
    labels_crop = tifffile.imread(str(lbl_path))

    return image_crop, labels_crop


def create_repair_session(image: np.ndarray, labels: np.ndarray,
                          selected_labels: List[int],
                          scale: Tuple[float, float, float],
                          crop_size: int = 224,
                          include_connected: bool = True,
                          connectivity: int = 1,
                          temp_dir: Optional[Path] = None,
                          image_path: Optional[Path] = None,
                          labels_path: Optional[Path] = None) -> CropRepairSession:
    """
    Create a new crop repair session.

    Parameters
    ----------
    image : np.ndarray
        3D or 4D intensity image.
    labels : np.ndarray
        3D label array.
    selected_labels : List[int]
        Labels to create repair crops for.
    scale : Tuple[float, float, float]
        Voxel scale (Z, Y, X).
    crop_size : int
        XY size of each crop.
    include_connected : bool
        Include connected labels in Z-range.
    connectivity : int
        Connectivity for finding connected labels.
    temp_dir : Path, optional
        Directory for temporary files.
    image_path : Path, optional
        Path to original image (for reference).
    labels_path : Path, optional
        Path to original labels (for final merge).

    Returns
    -------
    CropRepairSession
        Initialized repair session with crops extracted.
    """
    if temp_dir is None:
        temp_dir = Path.cwd() / 'temp_crop_repair'

    specs = generate_crop_specs(
        labels, selected_labels,
        crop_size=crop_size,
        include_connected=include_connected,
        connectivity=connectivity
    )

    session = CropRepairSession(
        crops=specs,
        current_idx=0,
        temp_dir=Path(temp_dir),
        image_path=image_path,
        labels_path=labels_path,
        scale=scale
    )

    # Save original labels for final merge
    session.temp_dir.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(session.temp_dir / 'original_labels.tif'),
                     labels.astype(np.uint16))

    # Extract and save all crops
    for spec in specs:
        img_crop, lbl_crop = extract_crop(image, labels, spec)
        save_crop_to_temp(img_crop, lbl_crop, spec, session.temp_dir)

    session.save_state()
    return session


def open_crop_for_repair(session: CropRepairSession):
    """
    Open napari viewer for current crop with repair widget.

    Parameters
    ----------
    session : CropRepairSession
        The repair session.

    Returns
    -------
    viewer : napari.Viewer
        New viewer instance.
    widget : RepairWidget
        The repair widget.
    """
    import napari
    from repair_widget import RepairWidget, setup_keybindings

    spec = session.current_crop
    if spec is None:
        raise ValueError("No current crop")

    img_crop, lbl_crop = load_crop_from_temp(spec, session.temp_dir)

    viewer = napari.Viewer(
        title=f"Crop Repair [{session.progress}] - Label {spec.primary_label}"
    )

    # Handle multi-channel images
    if img_crop.ndim == 4:
        for c in range(img_crop.shape[1]):
            name = 'Nuclei' if c == 0 else f'Channel_{c}'
            cmap = 'gray' if c == 0 else 'green'
            viewer.add_image(img_crop[:, c], name=name, scale=session.scale,
                             colormap=cmap)
        # Use nuclei channel for repair widget
        repair_image = img_crop[:, 0]
    else:
        viewer.add_image(img_crop, name='Image', scale=session.scale)
        repair_image = img_crop

    viewer.add_labels(lbl_crop, name='Segmentation', scale=session.scale, opacity=0.7)

    # Create repair widget
    widget = RepairWidget(
        viewer=viewer,
        image_data=repair_image,
        scale=session.scale,
        labels_layer_name='Segmentation',
        training_dir=session.temp_dir / 'training_crops'
    )
    viewer.window.add_dock_widget(widget, name='Label Repair', area='right')
    setup_keybindings(viewer)

    return viewer, widget


def save_current_crop(session: CropRepairSession, viewer) -> bool:
    """
    Save current crop labels from viewer.

    Returns True if successful.
    """
    spec = session.current_crop
    if spec is None:
        return False

    # Get labels from viewer
    labels_data = None
    for name in ['Repaired Segmentation', 'Segmentation']:
        if name in viewer.layers:
            labels_data = np.array(viewer.layers[name].data)
            break

    if labels_data is None:
        print("No segmentation layer found")
        return False

    # Save to temp
    lbl_path = session.temp_dir / f"crop_{spec.crop_id:03d}_labels.tif"
    tifffile.imwrite(str(lbl_path), labels_data.astype(np.uint16))
    print(f"Saved crop {spec.crop_id} labels")
    return True


def advance_session(session: CropRepairSession):
    """Move to next crop."""
    session.current_idx += 1
    session.save_state()


def finalize_session(session: CropRepairSession,
                     output_path: Optional[Path] = None) -> np.ndarray:
    """
    Merge all repaired crops back into original labels.

    Parameters
    ----------
    session : CropRepairSession
        The completed repair session.
    output_path : Path, optional
        Where to save the final labels. If None, uses labels_path.

    Returns
    -------
    np.ndarray
        Final merged labels.
    """
    # Load original labels
    original_path = session.temp_dir / 'original_labels.tif'
    result = tifffile.imread(str(original_path))

    # Merge each crop
    for spec in session.crops:
        _, repaired_crop = load_crop_from_temp(spec, session.temp_dir)
        result = merge_crop_back(result, repaired_crop, spec)

    # Save result
    if output_path is None:
        output_path = session.labels_path

    if output_path is not None:
        tifffile.imwrite(str(output_path), result.astype(np.uint16))
        print(f"Saved final labels to: {output_path}")

    return result


def cleanup_session(session: CropRepairSession):
    """Remove temporary files from session."""
    import shutil
    if session.temp_dir and session.temp_dir.exists():
        shutil.rmtree(session.temp_dir)
        print(f"Cleaned up: {session.temp_dir}")
