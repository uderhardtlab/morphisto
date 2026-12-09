"""Configuration classes for dual-channel segmentation pipeline."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class PreprocessingConfig:
    """Configuration for preprocessing parameters."""
    normalize: bool = True
    normalization_method: str = 'percentile'
    normalization_percentiles: tuple = (1, 99)
    gaussian_sigma: float = 0.8
    resample_to_isotropic: bool = True
    anisotropy: float = 2.6  # Z/XY voxel size ratio
    max_memory_gb: float = 8.0


@dataclass
class NucleiSegmentationConfig:
    """Configuration for nuclei segmentation."""
    method: str = 'cpsam'  # 'cpsam' or 'watershed'

    # Cellpose parameters (used when method='cpsam')
    # Pretrained variant ('cpsam', 'cpsam_v2', 'cpdino', 'cpdino-vitb') or 'custom'
    model_source: str = 'cpsam'
    custom_model_path: Optional[str] = None  # Path to custom .pt model file
    use_gpu: bool = True
    diameter: Optional[float] = 30.0
    flow_threshold: float = 0.4
    cellprob_threshold: float = 0.0
    anisotropy: float = 2.6
    batch_size: int = 32
    min_size: int = 15
    niter: int = 1000  # Maximum iterations for flow-based segmentation
    do_3d: bool = True

    # Watershed parameters (used when method='watershed')
    threshold_method: str = 'otsu'  # 'otsu', 'li', 'triangle', or 'manual'
    manual_threshold: Optional[float] = None  # Used if threshold_method='manual'
    min_distance: int = 10  # Minimum distance between nuclei peaks
    opening_footprint_size: int = 2  # Size for morphological opening
    use_gradient: bool = False  # Whether to use gradient magnitude
    gradient_sigma: float = 1.0  # Sigma for gradient if use_gradient=True


@dataclass
class CellSegmentationConfig:
    """Configuration for cell segmentation with nuclei seeds."""
    method: str = 'watershed'  # 'watershed', 'watershed_gradient', 'random_walker', or 'cellpose'
    gradient_sigma: float = 1.0
    compactness: float = 0.0
    intensity_threshold: Optional[float] = None
    mask_threshold_method: str = 'otsu'  # 'otsu', 'li', 'triangle', 'yen'
    beta: float = 130.0  # Random walker parameter (higher = smoother boundaries)
    # Cellpose parameters (if method='cellpose')
    model_type: str = 'cpsam'
    use_gpu: bool = True
    diameter: Optional[float] = None
    flow_threshold: float = 0.4
    cellprob_threshold: float = 0.0
    anisotropy: float = 2.6
    batch_size: int = 8
    min_size: int = 15
    do_3d: bool = True


@dataclass
class PostprocessingConfig:
    """Configuration for post-processing parameters."""
    min_object_size: int = 100
    max_object_size: Optional[int] = None
    fill_holes: bool = True
    remove_border_objects: bool = False
    border_buffer: int = 1


@dataclass
class VisualizationConfig:
    """Configuration for visualization parameters."""
    use_napari: bool = True
    nuclei_colormap: str = 'magenta'
    cell_colormap: str = 'green'
    opacity: float = 0.5


@dataclass
class DualChannelPipelineConfig:
    """Main configuration for dual-channel segmentation pipeline."""
    preprocessing: PreprocessingConfig = None
    nuclei_segmentation: NucleiSegmentationConfig = None
    cell_segmentation: CellSegmentationConfig = None
    postprocessing: PostprocessingConfig = None
    visualization: VisualizationConfig = None

    def __post_init__(self):
        if self.preprocessing is None:
            self.preprocessing = PreprocessingConfig()
        if self.nuclei_segmentation is None:
            self.nuclei_segmentation = NucleiSegmentationConfig()
        if self.cell_segmentation is None:
            self.cell_segmentation = CellSegmentationConfig()
        if self.postprocessing is None:
            self.postprocessing = PostprocessingConfig()
        if self.visualization is None:
            self.visualization = VisualizationConfig()


def create_default_config() -> DualChannelPipelineConfig:
    """
    Create a default configuration with sensible parameters.

    Returns
    -------
    config : DualChannelPipelineConfig
        Default configuration instance
    """
    return DualChannelPipelineConfig()
