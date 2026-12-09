from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PreprocessingConfig:
    target_spacing: float = 1.0
    voxel_grid_size: int = 64
    smooth_sigma: float = 0.5


@dataclass
class SpectralConfig:
    n_eigenvalues: int = 50
    normalization: str = 'areaindex'


@dataclass
class AutoencoderConfig:
    latent_dim: int = 32
    epochs: int = 50
    batch_size: int = 8
    learning_rate: float = 0.001
    use_gpu: bool = True


@dataclass
class ReductionConfig:
    pca_components: int = 20
    umap_neighbors: int = 15
    umap_min_dist: float = 0.1


@dataclass
class ClusteringConfig:
    n_clusters: int = 4
    method: str = 'kmeans'


@dataclass
class VisualizationConfig:
    use_napari: bool = True
    plot_dpi: int = 150
    export_format: str = 'png'


@dataclass
class MorphologyConfig:
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    spectral: SpectralConfig = field(default_factory=SpectralConfig)
    autoencoder: AutoencoderConfig = field(default_factory=AutoencoderConfig)
    reduction: ReductionConfig = field(default_factory=ReductionConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)


def create_default_config() -> MorphologyConfig:
    return MorphologyConfig(
        preprocessing=PreprocessingConfig(),
        spectral=SpectralConfig(),
        autoencoder=AutoencoderConfig(),
        reduction=ReductionConfig(),
        clustering=ClusteringConfig(),
        visualization=VisualizationConfig()
    )
