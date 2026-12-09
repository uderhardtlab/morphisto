"""Widgets of notebook H v2 (a copy of morphology_widgets.py; own defaults file)."""
import ipywidgets as widgets
from IPython.display import display
from typing import Dict
from pathlib import Path
import os


class MorphologyWidgets:

    _DEFAULTS_PATH = Path(__file__).parent / 'morphology_v2_defaults.json'

    # Widget types whose .value is JSON-serializable
    _SERIALIZABLE = (
        widgets.IntSlider, widgets.FloatSlider, widgets.FloatText,
        widgets.IntText, widgets.Checkbox, widgets.Dropdown,
        widgets.FloatLogSlider, widgets.RadioButtons, widgets.ColorPicker,
        widgets.Text, widgets.BoundedIntText, widgets.BoundedFloatText,
    )

    def __init__(self, config=None):
        self.config = config
        self.widgets: Dict[str, widgets.Widget] = {}
        self._create_widgets()
        self._load_defaults()
        if config is not None:
            self._bind_callbacks()

    # ------------------------------------------------------------------
    # Defaults persistence
    # ------------------------------------------------------------------

    def save_defaults(self):
        """Save current widget values to ``morphology_v2_defaults.json``."""
        import json
        data = {}
        for name, w in self.widgets.items():
            if isinstance(w, self._SERIALIZABLE):
                try:
                    val = w.value
                    # Ensure JSON-serializable
                    json.dumps(val)
                    data[name] = val
                except (TypeError, ValueError):
                    continue
        with open(self._DEFAULTS_PATH, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Defaults saved ({len(data)} parameters) -> {self._DEFAULTS_PATH.name}")

    def _load_defaults(self):
        """Restore widget values from ``morphology_v2_defaults.json`` if it exists."""
        import json
        if not self._DEFAULTS_PATH.exists():
            return
        try:
            with open(self._DEFAULTS_PATH) as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            return
        applied = 0
        for name, val in data.items():
            w = self.widgets.get(name)
            if w is None or not isinstance(w, self._SERIALIZABLE):
                continue
            try:
                # For Dropdown, verify value is in options
                if isinstance(w, (widgets.Dropdown, widgets.RadioButtons)):
                    if val not in [o if not isinstance(o, tuple) else o[1]
                                   for o in w.options]:
                        continue
                w.value = val
                applied += 1
            except Exception:
                continue
        if applied:
            print(f"Loaded {applied} defaults from {self._DEFAULTS_PATH.name}")

    def _create_widgets(self):
        # Workflow selection widgets
        self.widgets['run_morphology_features'] = widgets.Checkbox(
            value=False,
            description='Calculate discrete morphological parameters',
            style={'description_width': 'initial'},
            layout=widgets.Layout(width='450px')
        )

        self.widgets['run_autoencoder'] = widgets.Checkbox(
            value=True,
            description='AI magic (3D Autoencoder)',
            style={'description_width': 'initial'},
            layout=widgets.Layout(width='450px')
        )

        self.widgets['run_classifier'] = widgets.Checkbox(
            value=True,
            description='Diffusion-inspired Classifier (supervised)',
            style={'description_width': 'initial'},
            layout=widgets.Layout(width='450px')
        )

        # Classifier widgets
        self.widgets['label_source'] = widgets.Dropdown(
            options=['clustering', 'metadata', 'file'],
            value='clustering',
            description='Label source:',
            style={'description_width': '120px'},
            layout=widgets.Layout(width='300px')
        )

        self.widgets['metadata_column'] = widgets.Text(
            value='cell_type',
            description='Metadata column:',
            style={'description_width': '120px'},
            layout=widgets.Layout(width='300px')
        )

        self.widgets['label_file_path'] = widgets.Text(
            value='',
            placeholder='Path to CSV file with label_id and class columns',
            description='Label file path:',
            style={'description_width': '120px'},
            layout=widgets.Layout(width='500px')
        )

        self.widgets['label_file_browse'] = widgets.Button(
            description='Browse...',
            button_style='primary',
            layout=widgets.Layout(width='100px')
        )

        self.widgets['classifier_epochs'] = widgets.IntSlider(
            value=100,
            min=10,
            max=500,
            step=10,
            description='Training epochs:',
            style={'description_width': '120px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['classifier_batch_size'] = widgets.Dropdown(
            options=[4, 8, 16, 32],
            value=16,
            description='Batch size:',
            style={'description_width': '120px'},
            layout=widgets.Layout(width='250px')
        )

        self.widgets['classifier_learning_rate'] = widgets.FloatLogSlider(
            value=1e-3,
            base=10,
            min=-5,
            max=-1,
            step=0.1,
            description='Learning rate:',
            style={'description_width': '120px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['anomaly_threshold_percentile'] = widgets.IntSlider(
            value=95,
            min=90,
            max=99,
            step=1,
            description='Anomaly threshold:',
            style={'description_width': '120px'},
            layout=widgets.Layout(width='400px')
        )

        # Multi-condition comparison widgets
        self.widgets['multi_condition_add_button'] = widgets.Button(
            description='Add Files',
            button_style='success',
            icon='plus',
            layout=widgets.Layout(width='150px')
        )

        self.widgets['multi_condition_clear_button'] = widgets.Button(
            description='Clear All',
            button_style='warning',
            icon='trash',
            layout=widgets.Layout(width='150px')
        )

        self.widgets['multi_condition_files_display'] = widgets.VBox(
            [widgets.HTML(value='<p style="color: #666;">No files selected yet. Click "Add Files" to browse.</p>')],
            layout=widgets.Layout(width='800px', padding='10px', border='1px solid #ddd', border_radius='5px')
        )

        self.widgets['multi_condition_names_input'] = widgets.Textarea(
            value='Control\nTreatment',
            placeholder='Enter condition names (one per line):\nControl\nTreatment\nRecovery',
            description='Available conditions:',
            style={'description_width': '140px'},
            layout=widgets.Layout(width='400px', height='100px')
        )

        self.widgets['comparison_mode'] = widgets.RadioButtons(
            options=[
                ('Reference vs Test (compare each condition against reference)', 'reference_vs_test'),
                ('Pairwise (compare all condition pairs)', 'pairwise')
            ],
            value='reference_vs_test',
            description='Comparison mode:',
            style={'description_width': '140px'},
            layout=widgets.Layout(width='600px')
        )

        self.widgets['multi_condition_extract_features'] = widgets.Checkbox(
            value=False,
            description='Extract morphology features (enables UMAP, slower)',
            style={'description_width': 'initial'},
            layout=widgets.Layout(width='450px')
        )

        # Store selected files internally
        self.multi_condition_selected_files = []
        self.multi_condition_file_assignments = {}
        self.multi_condition_dropdown_widgets = []

        # Global interpretation toggle
        self.widgets['show_interpretations'] = widgets.Checkbox(
            value=True,
            description='Show summary for each analysis step',
            indent=False,
            layout=widgets.Layout(width='360px')
        )

        # AI analysis toggle
        self.widgets['enable_ai_analysis'] = widgets.Checkbox(
            value=False,
            description='Enable AI Analysis (requires ANTHROPIC_API_KEY)',
            style={'description_width': 'initial'}
        )

        # Preprocessing widgets
        self.widgets['target_spacing'] = widgets.FloatText(
            value=1.0,
            description='Target Spacing (umm):',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='300px')
        )

        self.widgets['voxel_grid_size'] = widgets.IntText(
            value=64,
            description='Voxel Grid Size:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='300px')
        )

        self.widgets['smooth_sigma'] = widgets.FloatText(
            value=0.5,
            description='Smoothing Sigma:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='300px')
        )

        # Spectral analysis widgets
        self.widgets['n_eigenvalues'] = widgets.IntSlider(
            value=50,
            min=10,
            max=100,
            step=5,
            description='N Eigenvalues:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['normalization'] = widgets.Dropdown(
            options=[('None', 'none'), ('Area', 'area'), ('Index', 'index'), ('Area+Index', 'areaindex')],
            value='areaindex',
            description='Normalization:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='300px')
        )

        # Autoencoder widgets
        self.widgets['latent_dim'] = widgets.IntSlider(
            value=128,
            min=8,
            max=256,
            step=8,
            description='Latent Dim:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['epochs'] = widgets.IntSlider(
            value=50,
            min=10,
            max=200,
            step=10,
            description='Epochs:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['batch_size'] = widgets.IntSlider(
            value=8,
            min=4,
            max=32,
            step=4,
            description='Batch Size:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['learning_rate'] = widgets.FloatText(
            value=0.001,
            description='Learning Rate:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='300px')
        )

        self.widgets['use_gpu'] = widgets.Checkbox(
            value=True,
            description='Use GPU (CUDA)',
            style={'description_width': 'initial'}
        )

        self.widgets['ae_align'] = widgets.Checkbox(
            value=True,
            description='Turn cells into their principal axes',
            style={'description_width': 'initial'}
        )

        self.widgets['ae_val_fraction'] = widgets.BoundedFloatText(
            value=0.1, min=0.0, max=0.5, step=0.05,
            description='Held out:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='250px')
        )

        self.widgets['ae_loss'] = widgets.Dropdown(
            options=[('BCE + Dice', 'bce+dice'), ('BCE', 'bce')],
            value='bce+dice',
            description='Loss:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='300px')
        )

        self.widgets['ae_model_path'] = widgets.Text(
            value='',
            placeholder='blank = train; a saved autoencoder (.pt) = apply it frozen',
            description='Frozen model:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='700px')
        )

        # Advanced morphometric features
        self.widgets['compute_spectral'] = widgets.Checkbox(
            value=True,
            description='Compute Spectral Features (Laplace-Beltrami eigenvalues)',
            style={'description_width': 'initial'}
        )

        self.widgets['compute_curvature'] = widgets.Checkbox(
            value=True,
            description='Compute Curvature Features (10 features)',
            style={'description_width': 'initial'}
        )

        self.widgets['compute_zernike'] = widgets.Checkbox(
            value=True,
            description='Compute Zernike Moments (121 features)',
            style={'description_width': 'initial'}
        )

        self.widgets['zernike_order'] = widgets.IntSlider(
            value=10,
            min=5,
            max=15,
            step=1,
            description='Zernike Order:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['compute_fractal'] = widgets.Checkbox(
            value=True,
            description='Compute Fractal Dimension (1 feature)',
            style={'description_width': 'initial'}
        )

        self.widgets['compute_orientation'] = widgets.Checkbox(
            value=True,
            description='Compute Form, Pose & Polarity',
            style={'description_width': 'initial'}
        )

        self.widgets['tissue_toward'] = widgets.Dropdown(
            options=[('higher Z (later planes)', '+z'), ('lower Z (first planes)', '-z')],
            value='+z',
            description='Tissue surface at:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['tissue_radius_um'] = widgets.FloatText(
            value=100.0,
            description='Layer fit (um):',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='250px')
        )

        self.widgets['nuclei_path'] = widgets.Text(
            value='',
            placeholder="blank = the nuclei notebook G exported with the cell labels",
            description='Nuclei labels:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='700px')
        )

        self.widgets['compute_spharm'] = widgets.Checkbox(
            value=True,
            description='Compute SPHARM (Spherical Harmonics)',
            style={'description_width': 'initial'}
        )

        self.widgets['spharm_degree'] = widgets.IntSlider(
            value=10,
            min=5,
            max=15,
            step=1,
            description='SPHARM degree:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['compute_process'] = widgets.Checkbox(
            value=True,
            description='Compute Processes (thickness spectrum, skeleton)',
            style={'description_width': 'initial'}
        )

        # Feature selection for combination
        self.widgets['use_spectral_features'] = widgets.Checkbox(
            value=True,
            description='Use Spectral Features (eigenvalues)...',
            style={'description_width': 'initial'}
        )

        self.widgets['use_autoencoder_features'] = widgets.Checkbox(
            value=True,
            description='Use Autoencoder Features...',
            style={'description_width': 'initial'}
        )

        self.widgets['use_curvature_features'] = widgets.Checkbox(
            value=True,
            description='Use Curvature Features...',
            style={'description_width': 'initial'}
        )

        self.widgets['use_zernike_features'] = widgets.Checkbox(
            value=True,
            description='Use Zernike Features...',
            style={'description_width': 'initial'}
        )

        self.widgets['use_fractal_features'] = widgets.Checkbox(
            value=True,
            description='Use Fractal Features...',
            style={'description_width': 'initial'}
        )

        self.widgets['use_orientation_features'] = widgets.Checkbox(
            value=True,
            description='Use Form Features...',
            style={'description_width': 'initial'}
        )

        self.widgets['use_spharm_features'] = widgets.Checkbox(
            value=True,
            description='Use SPHARM Features...',
            style={'description_width': 'initial'}
        )

        self.widgets['use_process_features'] = widgets.Checkbox(
            value=False,
            description='Use Process Features...',
            style={'description_width': 'initial'}
        )

        self.widgets['use_polarity_features'] = widgets.Checkbox(
            value=True,
            description='Use Polarity Features...',
            style={'description_width': 'initial'}
        )

        # Dimensionality reduction widgets
        self.widgets['pca_components'] = widgets.IntSlider(
            value=20,
            min=5,
            max=50,
            step=5,
            description='PCA Components:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['umap_neighbors'] = widgets.IntSlider(
            value=15,
            min=5,
            max=50,
            step=5,
            description='UMAP Neighbors:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['umap_min_dist'] = widgets.FloatSlider(
            value=0.1,
            min=0.0,
            max=1.0,
            step=0.05,
            description='UMAP Min Dist:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['umap_spread'] = widgets.FloatSlider(
            value=1.0,
            min=0.5,
            max=5.0,
            step=0.25,
            description='UMAP Spread:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        # Clustering widgets
        self.widgets['n_clusters'] = widgets.IntSlider(
            value=10,
            min=2,
            max=30,
            step=1,
            description='N Clusters:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['clustering_method'] = widgets.Dropdown(
            options=['leiden', 'hdbscan', 'kmeans', 'louvain', 'hierarchical', 'gmm'],
            value='leiden',
            description='Method:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['leiden_k_neighbors'] = widgets.IntSlider(
            value=15,
            min=5,
            max=50,
            step=1,
            description='Graph k-NN:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['leiden_resolution'] = widgets.FloatText(
            value=0.0,
            description='Resolution:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['cluster_view'] = widgets.Dropdown(
            options=['Archetypes (specialists)', 'Combined (balanced)', 'AE only', 'Explicit only'],
            value='Archetypes (specialists)',
            description='Active view:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['use_combined_features'] = widgets.Checkbox(
            value=True,
            description='Use Combined Features (selected features below)',
            style={'description_width': 'initial'}
        )

        self.widgets['cluster_on_umap'] = widgets.Checkbox(
            value=True,
            description='Cluster on UMAP (better visual alignment)',
            style={'description_width': 'initial'}
        )

        self.widgets['discovery_on_pca'] = widgets.Checkbox(
            value=False,
            description='Discover k on PCA (deterministic, UMAP-independent)',
            style={'description_width': 'initial'}
        )

        self.widgets['discovery_cross_validate'] = widgets.Checkbox(
            value=True,
            description='Cross-validate (require stability in both PCA and UMAP)',
            style={'description_width': 'initial'}
        )

        # Visualization widgets
        self.widgets['use_napari'] = widgets.Checkbox(
            value=True,
            description='Use Napari Viewer',
            style={'description_width': 'initial'}
        )

        # Spatial analysis widgets
        self.widgets['spatial_graph_method'] = widgets.Dropdown(
            options=['knn', 'radius', 'delaunay'],
            value='knn',
            description='Graph Method:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['spatial_k_neighbors'] = widgets.IntSlider(
            value=12,
            min=3,
            max=30,
            step=1,
            description='k Neighbors:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['spatial_radius'] = widgets.FloatText(
            value=150.0,
            description='Radius (pixels):',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['compute_spatial'] = widgets.Checkbox(
            value=True,
            description='Compute Spatial Features',
            style={'description_width': 'initial'},
            layout=widgets.Layout(display='none')  # hidden
        )

        self.widgets['regress_spatial'] = widgets.Checkbox(
            value=False,
            description='Regress out spatial coordinates',
            style={'description_width': 'initial'}
        )

        # Hotspot detection widgets (compute_hotspots kept for backward compat)
        self.widgets['compute_hotspots'] = widgets.Checkbox(
            value=True,
            description='Execute Morphology Hotspots Detection',
            style={'description_width': 'initial'},
            layout=widgets.Layout(display='none')  # hidden
        )

        self.widgets['hotspot_method'] = widgets.Dropdown(
            options=['local_clustering', 'morphology_first', 'kde', 'dbscan'],
            value='local_clustering',
            description='Method:',
            style={'description_width': '100px'},
            layout=widgets.Layout(width='300px')
        )

        self.widgets['hotspot_min_cluster_size'] = widgets.IntSlider(
            value=15,
            min=3,
            max=100,
            step=1,
            description='Min cluster size:',
            style={'description_width': '120px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['hotspot_n_pcs'] = widgets.IntSlider(
            value=5,
            min=1,
            max=10,
            step=1,
            description='PCs for morphology:',
            style={'description_width': '120px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['hotspot_spatial_eps'] = widgets.FloatSlider(
            value=0.05,
            min=0.01,
            max=0.50,
            step=0.01,
            description='Spatial grouping:',
            style={'description_width': '120px'},
            layout=widgets.Layout(width='400px'),
            readout_format='.2f'
        )

        self.widgets['hotspot_gi_threshold'] = widgets.FloatSlider(
            value=2.0,
            min=1.5,
            max=5.0,
            step=0.1,
            description='Gi* threshold:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px'),
            readout_format='.1f'
        )

        self.widgets['hotspot_gi_k'] = widgets.IntSlider(
            value=15,
            min=5,
            max=50,
            step=1,
            description='Gi* k-neighbors:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['hotspot_dbscan_spatial_weight'] = widgets.FloatSlider(
            value=0.5,
            min=0.1,
            max=0.9,
            step=0.05,
            description='Spatial weight:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px'),
            readout_format='.2f'
        )

        self.widgets['hotspot_kde_eps'] = widgets.FloatText(
            value=0.0,
            description='KDE spatial eps:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['hotspot_kde_bandwidth'] = widgets.FloatText(
            value=0.0,
            description='KDE bandwidth:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['hotspot_kde_percentile'] = widgets.IntSlider(
            value=80,
            min=50,
            max=99,
            step=1,
            description='KDE percentile:',
            style={'description_width': '150px'},
            layout=widgets.Layout(width='400px')
        )

        self.widgets['hotspot_morph_min_samples'] = widgets.IntSlider(
            value=3,
            min=2,
            max=10,
            step=1,
            description='HDBSCAN min_samples:',
            style={'description_width': '120px'},
            layout=widgets.Layout(width='400px')
        )

        # Napari visualization widgets
        self.widgets['viz_eigenvalue'] = widgets.Checkbox(
            value=True,
            description='Lambda1 (Eigenvalue)',
            style={'description_width': 'initial'}
        )

        self.widgets['viz_eigenvalue_as_labels'] = widgets.Checkbox(
            value=False,
            description='As Labels',
            style={'description_width': 'initial'}
        )

        self.widgets['viz_pc1'] = widgets.Checkbox(
            value=True,
            description='PC1 (Morphology)',
            style={'description_width': 'initial'}
        )

        self.widgets['viz_pc1_as_labels'] = widgets.Checkbox(
            value=False,
            description='As Labels',
            style={'description_width': 'initial'}
        )

        self.widgets['viz_local_density'] = widgets.Checkbox(
            value=True,
            description='Local Density',
            style={'description_width': 'initial'}
        )

        self.widgets['viz_local_density_as_labels'] = widgets.Checkbox(
            value=False,
            description='As Labels',
            style={'description_width': 'initial'}
        )

        self.widgets['viz_cluster_homogeneity'] = widgets.Checkbox(
            value=False,
            description='Cluster Homogeneity',
            style={'description_width': 'initial'}
        )

        self.widgets['viz_cluster_homogeneity_as_labels'] = widgets.Checkbox(
            value=False,
            description='As Labels',
            style={'description_width': 'initial'}
        )

        self.widgets['viz_neighborhood_similarity'] = widgets.Checkbox(
            value=False,
            description='Neighborhood Similarity',
            style={'description_width': 'initial'}
        )

        self.widgets['viz_neighborhood_similarity_as_labels'] = widgets.Checkbox(
            value=False,
            description='As Labels',
            style={'description_width': 'initial'}
        )

        self.widgets['viz_hotspots'] = widgets.Checkbox(
            value=True,
            description='Hotspot Labels',
            style={'description_width': 'initial'}
        )

        self.widgets['viz_clusters'] = widgets.Checkbox(
            value=True,
            description='Cluster Labels',
            style={'description_width': 'initial'}
        )

        self.widgets['viz_cluster_selection'] = widgets.SelectMultiple(
            options=[],
            value=[],
            description='Select clusters to display:',
            style={'description_width': 'initial'},
            layout=widgets.Layout(height='100px')
        )

        # Export widgets
        self.widgets['export_csv'] = widgets.Checkbox(
            value=True,
            description='Results CSV',
            style={'description_width': 'initial'}
        )
        self.widgets['export_features'] = widgets.Checkbox(
            value=True,
            description='Combined Features CSV',
            style={'description_width': 'initial'}
        )
        self.widgets['export_pca'] = widgets.Checkbox(
            value=True,
            description='PCA Features CSV',
            style={'description_width': 'initial'}
        )
        self.widgets['export_umap'] = widgets.Checkbox(
            value=True,
            description='UMAP Features CSV',
            style={'description_width': 'initial'}
        )
        self.widgets['export_spectral'] = widgets.Checkbox(
            value=False,
            description='Spectral Features CSV',
            style={'description_width': 'initial'}
        )
        self.widgets['export_models'] = widgets.Checkbox(
            value=True,
            description='PCA/UMAP Models (pkl)',
            style={'description_width': 'initial'}
        )
        self.widgets['export_autoencoder'] = widgets.Checkbox(
            value=True,
            description='Autoencoder Model (pth)',
            style={'description_width': 'initial'}
        )
        self.widgets['export_cluster_labels'] = widgets.Checkbox(
            value=False,
            description='Cluster Labels TIF (C0=1, C1=2, ...)',
            style={'description_width': 'initial'}
        )
        self.widgets['export_cluster_greyvalues'] = widgets.Checkbox(
            value=False,
            description='Cluster Grey Values TIF (C0=5, C1=10, ...)',
            style={'description_width': 'initial'}
        )
        self.widgets['export_hotspot_labels'] = widgets.Checkbox(
            value=False,
            description='Hotspot Labels TIF (H0=1, H1=2, ...)',
            style={'description_width': 'initial'}
        )
        self.widgets['export_hotspot_greyvalues'] = widgets.Checkbox(
            value=False,
            description='Hotspot Grey Values TIF (H0=5, H1=10, ...)',
            style={'description_width': 'initial'}
        )
        self.widgets['export_mask_cluster_selection'] = widgets.SelectMultiple(
            options=[],
            value=[],
            description='Clusters:',
            style={'description_width': 'initial'},
            layout=widgets.Layout(height='80px', width='200px')
        )
        self.widgets['export_mask_hotspot_selection'] = widgets.SelectMultiple(
            options=[],
            value=[],
            description='Hotspots:',
            style={'description_width': 'initial'},
            layout=widgets.Layout(height='80px', width='200px')
        )
        self.widgets['export_mask_grey_step'] = widgets.IntText(
            value=5,
            description='Grey step:',
            style={'description_width': 'initial'},
            layout=widgets.Layout(width='120px')
        )

        # Visualization theme widgets
        self.widgets['theme_background'] = widgets.ColorPicker(
            value='#1a2332',
            description='Background:',
            style={'description_width': '100px'},
            layout=widgets.Layout(width='250px')
        )

        self.widgets['theme_grid'] = widgets.ColorPicker(
            value='#2d3748',
            description='Grid:',
            style={'description_width': '100px'},
            layout=widgets.Layout(width='250px')
        )

        self.widgets['theme_text'] = widgets.ColorPicker(
            value='#e6edf3',
            description='Text:',
            style={'description_width': '100px'},
            layout=widgets.Layout(width='250px')
        )

        self.widgets['theme_accent1'] = widgets.ColorPicker(
            value='#58a6ff',
            description='Accent 1:',
            style={'description_width': '100px'},
            layout=widgets.Layout(width='250px')
        )

        self.widgets['theme_accent2'] = widgets.ColorPicker(
            value='#ff7b72',
            description='Accent 2:',
            style={'description_width': '100px'},
            layout=widgets.Layout(width='250px')
        )

        self.widgets['theme_accent3'] = widgets.ColorPicker(
            value='#3fb950',
            description='Accent 3:',
            style={'description_width': '100px'},
            layout=widgets.Layout(width='250px')
        )

        self.widgets['theme_sequential_cmap'] = widgets.Dropdown(
            options=['viridis', 'plasma', 'inferno', 'magma', 'cividis', 'turbo', 'twilight', 'YlOrRd', 'YlGnBu'],
            value='viridis',
            description='Sequential:',
            style={'description_width': '100px'},
            layout=widgets.Layout(width='250px')
        )

        self.widgets['theme_diverging_cmap'] = widgets.Dropdown(
            options=['RdYlBu_r', 'RdBu_r', 'RdGy_r', 'PiYG', 'PRGn', 'BrBG', 'coolwarm', 'seismic'],
            value='RdYlBu_r',
            description='Diverging:',
            style={'description_width': '100px'},
            layout=widgets.Layout(width='250px')
        )

        self.widgets['theme_preset'] = widgets.Dropdown(
            options=['Dark Blue (Current)', 'Dark Gray', 'Light', 'Black', 'Custom'],
            value='Dark Blue (Current)',
            description='Preset:',
            style={'description_width': '100px'},
            layout=widgets.Layout(width='250px')
        )

        self.widgets['apply_theme_btn'] = widgets.Button(
            description='Apply Theme',
            button_style='success',
            layout=widgets.Layout(width='150px')
        )

        self.widgets['reset_theme_btn'] = widgets.Button(
            description='Reset to Default',
            button_style='warning',
            layout=widgets.Layout(width='150px')
        )

        # Bind browse buttons
        self.widgets['label_file_browse'].on_click(
            lambda b: self._browse_file(self.widgets['label_file_path'], '*.csv')
        )
        self.widgets['multi_condition_add_button'].on_click(
            lambda b: self._add_multi_condition_files()
        )
        self.widgets['multi_condition_clear_button'].on_click(
            lambda b: self._clear_multi_condition_files()
        )

        # Theme button bindings
        self.widgets['apply_theme_btn'].on_click(
            lambda b: self._apply_theme()
        )
        self.widgets['reset_theme_btn'].on_click(
            lambda b: self._reset_theme()
        )
        self.widgets['theme_preset'].observe(
            self._on_preset_change, names='value'
        )

    def _browse_file(self, text_widget, file_filter):
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)

            current_path = text_widget.value
            if current_path and os.path.exists(os.path.dirname(current_path)):
                initial_dir = os.path.dirname(current_path)
            else:
                initial_dir = os.getcwd()

            if ';' in file_filter:
                filetypes = [('Image files', file_filter), ('All files', '*.*')]
            else:
                ext_name = file_filter.replace('*', '').replace('.', '').upper()
                filetypes = [(f'{ext_name} files', file_filter), ('All files', '*.*')]

            filename = filedialog.askopenfilename(
                title='Select file',
                initialdir=initial_dir,
                filetypes=filetypes
            )

            if filename:
                text_widget.value = filename

            root.destroy()
        except ImportError:
            print("File browser requires tkinter. Please install: pip install tk")

    def _bind_callbacks(self):
        if self.config is None:
            return

        # Preprocessing callbacks
        self.widgets['target_spacing'].observe(
            lambda change: setattr(self.config.preprocessing, 'target_spacing', change['new']),
            names='value'
        )
        self.widgets['voxel_grid_size'].observe(
            lambda change: setattr(self.config.preprocessing, 'voxel_grid_size', change['new']),
            names='value'
        )
        self.widgets['smooth_sigma'].observe(
            lambda change: setattr(self.config.preprocessing, 'smooth_sigma', change['new']),
            names='value'
        )

        # Spectral callbacks
        self.widgets['n_eigenvalues'].observe(
            lambda change: setattr(self.config.spectral, 'n_eigenvalues', change['new']),
            names='value'
        )
        self.widgets['normalization'].observe(
            lambda change: setattr(self.config.spectral, 'normalization', change['new']),
            names='value'
        )

        # Autoencoder callbacks
        self.widgets['latent_dim'].observe(
            lambda change: setattr(self.config.autoencoder, 'latent_dim', change['new']),
            names='value'
        )
        self.widgets['epochs'].observe(
            lambda change: setattr(self.config.autoencoder, 'epochs', change['new']),
            names='value'
        )
        self.widgets['batch_size'].observe(
            lambda change: setattr(self.config.autoencoder, 'batch_size', change['new']),
            names='value'
        )
        self.widgets['learning_rate'].observe(
            lambda change: setattr(self.config.autoencoder, 'learning_rate', change['new']),
            names='value'
        )
        self.widgets['use_gpu'].observe(
            lambda change: setattr(self.config.autoencoder, 'use_gpu', change['new']),
            names='value'
        )

        # Reduction callbacks
        self.widgets['pca_components'].observe(
            lambda change: setattr(self.config.reduction, 'pca_components', change['new']),
            names='value'
        )
        self.widgets['umap_neighbors'].observe(
            lambda change: setattr(self.config.reduction, 'umap_neighbors', change['new']),
            names='value'
        )
        self.widgets['umap_min_dist'].observe(
            lambda change: setattr(self.config.reduction, 'umap_min_dist', change['new']),
            names='value'
        )

        # Clustering callback
        self.widgets['n_clusters'].observe(
            lambda change: setattr(self.config.clustering, 'n_clusters', change['new']),
            names='value'
        )

    def _add_multi_condition_files(self):
        """Browse and add multiple files for multi-condition comparison"""
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)

            filenames = filedialog.askopenfilenames(
                title='Select mask files for conditions',
                initialdir=os.getcwd(),
                filetypes=[('TIFF files', '*.tif;*.tiff'), ('All files', '*.*')]
            )

            if filenames:
                for filename in filenames:
                    if filename not in self.multi_condition_selected_files:
                        self.multi_condition_selected_files.append(filename)
                        # Initialize with first condition by default
                        conditions = self._get_condition_names()
                        if conditions:
                            self.multi_condition_file_assignments[filename] = conditions[0]

                self._update_multi_condition_display()

            root.destroy()
        except ImportError:
            print("tkinter not available")
        except Exception as e:
            print(f"Error browsing files: {e}")

    def _clear_multi_condition_files(self):
        """Clear all selected files"""
        self.multi_condition_selected_files = []
        self.multi_condition_file_assignments = {}
        self._update_multi_condition_display()

    def _get_condition_names(self):
        """Parse condition names from textarea"""
        names_text = self.widgets['multi_condition_names_input'].value.strip()
        if not names_text:
            return []
        return [n.strip() for n in names_text.split('\n') if n.strip()]

    def _on_condition_dropdown_change(self, change, filepath):
        """Callback when a condition dropdown is changed"""
        self.multi_condition_file_assignments[filepath] = change['new']

    def _update_multi_condition_display(self):
        """Update the display showing selected files with interactive dropdowns"""
        if not self.multi_condition_selected_files:
            self.widgets['multi_condition_files_display'].children = [
                widgets.HTML(value='<p style="color: #666;">No files selected yet. Click "Add Files" to browse.</p>')
            ]
            self.multi_condition_dropdown_widgets = []
            return

        conditions = self._get_condition_names()
        if not conditions:
            self.widgets['multi_condition_files_display'].children = [
                widgets.HTML(value='<p style="color: #f66;">Please enter condition names above before selecting files.</p>')
            ]
            self.multi_condition_dropdown_widgets = []
            return

        # Build list of file display widgets
        file_widgets = []
        self.multi_condition_dropdown_widgets = []

        header_html = widgets.HTML(
            value=f'<b>Selected Files ({len(self.multi_condition_selected_files)}):</b>',
            layout=widgets.Layout(margin='0 0 10px 0')
        )
        file_widgets.append(header_html)

        for i, filepath in enumerate(self.multi_condition_selected_files, 1):
            filename = os.path.basename(filepath)
            current_condition = self.multi_condition_file_assignments.get(filepath, conditions[0])

            # Validate that current_condition is in available conditions, fallback to first if not
            if current_condition not in conditions:
                current_condition = conditions[0]

            # Update assignment if not set or invalid
            if filepath not in self.multi_condition_file_assignments or \
               self.multi_condition_file_assignments[filepath] not in conditions:
                self.multi_condition_file_assignments[filepath] = current_condition

            # File info label
            file_label = widgets.HTML(
                value=f'<div style="background: white; padding: 8px; border-left: 3px solid #4CAF50; margin-bottom: 5px;">'
                      f'<b>{i}.</b> <code>{filename}</code><br>'
                      f'<span style="color: #666; font-size: 11px;">{filepath}</span></div>',
                layout=widgets.Layout(width='700px')
            )

            # Condition dropdown
            condition_dropdown = widgets.Dropdown(
                options=conditions,
                value=current_condition,
                description='Condition:',
                style={'description_width': '80px'},
                layout=widgets.Layout(width='300px')
            )

            # Attach callback with filepath
            condition_dropdown.observe(
                lambda change, fp=filepath: self._on_condition_dropdown_change(change, fp),
                names='value'
            )

            self.multi_condition_dropdown_widgets.append(condition_dropdown)

            # Combine file label and dropdown in VBox
            file_row = widgets.VBox([
                file_label,
                condition_dropdown
            ], layout=widgets.Layout(margin='0 0 15px 0'))

            file_widgets.append(file_row)

        # Update the VBox children with all file widgets
        self.widgets['multi_condition_files_display'].children = file_widgets

        # Visualization callback
        self.widgets['use_napari'].observe(
            lambda change: setattr(self.config.visualization, 'use_napari', change['new']),
            names='value'
        )

    def display_controls(self):
        # Preprocessing section
        preprocessing_section = widgets.VBox([
            widgets.HTML('<h3>Preprocessing</h3>'),
            self.widgets['target_spacing'],
            self.widgets['voxel_grid_size'],
            self.widgets['smooth_sigma']
        ])

        # Spectral analysis section
        spectral_section = widgets.VBox([
            widgets.HTML('<h3>Spectral Analysis</h3>'),
            self.widgets['n_eigenvalues'],
            self.widgets['normalization']
        ])

        # Autoencoder section
        autoencoder_section = widgets.VBox([
            widgets.HTML('<h3>3D Autoencoder</h3>'),
            self.widgets['latent_dim'],
            self.widgets['epochs'],
            self.widgets['batch_size'],
            self.widgets['learning_rate'],
            self.widgets['use_gpu']
        ])

        # Advanced morphometrics section
        morphometrics_section = widgets.VBox([
            widgets.HTML('<h3>Advanced Morphometric Features</h3>'),
            widgets.HTML('<p style="color: #666; font-size: 12px;">Select which features to compute:</p>'),
            self.widgets['compute_curvature'],
            self.widgets['compute_zernike'],
            self.widgets['zernike_order'],
            self.widgets['compute_fractal'],
            widgets.HTML('<p style="color: #666; font-size: 12px; margin-top: 10px;"><b>Select which features to use in clustering:</b></p>'),
            widgets.HTML('<p style="color: #999; font-size: 11px; font-style: italic;">Uncheck features to exclude them from analysis. For example, uncheck all except Autoencoder to cluster only on autoencoder embeddings.</p>'),
            self.widgets['use_spectral_features'],
            self.widgets['use_autoencoder_features'],
            self.widgets['use_curvature_features'],
            self.widgets['use_zernike_features'],
            self.widgets['use_fractal_features'],
            self.widgets['use_orientation_features'],
            self.widgets['use_spharm_features'],
            self.widgets['use_process_features'],
            self.widgets['use_polarity_features']
        ])

        # Dimensionality reduction section
        reduction_section = widgets.VBox([
            widgets.HTML('<h3>Dimensionality Reduction</h3>'),
            self.widgets['pca_components'],
            self.widgets['umap_neighbors'],
            self.widgets['umap_min_dist'],
            self.widgets['umap_spread'],
        ])

        # Clustering section
        clustering_section = widgets.VBox([
            widgets.HTML('<h3>Clustering</h3>'),
            self.widgets['n_clusters'],
            self.widgets['clustering_method'],
            self.widgets['leiden_k_neighbors'],
            self.widgets['leiden_resolution'],
            self.widgets['use_combined_features'],
            self.widgets['cluster_on_umap']
        ])

        # Visualization section
        viz_section = widgets.VBox([
            widgets.HTML('<h3>Visualization</h3>'),
            self.widgets['use_napari']
        ])

        # Display all sections
        all_controls = widgets.VBox([
            preprocessing_section,
            spectral_section,
            autoencoder_section,
            morphometrics_section,
            reduction_section,
            clustering_section,
            viz_section
        ])

        display(all_controls)

    def show_interpretations(self):
        """Check if interpretations should be displayed"""
        return self.widgets['show_interpretations'].value

    def enable_ai_analysis(self):
        """Check if AI analysis should be run"""
        return self.widgets['enable_ai_analysis'].value

    def print_interpretation(self, title, interpretation):
        """Print formatted interpretation if enabled"""
        if self.show_interpretations():
            print("\n" + "=" * 70)
            print(f"INTERPRETATION: {title}")
            print("=" * 70)
            print(interpretation)
            print("=" * 70)

    def get_preprocessing_params(self):
        return {
            'target_spacing': self.widgets['target_spacing'].value,
            'voxel_grid_size': self.widgets['voxel_grid_size'].value,
            'smooth_sigma': self.widgets['smooth_sigma'].value
        }

    def get_spectral_params(self):
        return {
            'n_eigenvalues': self.widgets['n_eigenvalues'].value,
            'normalization': self.widgets['normalization'].value
        }

    def get_autoencoder_params(self):
        return {
            'latent_dim': self.widgets['latent_dim'].value,
            'epochs': self.widgets['epochs'].value,
            'batch_size': self.widgets['batch_size'].value,
            'learning_rate': self.widgets['learning_rate'].value,
            'use_gpu': self.widgets['use_gpu'].value,
            'align': self.widgets['ae_align'].value,
            'val_fraction': self.widgets['ae_val_fraction'].value,
            'loss': self.widgets['ae_loss'].value,
            'model_path': self.widgets['ae_model_path'].value.strip()
        }

    def get_morphometric_params(self):
        return {
            'compute_spectral': self.widgets['compute_spectral'].value,
            'compute_curvature': self.widgets['compute_curvature'].value,
            'compute_zernike': self.widgets['compute_zernike'].value,
            'zernike_order': self.widgets['zernike_order'].value,
            'compute_fractal': self.widgets['compute_fractal'].value,
            'compute_orientation': self.widgets['compute_orientation'].value,
            'tissue_toward': self.widgets['tissue_toward'].value,
            'tissue_radius_um': self.widgets['tissue_radius_um'].value,
            'nuclei_path': self.widgets['nuclei_path'].value.strip(),
            'compute_spharm': self.widgets['compute_spharm'].value,
            'spharm_degree': self.widgets['spharm_degree'].value,
            'compute_process': self.widgets['compute_process'].value,
            'use_spectral': self.widgets['use_spectral_features'].value,
            'use_autoencoder': self.widgets['use_autoencoder_features'].value,
            'use_curvature': self.widgets['use_curvature_features'].value,
            'use_zernike': self.widgets['use_zernike_features'].value,
            'use_fractal': self.widgets['use_fractal_features'].value,
            'use_form': self.widgets['use_orientation_features'].value,
            'use_spharm': self.widgets['use_spharm_features'].value,
            'use_process': self.widgets['use_process_features'].value
        }

    def get_shape_groups(self):
        """The feature groups chosen for the shape embedding, as the keyword
        arguments of ``MorphologyPipeline.shape_groups`` (shape only: no pose,
        no tissue polarity)."""
        params = self.get_morphometric_params()
        return {k: params[k] for k in ('use_spectral', 'use_autoencoder', 'use_curvature',
                                       'use_zernike', 'use_fractal', 'use_form', 'use_spharm',
                                       'use_process')}

    def get_reduction_params(self):
        return {
            'pca_components': self.widgets['pca_components'].value,
            'umap_neighbors': self.widgets['umap_neighbors'].value,
            'umap_min_dist': self.widgets['umap_min_dist'].value,
            'umap_spread': self.widgets['umap_spread'].value,
        }

    def get_cluster_view(self) -> str:
        """Active view: 'archetypes', 'combined', 'ae' or 'explicit'."""
        val = self.widgets['cluster_view'].value
        if val.startswith('Archetype'):
            return 'archetypes'
        if 'AE' in val:
            return 'ae'
        elif 'Explicit' in val:
            return 'explicit'
        return 'combined'

    def get_clustering_params(self):
        resolution = self.widgets['leiden_resolution'].value
        return {
            'n_clusters': self.widgets['n_clusters'].value,
            'method': self.widgets['clustering_method'].value,
            'use_combined': self.widgets['use_combined_features'].value,
            'use_umap': self.widgets['cluster_on_umap'].value,
            'leiden_k_neighbors': self.widgets['leiden_k_neighbors'].value,
            'leiden_resolution': resolution if resolution > 0 else None,
            'discovery_on_pca': self.widgets['discovery_on_pca'].value,
            'discovery_cross_validate': self.widgets['discovery_cross_validate'].value,
        }

    def get_umap_params(self):
        """Get UMAP parameters for dimensionality reduction"""
        return {
            'n_neighbors': self.widgets['umap_neighbors'].value,
            'min_dist': self.widgets['umap_min_dist'].value
        }

    def get_visualization_params(self):
        return {
            'use_napari': self.widgets['use_napari'].value
        }

    def get_spatial_params(self):
        return {
            'method': self.widgets['spatial_graph_method'].value,
            'k': self.widgets['spatial_k_neighbors'].value,
            'radius': self.widgets['spatial_radius'].value if self.widgets['spatial_graph_method'].value == 'radius' else None,
            'compute_spatial': self.widgets['compute_spatial'].value
        }

    def get_hotspot_params(self):
        return {
            'compute_hotspots': self.widgets['compute_hotspots'].value,
            'method': self.widgets['hotspot_method'].value,
            'min_cluster_size': self.widgets['hotspot_min_cluster_size'].value,
            'n_pcs': self.widgets['hotspot_n_pcs'].value,
            'spatial_eps_factor': self.widgets['hotspot_spatial_eps'].value,
            'morph_min_samples': self.widgets['hotspot_morph_min_samples'].value,
            'gi_threshold': self.widgets['hotspot_gi_threshold'].value,
            'gi_k': self.widgets['hotspot_gi_k'].value,
            'dbscan_spatial_weight': self.widgets['hotspot_dbscan_spatial_weight'].value,
            'kde_bandwidth': self.widgets['hotspot_kde_bandwidth'].value or None,
            'kde_percentile': self.widgets['hotspot_kde_percentile'].value,
            'kde_eps': self.widgets['hotspot_kde_eps'].value or None,
        }

    def get_napari_viz_params(self):
        return {
            'viz_eigenvalue': self.widgets['viz_eigenvalue'].value,
            'viz_eigenvalue_as_labels': self.widgets['viz_eigenvalue_as_labels'].value,
            'viz_pc1': self.widgets['viz_pc1'].value,
            'viz_pc1_as_labels': self.widgets['viz_pc1_as_labels'].value,
            'viz_local_density': self.widgets['viz_local_density'].value,
            'viz_local_density_as_labels': self.widgets['viz_local_density_as_labels'].value,
            'viz_cluster_homogeneity': self.widgets['viz_cluster_homogeneity'].value,
            'viz_cluster_homogeneity_as_labels': self.widgets['viz_cluster_homogeneity_as_labels'].value,
            'viz_neighborhood_similarity': self.widgets['viz_neighborhood_similarity'].value,
            'viz_neighborhood_similarity_as_labels': self.widgets['viz_neighborhood_similarity_as_labels'].value,
            'viz_hotspots': self.widgets['viz_hotspots'].value,
            'viz_clusters': self.widgets['viz_clusters'].value,
            'viz_cluster_selection': list(self.widgets['viz_cluster_selection'].value)
        }

    def update_cluster_options(self, cluster_ids):
        """Update the cluster selection widgets with available cluster IDs"""
        cluster_options = ['All'] + [f'Cluster {i}' for i in sorted(cluster_ids)]
        self.widgets['viz_cluster_selection'].options = cluster_options
        self.widgets['viz_cluster_selection'].value = []
        # Also update export mask cluster selection
        self.widgets['export_mask_cluster_selection'].options = cluster_options
        self.widgets['export_mask_cluster_selection'].value = ['All']

    def update_hotspot_options(self, hotspot_ids):
        """Update the hotspot selection widgets with available hotspot IDs"""
        hotspot_options = ['All'] + [f'Hotspot {i}' for i in sorted(hotspot_ids)]
        self.widgets['export_mask_hotspot_selection'].options = hotspot_options
        self.widgets['export_mask_hotspot_selection'].value = ['All']

    def display_workflow_selection(self):
        """Display workflow selection widgets"""
        from IPython.display import display
        workflow_section = widgets.VBox([
            widgets.HTML('<h3>Analysis Workflow Selection</h3>'),
            widgets.HTML('<p style="color: #666; font-size: 12px;">Choose which analysis methods to run:</p>'),
            self.widgets['run_morphology_features'],
            widgets.HTML('<p style="color: #999; font-size: 11px; margin-left: 20px; font-style: italic;">Computes traditional shape descriptors (spectral, curvature, Zernike, etc.)</p>'),
            self.widgets['run_autoencoder'],
            widgets.HTML('<p style="color: #999; font-size: 11px; margin-left: 20px; font-style: italic;">Learns shape representations using deep learning</p>'),
            self.widgets['run_classifier'],
            widgets.HTML('<p style="color: #999; font-size: 11px; margin-left: 20px; font-style: italic;">Supervised classification with uncertainty quantification and anomaly detection</p>'),
            widgets.HTML('<br><h4>Options</h4>'),
            self.widgets['show_interpretations'],
            self.widgets['enable_ai_analysis'],
            widgets.HTML('<p style="color: #999; font-size: 11px; margin-left: 20px; font-style: italic;">Automated Claude AI interpretation (set ANTHROPIC_API_KEY env variable)</p>'),
        ])
        display(workflow_section)

    def display_classifier_widgets(self):
        """Display classifier configuration widgets"""
        from IPython.display import display

        classifier_section = widgets.VBox([
            widgets.HTML('<h3>Classifier Configuration</h3>'),
            widgets.HTML('<p style="color: #666; font-size: 12px;">Configure label generation and training parameters:</p>'),
            widgets.HTML('<br><b>Label Generation:</b>'),
            self.widgets['label_source'],
            widgets.HTML(
                '<p style="color: #888; font-size: 11px; margin: 2px 0 8px 20px;">'
                '<b>clustering</b> -- use cluster assignments as classes (typical for comparative analysis)<br>'
                '<b>metadata</b> -- use a column from results_df (e.g. manual annotations)<br>'
                '<b>file</b> -- load from external CSV with label_id and class columns'
                '</p>'),
            self.widgets['metadata_column'],
            widgets.HBox([self.widgets['label_file_path'], self.widgets['label_file_browse']]),
            widgets.HTML('<br><b>Training Parameters:</b>'),
            self.widgets['classifier_epochs'],
            self.widgets['classifier_batch_size'],
            self.widgets['classifier_learning_rate'],
            widgets.HTML('<br><b>Anomaly Detection:</b>'),
            self.widgets['anomaly_threshold_percentile'],
            widgets.HTML('<p style="color: #999; font-size: 11px; margin-left: 20px; font-style: italic;">Percentile threshold for flagging anomalous cells (95 = top 5% reconstruction error)</p>'),
            self._make_save_defaults_button(),
        ])
        display(classifier_section)

    def get_workflow_selection(self):
        """Get workflow selection parameters"""
        return {
            'run_morphology_features': self.widgets['run_morphology_features'].value,
            'run_autoencoder': self.widgets['run_autoencoder'].value,
            'run_classifier': self.widgets['run_classifier'].value
        }

    def get_classifier_params(self):
        """Get classifier configuration parameters"""
        return {
            'label_source': self.widgets['label_source'].value,
            'metadata_column': self.widgets['metadata_column'].value,
            'label_file_path': self.widgets['label_file_path'].value,
            'epochs': self.widgets['classifier_epochs'].value,
            'batch_size': self.widgets['classifier_batch_size'].value,
            'learning_rate': self.widgets['classifier_learning_rate'].value,
            'anomaly_threshold_percentile': self.widgets['anomaly_threshold_percentile'].value
        }

    def get_multi_condition_params(self):
        """Parse and return multi-condition file paths and names"""
        if not self.multi_condition_selected_files:
            return None

        paths = self.multi_condition_selected_files
        names = [self.multi_condition_file_assignments.get(p, 'Unknown') for p in paths]

        return {
            'paths': paths,
            'names': names,
            'count': len(paths)
        }

    def get_comparison_mode(self):
        """Get the selected comparison mode"""
        return self.widgets['comparison_mode'].value

    def get_multi_condition_extract_features(self):
        """Get whether to extract morphology features for multi-condition"""
        return self.widgets['multi_condition_extract_features'].value

    def display_multi_condition_widgets(self):
        """Display multi-condition comparison widgets"""
        from IPython.display import display

        multi_condition_section = widgets.VBox([
            widgets.HTML('<h3>Multi-Condition Comparison</h3>'),
            widgets.HTML('<p style="color: #666; font-size: 12px;">Load and compare multiple experimental conditions:</p>'),
            widgets.HTML('<br><b>Step 1: Define condition names</b>'),
            self.widgets['multi_condition_names_input'],
            widgets.HTML('<br><b>Step 2: Select comparison mode</b>'),
            self.widgets['comparison_mode'],
            widgets.HTML('<p style="color: #888; font-size: 10px; margin-left: 20px; font-style: italic;">Reference vs Test: Compare each condition against reference dataset<br>Pairwise: Compare all condition pairs (e.g., Control vs Treatment)</p>'),
            widgets.HTML('<br><b>Step 3: Feature extraction options</b>'),
            self.widgets['multi_condition_extract_features'],
            widgets.HTML('<p style="color: #888; font-size: 10px; margin-left: 20px; font-style: italic;">Enable to compute morphology features for UMAP visualization. Classification-only is faster.</p>'),
            widgets.HTML('<br><b>Step 4: Select files and assign conditions</b>'),
            widgets.HBox([
                self.widgets['multi_condition_add_button'],
                self.widgets['multi_condition_clear_button']
            ]),
            widgets.HTML('<br>'),
            self.widgets['multi_condition_files_display'],
            widgets.HTML('<p style="color: #888; font-size: 11px; margin-top: 10px;"><b>Instructions:</b></p>'),
            widgets.HTML('<p style="color: #888; font-size: 11px; margin-left: 20px;">1. Enter condition names (one per line) above<br>2. Select comparison mode<br>3. Click "Add Files" to browse and select mask files<br>4. Use dropdowns to assign each file to a condition<br>5. Proceed to next cells to run comparison</p>'),
        ])
        display(multi_condition_section)

        # Listen for changes in condition names to update display
        self.widgets['multi_condition_names_input'].observe(
            lambda change: self._update_multi_condition_display(),
            names='value'
        )

    def _apply_theme(self):
        """Apply the current theme settings to plot_style module"""
        import src.plot_style as plot_style
        import matplotlib.pyplot as plt

        # Update the module constants (Colors properties will read these dynamically)
        plot_style.DARK_BACKGROUND = self.widgets['theme_background'].value
        plot_style.GRID_COLOR = self.widgets['theme_grid'].value
        plot_style.TEXT_COLOR = self.widgets['theme_text'].value
        plot_style.ACCENT_BLUE = self.widgets['theme_accent1'].value
        plot_style.ACCENT_ORANGE = self.widgets['theme_accent2'].value
        plot_style.ACCENT_GREEN = self.widgets['theme_accent3'].value
        plot_style.SEQUENTIAL_CMAP = self.widgets['theme_sequential_cmap'].value
        plot_style.DIVERGING_CMAP = self.widgets['theme_diverging_cmap'].value

        # Update categorical color list (first 3 colors)
        plot_style.CATEGORICAL_COLORS[0] = self.widgets['theme_accent1'].value
        plot_style.CATEGORICAL_COLORS[2] = self.widgets['theme_accent2'].value
        plot_style.CATEGORICAL_COLORS[1] = self.widgets['theme_accent3'].value

        # Apply the theme to matplotlib rcParams
        plot_style.setup_plot_style()

        # Close any existing figures to force recreation with new theme
        plt.close('all')

        # Verify Colors is reading new values
        from src.plot_style import Colors
        print("Theme applied successfully")
        print(f"  Background: {Colors.background}")
        print(f"  Text: {Colors.text}")
        print(f"  Accent colors: blue={Colors.blue}, orange={Colors.orange}, green={Colors.green}")
        print("\n" + "="*60)
        print("IMPORTANT: Rerun visualization cells to see the new theme")
        print("="*60)
        print("Cells to rerun:")
        print("  - Cell 29: Autoencoder embeddings")
        print("  - Cell 31: UMAP clustering")
        print("  - Cell 39+: Multi-condition dashboard")
        print("\nJust click on each cell and press Shift+Enter to rerun it.")

    def _reset_theme(self):
        """Reset theme to default dark blue"""
        self.widgets['theme_background'].value = '#1a2332'
        self.widgets['theme_grid'].value = '#2d3748'
        self.widgets['theme_text'].value = '#e6edf3'
        self.widgets['theme_accent1'].value = '#58a6ff'
        self.widgets['theme_accent2'].value = '#ff7b72'
        self.widgets['theme_accent3'].value = '#3fb950'
        self.widgets['theme_sequential_cmap'].value = 'viridis'
        self.widgets['theme_diverging_cmap'].value = 'RdYlBu_r'
        self.widgets['theme_preset'].value = 'Dark Blue (Current)'
        self._apply_theme()

    def _on_preset_change(self, change):
        """Handle theme preset selection"""
        preset = change['new']

        presets = {
            'Dark Blue (Current)': {
                'background': '#1a2332',
                'grid': '#2d3748',
                'text': '#e6edf3',
                'accent1': '#58a6ff',
                'accent2': '#ff7b72',
                'accent3': '#3fb950'
            },
            'Dark Gray': {
                'background': '#1e1e1e',
                'grid': '#3e3e3e',
                'text': '#e0e0e0',
                'accent1': '#4fc3f7',
                'accent2': '#ff6e40',
                'accent3': '#66bb6a'
            },
            'Black': {
                'background': '#000000',
                'grid': '#2a2a2a',
                'text': '#ffffff',
                'accent1': '#00bfff',
                'accent2': '#ff4500',
                'accent3': '#00ff00'
            },
            'Light': {
                'background': '#ffffff',
                'grid': '#d0d0d0',
                'text': '#000000',
                'accent1': '#1976d2',
                'accent2': '#d32f2f',
                'accent3': '#388e3c'
            }
        }

        if preset in presets:
            p = presets[preset]
            self.widgets['theme_background'].value = p['background']
            self.widgets['theme_grid'].value = p['grid']
            self.widgets['theme_text'].value = p['text']
            self.widgets['theme_accent1'].value = p['accent1']
            self.widgets['theme_accent2'].value = p['accent2']
            self.widgets['theme_accent3'].value = p['accent3']

    def get_theme_params(self):
        """Get current theme parameters"""
        return {
            'background': self.widgets['theme_background'].value,
            'grid': self.widgets['theme_grid'].value,
            'text': self.widgets['theme_text'].value,
            'accent1': self.widgets['theme_accent1'].value,
            'accent2': self.widgets['theme_accent2'].value,
            'accent3': self.widgets['theme_accent3'].value,
            'sequential_cmap': self.widgets['theme_sequential_cmap'].value,
            'diverging_cmap': self.widgets['theme_diverging_cmap'].value
        }

    def display_preprocessing(self):
        """Display preprocessing widgets with descriptions"""
        from IPython.display import display
        preprocessing_section = widgets.VBox([
            widgets.HTML('<h3>Preprocessing Parameters</h3>'),
            widgets.HBox([
                self.widgets['target_spacing'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Isotropic voxel size (umm) - makes Z/XY equal for analysis</span>')
            ]),
            widgets.HBox([
                self.widgets['voxel_grid_size'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Grid resolution for autoencoder/Zernike (32/64 typical)</span>')
            ]),
            widgets.HBox([
                self.widgets['smooth_sigma'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Gaussian smoothing (higher = smoother surfaces)</span>')
            ]),

            # Save defaults button
            widgets.HTML('<hr style="border-color: #333; margin: 15px 0 5px 0;">'),
            self._make_save_defaults_button(),
        ])
        display(preprocessing_section)

    def display_morphology_features(self):
        """Display combined spectral and morphometric feature widgets"""
        from IPython.display import display
        combined_section = widgets.VBox([
            widgets.HTML('<h3>Morphology Feature Computation</h3>'),
            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 5px 0;">Configure all morphological features to compute</p>'),

            # Spectral features
            widgets.HTML('<p style="color: #444; font-size: 12px; margin: 15px 0 5px 0; font-weight: bold;">Spectral Features (Laplace-Beltrami)</p>'),
            widgets.HBox([
                self.widgets['compute_spectral'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 5px;">Enable spectral eigenvalue computation</span>')
            ]),
            widgets.HBox([
                self.widgets['n_eigenvalues'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Number of eigenvalues (50 typical, more = finer details)</span>')
            ]),
            widgets.HBox([
                self.widgets['normalization'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Normalization (areaindex recommended for size-invariance)</span>')
            ]),

            # Morphometric features
            widgets.HTML('<p style="color: #444; font-size: 12px; margin: 15px 0 5px 0; font-weight: bold;">Advanced Morphometric Features</p>'),
            widgets.HBox([
                self.widgets['compute_curvature'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 5px;">Mean curvature and shape index at 1 um (11 features, free of size)</span>')
            ]),
            widgets.HBox([
                self.widgets['compute_zernike'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 5px;">3D Zernike invariants of the volume (35 for order 10; free of rotation and size)</span>')
            ]),
            widgets.HBox([
                self.widgets['zernike_order'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Polynomial order (10 typical)</span>')
            ]),
            widgets.HBox([
                self.widgets['compute_fractal'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 5px;">Fractal dimension (1 feature: surface complexity 2-3 range)</span>')
            ]),
            widgets.HBox([
                self.widgets['compute_orientation'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 5px;">Form (elongation, flatness, sphericity, solidity), pose (long-axis azimuth, elevation) and apico-basal polarity along the tissue normal -- pose and polarity never in the embedding</span>')
            ]),
            widgets.HBox([
                self.widgets['tissue_toward'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Side of the stack the tissue surface faces: up for every cell</span>')
            ]),
            widgets.HBox([
                self.widgets['tissue_radius_um'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Neighbourhood of the local layer fit: wider than the layer is thick, narrower than the surface bends</span>')
            ]),
            self.widgets['nuclei_path'],
            widgets.HBox([
                self.widgets['compute_spharm'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 5px;">Per-degree SPHARM amplitudes (free of rotation and size); the misfit flags cells that are not star-shaped</span>')
            ]),
            widgets.HBox([
                self.widgets['spharm_degree'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Degree (10 = 10 amplitudes)</span>')
            ]),
            widgets.HBox([
                self.widgets['compute_process'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 5px;">Share of the volume thinner than 1-6 um (openings) and the skeleton\'s tips, branches and lengths, on the masks as loaded at half the pixel -- the detail the autoencoder compresses away</span>')
            ]),


            # Save defaults button
            widgets.HTML('<hr style="border-color: #333; margin: 15px 0 5px 0;">'),
            self._make_save_defaults_button(),
        ])
        display(combined_section)

    def display_spectral(self):
        """Legacy method - redirects to combined display"""
        self.display_morphology_features()

    def display_morphometrics(self):
        """Legacy method - redirects to combined display"""
        self.display_morphology_features()

    def display_autoencoder(self):
        """Display autoencoder widgets with descriptions"""
        from IPython.display import display
        autoencoder_section = widgets.VBox([
            widgets.HTML('<h3>3D Autoencoder Parameters</h3>'),
            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 5px 0;">Deep learning for automatic feature extraction from 3D cell shapes</p>'),
            widgets.HBox([
                self.widgets['latent_dim'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Compressed representation size (128 typical; larger kept no more detail)</span>')
            ]),
            widgets.HBox([
                self.widgets['epochs'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Training iterations (50 typical, more = better convergence)</span>')
            ]),
            widgets.HBox([
                self.widgets['batch_size'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Samples per training step (32 typical, higher = faster but more memory)</span>')
            ]),
            widgets.HBox([
                self.widgets['learning_rate'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Optimization step size (0.001 typical, lower = more stable)</span>')
            ]),
            widgets.HBox([
                self.widgets['ae_loss'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">BCE + Dice keeps more thin processes (each cell\'s own overlap counts); BCE = earlier models</span>')
            ]),
            widgets.HBox([
                self.widgets['use_gpu'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 5px;">Enable GPU acceleration (RTX 4090 detected, ~10x speedup)</span>')
            ]),
            widgets.HBox([
                self.widgets['ae_align'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 5px;">The embedding learns shape, not how the cell lies in the tissue</span>')
            ]),
            widgets.HBox([
                self.widgets['ae_val_fraction'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Fraction of cells held out: their loss shows learning vs memorising and picks the epoch kept</span>')
            ]),
            self.widgets['ae_model_path'],
            widgets.HTML('<span style="color: #888; font-size: 10px;">Train once on cells pooled from all datasets (multi-dataset mode), then apply that model frozen: separately trained autoencoders have unrelated latent axes</span>'),
        

            # Save defaults button
            widgets.HTML('<hr style="border-color: #333; margin: 15px 0 5px 0;">'),
            self._make_save_defaults_button(),
        ])
        display(autoencoder_section)

    def display_reduction_and_clustering(self):
        """Display merged dimensionality reduction and clustering widgets with descriptions"""
        from IPython.display import display

        merged_section = widgets.VBox([
            widgets.HTML('<h3>Dimensionality Reduction & Clustering</h3>'),

            # PCA section
            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 10px 0 5px 0;"><b>PCA (Principal Component Analysis)</b> - Linear dimensionality reduction</p>'),
            widgets.HBox([
                self.widgets['pca_components'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Components to retain for downstream analysis</span>')
            ]),

            # UMAP section
            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 10px 0 5px 0;"><b>UMAP (Uniform Manifold Approximation)</b> - Nonlinear visualization</p>'),
            widgets.HBox([
                self.widgets['umap_neighbors'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Higher = smoother global structure</span>')
            ]),
            widgets.HBox([
                self.widgets['umap_min_dist'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Lower = tighter clusters</span>')
            ]),
            widgets.HBox([
                self.widgets['umap_spread'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Higher = more space between clusters</span>')
            ]),

            # Clustering section
            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 15px 0 5px 0;"><b>Clustering</b></p>'),
            widgets.HBox([
                self.widgets['n_clusters'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Target number of cell types/states</span>')
            ]),
            widgets.HBox([
                self.widgets['clustering_method'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">kmeans=fast | leiden/louvain=graph-based | gmm=probabilistic</span>')
            ]),

            # Graph-based clustering options
            widgets.HTML('<p style="color: #666; font-size: 10px; margin: 10px 0 5px 0;">Graph-based clustering (leiden/louvain):</p>'),
            widgets.HBox([
                self.widgets['leiden_k_neighbors'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Neighbors for k-NN graph (higher = coarser)</span>')
            ]),
            widgets.HBox([
                self.widgets['leiden_resolution'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">0 = auto-tune to N Clusters | >0 = fixed (higher = more clusters)</span>')
            ]),

            # Clustering options
            widgets.HTML('<p style="color: #666; font-size: 10px; margin: 10px 0 5px 0;">Cluster discovery:</p>'),
            widgets.HBox([
                self.widgets['discovery_cross_validate'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 5px;">Only recommend k stable in both PCA and UMAP</span>')
            ]),
            widgets.HBox([
                self.widgets['discovery_on_pca'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 5px;">Primary space = PCA (deterministic; ignored if cross-validate is on)</span>')
            ]),

            # Feature selection
            widgets.HTML('<p style="color: #666; font-size: 10px; margin: 10px 0 5px 0;">Feature selection for clustering:</p>'),
            widgets.HBox([
                self.widgets['use_spectral_features'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 5px;">Laplace-Beltrami eigenvalues (global shape)</span>')
            ]),
            widgets.HBox([
                self.widgets['use_autoencoder_features'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 5px;">Learned volumetric patterns</span>')
            ]),
            widgets.HBox([
                self.widgets['use_curvature_features'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 5px;">Surface geometry (protrusions, ruffles)</span>')
            ]),
            widgets.HBox([
                self.widgets['use_zernike_features'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 5px;">Rotation-invariant shape descriptors</span>')
            ]),
            widgets.HBox([
                self.widgets['use_fractal_features'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 5px;">Surface complexity measure</span>')
            ]),
            widgets.HBox([
                self.widgets['use_orientation_features'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 5px;">Elongation, flatness, sphericity, solidity (pose and tissue polarity stay out of the embedding)</span>')
            ]),
            widgets.HBox([
                self.widgets['use_spharm_features'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 5px;">Spherical harmonic coefficients</span>')
            ]),
            widgets.HBox([
                self.widgets['use_process_features'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 5px;">Thin parts and skeleton branches (processes)</span>')
            ]),

            # Save defaults button
            widgets.HTML('<hr style="border-color: #333; margin: 15px 0 5px 0;">'),
            self._make_save_defaults_button(),
        ])
        display(merged_section)

    def _make_save_defaults_button(self):
        """Create a 'Set as defaults' button that saves all widget values."""
        from IPython.display import display as ipy_display
        import ipywidgets

        btn = widgets.Button(
            description='Set as defaults',
            button_style='warning',
            icon='save',
            layout=widgets.Layout(width='200px'),
            tooltip='Save all current parameter values as defaults for future sessions'
        )
        status = widgets.HTML('')

        def _on_click(_):
            self.save_defaults()
            status.value = '<span style="color: #3fb950; font-size: 11px; margin-left: 10px;">Saved.</span>'

        btn.on_click(_on_click)
        return widgets.HBox([btn, status])

    def display_reduction(self):
        """Legacy method - redirects to merged display"""
        self.display_reduction_and_clustering()

    def display_clustering(self):
        """Legacy method - redirects to merged display"""
        pass  # Now handled by display_reduction_and_clustering()

    def create_napari_coloring_widget(self):
        """Create widget for selecting napari cell coloring"""
        coloring_widget = widgets.RadioButtons(
            options=[
                ('Cluster Assignment', 'cluster'),
                ('First Eigenvalue (Lambda1)', 'lambda1'),
                ('PC1', 'pc1'),
                ('Local Density (spatial)', 'density'),
                ('Experimental Group', 'group'),
                ('Original Labels', 'original')
            ],
            value='cluster',
            description='Color by:',
            style={'description_width': '120px'},
            layout=widgets.Layout(width='400px')
        )
        return coloring_widget

    def display_napari_coloring(self):
        """Display napari coloring selection widget"""
        from IPython.display import display
        self.widgets['napari_coloring'] = self.create_napari_coloring_widget()
        napari_section = widgets.VBox([
            widgets.HTML('<h3>Napari Visualization Options</h3>'),
            self.widgets['napari_coloring']
        ])
        display(napari_section)
        return self.widgets['napari_coloring']

    def display_spatial(self):
        """Display spatial analysis widgets with descriptions"""
        from IPython.display import display
        spatial_section = widgets.VBox([
            widgets.HTML('<h3>Spatial Analysis Parameters</h3>'),
            self.widgets['compute_spatial'],
            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 10px 0 5px 0;"><b>Graph construction method:</b></p>'),
            widgets.HBox([
                self.widgets['spatial_graph_method'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">knn=neighbors | radius=distance | delaunay=natural</span>')
            ]),
            widgets.HBox([
                self.widgets['spatial_k_neighbors'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Number of nearest neighbors (for knn method)</span>')
            ]),
            widgets.HBox([
                self.widgets['spatial_radius'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Max connection distance (for radius method)</span>')
            ]),
        

            # Save defaults button
            widgets.HTML('<hr style="border-color: #333; margin: 15px 0 5px 0;">'),
            self._make_save_defaults_button(),
        ])
        display(spatial_section)

    def display_hotspots(self):
        """Display hotspot detection widgets with descriptions"""
        from IPython.display import display
        hotspot_section = widgets.VBox([
            widgets.HTML('<h3>Morphology Hotspot Detection</h3>'),
            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 5px 0;">Detect spatial regions with distinct morphology patterns.</p>'),
            self.widgets['compute_hotspots'],
            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 10px 0 5px 0;"><b>Detection method:</b></p>'),
            widgets.HBox([
                self.widgets['hotspot_method'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">morphology_first=shape clusters | local_clustering=Gi* | dbscan=density | kde=kernel</span>')
            ]),
            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 10px 0 5px 0;"><b>General:</b></p>'),
            widgets.HBox([
                self.widgets['hotspot_min_cluster_size'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Minimum cells per hotspot (all methods)</span>')
            ]),

            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 10px 0 5px 0;"><b>local_clustering (Gi*):</b></p>'),
            widgets.HBox([
                self.widgets['hotspot_gi_threshold'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Higher = stricter (2.58=p<0.01, 1.96=p<0.05)</span>')
            ]),
            widgets.HBox([
                self.widgets['hotspot_gi_k'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Spatial neighbors for local statistic</span>')
            ]),

            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 10px 0 5px 0;"><b>dbscan:</b></p>'),
            widgets.HBox([
                self.widgets['hotspot_dbscan_spatial_weight'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">0=morphology only, 1=space only</span>')
            ]),

            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 10px 0 5px 0;"><b>kde:</b></p>'),
            widgets.HBox([
                self.widgets['hotspot_kde_bandwidth'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">0 = auto (Scott\'s rule)</span>')
            ]),
            widgets.HBox([
                self.widgets['hotspot_kde_percentile'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Density percentile threshold (higher = fewer hotspots)</span>')
            ]),
            widgets.HBox([
                self.widgets['hotspot_kde_eps'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Spatial DBSCAN eps in pixels (0 = auto from k-NN)</span>')
            ]),

            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 10px 0 5px 0;"><b>morphology_first:</b></p>'),
            widgets.HBox([
                self.widgets['hotspot_n_pcs'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">PCA dims for morphology clustering</span>')
            ]),
            widgets.HBox([
                self.widgets['hotspot_spatial_eps'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Lower = tighter spatial grouping</span>')
            ]),
            widgets.HBox([
                self.widgets['hotspot_morph_min_samples'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">HDBSCAN strictness (higher = fewer clusters)</span>')
            ]),
        

            # Save defaults button
            widgets.HTML('<hr style="border-color: #333; margin: 15px 0 5px 0;">'),
            self._make_save_defaults_button(),
        ])
        display(hotspot_section)

    def display_napari_visualization(self):
        """Display napari visualization selection widgets"""
        from IPython.display import display
        napari_section = widgets.VBox([
            widgets.HTML('<h3>Napari Visualization Layers</h3>'),
            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 5px 0 10px 0;">Select which features to add as layers. "As Labels" = selectable cells with discrete colors | unchecked = image with continuous colormap.</p>'),
            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 15px 0 10px 0;"><b>Morphology Features:</b></p>'),
            widgets.HBox([self.widgets['viz_eigenvalue'], self.widgets['viz_eigenvalue_as_labels']]),
            widgets.HBox([self.widgets['viz_pc1'], self.widgets['viz_pc1_as_labels']]),
            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 15px 0 10px 0;"><b>Spatial Features:</b></p>'),
            widgets.HBox([self.widgets['viz_local_density'], self.widgets['viz_local_density_as_labels']]),
            widgets.HBox([self.widgets['viz_cluster_homogeneity'], self.widgets['viz_cluster_homogeneity_as_labels']]),
            widgets.HBox([self.widgets['viz_neighborhood_similarity'], self.widgets['viz_neighborhood_similarity_as_labels']]),
            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 15px 0 10px 0;"><b>Clustering Results:</b></p>'),
            widgets.HBox([
                self.widgets['cluster_view'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">The groups every later step uses: archetype specialists or clusters</span>')
            ]),
            self.widgets['viz_hotspots'],
            self.widgets['viz_clusters'],
            widgets.HTML('<p style="color: #888; font-size: 10px; margin: 0 0 10px 20px;">Select specific clusters to display (no selection = show all):</p>'),
            self.widgets['viz_cluster_selection']
        ])
        display(napari_section)

    def display_visualization_theme(self):
        """Display visualization theme customization widgets"""
        from IPython.display import display

        theme_section = widgets.VBox([
            widgets.HTML('<h3>Visualization Theme</h3>'),
            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 5px 0 10px 0;">Customize colors and appearance of all plots, UMAPs, and bar charts.</p>'),

            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 10px 0 5px 0;"><b>Background Colors:</b></p>'),
            widgets.HBox([
                self.widgets['theme_background'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Plot background</span>')
            ]),
            widgets.HBox([
                self.widgets['theme_grid'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Grid lines</span>')
            ]),

            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 10px 0 5px 0;"><b>Text Colors:</b></p>'),
            widgets.HBox([
                self.widgets['theme_text'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Axes labels, titles, legends</span>')
            ]),

            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 10px 0 5px 0;"><b>Accent Colors:</b></p>'),
            widgets.HBox([
                self.widgets['theme_accent1'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Primary accent (blue)</span>')
            ]),
            widgets.HBox([
                self.widgets['theme_accent2'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Secondary accent (orange/coral)</span>')
            ]),
            widgets.HBox([
                self.widgets['theme_accent3'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Tertiary accent (green)</span>')
            ]),

            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 10px 0 5px 0;"><b>Colormaps:</b></p>'),
            widgets.HBox([
                self.widgets['theme_sequential_cmap'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">For continuous values (heatmaps, gradients)</span>')
            ]),
            widgets.HBox([
                self.widgets['theme_diverging_cmap'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">For positive/negative changes</span>')
            ]),

            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 15px 0 5px 0;"><b>Presets:</b></p>'),
            widgets.HBox([
                self.widgets['theme_preset'],
                widgets.HTML('<span style="color: #888; font-size: 10px; margin-left: 10px; line-height: 30px;">Quick theme selection</span>')
            ]),
            widgets.HBox([
                self.widgets['apply_theme_btn'],
                self.widgets['reset_theme_btn']
            ])
        ])
        display(theme_section)

    def display_export(self):
        """Display export configuration widgets"""
        from IPython.display import display

        export_section = widgets.VBox([
            widgets.HTML('<h3>Export Configuration</h3>'),
            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 5px 0 10px 0;">Select which data to export:</p>'),

            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 10px 0 5px 0;"><b>Data Files:</b></p>'),
            widgets.HBox([
                self.widgets['export_csv'],
                self.widgets['export_features'],
            ]),
            widgets.HBox([
                self.widgets['export_pca'],
                self.widgets['export_umap'],
            ]),
            self.widgets['export_spectral'],

            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 10px 0 5px 0;"><b>Models:</b></p>'),
            widgets.HBox([
                self.widgets['export_models'],
                self.widgets['export_autoencoder'],
            ]),

            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 10px 0 5px 0;"><b>3D Mask Export:</b></p>'),
            widgets.HTML('<p style="color: #888; font-size: 10px; margin: 8px 0 3px 0;"><i>Cluster-based:</i></p>'),
            self.widgets['export_cluster_labels'],
            self.widgets['export_cluster_greyvalues'],

            widgets.HTML('<p style="color: #888; font-size: 10px; margin: 8px 0 3px 0;"><i>Hotspot-based:</i></p>'),
            self.widgets['export_hotspot_labels'],
            self.widgets['export_hotspot_greyvalues'],

            widgets.HTML('<p style="color: #666; font-size: 11px; margin: 10px 0 5px 0;"><b>Selection:</b></p>'),
            widgets.HBox([
                self.widgets['export_mask_cluster_selection'],
                self.widgets['export_mask_hotspot_selection'],
                self.widgets['export_mask_grey_step'],
            ]),
        ])
        display(export_section)

    def get_export_params(self):
        """Get export configuration parameters"""
        # Parse cluster selection - handle "All" and "Cluster X" formats
        cluster_selected = list(self.widgets['export_mask_cluster_selection'].value)
        if 'All' in cluster_selected or len(cluster_selected) == 0:
            cluster_ids = None  # Export all clusters
        else:
            cluster_ids = []
            for item in cluster_selected:
                if item.startswith('Cluster'):
                    cluster_ids.append(int(item.replace('Cluster', '').strip()))

        # Parse hotspot selection
        hotspot_selected = list(self.widgets['export_mask_hotspot_selection'].value)
        if 'All' in hotspot_selected or len(hotspot_selected) == 0:
            hotspot_ids = None  # Export all hotspots
        else:
            hotspot_ids = []
            for item in hotspot_selected:
                if item.startswith('Hotspot'):
                    hotspot_ids.append(int(item.replace('Hotspot', '').strip()))

        return {
            'export_csv': self.widgets['export_csv'].value,
            'export_features': self.widgets['export_features'].value,
            'export_pca': self.widgets['export_pca'].value,
            'export_umap': self.widgets['export_umap'].value,
            'export_spectral': self.widgets['export_spectral'].value,
            'export_models': self.widgets['export_models'].value,
            'export_autoencoder': self.widgets['export_autoencoder'].value,
            'export_cluster_labels': self.widgets['export_cluster_labels'].value,
            'export_cluster_greyvalues': self.widgets['export_cluster_greyvalues'].value,
            'export_hotspot_labels': self.widgets['export_hotspot_labels'].value,
            'export_hotspot_greyvalues': self.widgets['export_hotspot_greyvalues'].value,
            'export_mask_clusters': cluster_ids,
            'export_mask_hotspots': hotspot_ids,
            'export_mask_grey_step': self.widgets['export_mask_grey_step'].value,
        }
