"""
UMAP Cell Selector Widget for Napari
Interactive selection of cells via UMAP plot or cluster selection.
"""

import numpy as np
from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QComboBox,
    QLabel, QCheckBox, QSpinBox, QGroupBox, QListWidget, QListWidgetItem,
    QAbstractItemView, QSplitter
)
from qtpy.QtCore import Qt
import matplotlib
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.widgets import LassoSelector
from matplotlib.path import Path

# The widget draws on its own Qt canvas, without pyplot: switching pyplot's
# backend here sent every later notebook plot to a Qt window.  It draws in
# matplotlib's defaults inside an rc_context, so the notebook's style
# (theme, seaborn) is never reset.
_PLAIN_STYLE = {key: value for key, value in matplotlib.rcParamsDefault.items()
                if key != 'backend'}


class UMAPSelectorWidget(QWidget):
    """
    Widget for selecting cells via UMAP visualization.

    Features:
    - Display UMAP with cells colored by cluster
    - Select cluster from dropdown to highlight in viewer
    - Lasso select cells directly on UMAP
    - Show/hide selected cells in napari labels layer
    """

    def __init__(self, viewer, umap_features, cluster_labels, labels_volume,
                 label_ids, hotspot_labels=None, napari_scale=None,
                 views=None, parent=None):
        """
        Parameters
        ----------
        viewer : napari.Viewer
            Napari viewer instance
        umap_features : ndarray
            UMAP coordinates (n_cells, 2)
        cluster_labels : ndarray
            Cluster assignment per cell (n_cells,)
        labels_volume : ndarray
            3D label volume (Z, Y, X) with instance segmentation
        label_ids : list
            List of label IDs corresponding to each cell index
        hotspot_labels : ndarray, optional
            Hotspot assignment per cell (n_cells,), -1 for no hotspot
        napari_scale : tuple, optional
            Scale for napari layers (Z, Y, X)
        views : dict, optional
            ``{name: {'umap': (n,2), 'labels': (n,)}}`` for multi-view support.
            If None, only the default view is shown.
        """
        super().__init__(parent)

        self.viewer = viewer
        self.umap_features = umap_features
        self.cluster_labels = cluster_labels
        self.hotspot_labels = hotspot_labels
        self.labels_volume = labels_volume
        self.label_ids = np.array(label_ids)
        self.napari_scale = napari_scale or (1, 1, 1)

        # Multi-view support
        self.views = views or {}
        self.active_view = 'Combined'

        # Subpopulation storage
        self.subpopulations = {}  # name -> set of indices

        self.n_cells = len(label_ids)
        self.n_clusters = len(np.unique(cluster_labels))

        # Count hotspots (excluding -1 which means no hotspot)
        if hotspot_labels is not None:
            unique_hotspots = [h for h in np.unique(hotspot_labels) if h >= 0]
            self.n_hotspots = len(unique_hotspots)
            self.hotspot_ids = sorted(unique_hotspots)
        else:
            self.n_hotspots = 0
            self.hotspot_ids = []

        # Selection state
        self.selected_indices = set()
        self.selection_layer = None

        # Colors for clusters
        self.cluster_colors = self._generate_colors(self.n_clusters)

        self._init_ui()
        self._setup_callbacks()
        self._update_umap_plot()

    def _generate_colors(self, n):
        """Generate distinct colors for clusters."""
        cmap = matplotlib.colormaps['tab10']
        return [cmap(i % 10) for i in range(n)]

    def _style_umap_axes(self):
        """Apply minimal dark style to UMAP axes, removing all grid elements."""
        ax = self.ax
        ax.set_facecolor('#1e1e1e')

        # Remove all spines
        for spine in ax.spines.values():
            spine.set_visible(False)

        # Remove grid completely
        ax.grid(False)
        ax.set_axisbelow(False)

        # Style ticks - minimal
        ax.tick_params(
            colors='#666666',
            labelsize=8,
            length=0,
            width=0,
            grid_linewidth=0,
            grid_alpha=0
        )

        # Remove any existing grid lines
        ax.xaxis.grid(False)
        ax.yaxis.grid(False)

    def _init_ui(self):
        """Initialize the widget UI."""
        layout = QVBoxLayout()
        self.setLayout(layout)

        # View selector row
        if self.views:
            view_row = QHBoxLayout()
            view_row.addWidget(QLabel("View:"))
            self.view_combo = QComboBox()
            self.view_combo.addItem("Combined")
            for name in self.views:
                self.view_combo.addItem(name)
            self.view_combo.setFixedWidth(140)
            view_row.addWidget(self.view_combo)
            view_row.addStretch()
            layout.addLayout(view_row)
        else:
            self.view_combo = None

        # Top controls - Cluster row
        cluster_row = QHBoxLayout()

        cluster_row.addWidget(QLabel("Cluster:"))
        self.cluster_combo = QComboBox()
        self.cluster_combo.addItem("None", -2)  # No cluster selected
        self.cluster_combo.addItem("All", -1)   # Show all clusters
        for c in range(self.n_clusters):
            count = (self.cluster_labels == c).sum()
            self.cluster_combo.addItem(f"C{c} ({count})", c)
        self.cluster_combo.setFixedWidth(100)
        cluster_row.addWidget(self.cluster_combo)

        self.show_cluster_btn = QPushButton("Show")
        self.show_cluster_btn.setFixedWidth(50)
        cluster_row.addWidget(self.show_cluster_btn)

        self.add_cluster_btn = QPushButton("+Sel")
        self.add_cluster_btn.setFixedWidth(40)
        self.add_cluster_btn.setToolTip("Add cluster to selection")
        cluster_row.addWidget(self.add_cluster_btn)

        cluster_row.addStretch()

        # Hotspot selector
        cluster_row.addWidget(QLabel("Hotspot:"))
        self.hotspot_combo = QComboBox()
        self.hotspot_combo.addItem("None", -2)
        if self.n_hotspots > 0:
            self.hotspot_combo.addItem("All", -1)
            for h in self.hotspot_ids:
                count = (self.hotspot_labels == h).sum()
                self.hotspot_combo.addItem(f"H{h} ({count})", h)
        self.hotspot_combo.setFixedWidth(100)
        cluster_row.addWidget(self.hotspot_combo)

        self.show_hotspot_btn = QPushButton("Show")
        self.show_hotspot_btn.setFixedWidth(50)
        cluster_row.addWidget(self.show_hotspot_btn)

        self.add_hotspot_btn = QPushButton("+Sel")
        self.add_hotspot_btn.setFixedWidth(40)
        self.add_hotspot_btn.setToolTip("Add hotspot to selection")
        cluster_row.addWidget(self.add_hotspot_btn)

        layout.addLayout(cluster_row)

        # Second row - selection controls
        controls = QHBoxLayout()

        self.hide_btn = QPushButton("Hide Layer")
        self.hide_btn.setFixedWidth(70)
        controls.addWidget(self.hide_btn)

        self.clear_btn = QPushButton("Clear Sel")
        self.clear_btn.setFixedWidth(70)
        controls.addWidget(self.clear_btn)

        controls.addStretch()

        self.lasso_mode = QCheckBox("Lasso Select")
        self.lasso_mode.setChecked(False)
        controls.addWidget(self.lasso_mode)

        layout.addLayout(controls)

        # UMAP figure - use isolated context to avoid global style interference
        self.figure = Figure(figsize=(6, 5), dpi=100)
        self.figure.patch.set_facecolor('#1e1e1e')
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)
        self._style_umap_axes()

        layout.addWidget(self.canvas)

        # Selection info
        info_layout = QHBoxLayout()
        self.selection_label = QLabel("Selected: 0 cells")
        info_layout.addWidget(self.selection_label)

        self.show_selection_btn = QPushButton("Show Selection")
        self.show_selection_btn.setFixedWidth(100)
        info_layout.addWidget(self.show_selection_btn)

        layout.addLayout(info_layout)

        # Selected cells list
        self.cells_list = QListWidget()
        self.cells_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.cells_list.setMaximumHeight(100)
        layout.addWidget(self.cells_list)

        # --- Subpopulation controls ---
        subpop_group = QGroupBox("Subpopulations")
        subpop_layout = QVBoxLayout()
        subpop_group.setLayout(subpop_layout)

        save_row = QHBoxLayout()
        self.subpop_name_input = QComboBox()
        self.subpop_name_input.setEditable(True)
        self.subpop_name_input.setFixedWidth(150)
        self.subpop_name_input.setToolTip("Enter name or select existing")
        save_row.addWidget(self.subpop_name_input)

        self.save_subpop_btn = QPushButton("Save")
        self.save_subpop_btn.setFixedWidth(50)
        self.save_subpop_btn.setToolTip("Save current selection as subpopulation")
        save_row.addWidget(self.save_subpop_btn)

        self.load_subpop_btn = QPushButton("Load")
        self.load_subpop_btn.setFixedWidth(50)
        self.load_subpop_btn.setToolTip("Load subpopulation into selection")
        save_row.addWidget(self.load_subpop_btn)

        self.delete_subpop_btn = QPushButton("Del")
        self.delete_subpop_btn.setFixedWidth(35)
        save_row.addWidget(self.delete_subpop_btn)

        save_row.addStretch()
        subpop_layout.addLayout(save_row)

        self.subpop_info = QLabel("")
        subpop_layout.addWidget(self.subpop_info)

        layout.addWidget(subpop_group)

        # Lasso selector (created when needed)
        self.lasso = None

    def _setup_callbacks(self):
        """Connect UI signals to callbacks."""
        self.cluster_combo.currentIndexChanged.connect(self._on_cluster_changed)
        self.show_cluster_btn.clicked.connect(self._show_cluster_in_viewer)
        self.add_cluster_btn.clicked.connect(self._add_cluster_to_selection)
        self.hotspot_combo.currentIndexChanged.connect(self._on_hotspot_changed)
        self.show_hotspot_btn.clicked.connect(self._show_hotspot_in_viewer)
        self.add_hotspot_btn.clicked.connect(self._add_hotspot_to_selection)
        self.hide_btn.clicked.connect(self._hide_selection_layer)
        self.clear_btn.clicked.connect(self._clear_selection)
        self.show_selection_btn.clicked.connect(self._show_selection_in_viewer)
        self.lasso_mode.stateChanged.connect(self._toggle_lasso_mode)
        self.canvas.mpl_connect('button_press_event', self._on_click)

        # View selector
        if self.view_combo is not None:
            self.view_combo.currentIndexChanged.connect(self._on_view_changed)

        # Subpopulation controls
        self.save_subpop_btn.clicked.connect(self._save_subpopulation)
        self.load_subpop_btn.clicked.connect(self._load_subpopulation)
        self.delete_subpop_btn.clicked.connect(self._delete_subpopulation)

    def _update_umap_plot(self, highlight_indices=None):
        """Redraw the UMAP plot in matplotlib's defaults (see _PLAIN_STYLE)."""
        with matplotlib.rc_context(_PLAIN_STYLE):
            self._draw_umap_plot(highlight_indices)

    def _draw_umap_plot(self, highlight_indices=None):
        self.ax.clear()

        # Set dark background
        self.figure.patch.set_facecolor('#1e1e1e')
        self.ax.set_facecolor('#1e1e1e')

        # Remove ALL grid elements
        self.ax.grid(False)
        self.ax.set_axisbelow(False)

        # Hide all spines
        for spine in self.ax.spines.values():
            spine.set_visible(False)
            spine.set_linewidth(0)

        # Configure ticks - no grid lines
        self.ax.tick_params(
            axis='both',
            which='both',
            colors='#666666',
            labelsize=8,
            length=0,
            width=0,
            grid_linewidth=0,
            grid_alpha=0,
            grid_color='#1e1e1e'
        )

        # Explicitly disable grid on both axes
        self.ax.xaxis.grid(False)
        self.ax.yaxis.grid(False)

        # Set grid properties to invisible even if somehow enabled
        self.ax.xaxis.set_tick_params(gridOn=False)
        self.ax.yaxis.set_tick_params(gridOn=False)

        # Get active view data
        umap = self._get_active_umap()
        labels = self._get_active_labels()
        unique_labels = sorted(set(labels[labels >= 0]))
        n_colors = max(len(unique_labels), len(self.cluster_colors))
        if n_colors > len(self.cluster_colors):
            self.cluster_colors = self._generate_colors(n_colors)

        # Plot all cells by cluster
        for c in unique_labels:
            mask = labels == c
            color = self.cluster_colors[c % len(self.cluster_colors)]
            alpha = 0.3 if highlight_indices is not None else 0.6
            self.ax.scatter(
                umap[mask, 0], umap[mask, 1],
                c=[color], s=15, alpha=alpha, label=f'C{c}'
            )

        # Highlight selected cells
        if highlight_indices is not None and len(highlight_indices) > 0:
            idx = list(highlight_indices)
            self.ax.scatter(
                umap[idx, 0], umap[idx, 1],
                c='white', s=40, alpha=0.9, edgecolors='yellow',
                linewidths=1.5, zorder=10
            )

        # Highlight current cluster selection
        current_cluster = self.cluster_combo.currentData()
        if current_cluster is not None and current_cluster >= 0:
            mask = labels == current_cluster
            self.ax.scatter(
                umap[mask, 0], umap[mask, 1],
                c='none', s=50, edgecolors='white', linewidths=1.5, zorder=5
            )

        # Highlight current hotspot selection
        current_hotspot = self.hotspot_combo.currentData()
        if self.hotspot_labels is not None and current_hotspot is not None:
            if current_hotspot == -1:
                mask = self.hotspot_labels >= 0
            elif current_hotspot >= 0:
                mask = self.hotspot_labels == current_hotspot
            else:
                mask = None

            if mask is not None and mask.any():
                self.ax.scatter(
                    umap[mask, 0], umap[mask, 1],
                    c='none', s=60, edgecolors='cyan', linewidths=2, zorder=6
                )

        self.ax.set_xlabel('UMAP 1', color='#cccccc', fontsize=9)
        self.ax.set_ylabel('UMAP 2', color='#cccccc', fontsize=9)

        n_clust = len(unique_labels)
        title = f'{self.active_view}: {self.n_cells} cells, {n_clust} clusters'
        if self.n_hotspots > 0:
            title += f', {self.n_hotspots} hotspots'
        self.ax.set_title(title, color='#cccccc', fontsize=10)

        # Final grid disable after all plotting
        self.ax.grid(False)

        self.canvas.draw()

    def _on_cluster_changed(self, index):
        """Handle cluster selection change - select those cells."""
        labels = self._get_active_labels()
        cluster_id = self.cluster_combo.currentData()
        if cluster_id == -2:
            self.selected_indices.clear()
        elif cluster_id == -1:
            self.selected_indices = set(range(self.n_cells))
        else:
            indices = np.where(labels == cluster_id)[0]
            self.selected_indices = set(indices.tolist())

        self._update_selection_ui()
        self._update_umap_plot(self.selected_indices)

    def _show_cluster_in_viewer(self):
        """Show only the selected cluster in napari."""
        labels = self._get_active_labels()
        cluster_id = self.cluster_combo.currentData()

        if cluster_id == -2:
            self._hide_selection_layer()
        elif cluster_id == -1:
            self._show_labels_in_viewer(list(range(self.n_cells)))
        else:
            indices = np.where(labels == cluster_id)[0]
            self._show_labels_in_viewer(indices.tolist())

    def _hide_selection_layer(self):
        """Hide/remove the UMAP selection layer."""
        layer_name = 'UMAP Selection'
        if layer_name in [l.name for l in self.viewer.layers]:
            self.viewer.layers.remove(layer_name)
            self.selection_layer = None
            print("Selection layer hidden")

    def _add_cluster_to_selection(self):
        """Add current cluster cells to selection."""
        labels = self._get_active_labels()
        cluster_id = self.cluster_combo.currentData()
        if cluster_id is not None and cluster_id >= 0:
            indices = np.where(labels == cluster_id)[0]
            self.selected_indices.update(indices.tolist())
            self._update_selection_ui()
            self._update_umap_plot(self.selected_indices)

    def _on_hotspot_changed(self, index):
        """Handle hotspot selection change - select those cells."""
        if self.hotspot_labels is None:
            return

        hotspot_id = self.hotspot_combo.currentData()
        if hotspot_id == -2:
            # None - clear selection
            self.selected_indices.clear()
        elif hotspot_id == -1:
            # All hotspots - select all cells in any hotspot
            indices = np.where(self.hotspot_labels >= 0)[0]
            self.selected_indices = set(indices.tolist())
        else:
            # Specific hotspot - select those cells
            indices = np.where(self.hotspot_labels == hotspot_id)[0]
            self.selected_indices = set(indices.tolist())

        self._update_selection_ui()
        self._update_umap_plot(self.selected_indices)

    def _show_hotspot_in_viewer(self):
        """Show only the selected hotspot in napari."""
        if self.hotspot_labels is None:
            print("No hotspot data available")
            return

        hotspot_id = self.hotspot_combo.currentData()

        if hotspot_id == -2:
            self._hide_selection_layer()
        elif hotspot_id == -1:
            # Show all hotspot cells (exclude -1 = no hotspot)
            indices = np.where(self.hotspot_labels >= 0)[0]
            self._show_labels_in_viewer(indices.tolist())
        else:
            indices = np.where(self.hotspot_labels == hotspot_id)[0]
            self._show_labels_in_viewer(indices.tolist())

    def _add_hotspot_to_selection(self):
        """Add current hotspot cells to selection."""
        if self.hotspot_labels is None:
            return

        hotspot_id = self.hotspot_combo.currentData()
        if hotspot_id is not None and hotspot_id >= 0:
            indices = np.where(self.hotspot_labels == hotspot_id)[0]
            self.selected_indices.update(indices.tolist())
            self._update_selection_ui()
            self._update_umap_plot(self.selected_indices)

    def _clear_selection(self):
        """Clear all selections."""
        self.selected_indices.clear()
        self._update_selection_ui()
        self._update_umap_plot()

        # Remove selection layer if exists
        if self.selection_layer is not None and self.selection_layer in self.viewer.layers:
            self.viewer.layers.remove(self.selection_layer)
            self.selection_layer = None

    def _show_selection_in_viewer(self):
        """Show selected cells in napari."""
        if len(self.selected_indices) > 0:
            self._show_labels_in_viewer(list(self.selected_indices))

    def _show_labels_in_viewer(self, indices):
        """Update napari to show only specified cell indices."""
        # Get label IDs for selected indices
        selected_label_ids = [self.label_ids[i] for i in indices]

        # Get base labels layer from napari to ensure matching dimensions/scale
        base_layer = None
        for name in ['cell_labels', 'labels']:
            if name in [l.name for l in self.viewer.layers]:
                base_layer = self.viewer.layers[name]
                break

        if base_layer is not None:
            base_labels = base_layer.data
            base_scale = tuple(base_layer.scale)
        else:
            base_labels = self.labels_volume
            base_scale = tuple(self.napari_scale) if hasattr(self.napari_scale, '__iter__') else (1, 1, 1)

        # Fast LUT-based filtering (much faster than np.isin for large volumes)
        max_label = int(base_labels.max()) + 1
        lut = np.zeros(max_label, dtype=np.int32)
        for label_id in selected_label_ids:
            if label_id < max_label:
                lut[label_id] = label_id  # Keep original label ID

        # Single array indexing operation - very fast
        filtered = lut[base_labels]

        # Update or create selection layer
        layer_name = 'UMAP Selection'
        if layer_name in [l.name for l in self.viewer.layers]:
            # Update existing layer data (faster than remove+add)
            self.viewer.layers[layer_name].data = filtered
        else:
            layer = self.viewer.add_labels(
                filtered,
                name=layer_name,
                scale=base_scale,
                opacity=0.7
            )
            layer._update_thumbnail = lambda: None  # Fix napari bug
            self.selection_layer = layer

        print(f"Showing {len(indices)} cells")

    def _update_selection_ui(self):
        """Update selection label and list."""
        n_selected = len(self.selected_indices)
        self.selection_label.setText(f"Selected: {n_selected} cells")

        # Update list
        self.cells_list.clear()
        for idx in sorted(self.selected_indices)[:100]:  # Limit to 100 for performance
            label_id = self.label_ids[idx]
            cluster = self.cluster_labels[idx]
            hotspot = self.hotspot_labels[idx] if self.hotspot_labels is not None else -1
            if hotspot >= 0:
                item = QListWidgetItem(f"Cell {label_id} (C{cluster}, H{hotspot})")
            else:
                item = QListWidgetItem(f"Cell {label_id} (C{cluster})")
            item.setData(Qt.UserRole, idx)
            self.cells_list.addItem(item)

        if n_selected > 100:
            self.cells_list.addItem(f"... and {n_selected - 100} more")

    def _toggle_lasso_mode(self, state):
        """Toggle lasso selection mode."""
        if state == Qt.Checked:
            self._enable_lasso()
        else:
            self._disable_lasso()

    def _enable_lasso(self):
        """Enable lasso selector."""
        if self.lasso is None:
            self.lasso = LassoSelector(self.ax, self._on_lasso_select)

    def _disable_lasso(self):
        """Disable lasso selector."""
        if self.lasso is not None:
            self.lasso.disconnect_events()
            self.lasso = None

    def _on_lasso_select(self, vertices):
        """Handle lasso selection."""
        path = Path(vertices)
        umap = self._get_active_umap()
        points = umap[:, :2]
        inside = path.contains_points(points)

        new_indices = np.where(inside)[0]
        self.selected_indices.update(new_indices.tolist())

        self._update_selection_ui()
        self._update_umap_plot(self.selected_indices)

    def _on_click(self, event):
        """Handle click on UMAP plot."""
        if event.inaxes != self.ax:
            return

        if self.lasso_mode.isChecked():
            return  # Lasso mode handles its own events

        # Find closest cell
        umap = self._get_active_umap()
        x, y = event.xdata, event.ydata
        distances = np.sqrt(
            (umap[:, 0] - x)**2 +
            (umap[:, 1] - y)**2
        )
        closest_idx = np.argmin(distances)

        # Check if close enough (in data units)
        umap_range = (
            umap[:, 0].max() - umap[:, 0].min(),
            umap[:, 1].max() - umap[:, 1].min()
        )
        threshold = max(umap_range) * 0.02

        if distances[closest_idx] < threshold:
            if event.button == 1:  # Left click - toggle selection
                if closest_idx in self.selected_indices:
                    self.selected_indices.discard(closest_idx)
                else:
                    self.selected_indices.add(closest_idx)

                self._update_selection_ui()
                self._update_umap_plot(self.selected_indices)

            elif event.button == 3:  # Right click - show info
                label_id = self.label_ids[closest_idx]
                cluster = self.cluster_labels[closest_idx]
                print(f"Cell {label_id}, Cluster {cluster}, UMAP: ({x:.2f}, {y:.2f})")


    def _on_view_changed(self, index):
        """Switch UMAP view (Combined / AE / Explicit)."""
        name = self.view_combo.currentText()
        if name == 'Combined' or name not in self.views:
            # Restore default
            self.active_view = 'Combined'
            # Already stored as self.umap_features / self.cluster_labels
        else:
            self.active_view = name

        # Update cluster combo
        labels = self._get_active_labels()
        n_clust = len(np.unique(labels[labels >= 0]))
        self.cluster_combo.blockSignals(True)
        self.cluster_combo.clear()
        self.cluster_combo.addItem("None", -2)
        self.cluster_combo.addItem("All", -1)
        for c in sorted(np.unique(labels)):
            if c < 0:
                continue
            count = (labels == c).sum()
            self.cluster_combo.addItem(f"C{c} ({count})", int(c))
        self.cluster_combo.blockSignals(False)

        self.selected_indices.clear()
        self._update_selection_ui()
        self._update_umap_plot()

    def _get_active_umap(self):
        """Return UMAP features for the active view."""
        if self.active_view != 'Combined' and self.active_view in self.views:
            return self.views[self.active_view]['umap']
        return self.umap_features

    def _get_active_labels(self):
        """Return cluster labels for the active view."""
        if self.active_view != 'Combined' and self.active_view in self.views:
            return self.views[self.active_view]['labels']
        return self.cluster_labels

    def _save_subpopulation(self):
        """Save current selection as a named subpopulation."""
        name = self.subpop_name_input.currentText().strip()
        if not name:
            self.subpop_info.setText("Enter a name first")
            return
        if len(self.selected_indices) == 0:
            self.subpop_info.setText("No cells selected")
            return

        self.subpopulations[name] = set(self.selected_indices)

        # Update combo dropdown
        if self.subpop_name_input.findText(name) < 0:
            self.subpop_name_input.addItem(name)

        self.subpop_info.setText(
            f"Saved '{name}': {len(self.selected_indices)} cells")
        print(f"Subpopulation '{name}': {len(self.selected_indices)} cells saved")

    def _load_subpopulation(self):
        """Load a saved subpopulation into the selection."""
        name = self.subpop_name_input.currentText().strip()
        if name not in self.subpopulations:
            self.subpop_info.setText(f"'{name}' not found")
            return

        self.selected_indices = set(self.subpopulations[name])
        self._update_selection_ui()
        self._update_umap_plot(self.selected_indices)
        self.subpop_info.setText(
            f"Loaded '{name}': {len(self.selected_indices)} cells")

    def _delete_subpopulation(self):
        """Delete a saved subpopulation."""
        name = self.subpop_name_input.currentText().strip()
        if name in self.subpopulations:
            del self.subpopulations[name]
            idx = self.subpop_name_input.findText(name)
            if idx >= 0:
                self.subpop_name_input.removeItem(idx)
            self.subpop_info.setText(f"Deleted '{name}'")

    def get_subpopulation_mask(self, name=None):
        """Return boolean mask for a subpopulation (for use in analysis cells).

        Parameters
        ----------
        name : str or None
            Subpopulation name.  If None, returns mask for current selection.

        Returns
        -------
        ndarray of bool, shape (n_cells,)
        """
        if name is not None:
            indices = self.subpopulations.get(name, set())
        else:
            indices = self.selected_indices

        mask = np.zeros(self.n_cells, dtype=bool)
        for idx in indices:
            mask[idx] = True
        return mask


def create_umap_selector(viewer, pipeline, results_df, labels_volume=None,
                         ae_umap=None, explicit_umap=None):
    """
    Factory function to create UMAP selector widget.

    Parameters
    ----------
    viewer : napari.Viewer
        Active napari viewer
    pipeline : MorphologyPipeline
        Pipeline with UMAP features
    results_df : DataFrame
        Results with cluster labels and optional hotspot labels
    labels_volume : ndarray, optional
        Labels volume (uses pipeline.labels if not provided)
    ae_umap : ndarray, optional
        (n_cells, 2) UMAP from AE features only
    explicit_umap : ndarray, optional
        (n_cells, 2) UMAP from explicit features only

    Returns
    -------
    widget : UMAPSelectorWidget
    """
    if pipeline.umap_features is None:
        raise ValueError("No UMAP features. Run apply_umap() first.")

    if 'cluster' not in results_df.columns:
        raise ValueError("No cluster labels in results_df.")

    umap_features = pipeline.umap_features
    cluster_labels = results_df['cluster'].values
    hotspot_labels = results_df['hotspot'].values if 'hotspot' in results_df.columns else None
    labels_vol = labels_volume if labels_volume is not None else pipeline.labels
    label_ids = pipeline.get_label_ids()
    scale = pipeline.get_napari_scale()

    # Build views dict
    views = {}
    if ae_umap is not None and 'cluster_ae' in results_df.columns:
        views['AE'] = {
            'umap': ae_umap,
            'labels': results_df['cluster_ae'].values,
        }
    if explicit_umap is not None and 'cluster_explicit' in results_df.columns:
        views['Explicit'] = {
            'umap': explicit_umap,
            'labels': results_df['cluster_explicit'].values,
        }

    widget = UMAPSelectorWidget(
        viewer=viewer,
        umap_features=umap_features,
        cluster_labels=cluster_labels,
        labels_volume=labels_vol,
        label_ids=label_ids,
        hotspot_labels=hotspot_labels,
        napari_scale=scale,
        views=views,
    )

    return widget
