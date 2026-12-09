"""Napari dock widget for label repair operations.

Two repair modes:
1. Direct Repair - repair the whole image directly
2. Crop-Based Repair - select masks, create 224x224 crops, repair one-by-one

Auto-execute mode: Operations trigger automatically when required points are placed.
- Merge 2D: 2 points -> auto-execute (stays in mode for repeated use)
- Merge 3D: 2 points -> auto-execute
- Delete 2D: 1 point -> auto-execute (removes label in current slice only)
- Delete 3D: 1 point -> auto-execute (removes label from all slices)
- Re-label Cont.: 1 point -> selects existing label, then re-labels others with that ID (stays in mode)
- Re-label New: 1 point -> creates new label, re-labels region in current slice (stays in mode)
- Paint Cont.: 1 point -> selects clicked label and enters napari paint mode (brush size 3)
- Paint New: 1 point -> creates new label and enters napari paint mode (brush size 3)
- Reslice: 2+ points -> requires "Go" button (variable point count)
- SAM Object / SAM Split / SAM Refine: 1 / 2 / 1 points -> SAM2 request in the
  micro-sam2 worker, applied when it returns
- SAM Background: every point is a negative click that reruns the last SAM
  operation (or waits for the next one)
"""

import logging
import weakref
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import List, Optional, Tuple
import tifffile
from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QTextEdit, QGroupBox, QFrame, QSpinBox,
    QRadioButton, QButtonGroup, QListWidget, QListWidgetItem,
    QCheckBox, QMessageBox, QComboBox
)
from qtpy.QtCore import Qt
from qtpy.QtGui import QFont

from label_repair import (
    reslice_label, delete_label, delete_label_3d,
    relabel_slice, merge_labels_2d, merge_labels_3d
)
from sam_repair import MODELS, SETTINGS, SamRepair


logger = logging.getLogger(__name__)

# napari thread workers of SAM2 requests, referenced until they finish
_QT_JOBS = set()


def qt_runner(job, done, failed):
    """Run *job* in a napari thread worker.

    *done* (with the result) or *failed* (with the exception) is then called
    in the GUI thread.
    """
    from napari.qt.threading import create_worker

    worker = create_worker(job, _start_thread=False,
                           _connect={'returned': done, 'errored': failed})
    _QT_JOBS.add(worker)
    worker.finished.connect(lambda: _QT_JOBS.discard(worker))
    worker.start()


class RepairWidget(QWidget):
    """Dock widget for label repair operations with auto-execute."""

    _SAM_MODE_LAYERS = ('SAM Object', 'SAM Split', 'SAM Refine')

    def __init__(self, viewer, image_data, scale, labels_layer_name='Segmentation',
                 training_dir=None, source=None, source_range=None,
                 origin_zyx=(0, 0, 0), source_path=None,
                 sam_client=None, sam_runner=None):
        super().__init__()
        self.viewer = viewer
        self.image_data = image_data
        # Provenance written next to every committed crop: which dataset (and
        # preprocessing stage) the intensities come from, and that volume's
        # tissue range (the normalization inference applies to it); computed
        # from image_data on first commit when not given.  origin_zyx places
        # image_data in its volume (a crop window), so commits record their
        # position in the volume too.
        self.source = source
        self.source_range = source_range
        self.origin_zyx = tuple(int(v) for v in origin_zyx)
        self.source_path = source_path
        self.scale = scale
        self.labels_layer_name = labels_layer_name
        self._previous_labels = None
        self._previous_operation = None
        self._processing = False  # Prevent re-entry during auto-execute
        self._relabel_current_id = None  # Persistent label ID for re-label mode
        self._paint_label_id = None  # Track label being painted for commit

        # Training crop tracking
        self._last_repair_region = None  # (z_min, z_max, y_min, y_max, x_min, x_max)
        self._last_repair_labels = None  # Label IDs involved in repair
        self._commit_count = 0

        # Training output directory
        if training_dir is None:
            training_dir = Path(__file__).resolve().parents[1] / 'results' / 'repair_training_crops'
        self.training_dir = Path(training_dir)
        self.training_dir.mkdir(parents=True, exist_ok=True)

        # Count existing crops
        self._commit_count = len(list(self.training_dir.glob('*_img.tif')))

        # Tools used since the last commit, for the crop's provenance; Undo
        # puts back the list as it was before the undone operation
        self._repair_tools = []
        self._tools_before_undo = None
        self._sam_tools_op = None  # SAM operation whose tool was noted last
        self._labels_edits = 0  # counts _update_labels calls

        # SAM2: sam_client=None is the kernel's shared worker, which only the
        # first SAM click or Start starts; sam_runner=None runs requests in a
        # napari thread worker
        self._sam_client = sam_client
        self._sam_runner = sam_runner if sam_runner is not None else qt_runner
        self._sam_available, self._sam_reason = self._check_sam_client()
        self._sam_repair = None
        self._sam_image = None
        self._sam_seconds = None
        self._sam_starting = False
        self._sam_watched = weakref.WeakSet()  # labels layers whose paint closes
        self._points_internal = False  # the widget edits a points layer
        self._points_before = {}  # point count of a layer before an addition

        self._setup_ui()
        self._setup_point_layers()
        self._setup_auto_execute()
        self._sam_watch_layers()
        self._update_sam_status()

    def _setup_ui(self):
        """Create the widget UI."""
        layout = QVBoxLayout()
        layout.setSpacing(8)

        # Title
        title = QLabel("Label Repair")
        title.setFont(QFont("Arial", 12, QFont.Bold))
        layout.addWidget(title)

        # Instructions - updated for auto-execute
        info = QLabel(
            "Select mode, then add points.\n"
            "Operations auto-execute when points complete.\n"
            "Reslice: click 'Go' when line is ready."
        )
        info.setStyleSheet("color: #666; font-size: 10px;")
        layout.addWidget(info)

        # Separator
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        layout.addWidget(line)

        # Mode selection buttons (replaces old operation buttons)
        modes_group = QGroupBox("Select Mode")
        modes_layout = QVBoxLayout()

        # Reslice mode + Go button (only operation that needs a button)
        reslice_row = QHBoxLayout()
        self.btn_mode_reslice = QPushButton("Reslice")
        self.btn_mode_reslice.setStyleSheet("background-color: #e74c3c; color: white;")
        self.btn_mode_reslice.setToolTip("Cut label along line across Z (2+ points)")
        self.btn_mode_reslice.clicked.connect(lambda: self._select_layer('Reslice Line'))
        reslice_row.addWidget(self.btn_mode_reslice)
        self.btn_reslice_go = QPushButton("Go")
        self.btn_reslice_go.setStyleSheet("background-color: #c0392b; color: white; font-weight: bold;")
        self.btn_reslice_go.setToolTip("Execute reslice with current points")
        self.btn_reslice_go.clicked.connect(self._on_reslice)
        self.btn_reslice_go.setFixedWidth(40)
        reslice_row.addWidget(self.btn_reslice_go)
        reslice_row.addWidget(QLabel("2+ pts"))
        modes_layout.addLayout(reslice_row)

        # Merge 2D mode (auto-executes on 2 points, stays in mode)
        merge2d_row = QHBoxLayout()
        self.btn_mode_merge2d = QPushButton("Merge 2D")
        self.btn_mode_merge2d.setStyleSheet("background-color: #27ae60; color: white;")
        self.btn_mode_merge2d.setToolTip("Merge B into A in one slice (stays in mode after merge)")
        self.btn_mode_merge2d.clicked.connect(lambda: self._select_layer('Merge 2D'))
        merge2d_row.addWidget(self.btn_mode_merge2d)
        merge2d_row.addWidget(QLabel("A,B (auto)"))
        modes_layout.addLayout(merge2d_row)

        # Merge 3D mode (auto-executes on 2 points)
        merge3d_row = QHBoxLayout()
        self.btn_mode_merge3d = QPushButton("Merge 3D")
        self.btn_mode_merge3d.setStyleSheet("background-color: #2ecc71; color: white;")
        self.btn_mode_merge3d.setToolTip("Merge B into A entirely (2 pts, auto)")
        self.btn_mode_merge3d.clicked.connect(lambda: self._select_layer('Merge 3D'))
        merge3d_row.addWidget(self.btn_mode_merge3d)
        merge3d_row.addWidget(QLabel("A,B (auto)"))
        modes_layout.addLayout(merge3d_row)

        # Delete 2D mode (auto-executes on 1 point, current slice only)
        delete_row = QHBoxLayout()
        self.btn_mode_delete = QPushButton("Delete 2D")
        self.btn_mode_delete.setStyleSheet("background-color: #95a5a6; color: white;")
        self.btn_mode_delete.setToolTip("Delete label in current slice (1 click, auto)")
        self.btn_mode_delete.clicked.connect(lambda: self._select_layer('Delete Point'))
        delete_row.addWidget(self.btn_mode_delete)

        # Delete 3D mode (auto-executes on 1 point, all slices)
        self.btn_mode_delete_3d = QPushButton("Delete 3D")
        self.btn_mode_delete_3d.setStyleSheet("background-color: #7f8c8d; color: white;")
        self.btn_mode_delete_3d.setToolTip("Delete label entirely (1 click, auto)")
        self.btn_mode_delete_3d.clicked.connect(lambda: self._select_layer('Delete 3D Point'))
        delete_row.addWidget(self.btn_mode_delete_3d)

        delete_row.addWidget(QLabel("1 click (auto)"))
        modes_layout.addLayout(delete_row)

        # Re-label Cont. mode (select existing label, then re-label others with that ID)
        relabel_cont_row = QHBoxLayout()
        self.btn_mode_relabel_cont = QPushButton("Re-label Cont.")
        self.btn_mode_relabel_cont.setStyleSheet("background-color: #8e44ad; color: white;")
        self.btn_mode_relabel_cont.setToolTip("Click label to select its ID, then re-label others with it")
        self.btn_mode_relabel_cont.clicked.connect(self._enter_relabel_cont)
        relabel_cont_row.addWidget(self.btn_mode_relabel_cont)
        self.btn_relabel_cont_reset = QPushButton("Reset Sel.")
        self.btn_relabel_cont_reset.setStyleSheet("background-color: #b39ddb; color: white;")
        self.btn_relabel_cont_reset.setToolTip("Clear the active source label; next click selects a new one")
        self.btn_relabel_cont_reset.clicked.connect(self._enter_relabel_cont)
        relabel_cont_row.addWidget(self.btn_relabel_cont_reset)
        relabel_cont_row.addWidget(QLabel("select -> re-label"))
        modes_layout.addLayout(relabel_cont_row)

        # Re-label New mode (create new label, re-label region in current slice)
        relabel_new_row = QHBoxLayout()
        self.btn_mode_relabel_new = QPushButton("Re-label New")
        self.btn_mode_relabel_new.setStyleSheet("background-color: #9b59b6; color: white;")
        self.btn_mode_relabel_new.setToolTip("Create new label and re-label region in current slice")
        self.btn_mode_relabel_new.clicked.connect(lambda: self._select_layer('Re-label New Point'))
        relabel_new_row.addWidget(self.btn_mode_relabel_new)
        relabel_new_row.addWidget(QLabel("new -> re-label"))
        modes_layout.addLayout(relabel_new_row)

        # Paint Continuing mode (click to select existing label and enter paint mode)
        paint_cont_row = QHBoxLayout()
        self.btn_mode_paint_cont = QPushButton("Paint Cont.")
        self.btn_mode_paint_cont.setStyleSheet("background-color: #e74c3c; color: white;")
        self.btn_mode_paint_cont.setToolTip("Click label to select it and enter paint mode (brush size 3)")
        self.btn_mode_paint_cont.clicked.connect(lambda: self._select_layer('Paint Cont. Point'))
        paint_cont_row.addWidget(self.btn_mode_paint_cont)
        paint_cont_row.addWidget(QLabel("1 click -> brush"))
        modes_layout.addLayout(paint_cont_row)

        # Paint New mode (create new label and enter paint mode)
        paint_new_row = QHBoxLayout()
        self.btn_mode_paint_new = QPushButton("Paint New")
        self.btn_mode_paint_new.setStyleSheet("background-color: #c0392b; color: white;")
        self.btn_mode_paint_new.setToolTip("Click to create new label and enter paint mode (brush size 3)")
        self.btn_mode_paint_new.clicked.connect(lambda: self._select_layer('Paint New Point'))
        paint_new_row.addWidget(self.btn_mode_paint_new)
        paint_new_row.addWidget(QLabel("1 click -> new label"))
        modes_layout.addLayout(paint_new_row)

        modes_group.setLayout(modes_layout)
        layout.addWidget(modes_group)

        self._setup_sam_group(layout)

        # Utility buttons
        util_layout = QHBoxLayout()
        self.btn_undo = QPushButton("Undo")
        self.btn_undo.clicked.connect(self._on_undo)
        self.btn_clear = QPushButton("Clear Points")
        self.btn_clear.clicked.connect(self._on_clear_all)
        util_layout.addWidget(self.btn_undo)
        util_layout.addWidget(self.btn_clear)
        layout.addLayout(util_layout)

        # Training commit section
        training_group = QGroupBox("Training Data")
        training_layout = QVBoxLayout()

        # Crop size control
        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("Crop size:"))
        self.crop_size_spin = QSpinBox()
        self.crop_size_spin.setRange(128, 512)
        self.crop_size_spin.setValue(224)
        self.crop_size_spin.setSingleStep(32)
        self.crop_size_spin.setToolTip("XY size of training crop (224 min for cpsam)")
        size_row.addWidget(self.crop_size_spin)
        size_row.addWidget(QLabel("px"))
        training_layout.addLayout(size_row)

        # Preview and Commit buttons
        commit_row = QHBoxLayout()
        self.btn_preview = QPushButton("Preview")
        self.btn_preview.setStyleSheet("background-color: #3498db; color: white;")
        self.btn_preview.setToolTip("Show crop boundaries in napari")
        self.btn_preview.clicked.connect(self._on_preview_crop)
        commit_row.addWidget(self.btn_preview)

        self.btn_commit = QPushButton("Commit")
        self.btn_commit.setStyleSheet("background-color: #9b59b6; color: white; font-weight: bold;")
        self.btn_commit.setToolTip("Save current repair region as training crop")
        self.btn_commit.clicked.connect(self._on_commit)
        commit_row.addWidget(self.btn_commit)
        training_layout.addLayout(commit_row)

        # Commit counter
        self.commit_label = QLabel(f"Crops saved: {self._commit_count}")
        self.commit_label.setStyleSheet("color: #9b59b6; font-weight: bold;")
        training_layout.addWidget(self.commit_label)

        training_group.setLayout(training_layout)
        layout.addWidget(training_group)


        # Output log
        self.output = QTextEdit()
        self.output.setReadOnly(True)
        self.output.setMaximumHeight(100)
        self.output.setStyleSheet("font-size: 10px; font-family: monospace;")
        layout.addWidget(self.output)

        self.setLayout(layout)

    def _setup_sam_group(self, layout):
        """SAM2 group: three modes, background clicks, model, switch, status."""
        self.sam_group = QGroupBox("SAM2 (micro-sam)")
        sam_layout = QVBoxLayout()

        # SAM Object mode (auto-executes on 1 point)
        sam_object_row = QHBoxLayout()
        self.btn_mode_sam_object = QPushButton("SAM Object")
        self.btn_mode_sam_object.setStyleSheet("background-color: #16a085; color: white;")
        self.btn_mode_sam_object.setToolTip(
            "Click background: new object; click a label: SAM2 redoes it (1 click, auto)")
        self.btn_mode_sam_object.clicked.connect(lambda: self._select_layer('SAM Object'))
        sam_object_row.addWidget(self.btn_mode_sam_object)
        sam_object_row.addWidget(QLabel("1 click (auto)"))
        sam_layout.addLayout(sam_object_row)

        # SAM Split mode (auto-executes on 2 points, both in one label)
        sam_split_row = QHBoxLayout()
        self.btn_mode_sam_split = QPushButton("SAM Split")
        self.btn_mode_sam_split.setStyleSheet("background-color: #d35400; color: white;")
        self.btn_mode_sam_split.setToolTip(
            "Split one label: A keeps its id, B gets a new one (2 clicks, auto)")
        self.btn_mode_sam_split.clicked.connect(lambda: self._select_layer('SAM Split'))
        sam_split_row.addWidget(self.btn_mode_sam_split)
        sam_split_row.addWidget(QLabel("A,B (auto)"))
        sam_layout.addLayout(sam_split_row)

        # SAM Refine mode (auto-executes on 1 point on a label)
        sam_refine_row = QHBoxLayout()
        self.btn_mode_sam_refine = QPushButton("SAM Refine")
        self.btn_mode_sam_refine.setStyleSheet("background-color: #2980b9; color: white;")
        self.btn_mode_sam_refine.setToolTip(
            "SAM2 redoes the clicked label from its widest slice (1 click, auto)")
        self.btn_mode_sam_refine.clicked.connect(lambda: self._select_layer('SAM Refine'))
        sam_refine_row.addWidget(self.btn_mode_sam_refine)
        sam_refine_row.addWidget(QLabel("1 click (auto)"))
        sam_layout.addLayout(sam_refine_row)

        # SAM Background (negative clicks, rerun the last SAM operation)
        sam_background_row = QHBoxLayout()
        self.btn_mode_sam_background = QPushButton("SAM Background")
        self.btn_mode_sam_background.setStyleSheet("background-color: #34495e; color: white;")
        self.btn_mode_sam_background.setToolTip(
            "Negative click: reruns the last SAM operation without this spot")
        self.btn_mode_sam_background.clicked.connect(
            lambda: self._select_layer('SAM Background'))
        sam_background_row.addWidget(self.btn_mode_sam_background)
        sam_background_row.addWidget(QLabel("each click reruns"))
        sam_layout.addLayout(sam_background_row)

        # Model and neighbour switch, shared by every widget of the kernel
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Model:"))
        self.sam_model_combo = QComboBox()
        self.sam_model_combo.addItems(list(MODELS))
        self.sam_model_combo.setCurrentText(str(SETTINGS['model']))
        self.sam_model_combo.setToolTip("SAM2 model, shared by the repair widgets of this kernel")
        self.sam_model_combo.currentTextChanged.connect(self._on_sam_model_changed)
        model_row.addWidget(self.sam_model_combo)
        sam_layout.addLayout(model_row)

        self.sam_neighbours_cb = QCheckBox("SAM takes voxels from neighbours")
        self.sam_neighbours_cb.setChecked(bool(SETTINGS['take_neighbours']))
        self.sam_neighbours_cb.setToolTip(
            "SAM Object and Refine also take voxels of other labels (they shrink; logged)")
        self.sam_neighbours_cb.toggled.connect(self._on_sam_neighbours_toggled)
        sam_layout.addWidget(self.sam_neighbours_cb)

        # Status line and Start button
        status_row = QHBoxLayout()
        self.sam_status = QLabel("SAM2: off")
        self.sam_status.setStyleSheet("color: #666; font-size: 10px;")
        status_row.addWidget(self.sam_status)
        self.btn_sam_start = QPushButton("Start")
        self.btn_sam_start.setToolTip("Start the SAM2 worker and load the model")
        self.btn_sam_start.clicked.connect(self._on_sam_start)
        self.btn_sam_start.setFixedWidth(50)
        status_row.addWidget(self.btn_sam_start)
        sam_layout.addLayout(status_row)

        self.sam_group.setLayout(sam_layout)
        if not self._sam_available:
            self.sam_group.setEnabled(False)
            self.sam_group.setToolTip(self._sam_reason or "SAM2 not available")
        layout.addWidget(self.sam_group)

    def _setup_point_layers(self):
        """Create the point layers for repair operations."""
        # Separate layers for each mode (Merge 2D and Merge 3D now have own layers)
        layer_configs = [
            ('Reslice Line', 'red'),
            ('Merge 2D', 'green'),
            ('Merge 3D', 'lime'),
            ('Delete Point', 'gray'),
            ('Delete 3D Point', 'darkgray'),
            ('Re-label Cont. Point', 'purple'),
            ('Re-label New Point', 'magenta'),
            ('Paint Cont. Point', 'orange'),
            ('Paint New Point', 'red'),
        ]
        # SAM2 layers only with the micro-sam2 env
        sam_configs = [
            ('SAM Object', 'cyan'),
            ('SAM Split', 'yellow'),
            ('SAM Refine', 'blue'),
            ('SAM Background', 'white'),
        ]
        if self._sam_available:
            layer_configs += sam_configs
        else:
            for name, color in sam_configs:
                if name in self.viewer.layers:
                    self.viewer.layers.remove(name)

        for name, color in layer_configs:
            # Remove existing layer if present
            if name in self.viewer.layers:
                self.viewer.layers.remove(name)

            # Add new layer with crosshair symbol, size 2
            self.viewer.add_points(
                np.zeros((0, 3)),
                name=name,
                face_color=color,
                border_color=color,
                size=2,
                scale=self.scale,
                symbol='cross'
            )

        # Remove old layers from previous versions
        for old_name in ['Merge Points', 'Paint Point', 'Re-label Point']:
            if old_name in self.viewer.layers:
                self.viewer.layers.remove(old_name)

        self._log("Select a mode and add points. Auto-executes when ready.")

        # Add orientation grid spanning full Z range
        self._add_grid_layer()

    def _add_grid_layer(self, spacing_um=250.0):
        """Add a coarse 2D grid overlay visible on every Z slice.

        The grid is built at 5x downsampled resolution to keep lines
        thick and visible, then displayed with a 5x scale factor.
        """
        if 'Grid' in self.viewer.layers:
            self.viewer.layers.remove('Grid')

        ny = self.image_data.shape[1]
        nx = self.image_data.shape[2]
        vz, vy, vx = self.scale

        # Build grid at 5x coarser resolution
        bin_factor = 5
        ny_small = ny // bin_factor
        nx_small = nx // bin_factor
        vy_coarse = vy * bin_factor
        vx_coarse = vx * bin_factor

        step_y = max(1, int(round(spacing_um / vy_coarse)))
        step_x = max(1, int(round(spacing_um / vx_coarse)))

        grid_2d = np.zeros((ny_small, nx_small), dtype=np.uint8)
        grid_2d[::step_y, :] = 255
        grid_2d[:, ::step_x] = 255

        grid_3d = np.broadcast_to(grid_2d[np.newaxis, :, :],
                                  (self.image_data.shape[0], ny_small, nx_small))

        self.viewer.add_image(
            grid_3d,
            name='Grid',
            colormap='yellow',
            blending='additive',
            opacity=0.15,
            scale=(vz, vy_coarse, vx_coarse),
        )

    def _setup_auto_execute(self):
        """Connect event listeners for auto-execute on point layers."""
        # Map layer names to their handler functions and required point counts
        self._auto_execute_config = {
            'Merge 2D': (self._on_merge_2d, 2),
            'Merge 3D': (self._on_merge_3d, 2),
            'Delete Point': (self._on_delete, 1),
            'Delete 3D Point': (self._on_delete_3d, 1),
            'Re-label Cont. Point': (self._on_relabel_cont, 1),
            'Re-label New Point': (self._on_relabel_new, 1),
            'Paint Cont. Point': (self._on_paint_cont, 1),
            'Paint New Point': (self._on_paint_new, 1),
            'SAM Object': (self._on_sam_object, 1),
            'SAM Split': (self._on_sam_split, 2),
            'SAM Refine': (self._on_sam_refine, 1),
            # Reslice not included - requires manual "Go" button
            # SAM Background not included - fires on every added point
        }

        # Connect data change events for auto-execute layers
        for layer_name in list(self._auto_execute_config.keys()) + ['SAM Background']:
            if layer_name in self.viewer.layers:
                layer = self.viewer.layers[layer_name]
                # Use a closure to capture layer_name
                layer.events.data.connect(
                    self._create_data_handler(layer_name)
                )

    def _create_data_handler(self, layer_name):
        """Create a data change handler for a specific layer."""
        def handler(event):
            self._on_points_changed(layer_name, getattr(event, 'action', None))
        return handler

    def _on_points_changed(self, layer_name, action=None):
        """Handle point data changes - auto-execute if conditions met.

        While SAM2 works, a point added to an auto-execute layer is removed
        again. 'SAM Background' fires on every added point.
        """
        if self._points_internal:
            return  # the widget's own edit of a points layer

        background = layer_name == 'SAM Background'
        if layer_name not in self._auto_execute_config and not background:
            return

        if background and action == 'removed':
            # the controller keeps its clicks: the layer shows them again
            self._log("SAM Background: negative clicks cannot be removed; use Undo")
            self._sync_sam_background()
            return

        if action == 'adding':
            self._points_before[layer_name] = len(self._get_points(layer_name))
        # Prevent re-entry. _processing without busy: a request of a replaced
        # controller (new image_data) still runs until its callback
        if self._sam.busy or self._processing:
            if action == 'added':
                points = self._get_points(layer_name)
                self._set_points(layer_name, points[:self._added_start(layer_name)])
                self._log("SAM2 busy, click ignored")
            return

        if background:
            if action == 'added':
                clicks = np.array(self._get_points(layer_name))
                clicks = clicks[self._added_start(layer_name):]
                self._processing = True
                try:
                    self._on_sam_background(clicks)
                finally:
                    self._processing = self._sam.busy
            return

        handler, required_points = self._auto_execute_config[layer_name]
        points = self._get_points(layer_name)

        if len(points) == required_points:
            sam_mode = layer_name in self._SAM_MODE_LAYERS
            if not sam_mode:
                # any other mode closes the SAM operation; its undo goes only
                # when the handler makes an undo block of its own (below)
                self._sam.close()
                self._sync_sam_background()
            edits = self._labels_edits
            block = self._previous_labels
            tools = list(self._repair_tools)
            self._processing = True
            try:
                handler()
            finally:
                # a SAM request keeps it set until its done/failed callback
                self._processing = self._sam.busy
            if (not sam_mode and self._previous_labels is not None
                    and self._previous_labels is not block):
                # a new undo block: Undo puts back the tools of before, and
                # it replaces the SAM operation's undo
                self._tools_before_undo = tools
                self._sam.forget()
                self._sync_sam_background()
            if not sam_mode and self._labels_edits != edits:
                self._note_repair_tool(self._previous_operation)

    def _select_layer(self, layer_name):
        """Select a point layer and set it to add mode."""
        if layer_name in self.viewer.layers:
            self.viewer.layers.selection.active = self.viewer.layers[layer_name]
            self.viewer.layers[layer_name].mode = 'add'
            self._log(f"Selected: {layer_name} (add mode)")

    def _get_points(self, layer_name):
        """Get points from a layer."""
        if layer_name in self.viewer.layers:
            return self.viewer.layers[layer_name].data
        return np.zeros((0, 3))

    def _clear_layer(self, layer_name):
        """Clear points from a layer."""
        if layer_name in self.viewer.layers:
            self._set_points(layer_name, np.zeros((0, 3)))

    def _get_labels(self):
        """Get current labels array.

        Returns the Repaired Segmentation layer data by reference (zero-copy)
        for in-place editing. Falls back to a copy of the original
        Segmentation layer to avoid mutating it directly.
        """
        if 'Repaired Segmentation' in self.viewer.layers:
            return self.viewer.layers['Repaired Segmentation'].data, 'Repaired Segmentation'
        name = self._source_layer_name()
        if name is not None:
            # First operation: copy so we don't mutate the original layer
            return np.array(self.viewer.layers[name].data), name
        return None, None

    def _source_layer_name(self):
        """Name of the layer the first repair copies, or None."""
        for name in [self.labels_layer_name, 'Segmentation']:
            if name in self.viewer.layers:
                return name
        return None

    def _update_labels(self, new_labels):
        """Update or create Repaired Segmentation layer.

        Reuses existing layer when possible to avoid the overhead of
        removing and re-adding (which rebuilds textures/colormaps).
        """
        if 'Repaired Segmentation' in self.viewer.layers:
            layer = self.viewer.layers['Repaired Segmentation']
            if layer.data is not new_labels:
                layer.data = new_labels
            else:
                layer.refresh()
        else:
            self.viewer.add_labels(
                new_labels,
                name='Repaired Segmentation',
                scale=self.scale,
                opacity=0.7,
                metadata={'repaired_from': self._source_layer_name()},
            )
            # a brush stroke on the new layer closes an open SAM operation
            watch = getattr(self, '_sam_watch_layers', None)
            if watch is not None:
                watch()
        self._labels_edits = getattr(self, '_labels_edits', 0) + 1

    def _log(self, message):
        """Add message to output log."""
        self.output.append(message)
        # Scroll to bottom
        scrollbar = self.output.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _on_reslice(self):
        """Handle reslice button click."""
        if self._sam.busy:
            self._log("SAM2 busy")
            return

        points = self._get_points('Reslice Line')
        if len(points) < 2:
            self._log(f"ERROR: Reslice needs at least 2 points (got {len(points)})")
            return

        labels, source = self._get_labels()
        if labels is None:
            self._log("ERROR: No segmentation found")
            return

        # any other edit closes the SAM operation and drops its undo
        self._sam.forget()
        self._sync_sam_background()

        self._previous_labels = labels.copy()
        self._previous_operation = 'reslice'
        self._tools_before_undo = list(self._repair_tools)

        # Use round() instead of int() to avoid truncation errors
        line_points = [(round(p[0]), round(p[1]), round(p[2])) for p in points]

        # Get label at first point for tracking
        z, y, x = line_points[0]
        original_label = int(labels[z, y, x]) if labels[z, y, x] > 0 else None

        result, success, msg = reslice_label(labels, self.image_data, line_points, inplace=True)

        if success:
            self._update_labels(result)
            self._clear_layer('Reslice Line')
            self._note_repair_tool(self._previous_operation)
            # Track affected region - find all new labels in the area
            if original_label:
                affected_labels = [original_label]
                # Find new labels created by reslice
                new_max = result.max()
                if new_max > labels.max():
                    affected_labels.append(int(new_max))
                self._track_repair_region(result, affected_labels)
        self._log(msg)

    def _on_merge_2d(self):
        """Handle merge 2D operation (auto-executes on 2 points, stays in mode)."""
        points = self._get_points('Merge 2D')
        if len(points) != 2:
            self._log(f"ERROR: Merge 2D needs 2 points A,B (got {len(points)})")
            return

        labels, source = self._get_labels()
        if labels is None:
            self._log("ERROR: No segmentation found")
            return

        self._previous_labels = labels.copy()
        self._previous_operation = 'merge_2d'

        # Use round() instead of int() to avoid truncation errors
        point_a = (round(points[0][0]), round(points[0][1]), round(points[0][2]))
        point_b = (round(points[1][0]), round(points[1][1]), round(points[1][2]))

        # Get labels for tracking
        label_a = int(labels[point_a]) if labels[point_a] > 0 else None
        label_b = int(labels[point_b]) if labels[point_b] > 0 else None

        result, success, msg = merge_labels_2d(labels, point_a, point_b, inplace=True)

        if success:
            self._update_labels(result)
            self._clear_layer('Merge 2D')
            # Track affected region (both labels)
            affected_labels = [l for l in [label_a, label_b] if l is not None]
            if affected_labels:
                self._track_repair_region(result, affected_labels)
            # Re-select the layer to stay in mode
            self._select_layer('Merge 2D')
        self._log(msg)

    def _on_merge_3d(self):
        """Handle merge 3D operation (auto-executes on 2 points)."""
        points = self._get_points('Merge 3D')
        if len(points) != 2:
            self._log(f"ERROR: Merge 3D needs 2 points A,B (got {len(points)})")
            return

        labels, source = self._get_labels()
        if labels is None:
            self._log("ERROR: No segmentation found")
            return

        self._previous_labels = labels.copy()
        self._previous_operation = 'merge_3d'

        # Use round() instead of int() to avoid truncation errors
        point_a = (round(points[0][0]), round(points[0][1]), round(points[0][2]))
        point_b = (round(points[1][0]), round(points[1][1]), round(points[1][2]))

        # Get labels for tracking
        label_a = int(labels[point_a]) if labels[point_a] > 0 else None
        label_b = int(labels[point_b]) if labels[point_b] > 0 else None

        result, success, msg = merge_labels_3d(labels, point_a, point_b, inplace=True)

        if success:
            self._update_labels(result)
            self._clear_layer('Merge 3D')
            # Track affected region (both labels)
            affected_labels = [l for l in [label_a, label_b] if l is not None]
            if affected_labels:
                self._track_repair_region(result, affected_labels)
        self._log(msg)

    def _on_delete(self):
        """Handle delete operation (auto-executes on 1 point)."""
        points = self._get_points('Delete Point')
        if len(points) != 1:
            self._log(f"ERROR: Delete needs 1 point (got {len(points)})")
            return

        labels, source = self._get_labels()
        if labels is None:
            self._log("ERROR: No segmentation found")
            return

        self._previous_labels = labels.copy()
        self._previous_operation = 'delete'

        # Use round() instead of int() to avoid truncation errors
        point = (round(points[0][0]), round(points[0][1]), round(points[0][2]))
        result, success, msg = delete_label(labels, point, inplace=True)

        if success:
            self._update_labels(result)
            self._clear_layer('Delete Point')
        self._log(msg)

    def _on_delete_3d(self):
        """Handle delete 3D operation (auto-executes on 1 point)."""
        points = self._get_points('Delete 3D Point')
        if len(points) != 1:
            self._log(f"ERROR: Delete 3D needs 1 point (got {len(points)})")
            return

        labels, source = self._get_labels()
        if labels is None:
            self._log("ERROR: No segmentation found")
            return

        self._previous_labels = labels.copy()
        self._previous_operation = 'delete_3d'

        point = (round(points[0][0]), round(points[0][1]), round(points[0][2]))
        result, success, msg = delete_label_3d(labels, point, inplace=True)

        if success:
            self._update_labels(result)
            self._clear_layer('Delete 3D Point')
        self._log(msg)

    def _enter_relabel_cont(self):
        """
        Enter or reset Re-label Cont. mode.

        Clears the active source label so the next click selects a new one.
        Wired to both the mode button (fresh start on entry) and the
        'Reset Sel.' button (reset without leaving the mode).
        """
        self._relabel_current_id = None
        self._clear_layer('Re-label Cont. Point')
        self._select_layer('Re-label Cont. Point')
        self._log("Re-label Cont.: click a label to select its ID as the source")

    def _on_relabel_cont(self):
        """Handle re-label continuing operation.

        First click: selects existing label ID
        Subsequent clicks: re-labels regions with that ID
        """
        points = self._get_points('Re-label Cont. Point')
        if len(points) != 1:
            self._log(f"ERROR: Re-label Cont. needs 1 point (got {len(points)})")
            return

        labels, source = self._get_labels()
        if labels is None:
            self._log("ERROR: No segmentation found")
            return

        point = (round(points[0][0]), round(points[0][1]), round(points[0][2]))
        z, y, x = point
        clicked_label = int(labels[z, y, x])

        # If no label ID set yet, this click selects the source label
        if self._relabel_current_id is None:
            if clicked_label == 0:
                self._log("ERROR: Click on a label to select it first")
                self._clear_layer('Re-label Cont. Point')
                return
            self._relabel_current_id = clicked_label
            self._clear_layer('Re-label Cont. Point')
            self._select_layer('Re-label Cont. Point')
            self._log(f"Re-label Cont.: label {clicked_label} selected, click regions to re-label")
            return

        # We have a label ID - re-label the clicked region
        self._previous_labels = labels.copy()
        self._previous_operation = 'relabel_cont'

        result, success, msg, _ = relabel_slice(
            labels, point, new_label=self._relabel_current_id, inplace=True
        )

        if success:
            self._update_labels(result)
            self._clear_layer('Re-label Cont. Point')
            self._select_layer('Re-label Cont. Point')
            self._log(f"{msg} [Label {self._relabel_current_id} active]")
        else:
            self._clear_layer('Re-label Cont. Point')
            self._select_layer('Re-label Cont. Point')
            self._log(msg)

    def _on_relabel_new(self):
        """Handle re-label new operation.

        First click: creates new label ID and re-labels region
        Subsequent clicks: re-labels regions with that same new ID
        """
        points = self._get_points('Re-label New Point')
        if len(points) != 1:
            self._log(f"ERROR: Re-label New needs 1 point (got {len(points)})")
            return

        labels, source = self._get_labels()
        if labels is None:
            self._log("ERROR: No segmentation found")
            return

        self._previous_labels = labels.copy()
        self._previous_operation = 'relabel_new'

        point = (round(points[0][0]), round(points[0][1]), round(points[0][2]))

        # Use persistent label ID if set, otherwise create new
        result, success, msg, new_label_id = relabel_slice(
            labels, point, new_label=self._relabel_current_id, inplace=True
        )

        if success:
            self._update_labels(result)
            self._clear_layer('Re-label New Point')
            # Store the label ID for subsequent clicks
            self._relabel_current_id = new_label_id
            self._select_layer('Re-label New Point')
            self._log(f"{msg} [Label {new_label_id} active]")
        else:
            self._clear_layer('Re-label New Point')
            self._select_layer('Re-label New Point')
            self._log(msg)

    def _on_paint_cont(self):
        """Handle paint continuing operation - select existing label and enter paint mode."""
        points = self._get_points('Paint Cont. Point')
        if len(points) != 1:
            self._log(f"ERROR: Paint Cont. needs 1 point (got {len(points)})")
            return

        labels, source = self._get_labels()
        if labels is None:
            self._log("ERROR: No segmentation found")
            return

        # Get the label at the clicked point
        point = (round(points[0][0]), round(points[0][1]), round(points[0][2]))
        z, y, x = point
        label_id = int(labels[z, y, x])

        if label_id == 0:
            self._log("ERROR: Clicked on background (no label)")
            self._clear_layer('Paint Cont. Point')
            return

        # Clear the point
        self._clear_layer('Paint Cont. Point')

        # Find the labels layer (prefer Repaired, fall back to Segmentation)
        labels_layer = None
        for layer_name in ['Repaired Segmentation', 'Segmentation']:
            if layer_name in self.viewer.layers:
                labels_layer = self.viewer.layers[layer_name]
                break

        if labels_layer is None:
            self._log("ERROR: No segmentation layer found")
            return

        # Select the labels layer
        self.viewer.layers.selection.active = labels_layer

        # Set the selected label for painting
        labels_layer.selected_label = label_id

        # Set brush size
        labels_layer.brush_size = 3

        # Set to paint mode
        labels_layer.mode = 'paint'

        # Track for commit
        self._paint_label_id = label_id
        self._log(f"Paint mode: label {label_id}, brush=3 (commit when done)")

    def _on_paint_new(self):
        """Handle paint new operation - create new label and enter paint mode."""
        points = self._get_points('Paint New Point')
        if len(points) != 1:
            self._log(f"ERROR: Paint New needs 1 point (got {len(points)})")
            return

        labels, source = self._get_labels()
        if labels is None:
            self._log("ERROR: No segmentation found")
            return

        # Clear the point
        self._clear_layer('Paint New Point')

        # Find the labels layer (prefer Repaired, fall back to Segmentation)
        labels_layer = None
        for layer_name in ['Repaired Segmentation', 'Segmentation']:
            if layer_name in self.viewer.layers:
                labels_layer = self.viewer.layers[layer_name]
                break

        if labels_layer is None:
            self._log("ERROR: No segmentation layer found")
            return

        # Create new label ID (max + 1)
        new_label_id = int(labels_layer.data.max()) + 1

        # Select the labels layer
        self.viewer.layers.selection.active = labels_layer

        # Set the selected label for painting
        labels_layer.selected_label = new_label_id

        # Set brush size
        labels_layer.brush_size = 3

        # Set to paint mode
        labels_layer.mode = 'paint'

        # Track for commit
        self._paint_label_id = new_label_id
        self._log(f"Paint NEW mode: label {new_label_id}, brush=3 (commit when done)")

    def _on_undo(self):
        """Handle undo button click."""
        if self._sam.busy:
            self._log("SAM2 busy")
            return

        if (self._previous_operation or '').startswith('sam_'):
            if self._undo_sam():
                self._restore_repair_tools()
            return

        if self._previous_labels is None:
            self._log("Nothing to undo")
            return

        self._update_labels(self._previous_labels)
        self._restore_repair_tools()
        self._log(f"Undone: {self._previous_operation}")

        self._previous_labels = None
        self._previous_operation = None

    def _on_clear_all(self):
        """Clear all point layers and reset re-label/paint/SAM state."""
        if self._sam.busy:
            self._log("SAM2 busy")
            return

        for name in ['Reslice Line', 'Merge 2D', 'Merge 3D',
                     'Delete Point', 'Delete 3D Point',
                     'Re-label Cont. Point', 'Re-label New Point',
                     'Paint Cont. Point', 'Paint New Point',
                     'SAM Object', 'SAM Split', 'SAM Refine']:
            self._clear_layer(name)
        # closes the SAM operation and drops the pending clicks; Undo of the
        # SAM operation still works
        self._sam.close()
        self._sam.drop_pending()
        self._sync_sam_background()
        self._relabel_current_id = None
        self._paint_label_id = None
        self._log("All points cleared, re-label/paint reset")

    # --- SAM2 modes ---

    def _check_sam_client(self):
        """(available, reason) of the SAM2 client; never starts the worker."""
        if self._sam_client is None:
            try:
                from sam_bridge import shared_worker
                self._sam_client = shared_worker()
            except Exception as exc:
                return False, f"SAM2 client not loaded: {exc}"
        try:
            ok, reason = self._sam_client.available()
        except Exception as exc:
            return False, f"SAM2 check failed: {exc}"
        return bool(ok), str(reason)

    @property
    def _sam(self):
        """SAM2 controller of the current image (see `_sam_follow_image`)."""
        self._sam_follow_image()
        return self._sam_repair

    def _sam_follow_image(self):
        """Build the controller, or rebuild it when ``image_data`` was replaced.

        The crop review replaces it between crops. The old controller is
        forgotten, so a result still in flight is discarded and never written
        into the new crop; ``_processing`` stays set until that job returns.
        The repair tools start empty for the new crop.
        """
        if self._sam_repair is not None and self._sam_image is self.image_data:
            return
        old = self._sam_repair
        self._sam_image = self.image_data
        self._sam_repair = SamRepair(self.image_data, self.scale,
                                     self._sam_norm_bounds, self._sam_client,
                                     run=self._run_sam)
        if old is not None:
            # tools noted on the previous crop are not this crop's provenance
            self._repair_tools = []
            self._tools_before_undo = None
            self._sam_tools_op = None
            in_flight = old.busy
            old.forget()
            if in_flight:
                self._log("SAM2: image replaced, the running request's result "
                          "will be discarded")
                self._update_sam_status()

    def _sam_norm_bounds(self):
        """Intensity bounds SAM2 normalises with: the volume's tissue range."""
        if self.source_range is None:
            from normalization import tissue_range
            self.source_range = tissue_range(self.image_data)
        return self.source_range

    def _run_sam(self, job, done, failed):
        """Runner handed to SamRepair.

        Whatever SamRepair's callback does (it can raise on a malformed
        result), the busy state ends and the SAM layers and the status show
        the controller's state again.
        """
        def finish(callback):
            def call(value):
                try:
                    # an image replaced meanwhile cancels the run first
                    self._sam_follow_image()
                    callback(value)
                except Exception as exc:
                    logger.exception('SAM2 result not applied')
                    self._log(f"ERROR: SAM2 result not applied: "
                              f"{type(exc).__name__}: {exc}")
                finally:
                    self._sam_finished()
            return call

        self._sam_runner(job, finish(done), finish(failed))

    def _sam_finished(self):
        """End of a SAM2 request: accept clicks again, show the state."""
        self._processing = False
        self._sync_sam_background()
        self._update_sam_status()

    def _set_points(self, layer_name, data):
        """Set a points layer's data without triggering auto-execute."""
        if layer_name not in self.viewer.layers:
            return
        previous = self._points_internal
        self._points_internal = True
        try:
            self.viewer.layers[layer_name].data = data
        finally:
            self._points_internal = previous

    def _added_start(self, layer_name):
        """Index of the first point of the last addition to a layer."""
        n = len(self._get_points(layer_name))
        return min(self._points_before.pop(layer_name, max(n - 1, 0)), n)

    def _sync_sam_background(self):
        """Show in 'SAM Background' the clicks the controller holds.

        These are the open operation's negative clicks, then the pending
        ones (volume voxels). Left as it is while a request runs.
        """
        if 'SAM Background' not in self.viewer.layers:
            return
        sam = self._sam
        if sam.busy:
            return
        clicks = list(sam.open.negatives) if sam.open is not None else []
        clicks += sam.pending
        data = np.array(clicks, dtype=float).reshape(-1, 3)
        current = np.asarray(self._get_points('SAM Background'))
        if current.shape == data.shape and np.array_equal(current, data):
            return
        self._set_points('SAM Background', data)

    def _update_sam_status(self):
        """Status line: worker state, model, seconds of the last request."""
        if not self._sam_available:
            self.sam_status.setText("SAM2: unavailable")
            return
        state = str(getattr(self._sam_client, 'state', 'off'))
        if self._sam_starting:
            state = 'starting'
        elif self._sam.busy or self._processing:
            # a request to a worker that is not running starts it first
            state = 'starting' if state in ('off', 'starting', 'error') else 'busy'
        text = f"SAM2: {state} | {self.sam_model_combo.currentText()}"
        if self._sam_seconds is not None:
            text += f" | {self._sam_seconds:.2f} s"
        self.sam_status.setText(text)

    def _on_sam_model_changed(self, text):
        SETTINGS['model'] = str(text)
        self._update_sam_status()

    def _on_sam_neighbours_toggled(self, checked):
        SETTINGS['take_neighbours'] = bool(checked)

    def _sam_store_settings(self):
        """Write this widget's model and switch to SETTINGS: what it shows runs."""
        SETTINGS['model'] = self.sam_model_combo.currentText()
        SETTINGS['take_neighbours'] = bool(self.sam_neighbours_cb.isChecked())

    def _sam_watch_layers(self):
        """Connect the labels layers' paint event once per layer.

        napari emits it after a brush stroke, fill or erase; such an edit
        closes the open SAM operation, so a rerun cannot restore its window
        over it. Assigning layer.data (as _update_labels does) emits no paint.
        """
        for name in ['Repaired Segmentation', self._source_layer_name()]:
            if name is None or name not in self.viewer.layers:
                continue
            layer = self.viewer.layers[name]
            paint = getattr(getattr(layer, 'events', None), 'paint', None)
            if paint is None or layer in self._sam_watched:
                continue
            paint.connect(self._on_labels_painted)
            self._sam_watched.add(layer)

    def _on_labels_painted(self, event=None):
        """A brush stroke, fill or erase closes the open SAM operation."""
        self._sam.close()
        self._sync_sam_background()

    def _on_sam_object(self):
        """SAM Object: new object on background, or redo the clicked label."""
        self._sam_submit('object', 'SAM Object')

    def _on_sam_split(self):
        """SAM Split: divide the label under clicks A, B into two."""
        self._sam_submit('split', 'SAM Split')

    def _on_sam_refine(self):
        """SAM Refine: redo the clicked label from its widest slice."""
        self._sam_submit('refine', 'SAM Refine')

    def _sam_submit(self, mode, layer_name):
        """Hand the clicks of a SAM layer to the controller; the layer is emptied."""
        clicks = np.array(self._get_points(layer_name), dtype=float)
        self._clear_layer(layer_name)

        labels, source = self._get_labels()
        if labels is None:
            self._log("ERROR: No segmentation found")
            return

        self._sam_watch_layers()
        self._sam_store_settings()
        try:
            refusal = self._sam.submit(mode, clicks, labels,
                                       self._on_sam_applied, self._on_sam_failed)
        except Exception as exc:
            logger.exception('SAM2 request not started')
            refusal = f"{layer_name} failed: {type(exc).__name__}: {exc}"
        if refusal:
            self._log(refusal)
        self._sync_sam_background()
        self._update_sam_status()

    def _on_sam_background(self, clicks):
        """Negative clicks: rerun the open SAM operation, or keep them for the next."""
        labels, source = self._get_labels()
        if labels is None:
            self._log("ERROR: No segmentation found")
            self._sync_sam_background()
            return

        self._sam_watch_layers()
        for click in clicks:
            try:
                result = self._sam.background(click, labels, self._on_sam_applied,
                                              self._on_sam_failed)
            except Exception as exc:
                logger.exception('SAM2 rerun not started')
                result = f"failed: {type(exc).__name__}: {exc}"
            if result.startswith('pending'):
                # 'pending: <reason>': the open operation was closed first
                point = tuple(int(v) for v in np.rint(click))
                reason = result.partition(': ')[2]
                prefix = f"{reason}; " if reason else ""
                self._log(f"SAM Background: {prefix}click {point} kept for the next SAM operation")
            elif result != 'rerun':
                self._log(f"SAM Background {result}")
        self._sync_sam_background()
        self._update_sam_status()

    def _on_sam_applied(self, labels, info, msg):
        """A SAM2 result is in *labels*: show it, keep its undo, track it."""
        active = self.viewer.layers.selection.active
        self._update_labels(labels)
        if active is not None and active in self.viewer.layers:
            self.viewer.layers.selection.active = active  # add_labels selects
        # window-local undo: the block lives in the controller
        self._previous_labels = None
        self._previous_operation = f"sam_{info['mode']}"
        self._track_sam_region(info['window'], info['touched'])
        # a new operation is a new undo block; a rerun belongs to its block
        op = self._sam.open
        if op is None or op is not self._sam_tools_op:
            self._tools_before_undo = list(self._repair_tools)
        self._sam_tools_op = op
        self._note_repair_tool(f"sam2:{info['model']}")
        self._sam_seconds = float(info['seconds'])
        self._log(msg)

    def _on_sam_failed(self, msg):
        """Nothing was written: refused, empty, failed or discarded."""
        self._log(msg)

    def _undo_sam(self):
        """Undo a SAM operation and its reruns: restore its window only.

        Returns True if a window was restored.
        """
        operation = self._previous_operation
        self._previous_operation = None
        labels, source = self._get_labels()
        window = self._sam.undo(labels) if labels is not None else None
        self._sync_sam_background()
        if window is None:
            self._log("Nothing to undo")
            return False
        self._update_labels(labels)
        size = "x".join(str(s.stop - s.start) for s in window)
        self._log(f"Undone: {operation} (window {size})")
        return True

    def _track_sam_region(self, window, ids):
        """Track a SAM operation's region from its window block only."""
        labels, source = self._get_labels()
        if labels is None:
            return
        window = tuple(window)
        bbox = self._compute_label_bbox(labels[window], list(ids))
        if bbox is None:
            return
        start = [s.start for s in window]
        offset = (start[0], start[0], start[1], start[1], start[2], start[2])
        self._last_repair_region = tuple(int(b) + o for b, o in zip(bbox, offset))
        self._last_repair_labels = [int(i) for i in ids]

    def _note_repair_tool(self, name):
        """Record a tool for the provenance of the next committed crop."""
        if name and name not in self._repair_tools:
            self._repair_tools.append(name)

    def _restore_repair_tools(self):
        """After an Undo: the tools as before the undone operation (the list
        is snapshotted whenever an operation creates its undo block)."""
        if self._tools_before_undo is not None:
            self._repair_tools = self._tools_before_undo
        self._tools_before_undo = None

    def _on_sam_start(self):
        """Start the SAM2 worker and load the model, through the runner."""
        if self._sam_starting:
            return
        self._sam_store_settings()
        model = SETTINGS['model']
        client = self._sam_client
        self._sam_starting = True
        self._update_sam_status()
        self._log(f"SAM2: starting, model {model}")

        def done(seconds):
            try:
                self._sam_seconds = float(seconds)
                self._log(f"SAM2 ready: {model} loaded in {self._sam_seconds:.2f} s")
            finally:
                self._sam_starting = False
                self._update_sam_status()

        def failed(exc):
            try:
                self._log(f"SAM2 start failed: {str(exc) or type(exc).__name__}")
            finally:
                self._sam_starting = False
                self._update_sam_status()

        try:
            self._sam_runner(lambda: client.load_model(model), done, failed)
        except Exception as exc:
            failed(exc)

    def _compute_label_bbox(self, labels, label_ids):
        """
        Compute bounding box around specified labels.

        Z: exact label extent (only slices with repaired labels)
        XY: exact label extent (will be recentered to crop_size in _compute_crop_bounds)

        Returns (z_min, z_max, y_min, y_max, x_min, x_max) or None if labels not found.
        """
        mask = np.isin(labels, label_ids)
        if not mask.any():
            return None

        coords = np.where(mask)
        z_min, z_max = coords[0].min(), coords[0].max() + 1
        y_min, y_max = coords[1].min(), coords[1].max() + 1
        x_min, x_max = coords[2].min(), coords[2].max() + 1

        return (z_min, z_max, y_min, y_max, x_min, x_max)

    def _track_repair_region(self, labels, label_ids):
        """Track the region affected by a repair operation."""
        bbox = self._compute_label_bbox(labels, label_ids)
        if bbox is not None:
            self._last_repair_region = bbox
            self._last_repair_labels = list(label_ids)

    def _compute_crop_bounds(self):
        """Compute crop bounds from repair region. Returns (z_min, z_max, y0, y1, x0, x1) or None."""
        labels, source = self._get_labels()
        if labels is None:
            return None, None, "No segmentation found"

        # If no repair region but we have a paint label, compute region from current labels
        if self._last_repair_region is None and self._paint_label_id is not None:
            labels_layer = None
            for layer_name in ['Repaired Segmentation', 'Segmentation']:
                if layer_name in self.viewer.layers:
                    labels_layer = self.viewer.layers[layer_name]
                    break
            if labels_layer is not None:
                current_labels = np.array(labels_layer.data)
                self._track_repair_region(current_labels, [self._paint_label_id])
                labels = current_labels

        if self._last_repair_region is None:
            return None, None, "No repair to preview. Run a repair first."

        z_min, z_max, y_min, y_max, x_min, x_max = self._last_repair_region
        crop_size = self.crop_size_spin.value()

        # Calculate crop center from repair region
        cy = (y_min + y_max) // 2
        cx = (x_min + x_max) // 2
        half = crop_size // 2

        # Compute XY bounds centered on repair region
        y0 = max(0, cy - half)
        y1 = min(self.image_data.shape[1], cy + half)
        x0 = max(0, cx - half)
        x1 = min(self.image_data.shape[2], cx + half)

        # Adjust if near edges
        if y1 - y0 < crop_size:
            if y0 == 0:
                y1 = min(self.image_data.shape[1], crop_size)
            else:
                y0 = max(0, self.image_data.shape[1] - crop_size)
        if x1 - x0 < crop_size:
            if x0 == 0:
                x1 = min(self.image_data.shape[2], crop_size)
            else:
                x0 = max(0, self.image_data.shape[2] - crop_size)

        return labels, (z_min, z_max, y0, y1, x0, x1), None

    def _on_preview_crop(self):
        """Show crop boundaries in napari as a rectangle."""
        labels, bounds, error = self._compute_crop_bounds()
        if error:
            self._log(f"ERROR: {error}")
            return

        z_min, z_max, y0, y1, x0, x1 = bounds

        # Remove old preview layer if exists
        if 'Crop Preview' in self.viewer.layers:
            self.viewer.layers.remove('Crop Preview')

        # Create rectangle vertices for the XY crop bounds
        # Rectangle corners: top-left, top-right, bottom-right, bottom-left
        # Use middle Z for the shape (napari will show it across Z)
        z_mid = (z_min + z_max) // 2
        rectangle = np.array([
            [z_mid, y0, x0],
            [z_mid, y0, x1],
            [z_mid, y1, x1],
            [z_mid, y1, x0],
        ])

        # Add shapes layer with rectangle
        self.viewer.add_shapes(
            [rectangle],
            shape_type='polygon',
            edge_color='cyan',
            edge_width=3,
            face_color='transparent',
            name='Crop Preview',
            scale=self.scale
        )

        # Count labels in crop region
        crop_labels = labels[z_min:z_max, y0:y1, x0:x1]
        unique_labels = np.unique(crop_labels)
        n_labels = len(unique_labels[unique_labels > 0])

        self._log(f"PREVIEW: Z=[{z_min}:{z_max}], Y=[{y0}:{y1}], X=[{x0}:{x1}]")
        self._log(f"  Crop size: {y1-y0}x{x1-x0}x{z_max-z_min}, {n_labels} labels")
        self._log(f"  Verify labels in cyan box, then click Commit")

    def _write_before_masks(self, crop_name, bounds):
        """Keep the unedited source layer's masks of a committed crop; never raises.

        The source is the layer the repairs were copied from (the Repaired
        layer's ``repaired_from``), else the layer the first repair would copy.
        """
        try:
            from crop_merge import write_before_masks

            z_min, z_max, y0, y1, x0, x1 = bounds
            layers = self.viewer.layers
            name = None
            if 'Repaired Segmentation' in layers:
                metadata = getattr(layers['Repaired Segmentation'], 'metadata', None)
                name = (metadata or {}).get('repaired_from')
            name = name or self._source_layer_name()
            if name is None:
                return
            layer = self.viewer.layers[name]
            before = np.asarray(layer.data[z_min:z_max, y0:y1, x0:x1])
            write_before_masks(self.training_dir, crop_name, before)
        except Exception as exc:
            logger.warning('masks before repair of %s not written: %s', crop_name, exc)

    def _on_commit(self):
        """Save current repair region as training crop."""
        sam = getattr(self, '_sam', None)
        if sam is not None and sam.busy:
            self._log("SAM2 busy")
            return

        labels, bounds, error = self._compute_crop_bounds()
        if error:
            self._log(f"ERROR: {error}")
            return

        z_min, z_max, y0, y1, x0, x1 = bounds

        # Extract crops
        img_crop = self.image_data[z_min:z_max, y0:y1, x0:x1].copy()
        lbl_crop = labels[z_min:z_max, y0:y1, x0:x1].copy()

        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        label_str = "_".join(str(lid) for lid in self._last_repair_labels[:3])
        crop_name = f"repair_{timestamp}_{label_str}"

        img_path = self.training_dir / f"{crop_name}_img.tif"
        lbl_path = self.training_dir / f"{crop_name}_masks.tif"

        # Save crops
        tifffile.imwrite(str(img_path), img_crop)
        tifffile.imwrite(str(lbl_path), lbl_crop.astype(np.uint16))
        if self.source_range is None:
            from normalization import tissue_range
            self.source_range = tissue_range(self.image_data)
        _write_crop_meta(self.training_dir / f"{crop_name}_meta.json", img_crop,
                         self.source, (z_min, z_max, y0, y1, x0, x1),
                         self.source_range, origin_zyx=self.origin_zyx,
                         source_path=self.source_path,
                         voxel_um=self.scale,
                         repair_tools=getattr(self, '_repair_tools', None))
        self._write_before_masks(crop_name, (z_min, z_max, y0, y1, x0, x1))

        self._commit_count += 1
        self.commit_label.setText(f"Crops saved: {self._commit_count}")

        n_cells = len(np.unique(lbl_crop)) - 1
        _record_commit(crop_name, self.training_dir, img_crop.shape, n_cells,
                       self.source_path)
        self._log(f"COMMITTED: {crop_name}")
        self._log(f"  Shape: {img_crop.shape}, {n_cells} cells")
        self._log(f"  Saved to: {self.training_dir.name}/")

        # Remove preview layer if exists
        if 'Crop Preview' in self.viewer.layers:
            self.viewer.layers.remove('Crop Preview')

        # Clear last repair (prevent double-commit)
        self._last_repair_region = None
        self._last_repair_labels = None
        self._paint_label_id = None
        self._repair_tools = []
        self._tools_before_undo = None  # an Undo now keeps the empty list
        # a rerun now would change labels already saved in this crop
        if sam is not None:
            sam.close()
            self._sync_sam_background()

def _record_commit(name: str, folder: Path, shape, n_cells: int,
                   source_path: Optional[str]) -> None:
    """Log a committed crop in the notebook's run record (none outside a
    notebook run); never raises."""
    try:
        import morphisto_io
        morphisto_io.record('repair crop', name=name, folder=str(folder),
                            shape=list(shape), cells=int(n_cells), source_path=source_path)
    except Exception as exc:
        logger.warning('commit of %s not recorded: %s', name, exc)


def _write_crop_meta(path: Path, img_crop: np.ndarray, source: Optional[str],
                     bounds: Tuple[int, ...],
                     volume_lowhigh: Optional[Tuple[float, float]] = None,
                     origin_zyx: Tuple[int, int, int] = (0, 0, 0),
                     source_path: Optional[str] = None,
                     voxel_um: Optional[Tuple[float, ...]] = None,
                     repair_tools: Optional[List[str]] = None) -> None:
    """Provenance sidecar of a committed crop.

    Crops from different datasets or preprocessing stages (raw 8-bit, 16-bit,
    deconvolved float) carry different intensity scales; the training survey
    groups crops by ``source`` so a mix is visible before training, and
    ``volume_lowhigh`` (the source volume's tissue range) lets training
    normalize the crop exactly as inference normalizes that volume.
    ``bounds_zyx`` are the bounds in the repaired image (a crop window in
    crop mode), ``volume_bounds_zyx`` the same bounds in the source volume
    (shifted by *origin_zyx*); with ``source_path`` and ``host`` a crop can be
    traced back to its original and the machine it was committed on.
    ``repair_tools`` (e.g. ``["sam2:hvit_b_cells", "merge_3d"]``) is written
    only when non-empty, so SAM-corrected crops can be told apart.
    """
    import json
    import platform

    vals = np.asarray(img_crop, dtype=np.float32)
    shift = [int(origin_zyx[axis // 2]) for axis in range(6)]
    meta = {
        'source': source,
        'source_path': str(source_path) if source_path else None,
        'dtype': str(img_crop.dtype),
        'shape_zyx': list(img_crop.shape),
        'bounds_zyx': [int(b) for b in bounds],
        'volume_bounds_zyx': [int(b) + s for b, s in zip(bounds, shift)],
        'host': platform.node(),
        'percentiles_1_50_99': [float(v) for v in np.percentile(vals, [1, 50, 99])],
        'volume_lowhigh': ([float(v) for v in volume_lowhigh]
                           if volume_lowhigh is not None else None),
        'created': datetime.now().isoformat(timespec='seconds'),
    }
    if voxel_um is not None:
        meta['voxel_um'] = [float(v) for v in voxel_um]
    if repair_tools:
        meta['repair_tools'] = [str(t) for t in repair_tools]
    try:
        path.write_text(json.dumps(meta, indent=2))
    except OSError:
        pass


def setup_keybindings(viewer):
    """
    Set up custom key bindings for napari viewer.

    Bindings:
        q - Z slice down
        w - Z slice up
    """
    @viewer.bind_key('q', overwrite=True)
    def z_down(viewer):
        """Move Z slice down."""
        current = viewer.dims.current_step[0]
        if current > 0:
            new_step = list(viewer.dims.current_step)
            new_step[0] = current - 1
            viewer.dims.current_step = tuple(new_step)

    @viewer.bind_key('w', overwrite=True)
    def z_up(viewer):
        """Move Z slice up."""
        current = viewer.dims.current_step[0]
        max_z = viewer.dims.range[0][1] - 1
        if current < max_z:
            new_step = list(viewer.dims.current_step)
            new_step[0] = current + 1
            viewer.dims.current_step = tuple(new_step)

    print("Key bindings: 'q' = Z down, 'w' = Z up")


class CropRepairModeWidget(QWidget):
    """Widget for selecting masks and generating training data crops."""

    def __init__(self, viewer, image_data, labels_data, scale,
                 labels_layer_name='Segmentation',
                 output_dir=None, source=None, source_path=None, source_range=None):
        """
        Initialize the training data generator widget.

        Parameters
        ----------
        viewer : napari.Viewer
            The napari viewer instance.
        image_data : np.ndarray
            The intensity image.
        labels_data : np.ndarray
            The label array.
        scale : tuple
            The scale for layers (z, y, x).
        labels_layer_name : str
            Name of the labels layer.
        output_dir : Path, optional
            Directory to save training crops.
        source, source_path : str, optional
            Dataset label and file of the intensities, recorded with every crop.
        source_range : (low, high), optional
            Tissue range of the dataset (e.g. ``normalization.dataset_range``);
            default: the tissue range of *image_data*.
        """
        super().__init__()
        self.viewer = viewer
        self.image_data = image_data
        self.labels_data = labels_data
        self.scale = scale
        self.labels_layer_name = labels_layer_name
        self.source = source
        self.source_path = source_path
        # the whole volume is here; each crop's repair widget only sees the crop
        if source_range is None:
            from normalization import tissue_range
            source_range = tissue_range(image_data)
        self.source_range = source_range

        if output_dir is None:
            output_dir = Path(__file__).resolve().parents[1] / 'results' / 'repair_training_crops'
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._selected_labels: List[int] = []
        self._pending_crops: List[dict] = []
        self._current_crop_idx: int = 0
        self._picking = False
        self._pick_callback_connected = False

        self._setup_ui()

    def _setup_ui(self):
        """Create the widget UI."""
        layout = QVBoxLayout()
        layout.setSpacing(8)

        # Title
        title = QLabel("Training Data Generator")
        title.setFont(QFont("Arial", 12, QFont.Bold))
        layout.addWidget(title)

        info = QLabel(
            "1. Click masks to select\n"
            "2. Generate crops (224x224)\n"
            "3. Repair & save as training data"
        )
        info.setStyleSheet("color: #666; font-size: 10px;")
        layout.addWidget(info)

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        layout.addWidget(line)

        # Selection mode
        select_group = QGroupBox("1. Select Masks")
        select_layout = QVBoxLayout()

        btn_row = QHBoxLayout()
        self.btn_select_mode = QPushButton("Select Mode")
        self.btn_select_mode.setStyleSheet("background-color: #3498db; color: white;")
        self.btn_select_mode.setToolTip("Click on masks to add/remove from selection")
        self.btn_select_mode.clicked.connect(self._enter_select_mode)
        btn_row.addWidget(self.btn_select_mode)

        self.btn_clear_selection = QPushButton("Clear")
        self.btn_clear_selection.clicked.connect(self._clear_selection)
        btn_row.addWidget(self.btn_clear_selection)
        select_layout.addLayout(btn_row)

        self.selection_list = QListWidget()
        self.selection_list.setMaximumHeight(100)
        select_layout.addWidget(self.selection_list)

        self.selection_count = QLabel("Selected: 0 masks")
        select_layout.addWidget(self.selection_count)

        select_group.setLayout(select_layout)
        layout.addWidget(select_group)

        # Crop settings
        crop_group = QGroupBox("2. Generate Crops")
        crop_layout = QVBoxLayout()

        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("Crop size:"))
        self.crop_size_spin = QSpinBox()
        self.crop_size_spin.setRange(128, 512)
        self.crop_size_spin.setValue(224)
        self.crop_size_spin.setSingleStep(32)
        size_row.addWidget(self.crop_size_spin)
        size_row.addWidget(QLabel("px"))
        crop_layout.addLayout(size_row)

        self.include_connected_cb = QCheckBox("Include connected masks in Z-range")
        self.include_connected_cb.setChecked(True)
        self.include_connected_cb.setToolTip(
            "Extend Z-range to include masks directly touching the selected mask"
        )
        crop_layout.addWidget(self.include_connected_cb)

        margin_row = QHBoxLayout()
        margin_row.addWidget(QLabel("Z margin:"))
        self.z_margin_spin = QSpinBox()
        self.z_margin_spin.setRange(0, 30)
        self.z_margin_spin.setValue(3)
        self.z_margin_spin.setToolTip(
            "Slices added above and below each crop, so SAM2 can extend an "
            "object in Z"
        )
        margin_row.addWidget(self.z_margin_spin)
        margin_row.addWidget(QLabel("slices"))
        crop_layout.addLayout(margin_row)

        self.btn_generate = QPushButton("Generate Crops")
        self.btn_generate.setStyleSheet(
            "background-color: #27ae60; color: white; font-weight: bold;"
        )
        self.btn_generate.clicked.connect(self._generate_crops)
        crop_layout.addWidget(self.btn_generate)

        self.crop_info = QLabel("")
        self.crop_info.setStyleSheet("color: #666;")
        crop_layout.addWidget(self.crop_info)

        crop_group.setLayout(crop_layout)
        layout.addWidget(crop_group)

        # Repair & Save
        repair_group = QGroupBox("3. Repair & Save")
        repair_layout = QVBoxLayout()

        self.btn_open_crop = QPushButton("Open Next Crop")
        self.btn_open_crop.setStyleSheet(
            "background-color: #9b59b6; color: white; font-weight: bold;"
        )
        self.btn_open_crop.setToolTip("Opens crop in new napari viewer (frees RAM)")
        self.btn_open_crop.clicked.connect(self._open_next_crop)
        self.btn_open_crop.setEnabled(False)
        repair_layout.addWidget(self.btn_open_crop)

        self.progress_info = QLabel("No crops generated")
        self.progress_info.setStyleSheet("color: #666;")
        repair_layout.addWidget(self.progress_info)

        # Output info
        self.output_info = QLabel(f"Output: {self.output_dir.name}/")
        self.output_info.setStyleSheet("color: #888; font-size: 9px;")
        repair_layout.addWidget(self.output_info)

        n_saved = len(list(self.output_dir.glob('*_img.tif')))
        self.saved_count = QLabel(f"Training pairs saved: {n_saved}")
        self.saved_count.setStyleSheet("color: #9b59b6; font-weight: bold;")
        repair_layout.addWidget(self.saved_count)

        repair_group.setLayout(repair_layout)
        layout.addWidget(repair_group)

        # Output log
        self.output = QTextEdit()
        self.output.setReadOnly(True)
        self.output.setMaximumHeight(80)
        self.output.setStyleSheet("font-size: 10px; font-family: monospace;")
        layout.addWidget(self.output)

        layout.addStretch()
        self.setLayout(layout)

    def _get_labels_layer(self):
        """Return the active labels layer, or None."""
        for name in ['Repaired Segmentation', self.labels_layer_name, 'Segmentation']:
            if name in self.viewer.layers:
                return self.viewer.layers[name]
        return None

    def _enter_select_mode(self):
        """Switch the labels layer to Pick mode for mask selection."""
        layer = self._get_labels_layer()
        if layer is None:
            self._log("ERROR: No labels layer found")
            return

        layer.mode = 'pick'
        self.viewer.layers.selection.active = layer
        self._picking = True

        # Connect callback once
        if not self._pick_callback_connected:
            layer.events.selected_label.connect(self._on_label_picked)
            self._pick_callback_connected = True

        # Prime to background so the first pick is always a value change.
        # napari's selected_label event only fires on change, so if the layer
        # already held the first mask's id the click would be silently ignored.
        layer.selected_label = 0

        self.btn_select_mode.setStyleSheet(
            "background-color: #e67e22; color: white; font-weight: bold;"
        )
        self.btn_select_mode.setText("Picking... (click masks)")
        self._log("Pick mode active -- click masks to select/deselect")

    def _on_label_picked(self, event):
        """Handle label picked via napari Pick mode."""
        if not self._picking:
            return

        layer = self._get_labels_layer()
        if layer is None:
            return

        label_id = int(layer.selected_label)
        if label_id <= 0:
            return

        if label_id in self._selected_labels:
            self._selected_labels.remove(label_id)
            self._log(f"Deselected label {label_id}")
        else:
            self._selected_labels.append(label_id)
            self._log(f"Selected label {label_id}")

        self._update_selection_display()

        # Reset to background so the next click -- even on the same mask -- is a
        # value change and re-fires the event (re-entrant call hits the
        # label_id <= 0 guard above and returns, so no recursion).
        layer.selected_label = 0

    def _get_current_labels(self):
        """Get current labels array."""
        for name in ['Repaired Segmentation', self.labels_layer_name, 'Segmentation']:
            if name in self.viewer.layers:
                return np.array(self.viewer.layers[name].data)
        return self.labels_data

    # selection and crop settings, for exporting the crops elsewhere (iPad)
    @property
    def selected_labels(self) -> List[int]:
        return [int(v) for v in self._selected_labels]

    @property
    def crop_size(self) -> int:
        return int(self.crop_size_spin.value())

    @property
    def include_connected(self) -> bool:
        return bool(self.include_connected_cb.isChecked())

    @property
    def z_margin(self) -> int:
        return int(self.z_margin_spin.value())

    def current_labels(self) -> np.ndarray:
        """The segmentation as currently shown (with any edits in the viewer)."""
        return self._get_current_labels()

    def _update_selection_display(self):
        """Update the selection list and count."""
        self.selection_list.clear()
        for label_id in self._selected_labels:
            item = QListWidgetItem(f"Label {label_id}")
            self.selection_list.addItem(item)

        self.selection_count.setText(f"Selected: {len(self._selected_labels)} masks")
        self.btn_generate.setEnabled(len(self._selected_labels) > 0)

    def add_label(self, label_id: int) -> None:
        """Add a mask to the selection (as a click in pick mode does); a mask
        already selected stays, background is ignored."""
        label_id = int(label_id)
        if label_id <= 0 or label_id in self._selected_labels:
            return
        self._selected_labels.append(label_id)
        self._log(f"Selected label {label_id}")
        self._update_selection_display()

    def _clear_selection(self):
        """Clear all selected masks and exit pick mode."""
        self._selected_labels = []
        self._picking = False
        self.btn_select_mode.setStyleSheet(
            "background-color: #3498db; color: white;"
        )
        self.btn_select_mode.setText("Select Mode")
        self._update_selection_display()
        self._log("Selection cleared")

    def _generate_crops(self):
        """Generate crop specifications for selected masks."""
        if not self._selected_labels:
            self._log("ERROR: No masks selected")
            return

        # Exit pick mode
        self._picking = False
        self.btn_select_mode.setStyleSheet(
            "background-color: #3498db; color: white;"
        )
        self.btn_select_mode.setText("Select Mode")

        from crop_repair_session import generate_crop_specs, extract_crop

        labels = self._get_current_labels()
        if labels is None:
            self._log("ERROR: No labels found")
            return

        crop_size = self.crop_size_spin.value()
        include_connected = self.include_connected_cb.isChecked()

        specs = generate_crop_specs(
            labels, self._selected_labels,
            crop_size=crop_size,
            include_connected=include_connected,
            connectivity=1,
            z_margin=self.z_margin_spin.value()
        )

        if not specs:
            self._log("ERROR: Could not generate crops")
            return

        # Store crops with their data
        self._pending_crops = []
        for spec in specs:
            img_crop, lbl_crop = extract_crop(self.image_data, labels, spec)
            self._pending_crops.append({
                'spec': spec,
                'image': img_crop,
                'labels': lbl_crop
            })

        self._current_crop_idx = 0

        total_z = sum(s.z_max - s.z_min for s in specs)
        connected_count = sum(len(s.connected_labels) for s in specs)

        self.crop_info.setText(
            f"{len(specs)} crops | Z slices: {total_z} | Connected: {connected_count}"
        )

        self._log(f"Generated {len(specs)} crops")
        for crop in self._pending_crops:
            s = crop['spec']
            self._log(f"  Crop {s.crop_id}: label={s.primary_label}, "
                      f"Z=[{s.z_min}:{s.z_max}], shape={crop['image'].shape}")

        self.btn_open_crop.setEnabled(True)
        self._update_progress()

    def _update_progress(self):
        """Update progress display."""
        if not self._pending_crops:
            self.progress_info.setText("No crops generated")
        elif self._current_crop_idx >= len(self._pending_crops):
            self.progress_info.setText("All crops processed!")
            self.btn_open_crop.setEnabled(False)
        else:
            self.progress_info.setText(
                f"Crop {self._current_crop_idx + 1}/{len(self._pending_crops)}"
            )

        n_saved = len(list(self.output_dir.glob('*_img.tif')))
        self.saved_count.setText(f"Training pairs saved: {n_saved}")

    def _open_next_crop(self):
        """Open current crop in new napari viewer for repair."""
        if self._current_crop_idx >= len(self._pending_crops):
            self._log("All crops processed!")
            return

        crop_data = self._pending_crops[self._current_crop_idx]
        spec = crop_data['spec']
        img_crop = crop_data['image']
        lbl_crop = crop_data['labels']

        self._log(f"Opening crop {self._current_crop_idx + 1}/{len(self._pending_crops)}...")

        # Show instructions
        msg = QMessageBox()
        msg.setWindowTitle("Crop Repair")
        msg.setText(
            f"Opening crop {self._current_crop_idx + 1}/{len(self._pending_crops)}\n\n"
            f"Primary label: {spec.primary_label}\n"
            f"Z range: {spec.z_min}-{spec.z_max}\n"
            f"Connected masks: {len(spec.connected_labels)}\n"
            f"Shape: {img_crop.shape}\n\n"
            "Workflow:\n"
            "1. Repair the masks in the new viewer\n"
            "2. Use 'Commit' in repair widget to save\n"
            "3. Close viewer when done\n"
            "4. Click 'Open Next Crop' for next one"
        )
        msg.exec_()

        # Open new viewer
        import napari
        viewer = napari.Viewer(
            title=f"Crop {self._current_crop_idx + 1}/{len(self._pending_crops)} - Label {spec.primary_label}"
        )

        # Add image (handle multi-channel)
        if img_crop.ndim == 4:
            for c in range(img_crop.shape[1]):
                name = 'Nuclei' if c == 0 else f'Channel_{c}'
                cmap = 'gray' if c == 0 else 'green'
                viewer.add_image(img_crop[:, c], name=name, scale=self.scale, colormap=cmap)
            repair_image = img_crop[:, 0]
        else:
            viewer.add_image(img_crop, name='Image', scale=self.scale)
            repair_image = img_crop

        viewer.add_labels(lbl_crop, name='Segmentation', scale=self.scale, opacity=0.7)

        # Create repair widget
        widget = RepairWidget(
            viewer=viewer,
            image_data=repair_image,
            scale=self.scale,
            labels_layer_name='Segmentation',
            training_dir=self.output_dir,
            source=self.source,
            source_range=self.source_range,
            origin_zyx=(spec.z_min, spec.y_min, spec.x_min),
            source_path=self.source_path,
        )
        viewer.window.add_dock_widget(widget, name='Label Repair', area='right')
        setup_keybindings(viewer)

        # Advance to next crop
        self._current_crop_idx += 1
        self._update_progress()

    def _log(self, message):
        """Add message to output log."""
        self.output.append(message)
        scrollbar = self.output.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())


def create_repair_widget(viewer, image_data, scale, labels_layer_name='Segmentation',
                         training_dir=None, source=None, source_path=None,
                         source_range=None):
    """
    Create and dock the repair widget (direct repair mode).

    Parameters
    ----------
    viewer : napari.Viewer
        The napari viewer instance.
    image_data : np.ndarray
        The intensity image (for watershed operations).
    scale : tuple
        The scale for point layers (z, y, x).
    labels_layer_name : str
        Name of the initial labels layer.
    training_dir : str or Path, optional
        Directory to save training crops. If None, uses
        '../results/repair_training_crops/'.
    source : str, optional
        Name of the loaded dataset, recorded with every committed crop.
    source_path : str, optional
        File of the loaded dataset, recorded with every committed crop.
    source_range : (low, high), optional
        Tissue range of the dataset; default: that of *image_data*.

    Returns
    -------
    widget : RepairWidget
        The created widget.
    """
    widget = RepairWidget(viewer, image_data, scale, labels_layer_name, training_dir,
                          source=source, source_path=source_path,
                          source_range=source_range)
    viewer.window.add_dock_widget(widget, name='Label Repair', area='right')

    # Set up navigation key bindings
    setup_keybindings(viewer)

    return widget


def create_crop_repair_widget(viewer, image_data, labels_data, scale,
                              labels_layer_name='Segmentation',
                              output_dir=None, source=None, source_path=None,
                              source_range=None):
    """
    Create and dock the training data generator widget.

    Parameters
    ----------
    viewer : napari.Viewer
        The napari viewer instance.
    image_data : np.ndarray
        The intensity image.
    labels_data : np.ndarray
        The label array.
    scale : tuple
        The scale for layers (z, y, x).
    labels_layer_name : str
        Name of the labels layer.
    output_dir : Path, optional
        Directory to save training crops.
    source : str, optional
        Name of the loaded dataset, recorded with every committed crop.
    source_path : str, optional
        File of the loaded dataset, recorded with every committed crop.
    source_range : (low, high), optional
        Tissue range of the dataset; default: that of *image_data*.

    Returns
    -------
    widget : CropRepairModeWidget
        The created widget.
    """
    widget = CropRepairModeWidget(
        viewer, image_data, labels_data, scale,
        labels_layer_name, output_dir, source=source, source_path=source_path,
        source_range=source_range,
    )
    viewer.window.add_dock_widget(widget, name='Training Data Generator', area='right')

    setup_keybindings(viewer)

    return widget


def create_dual_repair_widgets(viewer, image_data, labels_data, scale,
                               labels_layer_name='Segmentation',
                               training_dir=None):
    """
    Create both direct repair and training data generator widgets.

    Parameters
    ----------
    viewer : napari.Viewer
        The napari viewer instance.
    image_data : np.ndarray
        The intensity image.
    labels_data : np.ndarray
        The label array.
    scale : tuple
        The scale for layers (z, y, x).
    labels_layer_name : str
        Name of the labels layer.
    training_dir : str or Path, optional
        Directory to save training crops.

    Returns
    -------
    direct_widget : RepairWidget
        The direct repair widget.
    crop_widget : CropRepairModeWidget
        The training data generator widget.
    """
    direct_widget = RepairWidget(
        viewer, image_data, scale, labels_layer_name, training_dir
    )
    viewer.window.add_dock_widget(direct_widget, name='Direct Repair', area='right')

    crop_widget = CropRepairModeWidget(
        viewer, image_data, labels_data, scale,
        labels_layer_name, training_dir
    )
    viewer.window.add_dock_widget(crop_widget, name='Training Data Generator', area='right')

    setup_keybindings(viewer)

    return direct_widget, crop_widget
