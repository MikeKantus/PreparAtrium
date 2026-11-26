# MoviTrack
"""MoviTrack tools (residence heatmap and motion vector field) for PreparAtrium.

Works on an already drift-corrected stack, so no alignment is done here.
"""
import json
import warnings
import os
from dataclasses import asdict

import cv2
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.colors import hsv_to_rgb
from matplotlib.figure import Figure

from PySide6.QtCore import Qt, QTimer, QEvent
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QPushButton,
    QSizePolicy, QSlider, QSpinBox, QSplitter, QVBoxLayout, QWidget, QProgressDialog,
)

from preparatrium.gui.styles.app_theme import section_title
from preparatrium.core.session import get_session_name, default_filename
from preparatrium.gui.widgets.file_dialogs import save_dialog, open_dialog
from preparatrium.core.annotations import COLOR_PALETTES
from preparatrium.core.movitrack.particle_vectors import SkeletonDetectionParams, particle_vector_map_with_tracks


from preparatrium.core.movitrack.frames import to_uint8, meta_z_range, skeleton_params_from_meta, pixel_size_nm
from preparatrium.core.movitrack.masks import sample_mask_otsu, clean_mask
from preparatrium.core.movitrack.vector_field import (
    motion_vector_grid, farneback, mean_step_vectors, vector_table, mask_labels_at,
)
from preparatrium.core.movitrack.heatmap import residence_map, panorama
from preparatrium.core.movitrack.export import (
    write_heatmap_csv, write_vector_csv, save_masked_video, load_masked_video,
)
from preparatrium.gui.movitrack.constants import VECTOR_STEP, GRID_PRESETS, FLOW_FIRST_LAST, FLOW_CONSECUTIVE, ANGLE_PALETTES
from preparatrium.gui.movitrack.figures import _new_figure, _particle_skeleton_figure
from preparatrium.gui.movitrack.masks_panel import MoviTrackMasksMixin
from preparatrium.gui.movitrack.video_area import MoviTrackVideoMixin
from preparatrium.gui.movitrack.heatmap_panel import MoviTrackHeatmapMixin
from preparatrium.gui.movitrack.vectors_panel import MoviTrackVectorsMixin
from preparatrium.gui.movitrack.vector_export import MoviTrackVectorExportMixin


class MoviTrackWindow(
    MoviTrackMasksMixin,
    MoviTrackVideoMixin,
    MoviTrackHeatmapMixin,
    MoviTrackVectorsMixin,
    MoviTrackVectorExportMixin,
    QWidget,
):
    def __init__(self, stack, meta=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("PreparAtrium – MoviTrack")
        self.resize(1500, 800)

        self.meta = dict(meta) if meta else {}
        self._skeleton_params = skeleton_params_from_meta(self.meta)
        self.stack = to_uint8(stack, *meta_z_range(self.meta))
        self.raw_stack = np.asarray(stack, dtype=np.float32)
        self.custom_mask = None
        self._static_cache = None
        self.roi = None
        self.residence_last = None
        self.residence_masked = False
        self.residence_mask = None
        self.vector_data = None
        self.vector_filename = "vector_field.csv"
        self.vector_masked = False
        self._last_fig_pixmap = None
        self._vector_fig_pixmap = None
        self._particle_tracks = []
        self._particle_background = None
        self.current_vector_type = None  # "vectors", "particle_vectors"

        self.btn_heatmap = QPushButton("Heatmap")
        self.btn_heatmap_masked = QPushButton("Heatmap (masked)")
        self.btn_vectors = QPushButton("Vector field")
        self.btn_vectors_masked = QPushButton("Vector field (masked)")
        self.btn_particle_vectors = QPushButton("Particle vector map")
        self.spin_particle_points = QSpinBox()
        self.spin_particle_points.setRange(1, 50)
        self.spin_particle_points.setValue(3)

        self.btn_export_heatmap = QPushButton("Export heatmap")
        self.btn_export_vectors = QPushButton("Export vector field")
        self.btn_export_particle_vectors = QPushButton("Export particle vectors")
        
        # Keep separate button references for backward compatibility in methods
        self.btn_export_heatmap_csv = self.btn_export_heatmap
        self.btn_export_vector_image = self.btn_export_vectors
        self.btn_track_polymer = QPushButton("Track selected polymer...")

        self.btn_export_heatmap.setEnabled(False)
        self.btn_export_vectors.setEnabled(False)
        self.btn_export_particle_vectors.setEnabled(False)

        self.display = QLabel("No result yet")
        self.display.setAlignment(Qt.AlignCenter)
        self.display.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.display.setMinimumSize(120, 120)
        self.status_label = QLabel()

        controls = QGridLayout()
        
        # Tools overlay: Computation buttons in one row
        self.check_pano_below = QCheckBox("Panoramic image below")
        tools_row = QHBoxLayout()
        tools_row.addWidget(self.btn_heatmap)
        tools_row.addWidget(self.btn_heatmap_masked)
        tools_row.addWidget(self.btn_vectors)
        tools_row.addWidget(self.btn_vectors_masked)
        tools_row.addWidget(self.btn_particle_vectors, 1)
        tools_row.addWidget(QLabel("Points per particle:"))
        tools_row.addWidget(self.spin_particle_points)
        tools_row.addWidget(self.check_pano_below)
        tools_row.addWidget(self.btn_track_polymer)
        controls.addLayout(tools_row, 0, 0, 1, 2)
        
        # Export overlay: Export buttons in one row
        export_row = QHBoxLayout()
        export_row.addWidget(self.btn_export_heatmap)
        export_row.addWidget(self.btn_export_vectors)
        export_row.addWidget(self.btn_export_particle_vectors)
        export_row.addStretch()
        controls.addLayout(export_row, 1, 0, 1, 2)
        self.btn_edit_mask = QPushButton("Edit mask / profiles...")
        self.btn_clear_mask = QPushButton("Clear custom mask")
        self.btn_clear_mask.setEnabled(False)
        self.mask_label = QLabel("Mask: automatic (Otsu, first frame)")
        mask_row = QHBoxLayout()
        mask_row.addWidget(self.btn_edit_mask)
        mask_row.addWidget(self.btn_clear_mask)

        self.btn_save_masked = QPushButton("Save masked video...")
        self.btn_load_masked = QPushButton("Load masked video...")
        self.btn_save_masked.setEnabled(False)
        mask_row.addWidget(self.btn_save_masked)
        mask_row.addWidget(self.btn_load_masked)
        video_row = QHBoxLayout()
        video_row.addWidget(self.mask_label, 1)
        self.combo_grid = QComboBox()
        self.combo_grid.addItems(["Auto (20 px blocks)", *GRID_PRESETS, "Custom"])
        self.spin_cols = QSpinBox()
        self.spin_rows = QSpinBox()
        for s in (self.spin_cols, self.spin_rows):
            s.setRange(1, 512)
            s.setValue(16)
            s.setEnabled(False)
        self.check_roi = QCheckBox("Restrict to region")
        self.btn_roi = QPushButton("Select region...")
        self.btn_roi.setEnabled(False)
        self.roi_label = QLabel("Full frame")
        self.btn_show_particle_skeletons = QPushButton("Show particle skeletons...")
        self.btn_show_particle_skeletons.setEnabled(False)
        grid_row = QHBoxLayout()
        grid_row.addWidget(QLabel("Vector grid:"))
        grid_row.addWidget(self.combo_grid)
        grid_row.addWidget(QLabel("cols"))
        grid_row.addWidget(self.spin_cols)
        grid_row.addWidget(QLabel("rows"))
        grid_row.addWidget(self.spin_rows)
        grid_row.addWidget(self.check_roi)
        grid_row.addWidget(self.btn_roi)
        grid_row.addWidget(self.roi_label, 1)
        grid_row.addWidget(self.btn_show_particle_skeletons)

        self.combo_flow = QComboBox()
        self.combo_flow.addItems([FLOW_FIRST_LAST, FLOW_CONSECUTIVE])
        flow_row = QHBoxLayout()
        flow_row.addWidget(QLabel("Vector flow:"))
        flow_row.addWidget(self.combo_flow, 1)
        self.combo_angle_palette = QComboBox()
        self.combo_angle_palette.addItems(ANGLE_PALETTES)
        flow_row.addWidget(QLabel("Arrow colors (angle):"))
        flow_row.addWidget(self.combo_angle_palette)

        layout = QVBoxLayout(self)
        layout.addLayout(mask_row)
        layout.addLayout(video_row)
        layout.addLayout(grid_row)
        layout.addLayout(flow_row)
        layout.addLayout(controls)
        layout.addWidget(self._build_video_area(), 1)
        row = QHBoxLayout()
        row.addWidget(self.status_label, 1)
        layout.addLayout(row)

        self.btn_heatmap.clicked.connect(lambda: self.compute_heatmap(False))
        self.btn_heatmap_masked.clicked.connect(lambda: self.compute_heatmap(True))
        self.btn_vectors.clicked.connect(lambda: self.compute_vectors(False))
        self.btn_vectors_masked.clicked.connect(lambda: self.compute_vectors(True))
        self.btn_particle_vectors.clicked.connect(self.compute_particle_vectors)
        self.btn_show_particle_skeletons.clicked.connect(self.show_particle_skeletons)
        self.btn_export_heatmap.clicked.connect(self.export_heatmap_combined)
        self.btn_export_vectors.clicked.connect(self.export_vectors_combined)
        self.btn_export_particle_vectors.clicked.connect(self.export_particle_vectors_combined)
        self.btn_edit_mask.clicked.connect(self.edit_mask)
        self.btn_clear_mask.clicked.connect(self.clear_custom_mask)
        self.btn_save_masked.clicked.connect(self.save_masked_video)
        self.btn_load_masked.clicked.connect(self.load_masked_video)
        self.combo_grid.currentTextChanged.connect(
            lambda t: [s.setEnabled(t == "Custom") for s in (self.spin_cols, self.spin_rows)])
        self.check_roi.toggled.connect(self.btn_roi.setEnabled)
        self.check_roi.toggled.connect(self._update_roi_label)
        self.btn_roi.clicked.connect(self.select_roi)
        self.btn_track_polymer.clicked.connect(self.track_polymer)

        calib = pixel_size_nm(self.meta, self.stack.shape[1:])
        if calib:
            self.status_label.setText(f"Calibration: {calib[0]:.3f} x {calib[1]:.3f} nm/px")
        else:
            self.status_label.setText("No XY calibration in metadata: magnitude_nm will be empty")























    def eventFilter(self, obj, event):
        if event.type() == QEvent.Resize and obj in (
                getattr(self, "display", None), getattr(self, "video_label", None),
                getattr(self, "masked_label", None)):
            QTimer.singleShot(0, self._rescale_images)
        return super().eventFilter(obj, event)


    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh_display()
        self._show_video_frame(self.video_slider.value())















    


