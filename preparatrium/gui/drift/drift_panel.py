# gui/drift_panel.py
# Panel for visualizing and correcting drift in image stacks.
import json
import os
import sys
import time
from pathlib import Path
from PIL import Image
import numpy as np
import cv2
import matplotlib.pyplot as plt
import io

from PySide6.QtWidgets import (
    QWidget, QLabel, QPushButton, QVBoxLayout,
    QFileDialog, QHBoxLayout, QSlider, QProgressBar,
    QGridLayout, QDialog, QSizePolicy, QSizePolicy, QCheckBox, 
    QComboBox, QDoubleSpinBox, QSpinBox
)
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtCore import Qt, QEvent

from scipy.ndimage import shift as nd_shift

from preparatrium.gui.widgets.wrapped_label import WrappedLabel
from preparatrium.gui.widgets.qimage import frame_to_qimage_safe
from preparatrium.core.annotations import annotate_frame, COLOR_PALETTES
from preparatrium.core.session import get_session_name, default_filename
from preparatrium.gui.widgets.file_dialogs import save_dialog, open_dialog
from preparatrium.gui.styles.app_theme import section_title
from preparatrium.core.drift.masks import sample_mask_otsu, clean_mask
from preparatrium.core.drift.canvas import (
    propagate_mask,
    align_with_auto_canvas,
    crop_to_union_area,
)
from preparatrium.core.drift.ecc import ecc_align_first_global
from preparatrium.core.drift.pipeline import DriftPipeline, initial_ecc_global
from preparatrium.core.drift.optical_flow import crop_to_mask_union, rescale_to_uint8
from preparatrium.core.export.render import display_uint8
from preparatrium.core.export.video import open_xvid_writer, write_export_metadata, write_alpha_png, json_default
from preparatrium.core.io.video import read_avi_frames
from preparatrium.gui.widgets.qimage import numpy_to_qimage_copy
from preparatrium.gui.drift.plot_window import PlotWindow
from preparatrium.gui.drift.drift_loading import DriftLoadingMixin
from preparatrium.gui.drift.drift_preview import DriftPreviewMixin
from preparatrium.gui.drift.drift_trim import DriftTrimMixin
from preparatrium.gui.drift.drift_alignment import DriftAlignmentMixin
from preparatrium.gui.drift.drift_optical_flow import OpticalFlowMixin
from preparatrium.gui.drift.drift_particles import ParticlePickingMixin
from preparatrium.gui.drift.drift_layout import DriftLayoutMixin
from preparatrium.gui.drift.drift_export import DriftExportMixin


# ============================================================
#                   BASIC UTILITIES
# ============================================================




# ============================================================
#                   DRIFT PLOT WINDOW
# ============================================================


# ============================================================
#                   DRIFT WINDOW (FULLY FIXED)
# ============================================================
class DriftWindow(
    DriftLoadingMixin,
    DriftPreviewMixin,
    DriftTrimMixin,
    DriftAlignmentMixin,
    OpticalFlowMixin,
    ParticlePickingMixin,
    DriftLayoutMixin,
    DriftExportMixin,
    QWidget,
):
    def __init__(self, stack=None, meta=None):
        super().__init__()

        # Store incoming data
        self.stack = stack
        self.meta = meta

        # Internal buffers
        self.frames = None
        self.original_frames = None
        self.current_stack = None
        self.current_masks = None
        self.processed_masks = None
        self.processed_drifts = None
        self.tm_frames = None
        self.tm_masks = None
        self.tm_drifts = None
        self.drift_frames = None
        self.drift_masks = None
        self.drift_drifts = None
        self.initial_ecc_frame = None
        self.initial_ecc_masks = None
        self.ecc_frames = None
        self.ecc_masks = None
        self.particle_points = []
        self.particle_radii = []
        self._pending_point = None
        self.particle_drifts = None
        self.particle_confidence = None

        self.setWindowTitle("PreparAtrium – Drift and ECC Alignment")
        self.setMinimumSize(1366, 768)
        self.resize(1536, 1024)

        self._build_widgets()

        self._build_preview_labels()
        grid = self._build_grid()

        self._build_left_column(grid)

        self._build_right_column(grid)


        self._build_apply_layout(grid)

        self._build_connections()

        # ============================================================
        #                   LOAD STACK IF PROVIDED
        # ============================================================
        if self.stack is not None:
            self.reset_and_load_stack(self.stack, self.meta)

    # ============================================================
    #                   VIDEO LOADING and DISPLAY
    # ============================================================

    





    






    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Render again after the layout has its final geometry. This prevents
        # the first frame from using the label's placeholder size.
        self.update_original_frame(self.slider_original.value())
        self.update_current_frame(self.slider_current.value())
        self.update_processed_frame(self.slider_processed.value())








    # ============================================================
    #                   TRIM
    # ============================================================








    # ============================================================
    #                   ECC FIRST PASS
    # ============================================================




    # ============================================================
    #                  TEMPLATE MATCHING
    # ============================================================









    # ============================================================
    #          FINE PARTICLE TRACKING ALIGNMENT (USER POINTS)
    # ============================================================

    def eventFilter(self, obj, event):
        if obj is getattr(self, "label_current", None) and event.type() == QEvent.MouseButtonPress:
            pos = self._canvas_image_coords(event.position())
            if pos is not None:
                self._on_canvas_click(*pos)
            return True
        return super().eventFilter(obj, event)

    def _build_widgets(self):
        # ============================================================
        #                   CREATE ALL WIDGETS
        # ============================================================

        # LOAD controls (kept as before)
        self.btn_load = QPushButton("Load video")
        self.slider_original = QSlider(Qt.Horizontal)
        self.trim_start = QSlider(Qt.Horizontal)
        self.trim_end = QSlider(Qt.Horizontal)
        self.label_trim_start = QLabel("Frame 0")
        self.label_trim_end = QLabel("Frame 0")
        for lbl in (self.label_trim_start, self.label_trim_end):
            lbl.setMinimumWidth(70)
        self.frame_offset = 0  # original index of the first frame kept after trims
        self.btn_trim = QPushButton("Apply trim")
        self.btn_restore = QPushButton("Restore original")

        # ECC / drift controls
        self.btn_align_initial_ecc = QPushButton("Align ECC (first pass)")
        self.slider_initial_ecc = QSlider(Qt.Horizontal)
        self.btn_align_initial_ecc_seq = QPushButton("ECC (sequential)")
        self.btn_align_tm_seq = QPushButton("TM (sequential)")
        self.btn_align_tm = QPushButton("Template Matching")
        self.btn_drift_plot = QPushButton("Show drift (Template Matching drift plot)")
        self.btn_align_particle = QPushButton("Fine particle tracking alignment")
        self.btn_clear_points = QPushButton("Clear points")
        self.spin_point_radius = QSpinBox()
        self.spin_point_radius.setRange(3, 200)
        self.spin_point_radius.setValue(20)
        self.spin_point_radius.setToolTip("Default influence radius (px) used when a point gets no second click")
        self.spin_pt_search = QSpinBox()
        self.spin_pt_search.setRange(3, 200)
        self.spin_pt_search.setValue(15)
        self.spin_pt_minscore = QDoubleSpinBox()
        self.spin_pt_minscore.setRange(0.0, 1.0)
        self.spin_pt_minscore.setSingleStep(0.05)
        self.spin_pt_minscore.setValue(0.5)
        self.btn_accept_preview = QPushButton("Accept preview")
        self.btn_discard_preview = QPushButton("Discard preview")
        self.btn_save_aligned = QPushButton("Save aligned video")
        self.btn_open_kymo = QPushButton("Open Kymograph Panel")
        self.btn_open_movitrack = QPushButton("Go to MoviTrack")
        self.checkbox_overlay = QCheckBox("Overlay timestamp (s)")
        self.checkbox_overlay_frame = QCheckBox("Overlay frame #")
        self.combo_overlay_text_size = QComboBox()
        self.combo_overlay_text_size.addItems(["Small", "Medium", "Large"])
        self.combo_overlay_text_size.setCurrentText("Medium")
        self.combo_overlay_text_color = QComboBox()
        self.combo_overlay_text_color.addItems(["White", "Black", "Yellow", "Cyan", "Red"])
        self.combo_overlay_text_color.setCurrentText("White")
        self.checkbox_scale_bar = QCheckBox("Scale bar (1/5 width)")
        self.checkbox_display_speed = QCheckBox("Display speed")
        self.combo_scale_bar_color = QComboBox()
        self.combo_scale_bar_color.addItems(["White", "Black", "Yellow", "Cyan", "Red"])
        self.combo_scale_bar_color.setCurrentText("White")
        self.combo_color_palette = QComboBox()
        self.combo_color_palette.addItems(["Grayscale", "Viridis", "Plasma", "Turbo", "Hot"])

        # STATUS
        self.progress = QProgressBar()
        self.status_label = WrappedLabel("Status: waiting...")

    def _build_grid(self):
        # ============================================================
        #                   BUILD NEW 2x1 GRID LAYOUT (FIXED)
        # ============================================================

        grid = QGridLayout()
        grid.setSpacing(0)
        grid.setContentsMargins(0, 0, 0, 0)

        # Two columns: left = controls, right = videos
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 3)
        grid.setRowStretch(0, 1)
        return grid

    def _build_apply_layout(self, grid):
        # ------------------------------------------------------------
        # APPLY LAYOUT TO MAIN WINDOW
        # ------------------------------------------------------------

        main_container = QVBoxLayout()
        main_container.setContentsMargins(0, 0, 0, 0)
        main_container.setSpacing(0)
        main_container.addLayout(grid, 1)

        self.setLayout(main_container)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def _build_connections(self):
        # ============================================================
        #                   CONNECT SIGNALS
        # ============================================================
        self.btn_align_initial_ecc_seq.clicked.connect(self.align_initial_ecc_sequential)
        self.btn_align_tm_seq.clicked.connect(self.align_template_matching_sequential)

        # Connect Template Matching once during initialization.
        self.btn_align_tm.clicked.connect(self.align_template_matching)

        # Slider -> Template Matching viewer.
        self.slider_current.valueChanged.connect(self.update_current_frame)
        self.slider_processed.valueChanged.connect(self.update_processed_frame)

        # Drift plot (uses tm_drifts).
        self.btn_drift_plot.clicked.connect(self.show_drift)

        # Connect the remaining pipeline controls.
        self.btn_load.clicked.connect(self.load_video)
        self.slider_original.valueChanged.connect(self.update_original_frame)

        self.btn_trim.clicked.connect(self.apply_trim)
        self.trim_start.valueChanged.connect(self._on_trim_start_changed)
        self.trim_end.valueChanged.connect(self._on_trim_end_changed)
        self.btn_restore.clicked.connect(self.restore_original)

        self.btn_align_initial_ecc.clicked.connect(self.align_initial_ecc)
        self.btn_align_particle.clicked.connect(self.align_particle_tracking)
        self.btn_clear_points.clicked.connect(self.clear_particle_points)
        self.label_current.installEventFilter(self)
        self.btn_accept_preview.clicked.connect(self.accept_preview)
        self.btn_discard_preview.clicked.connect(self.discard_preview)
        self.btn_save_aligned.clicked.connect(self.save_fine_aligned_video)
        self.btn_open_kymo.clicked.connect(self.open_kymo_panel)
        self.btn_open_movitrack.clicked.connect(self.open_movitrack)
        for control in (self.checkbox_overlay, self.checkbox_overlay_frame, self.checkbox_scale_bar):
            control.toggled.connect(self._refresh_annotation_previews)
        self.combo_overlay_text_size.currentTextChanged.connect(self._refresh_annotation_previews)
        self.combo_overlay_text_color.currentTextChanged.connect(self._refresh_annotation_previews)
        self.combo_scale_bar_color.currentTextChanged.connect(self._refresh_annotation_previews)
        self.combo_color_palette.currentTextChanged.connect(self._refresh_annotation_previews)









    
# ============================================================
#                   MAIN ENTRY POINT
# ============================================================

#if __name__ == "__main__":
#    app = QApplication(sys.argv)
#    win = MainWindow()
#    win.show()
#    sys.exit(app.exec())