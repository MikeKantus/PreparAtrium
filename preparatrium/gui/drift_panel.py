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
from preparatrium.core.drift.pipeline import DriftPipeline


# ============================================================
#                   BASIC UTILITIES
# ============================================================

def read_avi_frames(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frames.append(gray)
    cap.release()
    return np.array(frames)


def numpy_to_qimage(frame):
    """
    Safely convert a 2D NumPy array (grayscale) to QImage.
    Use arr.strides[0] as bytes_per_line, ensure contiguity, and return a copy.
    """
    import numpy as np
    from PySide6.QtGui import QImage

    arr = np.asarray(frame)
    if arr.ndim != 2:
        raise ValueError("numpy_to_qimage: frame must be 2D grayscale")

    # Normalize unless the array is already uint8.
    if arr.dtype != np.uint8:
        a = arr.astype(np.float32)
        a = a - np.nanmin(a)
        rng = np.nanmax(a)
        if rng == 0 or np.isnan(rng):
            rng = 1.0
        arr = (a / rng * 255.0).astype(np.uint8)

    if not arr.flags['C_CONTIGUOUS']:
        arr = np.ascontiguousarray(arr)

    h, w = arr.shape
    bytes_per_line = arr.strides[0]
    qimg = QImage(arr.data, w, h, bytes_per_line, QImage.Format_Grayscale8)
    return qimg.copy()

# ============================================================
#                   DRIFT PLOT WINDOW
# ============================================================

class PlotWindow(QDialog):
    def __init__(self, drifts, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Drift plot")
        self.resize(600, 400)

        # Create a Matplotlib figure and render it into a PNG buffer.
        fig, ax = plt.subplots()
        ax.plot(drifts[:, 1], label="dx")
        ax.plot(drifts[:, 0], label="dy")
        ax.set_xlabel("Frame")
        ax.set_ylabel("Drift (pixels)")
        ax.legend()
        fig.tight_layout()

        buf = io.BytesIO()
        fig.canvas.print_png(buf)
        buf.seek(0)
        img = QImage.fromData(buf.getvalue())
        pix = QPixmap.fromImage(img)

        # Show the plot in a QLabel inside a QDialog (without plt.show()).
        label = QLabel(self)
        label.setPixmap(pix.scaled(self.width(), self.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

        layout = QVBoxLayout(self)
        layout.addWidget(label)
        self.setLayout(layout)

        # Close the Matplotlib figure to release memory.
        plt.close(fig)

# ============================================================
#                   DRIFT WINDOW (FULLY FIXED)
# ============================================================
class DriftWindow(QWidget):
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

        # ============================================================
        #                   PREVIEW LABELS (size policy + minimums)
        # ============================================================
        from PySide6.QtWidgets import QSizePolicy

        self.label_original = QLabel("Original video not loaded")
        self.label_original.setAlignment(Qt.AlignCenter)
        self.label_original.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.label_original.setMinimumSize(0, 0)
        self.label_original.setScaledContents(False)

        self.label_current = QLabel("Current stack not available")
        self.label_current.setAlignment(Qt.AlignCenter)
        self.label_current.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.label_current.setMinimumSize(0, 0)
        self.label_current.setScaledContents(False)
        self.slider_current = QSlider(Qt.Horizontal)
        self.slider_current.setMaximum(0)

        self.label_processed = QLabel("Processed stack not available")
        self.label_processed.setAlignment(Qt.AlignCenter)
        self.label_processed.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.label_processed.setMinimumSize(0, 0)
        self.label_processed.setScaledContents(False)
        self.slider_processed = QSlider(Qt.Horizontal)
        self.slider_processed.setMaximum(0)

        self.label_initial_ecc = self.label_processed
        self.label_drift = self.label_processed
        self.label_fine_ecc = self.label_processed
        self.slider_initial_ecc = self.slider_processed
        self.slider_drift = self.slider_processed
        self.slider_fine_ecc = self.slider_processed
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

        # ------------------------------------------------------------
        # LEFT COLUMN — ALL CONTROLS
        # ------------------------------------------------------------

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(16)

        # LOAD + TRIM CONTROLS
        load_trim_box = QVBoxLayout()
        load_trim_box.setSpacing(10)
        load_trim_box.addWidget(self.btn_load)

        trim_start_row = QHBoxLayout()
        trim_start_row.addWidget(QLabel("Start"))
        trim_start_row.addWidget(self.trim_start, 1)
        trim_start_row.addWidget(self.label_trim_start)
        load_trim_box.addLayout(trim_start_row)

        trim_end_row = QHBoxLayout()
        trim_end_row.addWidget(QLabel("End"))
        trim_end_row.addWidget(self.trim_end, 1)
        trim_end_row.addWidget(self.label_trim_end)
        load_trim_box.addLayout(trim_end_row)

        trim_buttons_row = QHBoxLayout()
        trim_buttons_row.addWidget(self.btn_trim)
        trim_buttons_row.addWidget(self.btn_restore)
        load_trim_box.addLayout(trim_buttons_row)

        left_layout.addLayout(load_trim_box)

        # PROCESSING CONTROLS (ECC, TM, etc.)
        processing_box = QVBoxLayout()
        processing_box.setSpacing(12)
        processing_box.addWidget(section_title("Processing controls"))

        processing_buttons = [
            self.btn_align_initial_ecc, self.btn_align_initial_ecc_seq,
            self.btn_align_tm, self.btn_align_tm_seq, self.btn_drift_plot,
            self.btn_align_particle, self.btn_clear_points, self.btn_accept_preview,
            self.btn_discard_preview, self.btn_save_aligned,
            self.btn_open_kymo, self.btn_open_movitrack,
        ]

        controls_grid = QGridLayout()
        controls_grid.setHorizontalSpacing(10)
        controls_grid.setVerticalSpacing(10)
        for index, button in enumerate(processing_buttons):
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            controls_grid.addWidget(button, index // 2, index % 2)

        processing_box.addLayout(controls_grid)

        particle_box = QVBoxLayout()
        particle_box.addWidget(QLabel(
            "Fine particle tracking: click a point on the current video, then click again "
            "to set its influence area. Add more points; their mean motion corrects the drift."))
        pt_row2 = QHBoxLayout()
        pt_row2.addWidget(QLabel("Default radius (px):"))
        pt_row2.addWidget(self.spin_point_radius)
        pt_row2.addWidget(QLabel("Search (px):"))
        pt_row2.addWidget(self.spin_pt_search)
        pt_row2.addWidget(QLabel("Min score:"))
        pt_row2.addWidget(self.spin_pt_minscore)
        particle_box.addLayout(pt_row2)
        processing_box.addLayout(particle_box)

        # Annotation controls
        annotation_layout = QGridLayout()
        annotation_layout.setHorizontalSpacing(10)
        annotation_layout.setVerticalSpacing(8)
        annotation_layout.addWidget(self.checkbox_overlay, 0, 0)
        annotation_layout.addWidget(self.checkbox_overlay_frame, 0, 1)
        annotation_layout.addWidget(QLabel("Text size"), 1, 0)
        annotation_layout.addWidget(self.combo_overlay_text_size, 1, 1)
        annotation_layout.addWidget(QLabel("Text color"), 2, 0)
        annotation_layout.addWidget(self.combo_overlay_text_color, 2, 1)
        annotation_layout.addWidget(self.checkbox_scale_bar, 3, 0)
        annotation_layout.addWidget(self.checkbox_display_speed, 3, 1)
        annotation_layout.addWidget(QLabel("Scale bar color"), 4, 0)
        annotation_layout.addWidget(self.combo_scale_bar_color, 4, 1)
        annotation_layout.addWidget(QLabel("Video palette"), 5, 0)
        annotation_layout.addWidget(self.combo_color_palette, 5, 1)

        processing_box.addLayout(annotation_layout)
        left_layout.addLayout(processing_box)

        # Progress + Status
        left_layout.addWidget(self.progress)
        left_layout.addWidget(self.status_label)

        grid.addWidget(left_panel, 0, 0)

        # ------------------------------------------------------------
        # RIGHT COLUMN — VIDEOS STACKED VERTICALLY
        # ------------------------------------------------------------

        right_panel = QWidget()
        right_panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        # CURRENT STACK PANEL
        title_current = section_title("Current stack")
        title_current.setAlignment(Qt.AlignCenter)

        current_panel = QWidget()
        
        current_v = QVBoxLayout(current_panel)
        current_v.setSpacing(0)
        current_v.setContentsMargins(0, 0, 0, 0)
        current_v.addWidget(title_current)
        current_v.addWidget(self.label_current)
        current_v.setStretch(1, 1)

        slider_row_current = QHBoxLayout()
        slider_row_current.addWidget(self.slider_current)
        current_v.addLayout(slider_row_current)

        right_layout.addWidget(current_panel)
        right_layout.setStretch(0, 1)

        # PROCESSED STACK PANEL
        title_processed = section_title("Processed stack preview")
        title_processed.setAlignment(Qt.AlignCenter)

        processed_panel = QWidget()
        
        processed_v = QVBoxLayout(processed_panel)
        processed_v.setSpacing(0)
        processed_v.setContentsMargins(0, 0, 0, 0)
        processed_v.addWidget(title_processed)
        processed_v.addWidget(self.label_processed)
        processed_v.setStretch(1, 1)

        slider_row_processed = QHBoxLayout()
        slider_row_processed.addWidget(self.slider_processed)
        processed_v.addLayout(slider_row_processed)

        right_layout.addWidget(processed_panel)
        right_layout.setStretch(1, 1)

        grid.addWidget(right_panel, 0, 1)
        grid.setRowStretch(0, 1)
        grid.setColumnStretch(1, 10)


        # ------------------------------------------------------------
        # APPLY LAYOUT TO MAIN WINDOW
        # ------------------------------------------------------------

        main_container = QVBoxLayout()
        main_container.setContentsMargins(0, 0, 0, 0)
        main_container.setSpacing(0)
        main_container.addLayout(grid, 1)

        self.setLayout(main_container)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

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
        #                   LOAD STACK IF PROVIDED
        # ============================================================
        if self.stack is not None:
            self.reset_and_load_stack(self.stack, self.meta)

    # ============================================================
    #                   VIDEO LOADING and DISPLAY
    # ============================================================

    def reset_and_load_stack(self, stack, meta=None):
        """Resets all internal drift state and loads a new stack."""
        self.stack = np.asarray(stack).copy()
        self.meta = dict(meta) if meta is not None else {}

        self.frames = self.stack.copy()
        self.original_frames = self.frames.copy()
        self.current_stack = self.frames.copy()
        self.current_masks = None
        self.frame_offset = 0

        # Clear all previews and calculated drift results
        self.processed_stack = None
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

        self.slider_original.setMaximum(len(self.frames) - 1)
        self.slider_current.setMaximum(len(self.current_stack) - 1)
        self.slider_drift.setMaximum(0)
        self.slider_fine_ecc.setMaximum(0)
        self.slider_processed.setMaximum(0)

        self.trim_start.setMaximum(len(self.frames) - 1)
        self.trim_start.setValue(0)
        self.trim_end.setMaximum(len(self.frames) - 1)
        self.trim_end.setValue(len(self.frames) - 1)
        self._update_trim_labels()

        self.update_original_frame(0)
        self.update_current_frame(0)
        self.label_processed.clear()
        self.label_processed.setText("Processed stack not available")
        self.status_label.setText(f"Video reset & loaded from AFMLoader: {len(self.frames)} frames")
    
    def _default_name_from_source(self, suffix):
        """Generate default filename based on the original source filename."""
        name = get_session_name()
        if name:
            return default_filename("", suffix)
        name = self.meta.get("source_filename")
        if name:
            base = os.path.splitext(name)[0]
            return f"{base}{suffix}"
        return f"output{suffix}"

    def open_kymo_panel(self):
        if self.current_stack is None:
            self.status_label.setText("No current stack available")
            return

        from preparatrium.gui.kymo_panel import KymoPanel
        self.kymo_window = KymoPanel(stack=self.current_stack, meta=self.meta)
        self.kymo_window.show()


    def open_movitrack(self):
        if self.current_stack is None:
            self.status_label.setText("No current stack available")
            return

        from preparatrium.gui.movitrack_window import MoviTrackWindow
        self.movitrack_window = MoviTrackWindow(stack=self.current_stack, meta=self.meta)
        self.movitrack_window.show()

    def load_video(self):
        path = open_dialog(
            self, "drift_load_video", "Select video", "", "AVI Files (*.avi)"
        )[0]
        if not path:
            return

        # -------------------------
        # Load video frames
        # -------------------------
        self.frames = read_avi_frames(path)
        self.original_frames = self.frames.copy()
        self.current_stack = self.frames.copy()
        self.current_masks = None
        self.frame_offset = 0
        self.processed_stack = None
        self.tm_drifts = None

        # -------------------------
        # Try to load metadata JSON
        # -------------------------
        metadata_path = os.path.splitext(path)[0] + "_metadata.json"
        if os.path.exists(metadata_path):
            try:
                with open(metadata_path, "r", encoding="utf-8") as f:
                    self.meta = json.load(f)
                self.status_label.setText(
                    f"Video loaded ({len(self.frames)} frames) + metadata"
                )
            except Exception as e:
                self.meta = {}
                self.status_label.setText(
                    f"Video loaded ({len(self.frames)} frames), but metadata failed: {e}"
                )
        else:
            # No metadata file found
            self.meta = {}
            self.status_label.setText(
                f"Video loaded ({len(self.frames)} frames), no metadata file found"
            )

        # -------------------------
        # Update UI sliders
        # -------------------------
        self.slider_original.setMaximum(len(self.frames) - 1)
        self.slider_current.setMaximum(len(self.current_stack) - 1)
        self.slider_drift.setMaximum(0)
        self.slider_fine_ecc.setMaximum(0)
        self.slider_processed.setMaximum(0)

        self.trim_start.setMaximum(len(self.frames) - 1)
        self.trim_end.setMaximum(len(self.frames) - 1)
        self.trim_start.setValue(0)
        self.trim_end.setValue(len(self.frames) - 1)
        self._update_trim_labels()

        # -------------------------
        # Update preview frames
        # -------------------------
        self.update_original_frame(0)
        self.update_current_frame(0)
        self.label_processed.setText("Processed stack not available")

    
    def update_original_frame(self, idx):
        if self.frames is None:
            return
        idx = max(0, min(idx, len(self.frames) - 1))
        frame = self.frames[idx]

        # Convert safely to QImage using frame_to_qimage_safe when available.
        try:
            # Use the local helper only as a fallback.
            from preparatrium.gui.widgets.qimage import frame_to_qimage_safe
            qimg = frame_to_qimage_safe(frame)
        except Exception:
            # Simple fallback: ensure uint8 and contiguous storage.
            import numpy as np
            arr = np.asarray(frame)
            if arr.dtype != np.uint8:
                a = arr.astype(np.float32)
                a = a - np.nanmin(a)
                rng = np.nanmax(a) or 1.0
                arr = (a / rng * 255.0).astype(np.uint8)
            if not arr.flags['C_CONTIGUOUS']:
                arr = np.ascontiguousarray(arr)
            from PySide6.QtGui import QImage
            h, w = arr.shape
            bytes_per_line = arr.strides[0]
            qimg = QImage(arr.data, w, h, bytes_per_line, QImage.Format_Grayscale8).copy()

        pix = QPixmap.fromImage(qimg)

        # Usar label_original (no label_preview)
        if hasattr(self, "label_original") and self.label_original is not None:
            target_w = max(1, self.label_original.width())
            target_h = max(1, self.label_original.height())
            self.label_original.setPixmap(pix.scaled(target_w, target_h, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            # Fallback if label_original does not exist.
            if hasattr(self, "label_drift") and self.label_drift is not None:
                target_w = max(1, self.label_drift.width())
                target_h = max(1, self.label_drift.height())
                self.label_drift.setPixmap(pix.scaled(target_w, target_h, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _display_stack_frame(self, stack, idx, label, mask_stack=None):
        if stack is None or len(stack) == 0:
            return
        idx = max(0, min(int(idx), len(stack) - 1))
        display = np.asarray(stack[idx]).copy()
        valid = None
        if mask_stack is not None and idx < len(mask_stack):
            valid = np.asarray(mask_stack[idx]) != 0
        elif (self.current_masks is not None and stack is self.current_stack
              and idx < len(self.current_masks)):
            valid = self.current_masks[idx]
        annotated = self._annotate_frame(display, idx, (max(1, label.width()), max(1, label.height())),
                                         valid_mask=valid)
        rgb = np.ascontiguousarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg)
        pix = pix.scaled(max(1, label.width()), max(1, label.height()),
                         Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(pix)

    def _raw_frame(self, frame, index, target_size=None, valid_mask=None):
        """Return a normalized BGR frame without any overlays."""
        arr = np.asarray(frame, dtype=float)
        if arr.ndim != 2:
            raise ValueError("Frame must be 2D grayscale")
        
        finite = np.isfinite(arr)
        metadata = self.meta or {}
        display_min = metadata.get("z_display_min_nm")
        display_max = metadata.get("z_display_max_nm")
        try:
            low = float(display_min)
            high = float(display_max)
            use_global_z_scale = np.isfinite(low) and np.isfinite(high) and high > low
        except (TypeError, ValueError):
            use_global_z_scale = False
        if not use_global_z_scale and finite.any():
            low, high = np.percentile(arr[finite], [0.5, 99.5])
            if high <= low:
                low, high = float(np.min(arr[finite])), float(np.max(arr[finite]))
        elif not use_global_z_scale:
            low, high = 0.0, 1.0
        if high <= low:
            high = low + 1.0
        
        image = np.nan_to_num(arr, nan=low, posinf=high, neginf=low)
        image = np.clip((image - low) * 255.0 / (high - low), 0, 255).astype(np.uint8)
        
        if valid_mask is not None:
            valid = np.asarray(valid_mask, dtype=bool)
            if valid.shape == image.shape:
                image[~valid] = 0
        
        native_h, native_w = image.shape
        palette = COLOR_PALETTES.get(self.combo_color_palette.currentText())
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if palette is None else cv2.applyColorMap(image, palette)
        
        if target_size:
            tw, th = target_size
            scale = min(tw / native_w, th / native_h)
            scale = max(scale, 0.05)
            out_w = max(1, int(round(native_w * scale)))
            out_h = max(1, int(round(native_h * scale)))
            if (out_w, out_h) != (native_w, native_h):
                interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
                bgr = cv2.resize(bgr, (out_w, out_h), interpolation=interp)
        
        return bgr

    def _annotate_frame(self, frame, index, target_size=None, layout_out=None, valid_mask=None):
        # Overlays show the original frame number, also after trimming.
        index += self.frame_offset
        return annotate_frame(
            frame, index, self.meta,
            valid_mask=valid_mask,
            show_timestamp=self.checkbox_overlay.isChecked(),
            show_frame_number=self.checkbox_overlay_frame.isChecked(),
            text_size=self.combo_overlay_text_size.currentText(),
            text_color=self.combo_overlay_text_color.currentText(),
            show_scale_bar=self.checkbox_scale_bar.isChecked(),
            scale_bar_color=self.combo_scale_bar_color.currentText(),
            color_palette=self.combo_color_palette.currentText(),
            target_size=target_size,
            layout_out=layout_out,
            show_speed=self.checkbox_display_speed.isChecked(),
        )

    def _save_alpha_frames(self, folder, frames, masks):
        """PNG sequence (BGRA) where the alignment padding is transparent.

        AVI cannot carry an alpha channel, so transparency is delivered as PNG frames.
        """
        folder.mkdir(parents=True, exist_ok=True)
        for index, frame in enumerate(frames):
            layout = {}
            bgr = self._annotate_frame(frame, index, (1024, 1024), layout_out=layout,
                                       valid_mask=masks[index])
            alpha = np.full(bgr.shape[:2], 255, dtype=np.uint8)
            x, y, w, h = layout["img_x"], layout["img_y"], layout["img_w"], layout["img_h"]
            m = cv2.resize(masks[index].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            alpha[y:y + h, x:x + w] = m * 255
            if not cv2.imwrite(str(folder / f"frame_{index:05d}.png"), np.dstack((bgr, alpha))):
                raise OSError(f"Could not write frame {index} to {folder}")

    def _refresh_annotation_previews(self, *_):
        self.update_current_frame()
        self.update_processed_frame()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Render again after the layout has its final geometry. This prevents
        # the first frame from using the label's placeholder size.
        self.update_original_frame(self.slider_original.value())
        self.update_current_frame(self.slider_current.value())
        self.update_processed_frame(self.slider_processed.value())

    def update_current_frame(self, idx=None):
        if idx is None:
            idx = self.slider_current.value()
        self._display_stack_frame(self.current_stack, idx, self.label_current)
        self._draw_point_markers()

    def update_processed_frame(self, idx=None):
        if idx is None:
            idx = self.slider_processed.value()
        # Masks are processing metadata, not a display overlay. Showing them
        # here makes the preview look like a binary/static mask instead of a video.
        self._display_stack_frame(self.processed_stack, idx, self.label_processed,
                                  mask_stack=self.processed_masks)

    def _set_processed_stack(self, stack, masks=None, drifts=None):
        self.processed_stack = np.asarray(stack).copy()
        self.processed_masks = masks
        self.processed_drifts = drifts
        self.slider_processed.setMaximum(max(0, len(self.processed_stack) - 1))
        self.slider_processed.setValue(0)
        self.update_processed_frame(0)

    def accept_preview(self):
        if self.processed_stack is None:
            self.status_label.setText("No processed preview to accept")
            return
        accepted_stack = self.processed_stack
        accepted_masks = self.processed_masks
        if accepted_masks is not None and len(accepted_masks) == len(accepted_stack):
            try:
                accepted_stack, accepted_masks = crop_to_union_area(accepted_stack, accepted_masks)
            except (ValueError, IndexError):
                # Keep the full preview if no valid coverage region exists.
                accepted_stack = self.processed_stack.copy()
                accepted_masks = None

        self.current_stack = np.asarray(accepted_stack).copy()
        self.current_masks = None if accepted_masks is None else np.asarray(accepted_masks, dtype=bool).copy()
        self.slider_current.setMaximum(len(self.current_stack) - 1)
        self.slider_current.setValue(0)
        self.update_current_frame(0)
        self.processed_stack = None
        self.processed_masks = None
        self.processed_drifts = None
        self.slider_processed.setMaximum(0)
        self.label_processed.clear()
        self.label_processed.setText("Processed stack not available")
        self.status_label.setText("Preview accepted as current stack")

    def discard_preview(self):
        if self.processed_drifts is not None:
            self.tm_drifts = None
        self.processed_stack = None
        self.processed_masks = None
        self.processed_drifts = None
        self.slider_processed.setMaximum(0)
        self.label_processed.clear()
        self.label_processed.setText("Processed stack not available")
        self.status_label.setText("Preview discarded")



    # ============================================================
    #                   TRIM
    # ============================================================

    def _reset_trim_sliders(self):
        last = len(self.frames) - 1
        self.trim_start.setMaximum(last)
        self.trim_end.setMaximum(last)
        self.trim_start.setValue(0)
        self.trim_end.setValue(last)
        self._update_trim_labels()

    def _update_trim_labels(self):
        self.label_trim_start.setText(f"Frame {self.frame_offset + self.trim_start.value()}")
        self.label_trim_end.setText(f"Frame {self.frame_offset + self.trim_end.value()}")

    def _on_trim_start_changed(self, value):
        if value > self.trim_end.value():
            self.trim_end.setValue(value)
        self._update_trim_labels()

    def _on_trim_end_changed(self, value):
        if value < self.trim_start.value():
            self.trim_start.setValue(value)
        self._update_trim_labels()

    def apply_trim(self):
        if self.frames is None:
            return
        s = self.trim_start.value()
        e = self.trim_end.value()
        first, last = self.frame_offset + s, self.frame_offset + e
        self.frames = self.frames[s:e+1]
        self.frame_offset = first
        self.current_stack = self.frames.copy()
        self.current_masks = None
        self.processed_stack = None
        self.processed_masks = None
        self.processed_drifts = None
        self.tm_drifts = None
        self.slider_original.setMaximum(len(self.frames) - 1)
        self.slider_current.setMaximum(len(self.current_stack) - 1)
        self.slider_processed.setMaximum(0)
        self._reset_trim_sliders()
        self.update_original_frame(0)
        self.update_current_frame(0)
        self.label_processed.setText("Processed stack not available")
        self.status_label.setText(f"Trim applied: {first} → {last}")

    def restore_original(self):
        if self.original_frames is None:
            return
        self.frames = self.original_frames.copy()
        self.frame_offset = 0
        self.current_stack = self.frames.copy()
        self.current_masks = None
        self.processed_stack = None
        self.processed_masks = None
        self.processed_drifts = None
        self.tm_drifts = None
        self.slider_original.setMaximum(len(self.frames) - 1)
        self.slider_current.setMaximum(len(self.current_stack) - 1)
        self.slider_processed.setMaximum(0)
        self._reset_trim_sliders()
        self.update_original_frame(0)
        self.update_current_frame(0)
        self.label_processed.setText("Processed stack not available")
        self.status_label.setText("Original video restored")

    # ============================================================
    #                  UPDATE PROGRESS
    # ============================================================
    def update_progress(self, pct, remaining):
            self.progress.setValue(pct)
            self.status_label.setText(
                f"{pct}% completed — Estimated remaining time: {remaining:.1f} s"
            )

    # ============================================================
    #                   ECC FIRST PASS
    # ============================================================

    def align_initial_ecc(self):
        if self.current_stack is None:
            self.status_label.setText("Load a video first")
            return

        self.status_label.setText("Aligning ECC (first pass)...")
        self.progress.setValue(0)
        self.tm_drifts = None

        # 1. Mask from first ORIGINAL frame
        mask0 = sample_mask_otsu(self.current_stack[0])
        mask0 = clean_mask(mask0)

        # 2. No drift yet → drift is zero
        zero_drifts = np.zeros((len(self.current_stack), 2), dtype=float)

        # 3. ECC alignment with mask (MoviTrack pattern)
        ecc_frames, ecc_masks_raw, ecc_transforms, H_pad, W_pad = ecc_align_first_global(
            self.current_stack, np.stack([mask0]*len(self.current_stack), axis=0)
        )

        # 4. Propagate mask through ECC transforms
        mask_ecc = propagate_mask(
            mask0,
            zero_drifts,
            ecc_transforms,
            H_pad=H_pad,
            W_pad=W_pad
        )

        # 5. Auto-crop to the area valid in every frame
        valid_masks = ecc_masks_raw
        try:
            ecc_frames, valid_masks = crop_to_union_area(ecc_frames, valid_masks)
        except ValueError:
            self.status_label.setText("ECC produced no valid frame coverage")
            return

        # 6. Save results
        self.initial_ecc_frame = ecc_frames
        self.initial_ecc_masks = valid_masks
        self._set_processed_stack(ecc_frames, valid_masks)

        self.status_label.setText("Initial ECC completed")
        self.progress.setValue(100)


    # This function must remain at class indentation.
    def update_initial_ecc_frame(self, idx):
        if self.initial_ecc_frame is None:
            return
        idx = max(0, min(idx, len(self.initial_ecc_frame) - 1))
        frame = self.initial_ecc_frame[idx]

        try:
            qimg = frame_to_qimage_safe(frame)
        except Exception:
            qimg = numpy_to_qimage(frame)

        pix = QPixmap.fromImage(qimg)
        if hasattr(self, "label_initial_ecc") and self.label_initial_ecc is not None:
            target_w = max(1, self.label_initial_ecc.width())
            target_h = max(1, self.label_initial_ecc.height())
            self.label_initial_ecc.setPixmap(
                pix.scaled(target_w, target_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )
    def align_initial_ecc_sequential(self):
        if self.current_stack is None:
            self.status_label.setText("Load a video first")
            return

        from preparatrium.core.drift.pipeline import DriftPipeline
        self.tm_drifts = None
        pipeline = DriftPipeline(self.current_stack)

        ecc_frames, ecc_masks, transforms, H_pad, W_pad = pipeline.run_ecc1_sequential()
        try:
            ecc_frames, ecc_masks = crop_to_union_area(ecc_frames, ecc_masks)
        except ValueError:
            self.status_label.setText("Sequential ECC produced no valid frame coverage")
            return

        self.initial_ecc_frame = ecc_frames
        self.initial_ecc_masks = ecc_masks
        self._set_processed_stack(ecc_frames, ecc_masks)

        self.status_label.setText("Sequential ECC completed")

    # ============================================================
    #                  TEMPLATE MATCHING
    # ============================================================

    def align_template_matching(self):
        if self.current_stack is None:
            self.status_label.setText("Load a video first")
            return

        self.status_label.setText("Aligning drift (Template Matching)...")
        self.progress.setValue(0)

        from preparatrium.core.drift.pipeline import DriftPipeline
        pipeline = DriftPipeline(self.current_stack)

        aligned, masks, drifts, conf = pipeline.run_tm_global(self.current_stack)

        # Save results
        self.tm_frames = aligned
        self.tm_masks = masks
        self.tm_drifts = drifts
        self.tm_confidence = conf

        # Smooth drift
        drifts_smooth, segments = DriftPipeline.process_tm_drifts(drifts, conf)
        self.tm_drifts = drifts_smooth
        self.tm_segments = segments

        # Update UI
        self._set_processed_stack(aligned, masks, drifts)

        self.status_label.setText("Template Matching completed")
        self.progress.setValue(100)

    def align_template_matching_sequential(self):
        if self.current_stack is None:
            self.status_label.setText("Load a video first")
            return

        from preparatrium.core.drift.pipeline import DriftPipeline
        pipeline = DriftPipeline(self.current_stack)

        aligned, masks, drifts, conf = pipeline.run_tm_sequential(self.current_stack)

        self.tm_frames = aligned
        self.tm_masks = masks
        self.tm_drifts = drifts
        self.tm_confidence = conf

        self._set_processed_stack(aligned, masks, drifts)

        self.status_label.setText("Sequential TM completed")

    def update_template_matching_frame(self, idx=None):
        """
        Show frame idx from self.tm_frames in self.label_drift,
        using self.tm_masks to mark areas outside the field of view.
        """
        if self.tm_frames is None:
            return

        if idx is None:
            try:
                idx = int(self.slider_drift.value())
            except Exception:
                idx = 0

        idx = max(0, min(idx, len(self.tm_frames) - 1))
        frame = self.tm_frames[idx]

        mask = None
        if self.tm_masks is not None and idx < len(self.tm_masks):
            mask = self.tm_masks[idx]

        display = np.asarray(frame).copy()
        if mask is not None:
            try:
                display[mask == 0] = 255
            except Exception:
                pass

        try:
            qimg = frame_to_qimage_safe(display)
        except Exception:
            qimg = numpy_to_qimage(display)

        pix = QPixmap.fromImage(qimg)

        target_w = max(1, self.label_drift.width())
        target_h = max(1, self.label_drift.height())
        self.label_drift.setPixmap(
            pix.scaled(target_w, target_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )

    def finish_optical_flow(self, aligned, masks, drifts):
        """
        Handle completion of the drift worker.
        Store results, crop using the mask, and update the UI safely.
        """
            # Store results.
        self.drift_drifts = drifts
        self.drift_frames = aligned
        self.drift_masks = masks

        # Exit if no frames were produced.
        if self.drift_frames is None or len(self.drift_frames) == 0:
            self.status_label.setText("Optical Flow produced no frames")
            self.progress.setValue(100)
            return

        # Union masks and crop once.
        try:
            mask_union = np.max(self.drift_masks, axis=0)
            ys, xs = np.where(mask_union > 0)
            if len(ys) > 0 and len(xs) > 0:
                ymin, ymax = ys.min(), ys.max()
                xmin, xmax = xs.min(), xs.max()
                self.drift_frames = self.drift_frames[:, ymin:ymax+1, xmin:xmax+1]
                self.drift_masks = self.drift_masks[:, ymin:ymax+1, xmin:xmax+1]
        except Exception:
            # Continue without cropping if mask processing fails.
            pass

        # Normalize to uint8 and ensure contiguous storage.
        try:
            arr = np.asarray(self.drift_frames)
            if arr.dtype != np.uint8:
                a = arr.astype(np.float32)
                a = a - np.nanmin(a)
                rng = np.nanmax(a)
                if rng == 0 or np.isnan(rng):
                    rng = 1.0
                arr = (a / rng * 255.0).astype(np.uint8)
            if not arr.flags['C_CONTIGUOUS']:
                arr = np.ascontiguousarray(arr)
            self.drift_frames = arr
        except Exception:
            # Leave frames unchanged and rely on the display fallback.
            pass

        # Update the slider and show the first frame.
        n = len(self.drift_frames)
        self.slider_drift.setMaximum(max(0, n - 1))
        self.slider_drift.setEnabled(n > 1)

        # Force an update of frame 0 using the robust display function.
        try:
            self.update_optical_flow_frame(0)
        except Exception:
            # Fallback: display the first frame manually.
            try:
                frame = self.drift_frames[0]
                try:
                    qimg = frame_to_qimage_safe(frame)
                except Exception:
                    qimg = numpy_to_qimage(frame.astype(np.uint8))
                pix = QPixmap.fromImage(qimg)
                if hasattr(self, "label_drift") and self.label_drift is not None:
                    target_w = max(1, self.label_drift.width())
                    target_h = max(1, self.label_drift.height())
                    self.label_drift.setPixmap(pix.scaled(target_w, target_h, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            except Exception:
                pass

        self.status_label.setText("Optical Flow alignment completed")
        self.progress.setValue(100)


    def update_optical_flow_frame(self, idx=None):
        """
        Safely display frame idx from drift_frames.
        If idx is None, read the value from slider_drift.
        """
        import numpy as np
        from PySide6.QtGui import QImage

        # Determine the frame index.
        if idx is None:
            if hasattr(self, "slider_drift"):
                try:
                    idx = int(self.slider_drift.value())
                except Exception:
                    idx = 0
            else:
                idx = 0

        # Select the available frame array safely.
        frames = None
        for name in ("drift_frames", "ecc_frames", "frames", "stack"):
            candidate = getattr(self, name, None)
            if candidate is not None:
                frames = candidate
                break

        if frames is None:
            return
        try:
            if len(frames) == 0:
                return
        except Exception:
            pass

        idx = max(0, min(int(idx), len(frames) - 1))
        frame = frames[idx]
        if frame is None:
            return

        # Get a mask if one exists.
        mask = None
        if hasattr(self, "drift_masks") and self.drift_masks is not None:
            try:
                if idx < len(self.drift_masks):
                    mask = self.drift_masks[idx]
            except Exception:
                mask = None

        # Prepare a display copy without modifying the source frame.
        display = np.asarray(frame).copy()
        if mask is not None:
            try:
                display[mask == 0] = 255
            except Exception:
                pass

        # Convert safely to QImage.
        try:
            qimg = frame_to_qimage_safe(display)
        except Exception:
            arr = np.asarray(display)
            # Convert color images to grayscale.
            if arr.ndim == 3 and arr.shape[2] in (3, 4):
                try:
                    import cv2
                    arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
                except Exception:
                    arr = arr[..., 0]

            # Handle NaNs.
            if np.isnan(arr).any():
                arr = arr.copy()
                arr[np.isnan(arr)] = np.nanmin(arr)

            # Normalize to uint8.
            if arr.dtype != np.uint8:
                a = arr.astype(np.float32)
                a = a - np.nanmin(a)
                rng = np.nanmax(a)
                if rng == 0 or np.isnan(rng):
                    rng = 1.0
                arr = (a / rng * 255.0).astype(np.uint8)

            if not arr.flags['C_CONTIGUOUS']:
                arr = np.ascontiguousarray(arr)

            h, w = arr.shape[:2]
            bytes_per_line = arr.strides[0]
            qimg = QImage(arr.data, w, h, bytes_per_line, QImage.Format_Grayscale8).copy()

        # Create a pixmap and assign it to the corresponding label.
        pix = QPixmap.fromImage(qimg)
        lbl = getattr(self, "label_drift", None) or getattr(self, "label_original", None) or getattr(self, "label_frame", None)
        if lbl is None:
            return

        target_w = max(1, lbl.width())
        target_h = max(1, lbl.height())
        lbl.setPixmap(pix.scaled(target_w, target_h, Qt.KeepAspectRatio, Qt.SmoothTransformation))


    def show_drift(self):
        if self.tm_drifts is None:
            self.status_label.setText("Run Template Matching first")
            return
        win = PlotWindow(self.tm_drifts, parent=self)
        win.exec()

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

    def _canvas_image_coords(self, pos):
        if self.current_stack is None:
            return None
        pix = self.label_current.pixmap()
        if pix is None or pix.width() == 0 or pix.height() == 0:
            return None
        H, W = self.current_stack.shape[1], self.current_stack.shape[2]
        ox = (self.label_current.width() - pix.width()) / 2.0
        oy = (self.label_current.height() - pix.height()) / 2.0
        x = (pos.x() - ox) * W / pix.width()
        y = (pos.y() - oy) * H / pix.height()
        if 0 <= x < W and 0 <= y < H:
            return float(y), float(x)
        return None

    def _on_canvas_click(self, y, x):
        if self.current_stack is None:
            return
        if self._pending_point is None:
            self._pending_point = (y, x)
            self.status_label.setText(
                f"Point at ({x:.0f}, {y:.0f}); click again to set its influence area (radius)")
        else:
            r = float(np.hypot(y - self._pending_point[0], x - self._pending_point[1]))
            if r < 3:
                r = float(self.spin_point_radius.value())
            self.particle_points.append(self._pending_point)
            self.particle_radii.append(r)
            self._pending_point = None
            self.status_label.setText(
                f"Point {len(self.particle_points)} added (radius {r:.0f} px). "
                "Click to add another point, then run Fine particle tracking alignment.")
        self._draw_point_markers()

    def clear_particle_points(self):
        self.particle_points = []
        self.particle_radii = []
        self._pending_point = None
        self.status_label.setText("Tracking points cleared")
        self._draw_point_markers()

    def _draw_point_markers(self):
        if self.current_stack is None:
            return
        pix = self.label_current.pixmap()
        if pix is None or pix.width() == 0:
            return
        img = pix.toImage()
        if img.width() == 0:
            return
        from PySide6.QtCore import QPointF
        from PySide6.QtGui import QPainter, QPen, QColor
        H, W = self.current_stack.shape[1], self.current_stack.shape[2]
        sx = img.width() / W
        sy = img.height() / H
        p = QPainter(img)
        p.setPen(QPen(QColor("yellow"), 2))
        for (py, px), r in zip(self.particle_points, self.particle_radii):
            p.drawEllipse(QPointF(px * sx, py * sy), r * sx, r * sy)
            p.drawPoint(QPointF(px * sx, py * sy))
        if self._pending_point is not None:
            py, px = self._pending_point
            p.setPen(QPen(QColor("cyan"), 2))
            p.drawPoint(QPointF(px * sx, py * sy))
        p.end()
        self.label_current.setPixmap(QPixmap.fromImage(img))

    def align_particle_tracking(self):
        if self.current_stack is None:
            self.status_label.setText("Load a video first")
            return
        if not self.particle_points:
            self.status_label.setText("Click on the current video to choose tracking points first")
            return

        self.status_label.setText("Fine particle tracking alignment...")
        self.progress.setValue(0)

        frames = self.current_stack
        tm_frames = getattr(self, "tm_frames", None)
        if (self.processed_stack is not None and tm_frames is not None
                and np.shape(self.processed_stack) == np.shape(tm_frames)):
            frames = self.processed_stack

        pipeline = DriftPipeline(frames)
        aligned, masks, drifts, conf = pipeline.run_particle_tracking(
            frames, self.particle_points, self.particle_radii,
            search_radius=self.spin_pt_search.value(), min_score=self.spin_pt_minscore.value())

        self.particle_drifts = drifts
        self.particle_confidence = conf
        self._set_processed_stack(aligned, masks, drifts)
        n_ok = int((conf > 0).sum())
        self.status_label.setText(
            f"Particle tracking alignment completed "
            f"({n_ok}/{len(frames)} frames with valid point tracks)")
        self.progress.setValue(100)


    def save_fine_aligned_video(self):
        if self.current_stack is None:
            self.status_label.setText("No current stack to save")
            return

        last_dir = self.meta.get("last_save_video_dir", "")
        
        # === Default filename based on first frame ===
        default_name = "video"

        # Si hay metadatos de frames, usamos el timestamp del primero
        fm = self.meta.get("frame_metadata")
        if isinstance(fm, list) and len(fm) > 0:
            ts = fm[0].get("timestamp")
            if ts is not None:
                # Limpieza del timestamp para usarlo como nombre de archivo
                safe_ts = str(ts).replace(":", "-").replace(" ", "_")
                default_name = f"{safe_ts}"

        default_name = "video"
        if get_session_name():
            default_name = default_filename("video", "")
        default_path = os.path.join(last_dir, default_name + ".avi")

        # Diálogo con nombre por defecto
        path, _ = save_dialog(
            self,
            "drift_save_video",
            "Save video",
            default_path,
            "AVI Files (*.avi)"
        )
        if not path:
            return

        # Convert stack to array
        frames = np.asarray(self.current_stack)
        if frames.ndim != 3 or frames.shape[0] == 0:
            self.status_label.setText("Current stack must contain grayscale frames")
            return

        finite = np.isfinite(frames)
        if not finite.any():
            self.status_label.setText("Current stack has no finite pixel values")
            return

        source_min = float(np.min(frames[finite]))
        source_max = float(np.max(frames[finite]))

        # annotate_frame does the display normalization itself (z display range from the
        # metadata, which is in physical units), so it must receive the unnormalized frames.
        masks = self.current_masks
        if masks is not None and masks.shape != frames.shape:
            masks = None
        sample_frame = self._annotate_frame(frames[0], 0, (1024, 1024),
                                            valid_mask=None if masks is None else masks[0])
        height, width = sample_frame.shape[:2]

        # --- Use XVID for maximum compatibility ---
        video_path = Path(path).with_suffix(".avi")
        metadata_path = video_path.with_suffix(".json")

        fps = float(
            (self.meta or {}).get("real_fps")
            or (self.meta or {}).get("frame_rate")
            or 20.0
        )

        # --- Write raw video (without overlays) ---
        raw_path = video_path.with_name(video_path.stem + "_raw.avi")
        raw_writer = cv2.VideoWriter(
            str(raw_path),
            cv2.VideoWriter_fourcc(*"XVID"),
            fps,
            (width, height),
            True  # Always write RGB frames
        )

        if not raw_writer.isOpened():
            self.status_label.setText("Could not open video writer for raw AVI")
            return

        try:
            for index, frame in enumerate(frames):
                raw_frame = self._raw_frame(frame, index, (1024, 1024),
                                            valid_mask=None if masks is None else masks[index])
                raw_writer.write(raw_frame)
        finally:
            raw_writer.release()
        
        # --- Write video with all overlays ---
        overlay_path = video_path.with_name(video_path.stem + "_with_overlays.avi")
        overlay_writer = cv2.VideoWriter(
            str(overlay_path),
            cv2.VideoWriter_fourcc(*"XVID"),
            fps,
            (width, height),
            True  # Always write RGB frames
        )

        if not overlay_writer.isOpened():
            self.status_label.setText("Could not open video writer for overlay AVI")
            return

        # --- Write frames with overlays ---
        try:
            for index, frame in enumerate(frames):
                rgb_frame = self._annotate_frame(frame, index, (1024, 1024),
                                                 valid_mask=None if masks is None else masks[index])

                # annotate_frame already returns BGR, which is what OpenCV expects.
                overlay_writer.write(rgb_frame)
        finally:
            overlay_writer.release()

        # --- Transparent padding: AVI has no alpha, so also write a BGRA PNG sequence ---
        # For the overlay version, save alpha frames if masks exist
        alpha_folder = None
        if masks is not None and not masks.all():
            alpha_folder = overlay_path.with_name(overlay_path.stem + "_alpha_png")
            try:
                self._save_alpha_frames(alpha_folder, frames, masks)
            except OSError as error:
                self.status_label.setText(f"Videos saved, but transparent PNG frames failed: {error}")
                return

        # --- Save metadata safely ---
        export_metadata = {
            "source_metadata": self.meta or {},
            "export": {
                "raw_video_file": raw_path.name,
                "overlay_video_file": overlay_path.name,
                "transparent_png_folder": alpha_folder.name if alpha_folder else None,
                "codec": "XVID",
                "fps": fps,
                "frame_count": int(frames.shape[0]),
                "frame_width": int(width),
                "frame_height": int(height),
                "stack_frame_shape_px": [int(frames.shape[1]), int(frames.shape[2])],
                "source_dtype": str(frames.dtype),
                "source_intensity_min": source_min,
                "source_intensity_max": source_max,
                "annotations": {
                    "timestamp": self.checkbox_overlay.isChecked(),
                    "frame_number": self.checkbox_overlay_frame.isChecked(),
                    "text_size": self.combo_overlay_text_size.currentText(),
                    "text_color": self.combo_overlay_text_color.currentText(),
                    "scale_bar": self.checkbox_scale_bar.isChecked(),
                    "scale_bar_color": self.combo_scale_bar_color.currentText(),
                    "display_speed": self.checkbox_display_speed.isChecked(),
                    "color_palette": self.combo_color_palette.currentText(),
                    "scale_bar_width_fraction": 0.2,
                },
            },
        }

        try:
            with metadata_path.open("w", encoding="utf-8") as metadata_file:
                json.dump(export_metadata, metadata_file, indent=2, default=self._json_default)
        except Exception as error:
            self.status_label.setText(f"Videos saved, but metadata failed: {error}")
            return

        extra = f" + transparent PNG frames ({alpha_folder.name})" if alpha_folder else ""
        self.status_label.setText(f"Saved 3 files: raw video {raw_path.name}, overlay video {overlay_path.name}, metadata {metadata_path.name}{extra}")


    @staticmethod
    def _json_default(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
    
# ============================================================
#                   MAIN ENTRY POINT
# ============================================================

#if __name__ == "__main__":
#    app = QApplication(sys.argv)
#    win = MainWindow()
#    win.show()
#    sys.exit(app.exec())