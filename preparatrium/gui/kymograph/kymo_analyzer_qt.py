"""Qt-based kymograph analyzer widget.

This replaces the matplotlib-based KymoAnalyzer with a Qt-based implementation
that integrates better with the rest of the PreparAtrium interface.
"""
import numpy as np
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSplitter,
    QPushButton, QSlider, QComboBox, QCheckBox, QGroupBox,
    QListWidget, QListWidgetItem, QFrame, QSpinBox, QDoubleSpinBox
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap, QColor


class KymoDisplay(QLabel):
    """Simple kymograph display widget."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background-color: #111;")
        self.setMinimumSize(400, 300)
        self.kymo_data = None
    
    def set_kymo_data(self, data):
        """Set kymograph data to display."""
        self.kymo_data = data
        self._update_display()
    
    def _update_display(self):
        """Update the display with current kymo data."""
        if self.kymo_data is None:
            self.setText("No kymograph data")
            return
        
        # Normalize data
        img = np.asarray(self.kymo_data, dtype=float)
        if img.size == 0:
            self.setText("Empty kymograph")
            return
        
        low, high = np.nanmin(img), np.nanmax(img)
        if high <= low:
            self.setText("Invalid kymograph data")
            return
        
        # Normalize to 0-255
        img_normalized = (np.clip((img - low) / (high - low), 0, 1) * 255).astype(np.uint8)
        
        # Create QImage
        height, width = img_normalized.shape
        bytes_per_line = width
        qimage = QImage(
            img_normalized.data, width, height, bytes_per_line, QImage.Format_Grayscale8
        )
        
        # Create pixmap and scale to fit
        pixmap = QPixmap.fromImage(qimage)
        scaled_pixmap = pixmap.scaled(
            self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        
        self.setPixmap(scaled_pixmap)

from preparatrium.gui.styles.app_theme import section_title
from preparatrium.core.kymograph.controller_qt import KymoControllerQt


class KymoAnalyzerQt(QWidget):
    """Qt-based kymograph analyzer with visualization and analysis tools."""
    
    def __init__(self, kymo_arrays, pixel_size=None, metadata=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Kymograph Analyzer")
        
        # Initialize controller and model
        self.pixel_size = pixel_size or 1.0
        self.metadata = metadata or {}
        self.time_per_frame = metadata.get('time_per_frame', 1.0) if metadata else 1.0
        
        # Store kymograph arrays
        self.kymo_arrays = [np.asarray(k, dtype=float) for k in kymo_arrays] if kymo_arrays else []
        self.current_kymo_index = 0
        
        # Controller for analysis operations
        self.controller = KymoControllerQt()  # Qt-based controller
        
        # State for analysis
        self.detected_ys = None
        self.detected_values = None
        self.detected_segments = []
        self.accepted_segments = set()
        self.lines = []
        self.next_line_id = 0
        self.pinned_values = []
        self.slope_list_offset = 0
        self.saved_list_offset = 0
        
        # Build UI
        self._build_ui()
        
        # Load first kymograph
        if self.kymo_arrays:
            self._load_kymo(0)
    
    def _build_ui(self):
        """Build the Qt-based user interface."""
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)
        
        # Create splitter for main areas
        splitter = QSplitter(Qt.Horizontal)
        
        # Left panel: controls and metadata
        left_panel = self._build_left_panel()
        splitter.addWidget(left_panel)
        
        # Center panel: kymograph display
        center_panel = self._build_center_panel()
        splitter.addWidget(center_panel)
        
        # Right panel: slope lists
        right_panel = self._build_right_panel()
        splitter.addWidget(right_panel)
        
        # Set initial sizes
        splitter.setSizes([300, 800, 250])
        
        main_layout.addWidget(splitter)
    
    def _build_left_panel(self):
        """Build left panel with controls and metadata."""
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(5, 5, 5, 5)
        left_layout.setSpacing(8)
        
        # Controls group
        controls_group = QGroupBox("Controls")
        controls_layout = QVBoxLayout(controls_group)
        
        # Navigation buttons
        nav_layout = QHBoxLayout()
        self.btn_prev = QPushButton("← Previous")
        self.btn_prev.clicked.connect(self._prev_kymo)
        self.btn_help_nav = QPushButton("?")
        self.btn_help_nav.setMaximumWidth(30)
        self.btn_next = QPushButton("Next →")
        self.btn_next.clicked.connect(self._next_kymo)
        
        nav_layout.addWidget(self.btn_prev)
        nav_layout.addWidget(self.btn_help_nav)
        nav_layout.addWidget(self.btn_next)
        controls_layout.addLayout(nav_layout)
        
        # Smoothing controls
        self.combo_smooth = QComboBox()
        self.combo_smooth.addItems(["Gaussian", "Median", "None"])
        self.combo_smooth.currentTextChanged.connect(self._set_smoothing_mode)
        controls_layout.addWidget(QLabel("Smoothing:"))
        controls_layout.addWidget(self.combo_smooth)
        
        self.slider_sigma = QSlider(Qt.Horizontal)
        self.slider_sigma.setRange(1, 9)
        self.slider_sigma.setValue(3)
        self.slider_sigma.valueChanged.connect(self._set_smoothing_param)
        controls_layout.addWidget(QLabel("Filter size:"))
        controls_layout.addWidget(self.slider_sigma)
        
        # Preview/Apply buttons
        preview_layout = QHBoxLayout()
        self.btn_preview = QPushButton("Preview")
        self.btn_preview.clicked.connect(self._preview_smoothing)
        self.btn_apply = QPushButton("Apply")
        self.btn_apply.clicked.connect(self._apply_smoothing)
        preview_layout.addWidget(self.btn_preview)
        preview_layout.addWidget(self.btn_apply)
        controls_layout.addLayout(preview_layout)
        
        # Brightness/Contrast
        controls_layout.addWidget(QLabel("Brightness:"))
        self.slider_bright = QSlider(Qt.Horizontal)
        self.slider_bright.setRange(-50, 50)
        self.slider_bright.setValue(0)
        self.slider_bright.valueChanged.connect(self._update_brightness)
        controls_layout.addWidget(self.slider_bright)
        
        controls_layout.addWidget(QLabel("Contrast:"))
        self.slider_contrast = QSlider(Qt.Horizontal)
        self.slider_contrast.setRange(1, 300)
        self.slider_contrast.setValue(100)
        self.slider_contrast.valueChanged.connect(self._update_contrast)
        controls_layout.addWidget(self.slider_contrast)
        
        left_layout.addWidget(controls_group)
        
        # ROI controls
        roi_group = QGroupBox("ROI & Detection")
        roi_layout = QVBoxLayout(roi_group)
        
        self.btn_roi = QPushButton("ROI")
        self.btn_roi.clicked.connect(self._toggle_roi_mode)
        roi_layout.addWidget(self.btn_roi)
        
        self.btn_roi_reset = QPushButton("Reset ROI")
        self.btn_roi_reset.clicked.connect(self._reset_roi)
        roi_layout.addWidget(self.btn_roi_reset)
        
        self.btn_detect = QPushButton("Detect")
        self.btn_detect.clicked.connect(self._run_detection)
        roi_layout.addWidget(self.btn_detect)
        
        self.btn_manualfit = QPushButton("Manual fit")
        self.btn_manualfit.clicked.connect(self._toggle_manual_fit)
        roi_layout.addWidget(self.btn_manualfit)
        
        self.btn_pick = QPushButton("Manual picking")
        self.btn_pick.clicked.connect(self._toggle_manual_pick)
        roi_layout.addWidget(self.btn_pick)
        
        self.btn_help_pick = QPushButton("?")
        self.btn_help_pick.setMaximumWidth(30)
        roi_layout.addWidget(self.btn_help_pick)
        
        self.btn_reset = QPushButton("RESET")
        self.btn_reset.clicked.connect(self._reset_analysis)
        roi_layout.addWidget(self.btn_reset)
        
        self.btn_help_reset = QPushButton("?")
        self.btn_help_reset.setMaximumWidth(30)
        roi_layout.addWidget(self.btn_help_reset)
        
        left_layout.addWidget(roi_group)
        
        # Metadata display
        meta_group = QGroupBox("Metadata")
        self.meta_layout = QVBoxLayout(meta_group)
        left_layout.addWidget(meta_group)
        
        # Export button
        self.btn_export = QPushButton("Export")
        self.btn_export.clicked.connect(self._export_lines)
        left_layout.addWidget(self.btn_export)
        
        return left_panel
    
    def _build_center_panel(self):
        """Build center panel with kymograph display."""
        center_panel = QWidget()
        center_layout = QVBoxLayout(center_panel)
        center_layout.setContentsMargins(5, 5, 5, 5)
        center_layout.setSpacing(8)
        
        # Title
        center_layout.addWidget(section_title("Kymograph"))
        
        # Canvas for kymograph display
        self.canvas = KymoDisplay()
        center_layout.addWidget(self.canvas, 1)
        
        # Length plot placeholder
        self.len_plot_label = QLabel("Length profile will appear here")
        self.len_plot_label.setAlignment(Qt.AlignCenter)
        self.len_plot_label.setStyleSheet("background-color: #111; min-height: 150px;")
        center_layout.addWidget(self.len_plot_label)
        
        # Index label
        self.kymo_index_label = QLabel("Kymo 1 of 1")
        self.kymo_index_label.setAlignment(Qt.AlignCenter)
        center_layout.addWidget(self.kymo_index_label)
        
        return center_panel
    
    def _build_right_panel(self):
        """Build right panel with slope lists."""
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(5, 5, 5, 5)
        right_layout.setSpacing(8)
        
        # Slopes list
        slopes_group = QGroupBox("Slopes")
        slopes_layout = QVBoxLayout(slopes_group)
        
        slopes_title_layout = QHBoxLayout()
        slopes_title_layout.addWidget(QLabel("Detected slopes"))
        self.btn_help_slopes = QPushButton("?")
        self.btn_help_slopes.setMaximumWidth(30)
        slopes_title_layout.addWidget(self.btn_help_slopes)
        slopes_layout.addLayout(slopes_title_layout)
        
        self.slopes_list = QListWidget()
        self.slopes_list.setStyleSheet("background-color: #111; color: #fff;")
        slopes_layout.addWidget(self.slopes_list)
        
        right_layout.addWidget(slopes_group)
        
        # Saved list
        saved_group = QGroupBox("Saved")
        saved_layout = QVBoxLayout(saved_group)
        
        saved_title_layout = QHBoxLayout()
        saved_title_layout.addWidget(QLabel("Saved slopes"))
        self.btn_help_saved = QPushButton("?")
        self.btn_help_saved.setMaximumWidth(30)
        saved_title_layout.addWidget(self.btn_help_saved)
        saved_layout.addLayout(saved_title_layout)
        
        self.saved_list = QListWidget()
        self.saved_list.setStyleSheet("background-color: #111; color: #fff;")
        saved_layout.addWidget(self.saved_list)
        
        right_layout.addWidget(saved_group)
        
        # Slope distribution
        boxplot_group = QGroupBox("Slope distribution")
        self.boxplot_label = QLabel("Distribution plot will appear here")
        self.boxplot_label.setAlignment(Qt.AlignCenter)
        self.boxplot_label.setStyleSheet("background-color: #111; min-height: 100px;")
        boxplot_layout = QVBoxLayout(boxplot_group)
        boxplot_layout.addWidget(self.boxplot_label)
        right_layout.addWidget(boxplot_group)
        
        return right_panel
    
    def _load_kymo(self, index):
        """Load a kymograph by index."""
        if index < 0 or index >= len(self.kymo_arrays):
            return
        
        self.current_kymo_index = index
        kymo_array = self.kymo_arrays[index]
        
        # Update controller with new kymo
        self.controller.load_kymo_array(kymo_array, self.pixel_size, self.time_per_frame)
        
        # Update canvas with kymo data
        self._update_canvas()
        
        # Update index label
        self.kymo_index_label.setText(f"Kymo {index + 1} of {len(self.kymo_arrays)}")
        
        # Update metadata display
        self._update_metadata()
    
    def _update_canvas(self):
        """Update canvas with current kymograph data."""
        if self.controller.kymo_roi is not None:
            # Set the kymograph data to the canvas
            self.canvas.set_kymo_data(self.controller.kymo_roi)
        else:
            self.canvas.setText("No kymograph data")
    
    def _update_metadata(self):
        """Update metadata display."""
        # Clear existing widgets
        while self.meta_layout.count():
            item = self.meta_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        
        # Add metadata
        rows = [
            ("Frames", self.controller.kymo_raw.shape[0] if self.controller.kymo_raw is not None else "-"),
            ("Pixel size", f"{self.pixel_size} nm" if self.pixel_size else "-"),
            ("Time per frame", f"{self.time_per_frame} s" if self.time_per_frame else "-"),
        ]
        for label, value in rows:
            row_layout = QHBoxLayout()
            row_layout.addWidget(QLabel(f"{label}:"))
            row_layout.addWidget(QLabel(str(value)))
            row_layout.addStretch()
            self.meta_layout.addLayout(row_layout)
    
    def _prev_kymo(self):
        """Go to previous kymograph."""
        if self.current_kymo_index > 0:
            self._load_kymo(self.current_kymo_index - 1)
    
    def _next_kymo(self):
        """Go to next kymograph."""
        if self.current_kymo_index < len(self.kymo_arrays) - 1:
            self._load_kymo(self.current_kymo_index + 1)
    
    def _set_smoothing_mode(self, mode):
        """Set smoothing mode."""
        self.controller.set_smoothing_mode(mode)
    
    def _set_smoothing_param(self, value):
        """Set smoothing parameter."""
        self.controller.set_smoothing_param(value)
    
    def _update_brightness(self, value):
        """Update brightness."""
        self.controller.brightness = value / 100.0
        self._apply_smoothing()
    
    def _update_contrast(self, value):
        """Update contrast."""
        self.controller.contrast = value / 100.0
        self._apply_smoothing()
    
    def _preview_smoothing(self):
        """Preview smoothing."""
        self.controller.preview_smoothing()
        self.canvas.update()
    
    def _apply_smoothing(self):
        """Apply smoothing."""
        self.controller.apply_smoothing()
        self.canvas.update()
    
    def _toggle_roi_mode(self):
        """Toggle ROI mode."""
        # TODO: Implement ROI selection in Qt canvas
        pass
    
    def _reset_roi(self):
        """Reset ROI."""
        self.controller.reset_roi()
        self.canvas.update()
    
    def _run_detection(self):
        """Run edge detection."""
        # TODO: Implement detection
        pass
    
    def _toggle_manual_fit(self):
        """Toggle manual fit mode."""
        # TODO: Implement manual fit
        pass
    
    def _toggle_manual_pick(self):
        """Toggle manual picking mode."""
        # TODO: Implement manual picking
        pass
    
    def _reset_analysis(self):
        """Reset analysis."""
        self.controller.apply_smoothing()
        self.canvas.update()
    
    def _export_lines(self):
        """Export lines."""
        # TODO: Implement export
        pass
