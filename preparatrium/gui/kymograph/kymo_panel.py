# gui/kymo_panel.py
# Fixed-size Qt kymograph workspace backed by the MVC components.
import threading
import numpy as np
from preparatrium.gui.widgets.file_dialogs import folder_dialog
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
    QSpinBox,
    QCheckBox,
)

from preparatrium.gui.kymograph.kymo_analyzer import KymoAnalyzer
from preparatrium.gui.kymograph.kymo_canvas import KymoCanvas
from preparatrium.core.kymograph.controller import KymoController
from preparatrium.core.kymograph.model import KymoModel
from preparatrium.gui.kymograph.kymo_manager import KymoManager
from preparatrium.gui.kymograph.kymo_analyzer_qt import KymoAnalyzerQt
from preparatrium.gui.polymers.polymer_dialog import PolymerDetectionDialog
from preparatrium.gui.styles.app_theme import section_title
from preparatrium.gui.utils import HelpIcon, get_help_text


import logging

logger = logging.getLogger(__name__)


class KymoPanel(QWidget):
    """Fixed-size Qt kymograph workspace backed by the MVC components."""

    def __init__(self, stack, meta=None):
        super().__init__()
        self.setWindowTitle("PreparAtrium - Kymograph analysis")
        self.setMinimumSize(1100, 700)
        self.resize(1536, 1024)

        self.model = KymoModel(np.asarray(stack), meta or {})
        self.model.current_frame = 0
        self.canvas = KymoCanvas(self.model)
        self.canvas.panel = self

        # The analyzer/controller API is shared with the standalone manager.
        self.analyzer = KymoAnalyzer(None, None)
        self.controller = KymoController(self.analyzer)
        self._build_ui()
        self._refresh_metadata()
        self._refresh_frame()

    def _build_ui(self):
        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.setRange(0, max(0, self.model.n_frames - 1))
        self.frame_slider.valueChanged.connect(self._on_frame_changed)
        self.frame_label = QLabel("Frame 0")

        self.btn_delete_line = QPushButton("Delete last line")
        self.btn_export = QPushButton("Export kymograms")
        self.btn_analyzer = QPushButton("Open analyzer")
        self.btn_delete_line.clicked.connect(self.delete_last_line)
        self.btn_export.clicked.connect(self.export_all_kymos)
        self.btn_analyzer.clicked.connect(self.open_analyzer)

        # New controls: panoramic overlay, radius, subpixel, detect polymers
        self.chk_panorama = QCheckBox("Panoramic overlay")
        self.chk_panorama.setChecked(False)
        self.chk_panorama.stateChanged.connect(self._on_panorama_toggled)

        self.spin_radius = QSpinBox()
        self.spin_radius.setRange(0, 10)
        self.spin_radius.setValue(1)
        self.spin_radius.setToolTip("Radius in pixels for perpendicular averaging")

        self.chk_subpixel = QCheckBox("Sub-pixel sampling (bilinear)")
        self.chk_subpixel.setChecked(False)

        self.btn_detect_polymers = QPushButton("Detect polymers")
        self.btn_detect_polymers.clicked.connect(self._on_detect_polymers)

        metadata_box = QGroupBox("Metadata")
        self.metadata_layout = QFormLayout(metadata_box)
        self.metadata_layout.setLabelAlignment(Qt.AlignLeft)

        self.kymo_list = QListWidget()
        self.kymo_list.itemSelectionChanged.connect(self._show_selected_kymo)
        self.kymo_preview = QLabel("Select a kymogram")
        self.kymo_preview.setAlignment(Qt.AlignCenter)
        self.kymo_preview.setMinimumSize(360, 360)
        self.kymo_preview.setStyleSheet("background-color: #111;")

        left_layout = QVBoxLayout()
        left_layout.addWidget(metadata_box)
        
        # Extracted kymographs title with help button
        extracted_title_row = QHBoxLayout()
        extracted_title_row.addWidget(section_title("Extracted kymographs"))
        extracted_title_row.addWidget(HelpIcon(get_help_text("extracted_kymographs")))
        extracted_title_row.addStretch()
        left_layout.addLayout(extracted_title_row)
        
        left_layout.addWidget(self.kymo_list, 1)
        left_widget = QWidget()
        left_widget.setLayout(left_layout)

        frame_controls = QHBoxLayout()
        frame_controls.addWidget(self.frame_label)
        frame_controls.addWidget(self.frame_slider, 1)

        button_layout = QHBoxLayout()
        for button in (self.btn_export, self.btn_analyzer, self.btn_detect_polymers):
            button_layout.addWidget(button)

        # Add new control layout
        extra_controls = QHBoxLayout()
        extra_controls.addWidget(self.chk_panorama)
        extra_controls.addWidget(self.chk_subpixel)
        extra_controls.addStretch(1)
        extra_controls.addWidget(QLabel("Radius:"))
        extra_controls.addWidget(self.spin_radius)

        center_layout = QVBoxLayout()
        
        # Video title with help button
        video_title_row = QHBoxLayout()
        video_title_row.addWidget(section_title("Video"))
        video_title_row.addWidget(HelpIcon(get_help_text("kymo_video")))
        video_title_row.addStretch()
        center_layout.addLayout(video_title_row)
        
        center_layout.addWidget(self.canvas, 1)
        center_layout.addLayout(frame_controls)
        
        # Delete last line button with help
        button_and_help = QHBoxLayout()
        button_and_help.addWidget(self.btn_delete_line)
        button_and_help.addWidget(HelpIcon(get_help_text("delete_last_line")))
        button_and_help.addStretch()
        
        center_layout.addLayout(button_and_help)
        center_layout.addLayout(button_layout)
        center_layout.addLayout(extra_controls)
        center_widget = QWidget()
        center_widget.setLayout(center_layout)

        right_layout = QVBoxLayout()
        right_layout.addWidget(section_title("Selected kymogram"))
        right_layout.addWidget(self.kymo_preview, 1)
        right_widget = QWidget()
        right_widget.setLayout(right_layout)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_widget)
        splitter.addWidget(center_widget)
        splitter.addWidget(right_widget)
        splitter.setSizes([280, 820, 360])

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.addWidget(splitter)

    def _on_panorama_toggled(self, state):
        self.canvas.panorama_overlay = bool(state)
        self.canvas.update()

    def _on_detect_polymers(self):
        # Open polymer detection dialog with live preview and filter controls
        try:
            dlg = PolymerDetectionDialog(self)
            dlg.exec()
        except Exception as e:
            logger.warning("Polymer detection dialog error: %s", e)

    def _refresh_metadata(self):
        while self.metadata_layout.rowCount():
            self.metadata_layout.removeRow(0)
        values = {
            "Source": self.model.source_name,
            "Frames": self.model.n_frames,
            "Height": self.model.shape[1],
            "Width": self.model.shape[2],
            "Pixel size (nm/px)": self.model.pixel_size_nm,
            "Frame rate (fps)": self.model.real_fps or "unknown",
        }
        for key, value in values.items():
            self.metadata_layout.addRow(QLabel(key), QLabel(str(value)))

    def _on_frame_changed(self, index):
        self.model.current_frame = int(index)
        self.frame_label.setText(f"Frame {index}")
        self._refresh_frame()

    def _refresh_frame(self):
        self.canvas.current_frame = self.model.current_frame
        self.canvas.update()

    def update_preview(self):
        self._refresh_frame()

    def delete_last_line(self):
        if self.model.manual_lines:
            self.model.delete_manual_line(len(self.model.manual_lines) - 1)
            if self.model.kymos:
                self.model.delete_kymograph(len(self.model.kymos) - 1)
                self.kymo_list.takeItem(self.kymo_list.count() - 1)
            self.canvas.selected_kymo_line_index = None
            self.canvas.update()

    def end_profile(self):
        if not self.canvas.active_line:
            return
        if len(self.canvas.active_line) < 2:
            self.canvas.active_line = []
            self.canvas.update()
            return
        line = list(self.canvas.active_line)
        self.model.add_manual_line(line)
        self.canvas.active_line = []
        # use radius and subpixel options
        radius = int(self.spin_radius.value())
        subpixel = bool(self.chk_subpixel.isChecked())
        entry = self.model.add_kymograph_from_line(line, radius_px=radius, subpixel=subpixel)
        self.kymo_list.addItem(QListWidgetItem(entry["label"]))
        self.canvas.update()

    def finish_profile_from_canvas(self):
        """Finish the active line after a right-click on the video."""
        self.end_profile()

    def _show_selected_kymo(self):
        index = self.kymo_list.currentRow()
        if index < 0 or index >= len(self.model.kymos):
            return
        entry = self.model.kymos[index]
        self.canvas.selected_kymo_line_index = index
        self.canvas.update()
        self.controller.load_kymo_array(
            entry["kymo"], self.model.pixel_size_nm,
            self.model.time_per_frame or 1.0,
        )
        self._set_kymo_pixmap(entry["kymo"])

    def _set_kymo_pixmap(self, kymo):
        array = np.asarray(kymo, dtype=float)
        if array.size == 0:
            self.kymo_preview.setText("Empty kymogram")
            return
        low, high = np.nanmin(array), np.nanmax(array)
        if high <= low:
            image = np.zeros(array.shape, dtype=np.uint8)
        else:
            image = (np.clip((array - low) / (high - low), 0, 1) * 255).astype(np.uint8)
        image = np.ascontiguousarray(image)
        qimage = QImage(image.data, image.shape[1], image.shape[0],
                        image.strides[0], QImage.Format_Grayscale8).copy()
        self.kymo_preview.setPixmap(QPixmap.fromImage(qimage).scaled(
            self.kymo_preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        ))

    def export_all_kymos(self):
        if not self.model.kymos:
            return
        folder = folder_dialog(self, "kymo_export", "Select folder")
        if folder:
            self.model.export_all_kymographs(folder)

    def open_analyzer(self):
        if self.model.kymos:
            # Build a normalized metadata dict for the analyzer
            meta = dict(self.model.meta) if hasattr(self.model, "meta") and self.model.meta else {}
            meta["pixel_size"] = self.model.pixel_size_nm
            if self.model.time_per_frame is not None:
                meta["time_per_frame"] = self.model.time_per_frame
            elif getattr(self.model, "frame_rate", None):
                meta["frame_rate"] = self.model.frame_rate
            meta["provenance"] = {"source": self.model.source_name}

            kymo_arrays = [np.asarray(entry["kymo"], dtype=float) for entry in self.model.kymos]

            # Open Qt-based analyzer
            try:
                self._kymo_analyzer_window = KymoAnalyzerQt(
                    kymo_arrays=kymo_arrays,
                    pixel_size=self.model.pixel_size_nm,
                    metadata=meta,
                )
                self._kymo_analyzer_window.show()
            except Exception as e:
                logger.warning("Failed to open KymoAnalyzerQt: %s", e)
                # Create a simple error message since KymoPanel doesn't have status_label
                from PySide6.QtWidgets import QMessageBox
                QMessageBox.warning(self, "Error", f"Failed to open analyzer: {e}")
