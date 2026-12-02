"""Loader filters: basic and advanced filter pipeline, histogram / grayscale range, history.

Part of AFMLoaderWidget: methods split from gui/afm_loader.py during the reorganization (code unchanged).
"""
import io
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QListWidget, QComboBox, QSpinBox, QCheckBox, QGridLayout, QSpinBox, QCheckBox, QGridLayout, QGroupBox, QDoubleSpinBox
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtCore import Qt
from preparatrium.core.processing.basic_filters import apply_basic_filters
from preparatrium.core.processing.advanced_pipeline import LINE_OPTIONS, apply_advanced_pipeline
from preparatrium.core.processing.histogram import histogram_clip_stack
from preparatrium.core.processing.grayscale import grayscale_metadata
from preparatrium.gui.utils import HelpIcon, get_help_text


class FiltersPanelMixin:
    """Loader filters: basic and advanced filter pipeline, histogram / grayscale range, history."""

    # -------------------------
    # Histogram preview sliders
    # -------------------------
    def _set_grayscale_z_max_text(self):
        value = self.meta.get("z_display_max_nm")
        self.z_grayscale_max_input.blockSignals(True)
        self.z_grayscale_max_input.setText(f"{float(value):.6g}" if value is not None else "")
        self.z_grayscale_max_input.blockSignals(False)

    def _update_grayscale_z_max(self):
        text = self.z_grayscale_max_input.text().strip()
        if not text:
            automatic_max = self.meta.get("z_auto_display_max_nm")
            if automatic_max is not None:
                self.meta["z_display_max_nm"] = automatic_max
                self._set_grayscale_z_max_text()
            self.update_preview()
            return
        try:
            value = float(text)
            if not np.isfinite(value) or value <= 0:
                raise ValueError
        except ValueError:
            unit = "a.u." if self.meta.get("video_intensity_only") else "nm"
            self.status_label.setText(f"Grayscale max must be a positive number in {unit}")
            self._set_grayscale_z_max_text()
            return
        self.meta["z_display_max_nm"] = value
        self.update_preview()
        self.update_metadata_panel()

    def on_histogram_slider_changed(self, _val=None):
        base = self.current_stack if self.current_stack is not None else self.original_stack
        if base is None:
            return
        lo_pct = self.slider_lower.value()
        hi_pct = self.slider_upper.value()
        if hi_pct <= lo_pct:
            self.status_label.setText("Histogram upper must be > lower")
            return
        try:
            preview_stack = histogram_clip_stack(base, lo_pct, hi_pct)
            self.processed_stack = preview_stack
            self._pending_history = [f"Histogram clipping: {lo_pct}% - {hi_pct}%"]
            idx = max(0, min(self.current_frame, len(preview_stack) - 1))
            frame = preview_stack[idx]
            layout = {}
            frame_disp = self._overlay_frame(frame, idx, self._preview_target(), layout)
            layout.update(out_w=frame_disp.shape[1], out_h=frame_disp.shape[0])
            self._preview_layout = layout
            rgb_frame = np.ascontiguousarray(cv2.cvtColor(frame_disp, cv2.COLOR_BGR2RGB))
            qimg = QImage(rgb_frame.data, rgb_frame.shape[1], rgb_frame.shape[0],
                          rgb_frame.strides[0], QImage.Format_RGB888).copy()
            pix = QPixmap.fromImage(qimg)
            pix = pix.scaled(self.label_preview.width(), self.label_preview.height(), Qt.KeepAspectRatio)
            self.label_preview.setPixmap(pix)
            self._update_colorbar(frame, pix.height())
            # IMPORTANT: histogram rendering only in right panel (label_hist)
            #self._update_histogram_from_array(preview_stack)
            self.status_label.setText(f"Preview clipping: {lo_pct}% - {hi_pct}%")
        except Exception as e:
            self.status_label.setText(f"Preview error: {e}")

    def _update_histogram_from_array(self, arr):
        data = arr.flatten()
        data = data[~np.isnan(data)]
        fig = plt.figure(figsize=(3, 2), dpi=100)
        ax = fig.add_subplot(111)
        ax.hist(data, bins=128, color="#2c7fb8")
        ax.set_xlabel("Height (a.u.)")
        ax.set_ylabel("Counts")
        fig.tight_layout()
        buf = io.BytesIO()
        fig.canvas.print_png(buf)
        buf.seek(0)
        img = QImage.fromData(buf.getvalue())
        pix = QPixmap.fromImage(img)
        pix = pix.scaled(self.label_hist.width(), self.label_hist.height(), Qt.KeepAspectRatio)
        self.label_hist.setPixmap(pix)
        plt.close(fig)

    # -------------------------
    # Full processing (background)
    # -------------------------
    def apply_filters(self):
        if self.original_stack is None:
            self.status_label.setText("No stack loaded.")
            return

        stack = (self.current_stack if self.current_stack is not None else self.original_stack).copy().astype(np.float64)

        level_method = self.combo_level.currentText()
        flat_method = self.combo_flatten.currentText()

        # Apply filters frame‑by‑frame
        stack, message = apply_basic_filters(stack, level_method, flat_method,
                                             self.slider_lower.value(), self.slider_upper.value())
        if message is not None:
            self.status_label.setText(message)
            return

        self.processed_stack = stack.astype(np.float32)
        self._pending_history = [
            f"Basic filters applied: level={level_method}, flatten={flat_method}"
        ]
        self.update_preview()
        self._recompute_grayscale_max(self.processed_stack)
        val = self.meta.get("z_max_height_nm", None)
        if val is not None:
            self.z_grayscale_max_input.setText(f"{val:.6g}")
            self.meta["z_display_max_nm"] = val
            self.update_preview()
        self.status_label.setText("Basic filters applied using PlayNano filters.py.")

    def accept_preview(self):
        if self.processed_stack is None:
            self.status_label.setText("No processed stack to accept.")
            return

        self.current_stack = self.processed_stack.copy()
        for operation in self._pending_history:
            self.meta.setdefault("processing_history", []).append(operation)
            self.list_history.addItem(operation)
        self.processed_stack = None
        self._lines_undo.clear()
        self._deactivate_mask()
        # Keep Z range metadata in sync with the accepted stack (sent to MoviTrack/drift)
        self._recompute_grayscale_max(self.current_stack)
        self.update_preview()
        self.status_label.setText("Preview accepted. Current stack updated.")

    def restart_editing(self):
        if self.original_stack is None:
            self.status_label.setText("No original stack loaded.")
            return

        self.current_stack = self.original_stack.copy()
        self.processed_stack = None
        self._lines_undo.clear()
        self.update_preview()
        self._recompute_grayscale_max(self.current_stack)
        self.meta["processing_history"] = []
        self.list_history.clear()
        self.status_label.setText("Editing restarted. Current stack reset.")

    def _clear_history(self):
        self.meta["processing_history"] = []
        self.list_history.clear()

    def _update_smooth_controls(self, *_):
        method = self.combo_smooth.currentText()
        self.spin_smooth_sigma.setEnabled(method == "Gaussian smooth")
        self.spin_smooth_size.setEnabled(method in ("Kernel (mean) smooth", "Savitzky-Golay smooth"))
        self.spin_smooth_order.setEnabled(method == "Savitzky-Golay smooth")

    def apply_advanced_pipeline(self, base_stack):
        if base_stack is None:
            self.status_label.setText("No stack loaded.")
            return

        stack = base_stack.copy().astype(np.float64)

        line_setting = LINE_OPTIONS.get(self.combo_line_level.currentText())

        stack = apply_advanced_pipeline(
            stack, line_setting,
            plane=self.chk_plane_level.isChecked(),
            plane_order=self.spin_plane_order.value(),
            plane_iterations=self.spin_plane_iterations.value(),
            median=self.chk_median_filter.isChecked(),
            median_size=self.spin_median_size.value(),
            despike=self.chk_despike.isChecked(),
            despike_sigma=self.spin_despike_sigma.value(),
            despike_neighborhood=self.spin_despike_neighborhood.value(),
            smooth_method=self.combo_smooth.currentText(),
            smooth_sigma=self.spin_smooth_sigma.value(),
            smooth_size=self.spin_smooth_size.value(),
            smooth_order=self.spin_smooth_order.value(),
        )

        self.processed_stack = stack.astype(np.float32)
        self._pending_history = [
            f"Advanced filters: plane={self.chk_plane_level.isChecked()} "
            f"(order {self.spin_plane_order.value()}, passes {self.spin_plane_iterations.value()}), "
            f"line={self.combo_line_level.currentText()}, "
            f"median={self.chk_median_filter.isChecked()} (kernel {self.spin_median_size.value()}), "
            f"despike={self.chk_despike.isChecked()} (sigma {self.spin_despike_sigma.value()}, "
            f"radius {self.spin_despike_neighborhood.value()}), "
            f"smooth={self.combo_smooth.currentText()}"
        ]
        self.update_preview()
        self._recompute_grayscale_max(self.processed_stack)
        self.status_label.setText("Advanced AFM filters applied.")

    def _recompute_grayscale_max(self, stack):
        
        if stack is None or not isinstance(stack, np.ndarray):
            return

        z_meta = grayscale_metadata(stack)
        if z_meta is None:
            return
        self.meta.update(z_meta)
        max_height = z_meta["z_max_height_nm"]

        # Update the menu field with the applied value
        self.z_grayscale_max_input.blockSignals(True)
        self.z_grayscale_max_input.setText(f"{max_height:.6g}")
        self.z_grayscale_max_input.blockSignals(False)

    def _set_grayscale_to_median(self):
        val = self.meta.get("z_median_height_nm", None)
        if val is not None:
            self.z_grayscale_max_input.setText(f"{val:.6g}")
            self.meta["z_display_max_nm"] = val
            self.update_preview()

    def _set_grayscale_to_max(self):
        val = self.meta.get("z_max_height_nm", None)
        if val is not None:
            self.z_grayscale_max_input.setText(f"{val:.6g}")
            self.meta["z_display_max_nm"] = val
            self.update_preview()

    def _build_filters(self):
        # ============================================================
        #  B1 — SIMPLE + ADVANCED FILTERS
        # ============================================================

        # Simple filters
        self.combo_level = QComboBox()
        self.combo_level.addItems(["None", "Plane", "Line"])
        self.combo_flatten = QComboBox()
        self.combo_flatten.addItems(["None", "Histogram", "Polynomial"])
        self.btn_apply = QPushButton("Apply filters")

        level_grid = QGridLayout()
        level_grid.addWidget(QLabel("Leveling"), 0, 0)
        level_grid.addWidget(self.combo_level, 0, 1)
        level_grid.addWidget(QLabel("Flatten"), 0, 2)
        level_grid.addWidget(self.combo_flatten, 0, 3)
        level_grid.addWidget(self.btn_apply, 0, 4)
        level_grid.setColumnStretch(1, 1)
        level_grid.setColumnStretch(3, 1)
        return level_grid

    def _build_leveling(self):
        # ============================================================
        #  ADVANCED LEVELING (GROUP 1)
        # ============================================================

        self.group_advanced_level = QGroupBox("Advanced Leveling")
        layout_advL = QVBoxLayout()
        self.group_advanced_level.setStyleSheet("""
            QGroupBox {
                background-color: rgba(240, 240, 250, 50);
                border: 1px solid rgba(150, 150, 200, 200);
                border-radius: 4px;
                margin-top: 4px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 6px;
                padding: 0 3px;
            }
        """)
        layout_advL.setContentsMargins(4, 4, 4, 4)
        layout_advL.setSpacing(4)
        
        plane_line_row = QHBoxLayout()
        
        # Add help icon at the start
        plane_line_row.addWidget(HelpIcon(get_help_text("advanced_leveling")))

        self.chk_plane_level = QCheckBox("Robust leveling")
        plane_line_row.addWidget(self.chk_plane_level)

        plane_line_row.addWidget(QLabel("Order"))
        self.spin_plane_order = QSpinBox()
        self.spin_plane_order.setRange(1, 3)
        self.spin_plane_order.setFixedWidth(55)
        plane_line_row.addWidget(self.spin_plane_order)

        plane_line_row.addWidget(QLabel("Passes"))
        self.spin_plane_iterations = QSpinBox()
        self.spin_plane_iterations.setRange(1, 10)
        self.spin_plane_iterations.setFixedWidth(55)
        plane_line_row.addWidget(self.spin_plane_iterations)

        plane_line_row.addWidget(QLabel("Line leveling"))
        self.combo_line_level = QComboBox()
        self.combo_line_level.addItems([
            "No line leveling", "Median offset", "Median slope",
            "Mean offset", "Mean slope"
        ])
        plane_line_row.addWidget(self.combo_line_level)

        layout_advL.addLayout(plane_line_row)
        self.group_advanced_level.setLayout(layout_advL)

    def _build_smoothing(self):
        # ============================================================
        #  ADVANCED SMOOTHING AND DENOISING (GROUP 2)
        # ============================================================

        self.group_advanced_smooth = QGroupBox("Advanced Smoothing and Denoising")
        layout_SD = QVBoxLayout()
        self.group_advanced_smooth.setStyleSheet("""
            QGroupBox {
                background-color: rgba(240, 255, 240, 50);
                border: 1px solid rgba(150, 200, 150, 200);
                border-radius: 4px;
                margin-top: 4px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 6px;
                padding: 0 3px;
            }
        """)
        layout_SD.setContentsMargins(4, 4, 4, 4)
        layout_SD.setSpacing(4)
        # Median + Kernel + Smooth dropdown
        median_smooth_row = QHBoxLayout()
        
        # Add help icon at the start
        median_smooth_row.addWidget(HelpIcon(get_help_text("advanced_smoothing")))

        self.chk_median_filter = QCheckBox("Median filter")
        median_smooth_row.addWidget(self.chk_median_filter)

        median_smooth_row.addWidget(QLabel("Kernel"))
        self.spin_median_size = QSpinBox()
        self.spin_median_size.setRange(1, 15)
        self.spin_median_size.setFixedWidth(55)
        median_smooth_row.addWidget(self.spin_median_size)

        median_smooth_row.addWidget(QLabel("Smooth"))
        self.combo_smooth = QComboBox()
        self.combo_smooth.addItems([
            "None", "Gaussian smooth", "Kernel (mean) smooth", "Savitzky-Golay smooth"
        ])
        median_smooth_row.addWidget(self.combo_smooth)

        layout_SD.addLayout(median_smooth_row)

        # Smooth parameters
        smooth_row = QHBoxLayout()

        smooth_row.addWidget(QLabel("Sigma"))
        self.spin_smooth_sigma = QDoubleSpinBox()
        self.spin_smooth_sigma.setRange(0.1, 10.0)
        self.spin_smooth_sigma.setFixedWidth(65)
        smooth_row.addWidget(self.spin_smooth_sigma)

        smooth_row.addWidget(QLabel("Window"))
        self.spin_smooth_size = QSpinBox()
        self.spin_smooth_size.setRange(3, 51)
        self.spin_smooth_size.setFixedWidth(55)
        smooth_row.addWidget(self.spin_smooth_size)

        smooth_row.addWidget(QLabel("Order"))
        self.spin_smooth_order = QSpinBox()
        self.spin_smooth_order.setRange(1, 6)
        self.spin_smooth_order.setFixedWidth(55)
        smooth_row.addWidget(self.spin_smooth_order)

        layout_SD.addLayout(smooth_row)

        # Despike
        despike_row = QHBoxLayout()

        self.chk_despike = QCheckBox("Remove spikes")
        despike_row.addWidget(self.chk_despike)

        despike_row.addWidget(QLabel("Sigma"))
        self.spin_despike_sigma = QSpinBox()
        self.spin_despike_sigma.setRange(1, 10)
        self.spin_despike_sigma.setFixedWidth(55)
        despike_row.addWidget(self.spin_despike_sigma)

        despike_row.addWidget(QLabel("Radius"))
        self.spin_despike_neighborhood = QSpinBox()
        self.spin_despike_neighborhood.setRange(1, 7)
        self.spin_despike_neighborhood.setFixedWidth(55)
        despike_row.addWidget(self.spin_despike_neighborhood)

        layout_SD.addLayout(despike_row)

        # Remove lines: pick two points on the preview, bad scan lines between
        # them are replaced by the interpolation of the neighbouring lines.
        self._line_points = []
        self._preview_layout = {}
        lines_row = QHBoxLayout()
        self.btn_pick_lines = QPushButton("Remove lines: pick 2 points")
        self.btn_pick_lines.setCheckable(True)
        self.btn_pick_lines.toggled.connect(self._on_pick_lines_toggled)
        lines_row.addWidget(self.btn_pick_lines)
        self.chk_lines_all_frames = QCheckBox("All frames")
        lines_row.addWidget(self.chk_lines_all_frames)
        self.btn_apply_lines = QPushButton("Undo")
        self.btn_apply_lines.setToolTip("Undo the last Remove lines (right-click on the preview to pick/remove)")
        self.btn_apply_lines.clicked.connect(self._undo_remove_lines)
        self._lines_undo = []
        lines_row.addWidget(self.btn_apply_lines)
        layout_SD.addLayout(lines_row)

        self.group_advanced_smooth.setLayout(layout_SD)

    def _build_advanced_actions(self):
        # ============================================================
        #  ADVANCED ACTIONS (GROUP 3)
        # ============================================================

        self.group_advanced_actions = QGroupBox("Advanced Actions")
        layout_PB = QHBoxLayout()
        self.group_advanced_actions.setStyleSheet("""
            QGroupBox {
                background-color: rgba(255, 255, 240, 50);
                border: 1px solid rgba(200, 150, 150, 200);
                border-radius: 4px;
                margin-top: 4px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 6px;
                padding: 0 3px;
            }
        """)
        layout_PB.setContentsMargins(4, 4, 4, 4)
        layout_PB.setSpacing(4)

        # Add help icon at the start
        layout_PB.addWidget(HelpIcon(get_help_text("advanced_actions")))
        
        self.btn_apply_advanced = QPushButton("Apply Advanced")
        self.btn_accept = QPushButton("Accept preview")
        self.btn_restart = QPushButton("Restart editing")

        layout_PB.addWidget(self.btn_apply_advanced)
        layout_PB.addWidget(self.btn_accept)
        layout_PB.addWidget(self.btn_restart)

        self.group_advanced_actions.setLayout(layout_PB)

    def _build_history(self):
        # ============================================================
        #  B2 — HISTORIAL
        # ============================================================
        self.btn_delete_history = QPushButton()
        self.btn_delete_history.setText("Delete history")

        self.list_history = QListWidget()
        self.list_templates = QListWidget()
        self.list_templates.addItem("HS-AFM standard")
        self.list_templates.itemClicked.connect(self._on_template_clicked)
        delete_history = QHBoxLayout()
        delete_history.addWidget(self.btn_delete_history)
        self.btn_load_template = QPushButton("Load template")
       

        delete_history.addWidget(self.btn_load_template)


        self.meta["processing_templates"]["HS-AFM standard"] = [
            ("plane", {"order": 1, "robust": True, "iters": 3}),
            ("line", {"method": "median", "fit": "offset"}),
            ("median", {"size": 3}),
            ("despike", {"k_sigma": 3, "neigh": 3}),
            ("smooth", {"method": "Gaussian smooth", "sigma": 1.0}),
        ]
