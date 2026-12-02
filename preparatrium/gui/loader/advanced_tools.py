"""Loader advanced tools: object mask, masked flatten, FFT clean, remove lines.

Part of AFMLoaderWidget: methods split from gui/afm_loader.py during the reorganization (code unchanged).
"""
import numpy as np
import cv2
from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QComboBox, QSlider, QApplication, QSpinBox, QGridLayout, QSpinBox, QGridLayout, QGroupBox
from PySide6.QtCore import Qt
from preparatrium.core.processing.remove_lines import remove_lines_in_frames
from preparatrium.core.processing.advanced_flatten import masked_flatten, ROW_METHODS
from preparatrium.core.processing.fft_clean import masked_fft_clean
from preparatrium.core.processing.segmentation import (
    METHODS as SEG_METHODS, BACKGROUNDS as SEG_BACKGROUNDS,
    DEFAULT_PARAMS as SEG_DEFAULTS, segment_frame,
)
from preparatrium.gui.utils import HelpIcon, get_help_text


class AdvancedToolsMixin:
    """Loader advanced tools: object mask, masked flatten, FFT clean, remove lines."""

    # -------------------------
    # Live object mask (Advanced flattening)
    # -------------------------
    def _detect_params(self):
        p = dict(SEG_DEFAULTS)
        p.update(
            background=self.combo_detect_background.currentText(),
            sigma=float(self.slider_detect_smoothing.value()),
            dark=self.combo_detect_polarity.currentIndex() == 1,
            method=self.combo_detect_method.currentText(),
            offset=float(self.slider_detect_threshold.value()),
            manual=50.0,
        )
        return p

    def _segment_frame(self, frame):
        mask, _ = segment_frame(np.nan_to_num(np.asarray(frame, dtype=np.float32)), self._detect_params())
        return mask

    def _on_detect_toggled(self, on):
        self._mask_active = bool(on)
        self.update_preview()

    def _refresh_mask_overlay(self, *_):
        if self._mask_active:
            self.update_preview()

    def _deactivate_mask(self):
        self._mask_active = False
        btn = getattr(self, "btn_detect_objects", None)
        if btn is not None and btn.isChecked():
            btn.blockSignals(True)
            btn.setChecked(False)
            btn.blockSignals(False)

    @staticmethod
    def _blend_mask(img_bgr, mask, layout):
        """Tint the masked pixels red over the image area of an annotated frame."""
        x, y, w, h = layout["img_x"], layout["img_y"], layout["img_w"], layout["img_h"]
        roi = img_bgr[y:y + h, x:x + w]
        m = cv2.resize(mask.astype(np.uint8), (roi.shape[1], roi.shape[0]),
                       interpolation=cv2.INTER_NEAREST).astype(bool)
        roi[m] = (0.65 * roi[m] + 0.35 * np.array([0, 0, 255])).astype(np.uint8)
        return img_bgr

    def _flatten_base_stack(self):
        return self.current_stack

    def _masked_stack_op(self, func, label):
        """Run func(frame, mask) on every frame using the live detection settings."""
        base = self._flatten_base_stack()
        if base is None:
            self.status_label.setText("No stack loaded.")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            out = np.array([func(f, self._segment_frame(f)) for f in base], dtype=np.float32)
        finally:
            QApplication.restoreOverrideCursor()
        self.processed_stack = out  # also hides the live mask
        self._pending_history = [f"{label} applied"]
        self.update_preview()
        self.status_label.setText(f"{label} applied.")

    def advanced_flatten(self, frame, mask):
        """Plane + row alignment fitted outside the mask (TopoStats / Gwyddion style), applied to the whole frame."""
        return masked_flatten(
            frame, mask, plane_order=self.spin_flat_order.value(),
            row_method=self.combo_flat_rows.currentText(), grow=self.spin_flat_grow.value())

    def _apply_advanced_flatten(self):
        self._masked_stack_op(self.advanced_flatten, "Advanced flatten")

    def _apply_fft_clean(self):
        self._masked_stack_op(self.fft_clean, "FFT artifact removal")

    def fft_clean(self, frame, mask):
        return masked_fft_clean(frame, mask, grow=self.spin_flat_grow.value())

    # -------------------------
    # Remove lines tool
    # -------------------------
    def _on_pick_lines_toggled(self, on):
        self._line_points = []
        self.label_preview.setCursor(Qt.CrossCursor if on else Qt.ArrowCursor)
        if on:
            self.status_label.setText("Remove lines: click the first and last bad line on the preview.")

    def _pick_line_at(self, pos, apply_on_second=False):
        pix = self.label_preview.pixmap()
        lay = self._preview_layout
        if pix is None or pix.isNull() or not lay:
            return
        off_x = (self.label_preview.width() - pix.width()) / 2
        off_y = (self.label_preview.height() - pix.height()) / 2
        s = pix.width() / lay["out_w"]
        oy = (pos.y() - off_y) / s - lay["img_y"]
        if not 0 <= oy < lay["img_h"]:
            self.status_label.setText("Click inside the image area.")
            return
        row = int(oy / lay["img_h"] * lay["native_h"])
        row = max(0, min(lay["native_h"] - 1, row))
        if len(self._line_points) >= 2:
            self._line_points = []
        self._line_points.append(row)
        if len(self._line_points) == 1:
            self.status_label.setText(f"Line {row} selected. Click the second point.")
        else:
            a, b = sorted(self._line_points)
            if apply_on_second:
                self._apply_remove_lines()
            else:
                self.status_label.setText(f"Lines {a}-{b} selected.")
                self._apply_remove_lines()

    def _undo_remove_lines(self):
        if not self._lines_undo:
            self.status_label.setText("Nothing to undo.")
            return
        owner, result, previous, previous_history, msg = self._lines_undo.pop()
        if owner is not self.current_stack or result is not self.processed_stack:
            self._lines_undo.clear()
            self.status_label.setText("Nothing to undo.")
            return
        self.processed_stack = previous
        self._pending_history = previous_history
        self.update_preview()
        self.status_label.setText(f"Undone: {msg}")

    def _apply_remove_lines(self):
        base = self.processed_stack if self.processed_stack is not None else self.current_stack
        if base is None:
            self.status_label.setText("No stack loaded.")
            self._line_points = []
            return
        if not self._line_points:
            self.status_label.setText("Pick one or two points first.")
            return
        y_a = self._line_points[0]
        y_b = self._line_points[-1]
        frames = range(base.shape[0]) if self.chk_lines_all_frames.isChecked() \
            else [max(0, min(self.current_frame, base.shape[0] - 1))]
        stack = remove_lines_in_frames(base, y_a, y_b, frames)
        a, b = sorted((y_a, y_b))
        msg = f"Remove lines {a}-{b} ({'all frames' if len(frames) > 1 else 'frame ' + str(frames[0])})"
        previous_history = list(self._pending_history)
        self._lines_undo.append((self.current_stack, stack, self.processed_stack, previous_history, msg))
        del self._lines_undo[:-10]
        self.processed_stack = stack
        self._pending_history = previous_history + [msg]
        self.update_preview()
        self.status_label.setText(msg + " applied. Accept preview to keep it.")
        self._line_points = []

    def _build_flattening(self):
        # ============================================================
        #  ADVANCED FLATTENING PANEL
        # ============================================================

        self.group_advanced_flat = QGroupBox("Advanced Flattening")
        layout_advF = QVBoxLayout()
        self.group_advanced_flat.setStyleSheet("""
            QGroupBox {
                background-color: rgba(255, 240, 240, 50);
                border: 1px solid rgba(200, 150, 200, 200);
                border-radius: 4px;
                margin-top: 4px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 6px;
                padding: 0 3px;
            }
        """)
        layout_advF.setContentsMargins(4, 4, 4, 4)
        layout_advF.setSpacing(4)

        # --- Object detection (live mask drawn over the preview) ---
        detect_header = QHBoxLayout()
        detect_header.addWidget(HelpIcon(get_help_text("advanced_flattening")))
        detect_header.addStretch()
        layout_advF.addLayout(detect_header)
        
        self.btn_detect_objects = QPushButton("Detect objects (live mask)")
        self.btn_detect_objects.setCheckable(True)
        self.btn_detect_objects.toggled.connect(self._on_detect_toggled)

        self.combo_detect_method = QComboBox()
        self.combo_detect_method.addItems(SEG_METHODS)
        self.combo_detect_background = QComboBox()
        self.combo_detect_background.addItems(SEG_BACKGROUNDS)
        self.combo_detect_background.setCurrentText("Plane")
        self.combo_detect_polarity = QComboBox()
        self.combo_detect_polarity.addItems(["Bright objects", "Dark objects"])
        self.combo_detect_polarity.setCurrentIndex(1)

        # Threshold offset in % of the data range; smoothing sigma in px
        self.slider_detect_threshold = QSlider(Qt.Horizontal)
        self.slider_detect_threshold.setRange(-50, 50)
        self.slider_detect_threshold.setValue(0)

        self.slider_detect_smoothing = QSlider(Qt.Horizontal)
        self.slider_detect_smoothing.setRange(0, 10)
        self.slider_detect_smoothing.setValue(1)

        detect_layout = QGridLayout()
        detect_layout.addWidget(QLabel("Method"), 0, 0)
        detect_layout.addWidget(self.combo_detect_method, 0, 1)
        detect_layout.addWidget(QLabel("Background"), 0, 2)
        detect_layout.addWidget(self.combo_detect_background, 0, 3)
        detect_layout.addWidget(QLabel("Objects"), 1, 0)
        detect_layout.addWidget(self.combo_detect_polarity, 1, 1, 1, 3)
        detect_layout.addWidget(QLabel("Threshold offset (%)"), 2, 0)
        detect_layout.addWidget(self.slider_detect_threshold, 2, 1, 1, 3)
        detect_layout.addWidget(QLabel("Smoothing (px)"), 3, 0)
        detect_layout.addWidget(self.slider_detect_smoothing, 3, 1, 1, 3)

        # Masked flatten model (Gwyddion / TopoStats style)
        self.spin_flat_order = QSpinBox()
        self.spin_flat_order.setRange(1, 3)
        self.spin_flat_order.setValue(1)
        self.combo_flat_rows = QComboBox()
        self.combo_flat_rows.addItems(ROW_METHODS)
        self.spin_flat_grow = QSpinBox()
        self.spin_flat_grow.setRange(0, 30)
        self.spin_flat_grow.setValue(3)
        detect_layout.addWidget(QLabel("Plane order"), 4, 0)
        detect_layout.addWidget(self.spin_flat_order, 4, 1)
        detect_layout.addWidget(QLabel("Mask grow (px)"), 4, 2)
        detect_layout.addWidget(self.spin_flat_grow, 4, 3)
        detect_layout.addWidget(QLabel("Row alignment"), 5, 0)
        detect_layout.addWidget(self.combo_flat_rows, 5, 1, 1, 3)
        detect_layout.setColumnStretch(1, 1)
        detect_layout.setColumnStretch(3, 1)
        for w in (self.combo_detect_method, self.combo_detect_background, self.combo_detect_polarity):
            w.currentIndexChanged.connect(self._refresh_mask_overlay)
        for w in (self.slider_detect_threshold, self.slider_detect_smoothing):
            w.valueChanged.connect(self._refresh_mask_overlay)

        # --- Advanced flatten ---
        self.btn_apply_adv_flat = QPushButton("Apply advanced flatten")
        self.btn_apply_adv_flat.clicked.connect(self._apply_advanced_flatten)

        # --- FFT cleaning ---
        self.btn_apply_fft = QPushButton("Apply FFT artifact removal")
        self.btn_apply_fft.clicked.connect(self._apply_fft_clean)

        # Add widgets to panel
        layout_advF.addWidget(self.btn_detect_objects)
        layout_advF.addLayout(detect_layout)
        buttons_advF = QHBoxLayout()
        buttons_advF.addWidget(self.btn_apply_adv_flat)
        buttons_advF.addWidget(self.btn_apply_fft)

        layout_advF.addLayout(buttons_advF)


        self.group_advanced_flat.setLayout(layout_advF)
