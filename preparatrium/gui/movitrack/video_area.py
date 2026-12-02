"""MoviTrack video area and result display: playback, calibration text, figures shown in the window.

Part of MoviTrackWindow: methods split from gui/movitrack_window.py during the reorganization (code unchanged).
"""
import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSlider, QSplitter, QVBoxLayout, QWidget
from preparatrium.gui.styles.app_theme import section_title
from preparatrium.core.annotations import COLOR_PALETTES
from preparatrium.core.movitrack.frames import pixel_size_nm
from preparatrium.gui.movitrack.constants import VECTOR_STEP, GRID_PRESETS


class MoviTrackVideoMixin:
    """MoviTrack video area and result display: playback, calibration text, figures shown in the window."""

    def _calibration_text(self):
        calib = pixel_size_nm(self.meta, self.stack.shape[1:])
        if calib:
            return f"Calibration: {calib[0]:.3f} x {calib[1]:.3f} nm/px"
        return "No XY calibration in metadata: magnitude_nm will be empty"

    def _analysis_frame(self, f, masked):
        """Frame with the background zeroed when masked analysis is requested."""
        if masked and self.custom_mask is not None:
            return np.where(self.custom_mask[f], self.stack[f], 0).astype(np.uint8)
        return self.stack[f]

    def _build_video_area(self):
        """Result image on the left; original and masked video (synchronized) on the right."""
        def video_label():
            lab = QLabel()
            lab.setAlignment(Qt.AlignCenter)
            lab.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
            lab.setMinimumSize(80, 60)
            return lab

        self.video_label = video_label()
        self.masked_label = video_label()
        self.video_slider = QSlider(Qt.Horizontal)
        self.btn_play = QPushButton("Play")
        self.btn_play.setCheckable(True)
        self.video_frame_label = QLabel("Frame 0")
        self.combo_palette = QComboBox()
        self.combo_palette.addItems(list(COLOR_PALETTES))
        self.combo_palette.currentTextChanged.connect(lambda _t: self._show_video_frame(self.video_slider.value()))
        self._video_timer = QTimer(self)
        self.video_slider.valueChanged.connect(self._show_video_frame)
        self.btn_play.toggled.connect(self._toggle_video)
        self._video_timer.timeout.connect(self._next_video_frame)

        controls = QHBoxLayout()
        controls.addWidget(self.btn_play)
        controls.addWidget(self.video_slider, 1)
        controls.addWidget(self.video_frame_label)
        controls.addWidget(QLabel("Palette"))
        controls.addWidget(self.combo_palette)
        video_col = QVBoxLayout()
        video_col.addWidget(section_title("Video"))
        video_col.addWidget(self.video_label, 1)
        video_col.addWidget(section_title("Masked video"))
        video_col.addWidget(self.masked_label, 1)
        video_col.addLayout(controls)
        video_w = QWidget()
        video_w.setLayout(video_col)

        result_col = QVBoxLayout()
        result_col.addWidget(section_title("Heatmap / vector field"))
        result_col.addWidget(self.display, 1)
        result_w = QWidget()
        result_w.setLayout(result_col)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(result_w)
        splitter.addWidget(video_w)
        splitter.setSizes([800, 500])
        self._refresh_video()
        for w in (self.display, self.video_label, self.masked_label):
            w.installEventFilter(self)
        return splitter

    def _video_interval_ms(self):
        fps = self.meta.get("real_fps") or self.meta.get("fps") or self.meta.get("frame_rate_fps") or 10
        try:
            return max(20, int(round(1000.0 / float(fps))))
        except (TypeError, ValueError, ZeroDivisionError):
            return 100

    def _toggle_video(self, on):
        self.btn_play.setText("Pause" if on else "Play")
        if on:
            self._video_timer.start(self._video_interval_ms())
        else:
            self._video_timer.stop()

    def _next_video_frame(self):
        self.video_slider.setValue((self.video_slider.value() + 1) % len(self.stack))

    def _refresh_video(self):
        """Re-sync the player after the stack or the masks changed."""
        self.video_slider.setRange(0, len(self.stack) - 1)
        self._show_video_frame(self.video_slider.value())

    def _show_video_frame(self, f):
        f = max(0, min(int(f), len(self.stack) - 1))
        original = self.stack[f]
        keep = self._mask_for(f) > 0
        masked = np.where(keep, original, 0).astype(np.uint8)
        cv_palette = COLOR_PALETTES.get(self.combo_palette.currentText())
        for label, gray in ((self.video_label, original), (self.masked_label, masked)):
            g = np.ascontiguousarray(gray)
            h, w = g.shape
            if cv_palette is None:
                qimg = QImage(g.data, w, h, w, QImage.Format_Grayscale8).copy()
            else:
                rgb = cv2.cvtColor(cv2.applyColorMap(g, cv_palette), cv2.COLOR_BGR2RGB)
                if label is self.masked_label:
                    rgb[~keep] = 0
                rgb = np.ascontiguousarray(rgb)
                qimg = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy()
            label.setPixmap(QPixmap.fromImage(qimg).scaled(
                label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.video_frame_label.setText(f"Frame {f} / {len(self.stack) - 1}")

    def _grid_shape(self):
        H, W = self.stack.shape[1:]
        roi = self.roi if self.check_roi.isChecked() else None
        x0, y0, x1, y1 = roi if roi else (0, 0, W, H)
        choice = self.combo_grid.currentText()
        if choice in GRID_PRESETS:
            cols, rows = GRID_PRESETS[choice]
        elif choice == "Custom":
            cols, rows = self.spin_cols.value(), self.spin_rows.value()
        else:
            cols = int(np.ceil((x1 - x0) / VECTOR_STEP))
            rows = int(np.ceil((y1 - y0) / VECTOR_STEP))
        return max(1, min(cols, x1 - x0)), max(1, min(rows, y1 - y0)), roi

    def _show_figure(self, fig):
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        img = np.asarray(fig.canvas.buffer_rgba()).reshape(h, w, 4)[:, :, :3].copy()
        qimg = QImage(img.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self._last_fig_pixmap = QPixmap.fromImage(qimg)
        self._refresh_display()

    def _refresh_display(self):
        if self._last_fig_pixmap is not None:
            self.display.setPixmap(self._last_fig_pixmap.scaled(
                self.display.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _rescale_images(self):
        self._refresh_display()
        self._show_video_frame(self.video_slider.value())
