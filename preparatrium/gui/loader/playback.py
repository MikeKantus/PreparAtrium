"""Loader playback: play/stop, speed, frame stepping.

Part of AFMLoaderWidget: methods split from gui/afm_loader.py during the reorganization (code unchanged).
"""
from PySide6.QtWidgets import QLabel, QPushButton, QHBoxLayout, QComboBox, QSlider, QProgressBar, QSpinBox, QCheckBox, QFrame, QGridLayout, QSpinBox, QCheckBox, QFrame, QGridLayout, QGroupBox, QLineEdit
from PySide6.QtCore import Qt
from preparatrium.gui.widgets.wrapped_label import WrappedLabel


class PlaybackMixin:
    """Loader playback: play/stop, speed, frame stepping."""

    # -------------------------
    # Playback
    # -------------------------
    def start_play(self):
        if self.current_stack is None:
            self.status_label.setText("No stack to play")
            return
        interval = self._playback_interval_ms()
        self._timer.start(interval)
        self.status_label.setText("Playing")

    def _base_fps(self):
        try:
            return float(self.meta.get("real_fps") or self.meta.get("frame_rate") or 10)
        except (TypeError, ValueError):
            return 10.0

    def _playback_interval_ms(self):
        return max(1, int(round(1000.0 / (self._base_fps() * self.speed_multiplier))))

    def update_speed(self):
        try:
            m = float(self.speed_input.text())
            if m <= 0:
                raise ValueError
            self.speed_multiplier = m
            if self._timer.isActive():
                self._timer.setInterval(self._playback_interval_ms())
            self.status_label.setText(f"Speed multiplier set to {m}")
        except ValueError:
            self.status_label.setText("Invalid speed multiplier")

    def stop_play(self):
        self._timer.stop()
        self.status_label.setText("Paused")

    def _advance_frame(self):
        if self.current_stack is None:
            return
        self.current_frame = (self.current_frame + 1) % len(self.current_stack)
        self.update_preview()

    def prev_frame(self):
        if self.current_stack is None:
            return
        self.current_frame = max(0, self.current_frame - 1)
        self.update_preview()

    def next_frame(self):
        if self.current_stack is None:
            return
        self.current_frame = min(len(self.current_stack) - 1, self.current_frame + 1)
        self.update_preview()

    def on_spin_frame_changed(self, val):
        self.current_frame = val
        self.update_preview()

    def on_slider_time_changed(self, val):
        self.current_frame = val
        self.update_preview()

    def _build_display_playback(self):
        # ============================================================
        #  D2 — DISPLAY + PLAYBACK + METADATA
        # ============================================================

        # Display box
        display_box = QGroupBox("Display")
        display_box.setStyleSheet("""
            QGroupBox {
                background-color: rgba(240, 240, 255, 50);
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
        display_grid = QGridLayout(display_box)

        self.slider_lower = QSlider(Qt.Horizontal)
        self.slider_upper = QSlider(Qt.Horizontal)
        self.slider_lower.setRange(0, 100)
        self.slider_upper.setRange(0, 100)
        self.slider_upper.setValue(100)
        self.checkbox_overlay =  QCheckBox("Overlay timestamp")
        self.checkbox_overlay_frame = QCheckBox("Overlay frame #")
        self.combo_overlay_text_size = QComboBox()
        self.combo_overlay_text_size.addItems(["Small", "Medium", "Large"])
        self.combo_overlay_text_color = QComboBox()
        self.combo_overlay_text_color.addItems(["White", "Black", "Yellow", "Cyan", "Red"])
        self.checkbox_scale_bar = QCheckBox("Scale bar")
        self.checkbox_display_speed = QCheckBox("Display speed")
        self.combo_scale_bar_color = QComboBox()
        self.combo_scale_bar_color.addItems(["White", "Black", "Yellow", "Cyan", "Red"])
        self.combo_color_palette = QComboBox()
        self.combo_color_palette.addItems(["Grayscale", "Viridis", "Plasma", "Turbo", "Hot"])
        self.z_grayscale_max_input = QLineEdit()
        self.btn_set_grayscale_median = QPushButton("Set median")
        self.btn_set_grayscale_max = QPushButton("Set max")

        display_grid.addWidget(QLabel("Lower threshold"), 0, 0)
        display_grid.addWidget(self.slider_lower, 0, 1, 1, 3)
        display_grid.addWidget(QLabel("Upper threshold"), 1, 0)
        display_grid.addWidget(self.slider_upper, 1, 1, 1, 3)
        display_grid.addWidget(self.checkbox_overlay, 2, 0)
        display_grid.addWidget(self.checkbox_overlay_frame, 2, 1)
        display_grid.addWidget(self.checkbox_scale_bar, 3, 0)
        display_grid.addWidget(self.checkbox_display_speed, 3, 1)
        display_grid.addWidget(QLabel("Text size"), 4, 0)
        display_grid.addWidget(self.combo_overlay_text_size, 4, 1)
        display_grid.addWidget(QLabel("Text color"), 4, 2)
        display_grid.addWidget(self.combo_overlay_text_color, 4, 3)
        display_grid.addWidget(QLabel("Scale bar color"), 5, 0)
        display_grid.addWidget(self.combo_scale_bar_color, 5, 1)
        display_grid.addWidget(QLabel("Video palette"), 5, 2)
        display_grid.addWidget(self.combo_color_palette, 5, 3)
        self.label_grayscale_max = QLabel("Grayscale Z max (nm)")
        display_grid.addWidget(self.label_grayscale_max, 6, 0)
        display_grid.addWidget(self.z_grayscale_max_input, 6, 1)
        display_grid.addWidget(self.btn_set_grayscale_median, 7, 0)
        display_grid.addWidget(self.btn_set_grayscale_max, 7, 1)

        # Playback
        self.btn_prev = QPushButton("Prev")
        self.btn_play = QPushButton("Play")
        self.btn_pause = QPushButton("Pause")
        self.btn_next = QPushButton("Next")
        self.spin_frame = QSpinBox()
        self.slider_time = QSlider(Qt.Horizontal)

        play_row = QHBoxLayout()
        play_row.addWidget(self.btn_prev)
        play_row.addWidget(self.btn_play)
        play_row.addWidget(self.btn_pause)
        play_row.addWidget(self.btn_next)
        play_row.addWidget(QLabel("Frame"))
        play_row.addWidget(self.spin_frame)

        # Speed
        self.speed_input = QLineEdit("1.0")
        self.btn_set_speed = QPushButton("Set speed")
        speed_row = QHBoxLayout()
        speed_row.addWidget(QLabel("Speed"))
        speed_row.addWidget(self.speed_input)
        speed_row.addWidget(self.btn_set_speed)

        # Status + progress
        self.status_label = WrappedLabel("Status: ready")
        self.progress = QProgressBar()
        self.progress.setVisible(False)

        # Metadata panel
        self.meta_frame = QFrame()
        meta_layout = QGridLayout(self.meta_frame)
        self.meta_labels = {}
        self.meta_title_labels = {}

        for i, (label, key) in enumerate([
            ("Num Imgs", "num_imgs"),
            ("y pixels", "y_pixels"),
            ("x pixels", "x_pixels"),
            ("X-Range (nm)", "x_range_nm"),
            ("nm/pixel", "pixel_size_nm"),
            ("Z min (nm)", "z_display_min_nm"),
            ("Z max (nm)", "z_display_max_nm"),
            ("Line/s", "frame_rate"),
            ("FPS", "real_fps"),
            ("Channel", "channel")
        ]):
            title = QLabel(label)
            meta_layout.addWidget(title, i, 0)
            self.meta_title_labels[key] = title
            val = QLabel("-")
            meta_layout.addWidget(val, i, 1)
            self.meta_labels[key] = val
        return display_box, play_row, speed_row
