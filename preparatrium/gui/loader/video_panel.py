"""Loader video input: loading a video file and editing its calibration.

Part of AFMLoaderWidget: methods split from gui/afm_loader.py during the reorganization (code unchanged).
"""
import os
import numpy as np
import cv2
from PySide6.QtWidgets import QLabel, QListWidgetItem, QListWidgetItem, QLineEdit, QDialog, QDialogButtonBox, QFormLayout, QMessageBox
from PySide6.QtCore import Qt
from preparatrium.core.io.video import (
    find_video_sidecar, read_video_sidecar, read_video_frames, parse_video_calibration, build_video_meta,
)
from preparatrium.core.session import get_session_name, set_session_name, name_from_path
from preparatrium.gui.widgets.file_dialogs import open_dialog


class VideoPanelMixin:
    """Loader video input: loading a video file and editing its calibration."""

    # -------------------------
    # Loading folder / files
    # -------------------------
    def load_video(self):
        path, _ = open_dialog(
            self, "afm_load_video", "Select video", self.current_file_or_folder or "",
            "Video Files (*.avi *.mp4);;All files (*)")
        if not path:
            return

        sidecar = find_video_sidecar(path)
        metadata = {}
        if sidecar:
            try:
                metadata = read_video_sidecar(sidecar)
            except (OSError, ValueError) as exc:
                self.status_label.setText(f"Could not load video metadata: {exc}")
                QMessageBox.warning(self, "Video metadata", f"Could not load video metadata: {exc}")
                return

        try:
            stack, fps = read_video_frames(path)
        except (ValueError, cv2.error) as exc:
            self.status_label.setText(f"Could not load video: {exc}")
            QMessageBox.warning(self, "Load video", f"Could not load video: {exc}")
            return

        try:
            x_range, y_range, numeric_metadata = parse_video_calibration(metadata, self.resolve_meta_value)
        except (TypeError, ValueError) as exc:
            self.status_label.setText(f"Could not load video metadata: {exc}")
            QMessageBox.warning(self, "Video metadata", f"Could not load video metadata: {exc}")
            return

        self._timer.stop()
        templates = self.meta.get("processing_templates", {})
        self.meta = build_video_meta(metadata, templates, path, stack, numeric_metadata, fps,
                                     x_range, y_range, self.meta_aliases)
        self.original_stack = stack
        self.current_stack = stack.copy()
        self.processed_stack = None
        self.current_frame = 0
        self.list_history.clear()
        self.z_grayscale_max_input.setText("255")
        set_session_name(name_from_path(path))
        self.edit_session_name.setText(get_session_name())
        self.current_file_or_folder = os.path.dirname(path)

        was_blocked = self.list_files.blockSignals(True)
        self.list_files.clear()
        for index in range(len(stack)):
            item = QListWidgetItem(f"{name_from_path(path)}_frame_{index:04d}")
            item.setData(Qt.UserRole, ("video_frame", index))
            self.list_files.addItem(item)
        self.list_files.setCurrentRow(0)
        self.list_files.blockSignals(was_blocked)
        self.spin_frame.setRange(0, len(stack) - 1)
        self.slider_time.setRange(0, len(stack) - 1)
        self.spin_frame.setValue(0)
        self.slider_time.setValue(0)
        self.btn_video_calibration.setEnabled(True)
        self.label_grayscale_max.setText("Grayscale max (a.u.)")
        self.meta_title_labels["z_display_min_nm"].setText("Intensity min (a.u.)")
        self.meta_title_labels["z_display_max_nm"].setText("Intensity max (a.u.)")
        self.update_preview()
        self.update_metadata_panel()
        if sidecar is None:
            warning = "Metadata not found, calibration will not be accurate"
            self.status_label.setText(warning)
            QMessageBox.warning(self, "Video metadata", warning)
        else:
            self.status_label.setText(
                f"Loaded {len(stack)} video frames. Intensities are not calibrated heights.")

    def edit_video_calibration(self):
        if self.meta.get("_source_format") != "video":
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Video calibration")
        layout = QFormLayout(dialog)
        fields = {}
        for label, key in (("X range (nm)", "x_range_nm"), ("Y range (nm)", "y_range_nm"),
                           ("FPS", "real_fps"), ("Lines/s", "frame_rate"),
                           ("Channel", "channel")):
            value = self.resolve_meta_value(self.meta, key)
            field = QLineEdit("" if value is None else str(value))
            fields[key] = field
            layout.addRow(label, field)
        layout.addRow(QLabel("Leave unknown values empty. Video intensities are not physical heights."))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        layout.addRow(buttons)
        buttons.rejected.connect(dialog.reject)

        def apply_calibration():
            values = {}
            for key, field in fields.items():
                text = field.text().strip()
                if key != "channel" and text:
                    try:
                        value = float(text)
                        if not np.isfinite(value) or value <= 0:
                            raise ValueError
                    except ValueError:
                        QMessageBox.warning(dialog, "Video calibration",
                                            "Numeric calibration values must be positive finite numbers.")
                        return
                    values[key] = value
                elif text:
                    values[key] = text
            for key in fields:
                for alias in self.meta_aliases.get(key, [key]):
                    self.meta.pop(alias, None)
                if key in values:
                    self.meta[key] = values[key]
            for alias in self.meta_aliases["pixel_size_nm"]:
                self.meta.pop(alias, None)
            if "x_range_nm" in values:
                self.meta["pixel_size_nm"] = values["x_range_nm"] / self.current_stack.shape[2]
            self.update_metadata_panel()
            self.update_preview()
            if self._timer.isActive():
                self._timer.setInterval(self._playback_interval_ms())
            self.status_label.setText("Video calibration updated")
            dialog.accept()

        buttons.accepted.connect(apply_calibration)
        dialog.exec()
