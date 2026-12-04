"""Loader preview: frame rendering, mask overlay and colorbar.

Part of AFMLoaderWidget: methods split from gui/afm_loader.py during the reorganization (code unchanged).
"""
import numpy as np
import cv2
from PySide6.QtWidgets import QLabel
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtCore import Qt
from preparatrium.core.annotations import annotate_frame, get_display_range, COLOR_PALETTES


class PreviewMixin:
    """Loader preview: frame rendering, mask overlay and colorbar."""

    def _preview_target(self):
        return max(1, self.label_preview.width()), max(1, self.label_preview.height())

    def _raw_frame(self, frame, idx, target_size=None):
        """Return a normalized BGR frame without any overlays."""
        arr = np.asarray(frame, dtype=float)
        if arr.ndim != 2:
            raise ValueError("Frame must be 2D grayscale")
        
        finite = np.isfinite(arr)
        metadata = self.meta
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

    def _overlay_frame(self, frame, idx, target_size=None, layout_out=None):
        return annotate_frame(
            frame, idx, self.meta,
            show_timestamp=self.checkbox_overlay.isChecked(),
            show_frame_number=self.checkbox_overlay_frame.isChecked(),
            text_size=self.combo_overlay_text_size.currentText(),
            text_color=self.combo_overlay_text_color.currentText(),
            show_scale_bar=self.checkbox_scale_bar.isChecked(),
            scale_bar_color=self.combo_scale_bar_color.currentText(),
            color_palette=self.combo_color_palette.currentText(),
            target_size=target_size,
            layout_out=layout_out,
            speed_factor=self.speed_multiplier,
            show_speed=self.checkbox_display_speed.isChecked(),
        )

    def update_preview(self):
        """
        Show the current frame using frame_to_qimage_safe.
        Call this function after updating self.current_frame,
        self.processed_stack or self.original_stack.
        """
        base = self.processed_stack if self.processed_stack is not None else self.current_stack
        if base is None:
            self.label_preview.clear()
            self.label_colorbar.clear()
            return

        idx = max(0, min(self.current_frame, len(base) - 1))
        first = self.list_files.item(0)
        first_data = first.data(Qt.UserRole) if first else None
        if (isinstance(first_data, (tuple, list)) and len(first_data) == 2
                and first_data[0] == "video_frame"):
            for widget in (self.spin_frame, self.slider_time, self.list_files):
                previous = widget.blockSignals(True)
                if widget is self.list_files:
                    widget.setCurrentRow(idx)
                else:
                    widget.setValue(idx)
                widget.blockSignals(previous)
        frame = base[idx]

        # If applying overlays, work on a copy and do not modify the original 'frame'
        layout = {}
        frame_disp = self._overlay_frame(frame, idx, self._preview_target(), layout)
        layout.update(out_w=frame_disp.shape[1], out_h=frame_disp.shape[0])
        self._preview_layout = layout
        if self._mask_active:
            frame_disp = self._blend_mask(frame_disp, self._segment_frame(frame), layout)
        ml_mask = self._active_ml_mask()
        if self.chk_show_ml_mask.isChecked() and ml_mask is not None:
            frame_disp = self._blend_mask(frame_disp, ml_mask[idx], layout)

        rgb_frame = np.ascontiguousarray(cv2.cvtColor(frame_disp, cv2.COLOR_BGR2RGB))
        qimg = QImage(rgb_frame.data, rgb_frame.shape[1], rgb_frame.shape[0],
                      rgb_frame.strides[0], QImage.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg)
        pix = pix.scaled(self.label_preview.width(), self.label_preview.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.label_preview.setPixmap(pix)
        self._update_colorbar(frame, pix.height())

    def _update_colorbar(self, frame, height):
        """Draw a vertical colorbar (max on top, min at bottom) in nm."""
        try:
            low, high = get_display_range(frame, self.meta)
            h = max(60, int(height))
            ramp = np.linspace(255, 0, h).astype(np.uint8).reshape(h, 1)
            ramp = np.repeat(ramp, 20, axis=1)
            palette = COLOR_PALETTES.get(self.combo_color_palette.currentText())
            bgr = cv2.cvtColor(ramp, cv2.COLOR_GRAY2BGR) if palette is None else cv2.applyColorMap(ramp, palette)
            # Transparent background (RGBA); ramp opaque, labels and border white
            canvas = np.zeros((h, 90, 4), np.uint8)
            canvas[:, 2:22, :3] = bgr
            canvas[:, 2:22, 3] = 255
            font = cv2.FONT_HERSHEY_SIMPLEX
            white = (255, 255, 255, 255)
            cv2.rectangle(canvas, (2, 0), (21, h - 1), white, 1)
            for text, y in ((f"{high:.4g} nm", 12), (f"{low:.4g} nm", h - 4)):
                cv2.putText(canvas, text, (25, y), font, 0.38, white, 1, cv2.LINE_AA)
            rgba = np.ascontiguousarray(canvas[:, :, [2, 1, 0, 3]])
            qimg = QImage(rgba.data, rgba.shape[1], rgba.shape[0], rgba.strides[0], QImage.Format_RGBA8888).copy()
            self.label_colorbar.setPixmap(QPixmap.fromImage(qimg))
        except Exception:
            self.label_colorbar.clear()

    def _build_video_display(self):
        # ============================================================
        #  C1 — VIDEO DISPLAY
        # ============================================================

        self.label_preview = QLabel("Preview")
        self.label_preview.setAlignment(Qt.AlignCenter)
        self.label_preview.setMinimumSize(480, 360)
        self.label_preview.setMaximumSize(1280, 960)
        self.label_preview.installEventFilter(self)
