"""Drift panel previews: original / processed frame display and annotations.

Part of DriftWindow: methods split from gui/drift_panel.py during the reorganization (code unchanged).
"""
import numpy as np
import cv2
from PySide6.QtWidgets import QLabel, QSlider, QSizePolicy, QSizePolicy
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtCore import Qt
from preparatrium.gui.widgets.qimage import frame_to_qimage_safe
from preparatrium.core.annotations import annotate_frame, COLOR_PALETTES
from preparatrium.core.export.render import display_uint8


class DriftPreviewMixin:
    """Drift panel previews: original / processed frame display and annotations."""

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
        image = display_uint8(frame, self.meta, valid_mask)
        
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

    def _refresh_annotation_previews(self, *_):
        self.update_current_frame()
        self.update_processed_frame()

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

    def _build_preview_labels(self):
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
