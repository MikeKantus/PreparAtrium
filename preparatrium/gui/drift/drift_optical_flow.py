"""Drift panel optical-flow result handling (no button any more, B01).

Part of DriftWindow: methods split from gui/drift_panel.py during the reorganization (code unchanged).
"""
import numpy as np
import cv2
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtCore import Qt
from preparatrium.gui.widgets.qimage import frame_to_qimage_safe
from preparatrium.core.drift.optical_flow import crop_to_mask_union, rescale_to_uint8
from preparatrium.gui.widgets.qimage import numpy_to_qimage_copy


class OpticalFlowMixin:
    """Drift panel optical-flow result handling (no button any more, B01)."""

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
            self.drift_frames, self.drift_masks = crop_to_mask_union(self.drift_frames, self.drift_masks)
        except Exception:
            # Continue without cropping if mask processing fails.
            pass

        # Normalize to uint8 and ensure contiguous storage.
        try:
            self.drift_frames = rescale_to_uint8(self.drift_frames)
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
                    qimg = numpy_to_qimage_copy(frame.astype(np.uint8))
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
