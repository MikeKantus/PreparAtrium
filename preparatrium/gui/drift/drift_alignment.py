"""Drift panel alignment: ECC and template matching runs and their frame viewers, drift plot.

Part of DriftWindow: methods split from gui/drift_panel.py during the reorganization (code unchanged).
"""
import numpy as np
from PySide6.QtGui import QPixmap
from PySide6.QtCore import Qt
from preparatrium.gui.widgets.qimage import frame_to_qimage_safe
from preparatrium.core.drift.canvas import crop_to_union_area
from preparatrium.core.drift.pipeline import DriftPipeline, initial_ecc_global
from preparatrium.gui.widgets.qimage import numpy_to_qimage_copy
from preparatrium.gui.drift.plot_window import PlotWindow


class DriftAlignmentMixin:
    """Drift panel alignment: ECC and template matching runs and their frame viewers, drift plot."""

    def align_initial_ecc(self):
        if self.current_stack is None:
            self.status_label.setText("Load a video first")
            return

        self.status_label.setText("Aligning ECC (first pass)...")
        self.progress.setValue(0)
        self.tm_drifts = None

        # 1.-4. Otsu mask of the first frame, ECC alignment, mask propagation
        ecc_frames, ecc_masks_raw = initial_ecc_global(self.current_stack)

        # 5. Auto-crop to the area valid in every frame
        valid_masks = ecc_masks_raw
        try:
            ecc_frames, valid_masks = crop_to_union_area(ecc_frames, valid_masks)
        except ValueError:
            self.status_label.setText("ECC produced no valid frame coverage")
            return

        # 6. Save results
        self.initial_ecc_frame = ecc_frames
        self.initial_ecc_masks = valid_masks
        self._set_processed_stack(ecc_frames, valid_masks)

        self.status_label.setText("Initial ECC completed")
        self.progress.setValue(100)

    # This function must remain at class indentation.
    def update_initial_ecc_frame(self, idx):
        if self.initial_ecc_frame is None:
            return
        idx = max(0, min(idx, len(self.initial_ecc_frame) - 1))
        frame = self.initial_ecc_frame[idx]

        try:
            qimg = frame_to_qimage_safe(frame)
        except Exception:
            qimg = numpy_to_qimage_copy(frame)

        pix = QPixmap.fromImage(qimg)
        if hasattr(self, "label_initial_ecc") and self.label_initial_ecc is not None:
            target_w = max(1, self.label_initial_ecc.width())
            target_h = max(1, self.label_initial_ecc.height())
            self.label_initial_ecc.setPixmap(
                pix.scaled(target_w, target_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )

    def align_initial_ecc_sequential(self):
        if self.current_stack is None:
            self.status_label.setText("Load a video first")
            return

        from preparatrium.core.drift.pipeline import DriftPipeline
        self.tm_drifts = None
        pipeline = DriftPipeline(self.current_stack)

        ecc_frames, ecc_masks, transforms, H_pad, W_pad = pipeline.run_ecc1_sequential()
        try:
            ecc_frames, ecc_masks = crop_to_union_area(ecc_frames, ecc_masks)
        except ValueError:
            self.status_label.setText("Sequential ECC produced no valid frame coverage")
            return

        self.initial_ecc_frame = ecc_frames
        self.initial_ecc_masks = ecc_masks
        self._set_processed_stack(ecc_frames, ecc_masks)

        self.status_label.setText("Sequential ECC completed")

    def align_template_matching(self):
        if self.current_stack is None:
            self.status_label.setText("Load a video first")
            return

        self.status_label.setText("Aligning drift (Template Matching)...")
        self.progress.setValue(0)

        from preparatrium.core.drift.pipeline import DriftPipeline
        pipeline = DriftPipeline(self.current_stack)

        aligned, masks, drifts, conf = pipeline.run_tm_global(self.current_stack)

        # Save results
        self.tm_frames = aligned
        self.tm_masks = masks
        self.tm_drifts = drifts
        self.tm_confidence = conf

        # Smooth drift
        drifts_smooth, segments = DriftPipeline.process_tm_drifts(drifts, conf)
        self.tm_drifts = drifts_smooth
        self.tm_segments = segments

        # Update UI
        self._set_processed_stack(aligned, masks, drifts)

        self.status_label.setText("Template Matching completed")
        self.progress.setValue(100)

    def align_template_matching_sequential(self):
        if self.current_stack is None:
            self.status_label.setText("Load a video first")
            return

        from preparatrium.core.drift.pipeline import DriftPipeline
        pipeline = DriftPipeline(self.current_stack)

        aligned, masks, drifts, conf = pipeline.run_tm_sequential(self.current_stack)

        self.tm_frames = aligned
        self.tm_masks = masks
        self.tm_drifts = drifts
        self.tm_confidence = conf

        self._set_processed_stack(aligned, masks, drifts)

        self.status_label.setText("Sequential TM completed")

    def update_template_matching_frame(self, idx=None):
        """
        Show frame idx from self.tm_frames in self.label_drift,
        using self.tm_masks to mark areas outside the field of view.
        """
        if self.tm_frames is None:
            return

        if idx is None:
            try:
                idx = int(self.slider_drift.value())
            except Exception:
                idx = 0

        idx = max(0, min(idx, len(self.tm_frames) - 1))
        frame = self.tm_frames[idx]

        mask = None
        if self.tm_masks is not None and idx < len(self.tm_masks):
            mask = self.tm_masks[idx]

        display = np.asarray(frame).copy()
        if mask is not None:
            try:
                display[mask == 0] = 255
            except Exception:
                pass

        try:
            qimg = frame_to_qimage_safe(display)
        except Exception:
            qimg = numpy_to_qimage_copy(display)

        pix = QPixmap.fromImage(qimg)

        target_w = max(1, self.label_drift.width())
        target_h = max(1, self.label_drift.height())
        self.label_drift.setPixmap(
            pix.scaled(target_w, target_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )

    def show_drift(self):
        if self.tm_drifts is None:
            self.status_label.setText("Run Template Matching first")
            return
        win = PlotWindow(self.tm_drifts, parent=self)
        win.exec()
