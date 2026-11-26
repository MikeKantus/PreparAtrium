"""Drift panel result handling: accept / discard preview, trim, restore original, progress.

Part of DriftWindow: methods split from gui/drift_panel.py during the reorganization (code unchanged).
"""
import numpy as np
from preparatrium.core.drift.canvas import crop_to_union_area


class DriftTrimMixin:
    """Drift panel result handling: accept / discard preview, trim, restore original, progress."""

    def accept_preview(self):
        if self.processed_stack is None:
            self.status_label.setText("No processed preview to accept")
            return
        accepted_stack = self.processed_stack
        accepted_masks = self.processed_masks
        if accepted_masks is not None and len(accepted_masks) == len(accepted_stack):
            try:
                accepted_stack, accepted_masks = crop_to_union_area(accepted_stack, accepted_masks)
            except (ValueError, IndexError):
                # Keep the full preview if no valid coverage region exists.
                accepted_stack = self.processed_stack.copy()
                accepted_masks = None

        self.current_stack = np.asarray(accepted_stack).copy()
        self.current_masks = None if accepted_masks is None else np.asarray(accepted_masks, dtype=bool).copy()
        self.slider_current.setMaximum(len(self.current_stack) - 1)
        self.slider_current.setValue(0)
        self.update_current_frame(0)
        self.processed_stack = None
        self.processed_masks = None
        self.processed_drifts = None
        self.slider_processed.setMaximum(0)
        self.label_processed.clear()
        self.label_processed.setText("Processed stack not available")
        self.status_label.setText("Preview accepted as current stack")

    def discard_preview(self):
        if self.processed_drifts is not None:
            self.tm_drifts = None
        self.processed_stack = None
        self.processed_masks = None
        self.processed_drifts = None
        self.slider_processed.setMaximum(0)
        self.label_processed.clear()
        self.label_processed.setText("Processed stack not available")
        self.status_label.setText("Preview discarded")

    def _reset_trim_sliders(self):
        last = len(self.frames) - 1
        self.trim_start.setMaximum(last)
        self.trim_end.setMaximum(last)
        self.trim_start.setValue(0)
        self.trim_end.setValue(last)
        self._update_trim_labels()

    def _update_trim_labels(self):
        self.label_trim_start.setText(f"Frame {self.frame_offset + self.trim_start.value()}")
        self.label_trim_end.setText(f"Frame {self.frame_offset + self.trim_end.value()}")

    def _on_trim_start_changed(self, value):
        if value > self.trim_end.value():
            self.trim_end.setValue(value)
        self._update_trim_labels()

    def _on_trim_end_changed(self, value):
        if value < self.trim_start.value():
            self.trim_start.setValue(value)
        self._update_trim_labels()

    def apply_trim(self):
        if self.frames is None:
            return
        s = self.trim_start.value()
        e = self.trim_end.value()
        first, last = self.frame_offset + s, self.frame_offset + e
        self.frames = self.frames[s:e+1]
        self.frame_offset = first
        self.current_stack = self.frames.copy()
        self.current_masks = None
        self.processed_stack = None
        self.processed_masks = None
        self.processed_drifts = None
        self.tm_drifts = None
        self.slider_original.setMaximum(len(self.frames) - 1)
        self.slider_current.setMaximum(len(self.current_stack) - 1)
        self.slider_processed.setMaximum(0)
        self._reset_trim_sliders()
        self.update_original_frame(0)
        self.update_current_frame(0)
        self.label_processed.setText("Processed stack not available")
        self.status_label.setText(f"Trim applied: {first} → {last}")

    def restore_original(self):
        if self.original_frames is None:
            return
        self.frames = self.original_frames.copy()
        self.frame_offset = 0
        self.current_stack = self.frames.copy()
        self.current_masks = None
        self.processed_stack = None
        self.processed_masks = None
        self.processed_drifts = None
        self.tm_drifts = None
        self.slider_original.setMaximum(len(self.frames) - 1)
        self.slider_current.setMaximum(len(self.current_stack) - 1)
        self.slider_processed.setMaximum(0)
        self._reset_trim_sliders()
        self.update_original_frame(0)
        self.update_current_frame(0)
        self.label_processed.setText("Processed stack not available")
        self.status_label.setText("Original video restored")

    # ============================================================
    #                  UPDATE PROGRESS
    # ============================================================
    def update_progress(self, pct, remaining):
            self.progress.setValue(pct)
            self.status_label.setText(
                f"{pct}% completed — Estimated remaining time: {remaining:.1f} s"
            )
