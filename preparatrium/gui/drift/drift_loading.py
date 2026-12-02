"""Drift panel input: (re)loading a stack or a video, default names, opening kymograph / MoviTrack.

Part of DriftWindow: methods split from gui/drift_panel.py during the reorganization (code unchanged).
"""
import json
import os
import numpy as np
from preparatrium.core.session import get_session_name, default_filename
from preparatrium.gui.widgets.file_dialogs import open_dialog
from preparatrium.core.io.video import read_avi_frames


class DriftLoadingMixin:
    """Drift panel input: (re)loading a stack or a video, default names, opening kymograph / MoviTrack."""

    def reset_and_load_stack(self, stack, meta=None):
        """Resets all internal drift state and loads a new stack."""
        self.stack = np.asarray(stack).copy()
        self.meta = dict(meta) if meta is not None else {}

        self.frames = self.stack.copy()
        self.original_frames = self.frames.copy()
        self.current_stack = self.frames.copy()
        self.current_masks = None
        self.frame_offset = 0

        # Clear all previews and calculated drift results
        self.processed_stack = None
        self.processed_masks = None
        self.processed_drifts = None
        self.tm_frames = None
        self.tm_masks = None
        self.tm_drifts = None
        self.drift_frames = None
        self.drift_masks = None
        self.drift_drifts = None
        self.initial_ecc_frame = None
        self.initial_ecc_masks = None
        self.ecc_frames = None
        self.ecc_masks = None
        self.particle_points = []
        self.particle_radii = []
        self._pending_point = None
        self.particle_drifts = None
        self.particle_confidence = None

        self.slider_original.setMaximum(len(self.frames) - 1)
        self.slider_current.setMaximum(len(self.current_stack) - 1)
        self.slider_drift.setMaximum(0)
        self.slider_fine_ecc.setMaximum(0)
        self.slider_processed.setMaximum(0)

        self.trim_start.setMaximum(len(self.frames) - 1)
        self.trim_start.setValue(0)
        self.trim_end.setMaximum(len(self.frames) - 1)
        self.trim_end.setValue(len(self.frames) - 1)
        self._update_trim_labels()

        self.update_original_frame(0)
        self.update_current_frame(0)
        self.label_processed.clear()
        self.label_processed.setText("Processed stack not available")
        self.status_label.setText(f"Video reset & loaded from AFMLoader: {len(self.frames)} frames")

    def _default_name_from_source(self, suffix):
        """Generate default filename based on the original source filename."""
        name = get_session_name()
        if name:
            return default_filename("", suffix)
        name = self.meta.get("source_filename")
        if name:
            base = os.path.splitext(name)[0]
            return f"{base}{suffix}"
        return f"output{suffix}"

    def open_kymo_panel(self):
        if self.current_stack is None:
            self.status_label.setText("No current stack available")
            return

        from preparatrium.gui.kymograph.kymo_panel import KymoPanel
        self.kymo_window = KymoPanel(stack=self.current_stack, meta=self.meta)
        self.kymo_window.show()

    def open_movitrack(self):
        if self.current_stack is None:
            self.status_label.setText("No current stack available")
            return

        from preparatrium.gui.movitrack.movitrack_window import MoviTrackWindow
        self.movitrack_window = MoviTrackWindow(stack=self.current_stack, meta=self.meta)
        self.movitrack_window.show()

    def load_video(self):
        path = open_dialog(
            self, "drift_load_video", "Select video", "", "AVI Files (*.avi)"
        )[0]
        if not path:
            return

        # -------------------------
        # Load video frames
        # -------------------------
        self.frames = read_avi_frames(path)
        self.original_frames = self.frames.copy()
        self.current_stack = self.frames.copy()
        self.current_masks = None
        self.frame_offset = 0
        self.processed_stack = None
        self.tm_drifts = None

        # -------------------------
        # Try to load metadata JSON
        # -------------------------
        metadata_path = os.path.splitext(path)[0] + "_metadata.json"
        if os.path.exists(metadata_path):
            try:
                with open(metadata_path, "r", encoding="utf-8") as f:
                    self.meta = json.load(f)
                self.status_label.setText(
                    f"Video loaded ({len(self.frames)} frames) + metadata"
                )
            except Exception as e:
                self.meta = {}
                self.status_label.setText(
                    f"Video loaded ({len(self.frames)} frames), but metadata failed: {e}"
                )
        else:
            # No metadata file found
            self.meta = {}
            self.status_label.setText(
                f"Video loaded ({len(self.frames)} frames), no metadata file found"
            )

        # -------------------------
        # Update UI sliders
        # -------------------------
        self.slider_original.setMaximum(len(self.frames) - 1)
        self.slider_current.setMaximum(len(self.current_stack) - 1)
        self.slider_drift.setMaximum(0)
        self.slider_fine_ecc.setMaximum(0)
        self.slider_processed.setMaximum(0)

        self.trim_start.setMaximum(len(self.frames) - 1)
        self.trim_end.setMaximum(len(self.frames) - 1)
        self.trim_start.setValue(0)
        self.trim_end.setValue(len(self.frames) - 1)
        self._update_trim_labels()

        # -------------------------
        # Update preview frames
        # -------------------------
        self.update_original_frame(0)
        self.update_current_frame(0)
        self.label_processed.setText("Processed stack not available")
