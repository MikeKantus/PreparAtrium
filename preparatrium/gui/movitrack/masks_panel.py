"""MoviTrack masks: static / custom masks, masked video save and load, mask editor, ROI, polymer tracker.

Part of MoviTrackWindow: methods split from gui/movitrack_window.py during the reorganization (code unchanged).
"""
from dataclasses import asdict
import numpy as np
from preparatrium.core.session import default_filename
from preparatrium.gui.widgets.file_dialogs import save_dialog, open_dialog
from preparatrium.core.movitrack.frames import to_uint8, meta_z_range, skeleton_params_from_meta, pixel_size_nm
from preparatrium.core.movitrack.masks import sample_mask_otsu, clean_mask
from preparatrium.core.movitrack.export import save_masked_video, load_masked_video
from preparatrium.gui.movitrack.constants import FLOW_CONSECUTIVE


class MoviTrackMasksMixin:
    """MoviTrack masks: static / custom masks, masked video save and load, mask editor, ROI, polymer tracker."""

    # ------------------------------------------------------------
    def _static_mask(self):
        """Otsu mask of the first frame, used when no per-frame masks were made."""
        if self._static_cache is None:
            self._static_cache = clean_mask(sample_mask_otsu(self.stack[0]))
        return self._static_cache

    def _mask_for(self, f):
        if self.custom_mask is not None:
            return self.custom_mask[f].astype(np.uint8)
        return self._static_mask()

    def save_masked_video(self):
        """Save the stack with the background removed, plus its masks and calibration (.npz)."""
        if self.custom_mask is None:
            self.status_label.setText("Create the per-frame masks first (Edit mask / profiles)")
            return
        path = save_dialog(
            self, "movitrack_masked_video", "Save masked video", default_filename("masked_video.npz", "_masked_video.npz"), "Masked video (*.npz)")[0]
        if not path:
            return
        if not path.lower().endswith(".npz"):
            path += ".npz"
        try:
            save_masked_video(path, self.raw_stack, self.stack, self.custom_mask, self.meta)
        except OSError as exc:
            self.status_label.setText(f"Could not save masked video: {exc}")
            return
        self.status_label.setText("Masked video saved (.npz for analysis, _preview.avi for viewing)")

    def load_masked_video(self):
        path = open_dialog(
            self, "movitrack_load_masked", "Load masked video", "", "Masked video (*.npz)")[0]
        if not path:
            return
        try:
            frames, masks, meta = load_masked_video(path)
            params = skeleton_params_from_meta(meta)
        except (OSError, KeyError, ValueError) as exc:
            self.status_label.setText(f"Not a valid masked video: {exc}")
            return
        self.raw_stack = np.asarray(frames, dtype=np.float32)
        self.meta = meta
        self._skeleton_params = params
        self.stack = to_uint8(self.raw_stack, *meta_z_range(meta))
        self._static_cache = None
        self.roi = None
        self.residence_last = None
        self.vector_data = None
        self._vector_fig_pixmap = None
        self.btn_export_vectors.setEnabled(False)
        self.btn_export_particle_vectors.setEnabled(False)
        self._set_custom_mask(masks)
        self._update_roi_label()
        note = (" Skeleton detection uses default settings; adjust them in Edit mask / profiles."
                if "particle_skeleton_params" not in meta else "")
        self.status_label.setText(f"Loaded masked video: {len(frames)} frames. " + self._calibration_text() + note)

    def edit_mask(self):
        from preparatrium.gui.movitrack.mask_editor import MaskEditorDialog
        calib = pixel_size_nm(self.meta, self.stack.shape[1:])
        z_amp = None if self.meta.get("video_intensity_only") else (
            self.meta.get("z_display_max_nm") or self.meta.get("z_scale_max_nm"))
        fps = self.meta.get("real_fps") or self.meta.get("fps") or self.meta.get("frame_rate_fps")
        source_files = self.meta.get("source_files") or []
        dlg = MaskEditorDialog(
            self.raw_stack,
            px_x_nm=calib[0] if calib else None, px_y_nm=calib[1] if calib else None,
            z_amp_nm=z_amp, mask=self.custom_mask, dt_s=1.0 / float(fps) if fps else None,
            parent=self, source_filename=self.meta.get("source_filename") or (
                source_files[0] if source_files else None))
        dlg.combo_color_palette.setCurrentText(self.combo_palette.currentText())
        dlg.combo_color_palette.currentTextChanged.connect(self.combo_palette.setCurrentText)
        dlg.set_skeleton_detection_params(self._skeleton_params)

        def apply_mask(masks):
            self._skeleton_params = dlg.skeleton_detection_params()
            self.meta["particle_skeleton_params"] = asdict(self._skeleton_params)
            self._set_custom_mask(masks)

        dlg.mask_applied.connect(apply_mask)
        dlg.exec()

    def _set_custom_mask(self, masks):
        self._clear_particle_skeletons()
        self.custom_mask = np.asarray(masks, dtype=bool)
        self.btn_clear_mask.setEnabled(True)
        self.btn_save_masked.setEnabled(True)
        area = self.custom_mask.reshape(len(self.custom_mask), -1).sum(axis=1)
        self.mask_label.setText(
            f"Mask: custom per frame (mean {area.mean():.0f} px, {area.min()}-{area.max()})")
        self.combo_flow.setCurrentText(FLOW_CONSECUTIVE)
        self._refresh_video()

    def clear_custom_mask(self):
        self._clear_particle_skeletons()
        self.custom_mask = None
        self.btn_clear_mask.setEnabled(False)
        self.mask_label.setText("Mask: automatic (Otsu, first frame)")
        self._refresh_video()

    def select_roi(self):
        from preparatrium.gui.movitrack.mask_editor import RoiPickerDialog
        dlg = RoiPickerDialog(self.raw_stack.mean(axis=0), parent=self)
        if dlg.exec() and dlg.roi:
            self.roi = dlg.roi
        self._update_roi_label()

    def _analysis_masks(self):
        """Per-frame bool masks: the edited custom masks if present, else per-frame Otsu."""
        if self.custom_mask is not None:
            return np.asarray(self.custom_mask, dtype=bool)
        return np.stack([clean_mask(sample_mask_otsu(f)) > 0 for f in self.stack])

    def track_polymer(self, particle_mode=False, modal=True):
        """Open the selected-polymer tracker: click a polymer, split it into segments,
        follow each segment and decompose the motion (see core/polymer_track.py)."""
        from preparatrium.gui.polymers.polymer_tracker_dialog import PolymerTrackerDialog
        n_segments = self.spin_particle_points.value() if particle_mode else None
        dlg = PolymerTrackerDialog(
            self.stack, self.raw_stack, self._analysis_masks(), meta=self.meta, parent=self,
            n_segments=n_segments, preserve_seed_separation=particle_mode)
        if modal:
            dlg.exec()
        else:
            self._particle_tracker_dialog = dlg
            dlg.show()
        return dlg

    def _update_roi_label(self, *_):
        if self.check_roi.isChecked() and self.roi:
            x0, y0, x1, y1 = self.roi
            self.roi_label.setText(f"x {x0}-{x1}, y {y0}-{y1}")
        else:
            self.roi_label.setText("Full frame")
