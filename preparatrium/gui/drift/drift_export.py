"""Drift panel export: aligned / overlay videos, transparent PNG frames, metadata JSON.

Part of DriftWindow: methods split from gui/drift_panel.py during the reorganization (code unchanged).
"""
import os
from pathlib import Path
import numpy as np
from preparatrium.core.session import get_session_name, default_filename
from preparatrium.gui.widgets.file_dialogs import save_dialog
from preparatrium.core.export.video import open_xvid_writer, write_export_metadata, write_alpha_png, json_default


class DriftExportMixin:
    """Drift panel export: aligned / overlay videos, transparent PNG frames, metadata JSON."""

    def _save_alpha_frames(self, folder, frames, masks):
        """PNG sequence (BGRA) where the alignment padding is transparent.

        AVI cannot carry an alpha channel, so transparency is delivered as PNG frames.
        """
        folder.mkdir(parents=True, exist_ok=True)
        for index, frame in enumerate(frames):
            layout = {}
            bgr = self._annotate_frame(frame, index, (1024, 1024), layout_out=layout,
                                       valid_mask=masks[index])
            write_alpha_png(folder, index, bgr, masks[index], layout)

    def save_fine_aligned_video(self):
        if self.current_stack is None:
            self.status_label.setText("No current stack to save")
            return

        last_dir = self.meta.get("last_save_video_dir", "")
        
        # === Default filename based on first frame ===
        default_name = "video"

        # Si hay metadatos de frames, usamos el timestamp del primero
        fm = self.meta.get("frame_metadata")
        if isinstance(fm, list) and len(fm) > 0:
            ts = fm[0].get("timestamp")
            if ts is not None:
                # Limpieza del timestamp para usarlo como nombre de archivo
                safe_ts = str(ts).replace(":", "-").replace(" ", "_")
                default_name = f"{safe_ts}"

        default_name = "video"
        if get_session_name():
            default_name = default_filename("video", "")
        default_path = os.path.join(last_dir, default_name + ".avi")

        # Diálogo con nombre por defecto
        path, _ = save_dialog(
            self,
            "drift_save_video",
            "Save video",
            default_path,
            "AVI Files (*.avi)"
        )
        if not path:
            return

        # Convert stack to array
        frames = np.asarray(self.current_stack)
        if frames.ndim != 3 or frames.shape[0] == 0:
            self.status_label.setText("Current stack must contain grayscale frames")
            return

        finite = np.isfinite(frames)
        if not finite.any():
            self.status_label.setText("Current stack has no finite pixel values")
            return

        source_min = float(np.min(frames[finite]))
        source_max = float(np.max(frames[finite]))

        # annotate_frame does the display normalization itself (z display range from the
        # metadata, which is in physical units), so it must receive the unnormalized frames.
        masks = self.current_masks
        if masks is not None and masks.shape != frames.shape:
            masks = None
        sample_frame = self._annotate_frame(frames[0], 0, (1024, 1024),
                                            valid_mask=None if masks is None else masks[0])
        height, width = sample_frame.shape[:2]

        # --- Use XVID for maximum compatibility ---
        video_path = Path(path).with_suffix(".avi")
        metadata_path = video_path.with_suffix(".json")

        fps = float(
            (self.meta or {}).get("real_fps")
            or (self.meta or {}).get("frame_rate")
            or 20.0
        )

        # --- Write raw video (without overlays) ---
        raw_path = video_path.with_name(video_path.stem + "_raw.avi")
        raw_writer = open_xvid_writer(raw_path, fps, (width, height))

        if not raw_writer.isOpened():
            self.status_label.setText("Could not open video writer for raw AVI")
            return

        try:
            for index, frame in enumerate(frames):
                raw_frame = self._raw_frame(frame, index, (1024, 1024),
                                            valid_mask=None if masks is None else masks[index])
                raw_writer.write(raw_frame)
        finally:
            raw_writer.release()
        
        # --- Write video with all overlays ---
        overlay_path = video_path.with_name(video_path.stem + "_with_overlays.avi")
        overlay_writer = open_xvid_writer(overlay_path, fps, (width, height))

        if not overlay_writer.isOpened():
            self.status_label.setText("Could not open video writer for overlay AVI")
            return

        # --- Write frames with overlays ---
        try:
            for index, frame in enumerate(frames):
                rgb_frame = self._annotate_frame(frame, index, (1024, 1024),
                                                 valid_mask=None if masks is None else masks[index])

                # annotate_frame already returns BGR, which is what OpenCV expects.
                overlay_writer.write(rgb_frame)
        finally:
            overlay_writer.release()

        # --- Transparent padding: AVI has no alpha, so also write a BGRA PNG sequence ---
        # For the overlay version, save alpha frames if masks exist
        alpha_folder = None
        if masks is not None and not masks.all():
            alpha_folder = overlay_path.with_name(overlay_path.stem + "_alpha_png")
            try:
                self._save_alpha_frames(alpha_folder, frames, masks)
            except OSError as error:
                self.status_label.setText(f"Videos saved, but transparent PNG frames failed: {error}")
                return

        # --- Save metadata safely ---
        export_metadata = {
            "source_metadata": self.meta or {},
            "export": {
                "raw_video_file": raw_path.name,
                "overlay_video_file": overlay_path.name,
                "transparent_png_folder": alpha_folder.name if alpha_folder else None,
                "codec": "XVID",
                "fps": fps,
                "frame_count": int(frames.shape[0]),
                "frame_width": int(width),
                "frame_height": int(height),
                "stack_frame_shape_px": [int(frames.shape[1]), int(frames.shape[2])],
                "source_dtype": str(frames.dtype),
                "source_intensity_min": source_min,
                "source_intensity_max": source_max,
                "annotations": {
                    "timestamp": self.checkbox_overlay.isChecked(),
                    "frame_number": self.checkbox_overlay_frame.isChecked(),
                    "text_size": self.combo_overlay_text_size.currentText(),
                    "text_color": self.combo_overlay_text_color.currentText(),
                    "scale_bar": self.checkbox_scale_bar.isChecked(),
                    "scale_bar_color": self.combo_scale_bar_color.currentText(),
                    "display_speed": self.checkbox_display_speed.isChecked(),
                    "color_palette": self.combo_color_palette.currentText(),
                    "scale_bar_width_fraction": 0.2,
                },
            },
        }

        try:
            write_export_metadata(metadata_path, export_metadata)
        except Exception as error:
            self.status_label.setText(f"Videos saved, but metadata failed: {error}")
            return

        extra = f" + transparent PNG frames ({alpha_folder.name})" if alpha_folder else ""
        self.status_label.setText(f"Saved 3 files: raw video {raw_path.name}, overlay video {overlay_path.name}, metadata {metadata_path.name}{extra}")

    @staticmethod
    def _json_default(value):
        return json_default(value)
