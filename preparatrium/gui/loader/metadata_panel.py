"""Loader metadata: reading per-file metadata and showing it in the metadata panel.

Part of AFMLoaderWidget: methods split from gui/afm_loader.py during the reorganization (code unchanged).
"""
import os
from preparatrium.core.io.metadata import resolve_meta_value
from preparatrium.core.io.jpk import read_metadata_jpk
from preparatrium.core.io.tiff import load_tiff_with_metadata
from preparatrium.core.io.stack_loading import read_file_to_frames


import logging

logger = logging.getLogger(__name__)


class MetadataPanelMixin:
    """Loader metadata: reading per-file metadata and showing it in the metadata panel."""

    def resolve_meta_value(self, dict, key):
        """
        Return the value of metadata 'key', looking through all its equivalent names.
        """
        return resolve_meta_value(dict, key, self.meta_aliases)

    def _read_metadata_jpk(self, path):
        """
        Read metadata from generated JPK, ASD, STP/SPM, and TIFF files.
        Always returns a dictionary.
        """
        return read_metadata_jpk(path)

    def load_tiff_with_metadata(self, tiff_path):
        return load_tiff_with_metadata(tiff_path, self._read_metadata_jpk)

    def _read_file_to_frames(self, p):
        ext = os.path.splitext(p)[1].lower()

        # Routes to loader methods that are not defined (bug B03); kept unchanged.
        if ext in (".stp", ".spm", ".stm"):
            return self._load_stp_spm(p)

        if ext in (".h5", ".hdf5"):
            return self._load_hdf5(p)

        if ext == ".avi":
            return self._load_avi(p)
        
        if ext == ".asd":
            return self._load_asd_file(p)

        return read_file_to_frames(p, self._read_metadata_jpk)

    def _load_asd_file(self, p):
        """Load ASD file, respecting the asd_to_stack mode (first image or full stack)."""
        from AFMReader.asd import load_asd
        from preparatrium.core.io.asd import read_asd_cache, zero_asd_z_offset
        
        cached = read_asd_cache(p)
        if cached is not None:
            frames, meta = cached[0], cached[1]
        else:
            result = load_asd(p, channel="TP")
            frames, meta = zero_asd_z_offset(result[0], dict(result[2] or {}))
        
        # Apply asd_to_stack mode (first image only or full stack)
        asd_mode = self.combo_asd_mode.currentData()
        if asd_mode == "first" and frames.ndim == 3:
            frames = frames[:1]  # Keep only first frame
        
        return frames, meta

    def update_metadata_panel(self):
        # Update the metadata panel with current metadata values

        # --- Num Imgs ---
        num_imgs = self.resolve_meta_value(self.meta, "num_imgs")
        if num_imgs is None and self.original_stack is not None:
            num_imgs = self.original_stack.shape[0]
        self.meta_labels["num_imgs"].setText(str(num_imgs) if num_imgs is not None else "-")

        # --- X/Y pixels ---
        x_pixels = self.resolve_meta_value(self.meta, "x_pixels")
        y_pixels = self.resolve_meta_value(self.meta, "y_pixels")

        if (x_pixels is None or y_pixels is None) and self.original_stack is not None:
            y_pixels = self.original_stack.shape[-2]
            x_pixels = self.original_stack.shape[-1]

        self.meta_labels["x_pixels"].setText(f"{int(round(x_pixels))}" if x_pixels is not None else "-")
        self.meta_labels["y_pixels"].setText(f"{int(round(y_pixels))}" if y_pixels is not None else "-")


        # --- real FPS ---
        real_fps = self.resolve_meta_value(self.meta, "real_fps")

        self.meta_labels["real_fps"].setText(f"{real_fps:.3f}" if real_fps is not None else "-")

        # --- X-Range (nm) ---
        x_range = self.resolve_meta_value(self.meta, "x_range_nm")
        self.meta_labels["x_range_nm"].setText(f"{int(round(x_range))}" if x_range is not None else "-")

        # --- Z min / Z max ---
        z_min = self.resolve_meta_value(self.meta, "z_display_min_nm")
        z_max = self.resolve_meta_value(self.meta, "z_display_max_nm")
        if z_min is None:
            z_min = self.resolve_meta_value(self.meta, "z_data_min_nm")
        if z_max is None:
            z_max = self.resolve_meta_value(self.meta, "z_data_max_nm")

        self.meta_labels["z_display_min_nm"].setText(
            f"{float(z_min):.2f}" if z_min is not None else "-"
        )
        logger.debug("DEBUG PANEL Z MIN/MAX: %s %s", z_min, z_max)

        self.meta_labels["z_display_max_nm"].setText(
            f"{float(z_max):.2f}" if z_max is not None else "-"
        )


        # --- Frame rate (raw) ---
        frame_rate = self.resolve_meta_value(self.meta, "frame_rate")
        self.meta_labels["frame_rate"].setText(str(frame_rate) if frame_rate is not None else "-")

        # --- Channel ---
        channel = self.resolve_meta_value(self.meta, "channel")
        self.meta_labels["channel"].setText(str(channel) if channel not in (None, "unknown") else "-")

        # --- Pixel size (nm/pixel) ---
        pixel_size = self.resolve_meta_value(self.meta, "pixel_size_nm")
        if pixel_size is None and x_range is not None and x_pixels not in (None, 0):
            pixel_size = x_range / x_pixels

        self.meta_labels["pixel_size_nm"].setText(
            f"{pixel_size:.2f}" if pixel_size is not None else "-"
        )
