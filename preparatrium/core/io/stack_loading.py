"""Reading selected files into frames.

Moved from gui/afm_loader.py during the reorganization (code unchanged).
"""
import os
import numpy as np
import tifffile
from AFMReader.asd import load_asd

from preparatrium.core.io.asd import read_asd_cache, zero_asd_z_offset
from preparatrium.core.io.jpk_qi import read_qi_file
from playnano.processing.filters import vertical_flip


def apply_vertical_flip(frames):
    """Apply vertical flip to all frames."""
    if frames.ndim == 2:
        return vertical_flip(frames)
    elif frames.ndim == 3:
        return np.array([vertical_flip(f) for f in frames])
    return frames


def zero_baseline_per_frame(frames):
    """Shift each finite frame independently so its minimum height is zero."""
    normalized = np.asarray(frames, dtype=np.float32).copy()
    for frame in normalized:
        finite = np.isfinite(frame)
        if finite.any():
            frame[finite] -= np.min(frame[finite])
    return normalized


def read_file_to_frames(p, read_metadata):
    ext = os.path.splitext(p)[1].lower()

    # ------------------------------------------------------------
    # Special routes that are maintained
    # ------------------------------------------------------------
    if ext == ".asd":
        cached = read_asd_cache(p)
        if cached is not None:
            frames = apply_vertical_flip(cached[0])
            return frames, cached[1]
        result = load_asd(p, channel="TP")
        frames, meta = zero_asd_z_offset(result[0], dict(result[2] or {}))
        frames = apply_vertical_flip(frames)
        return frames, meta

    # ------------------------------------------------------------
    # SPECIAL ROUTE FOR .jpk-qi-image → convert to TIFF + JSON
    # ------------------------------------------------------------
    if p.lower().endswith(".jpk-qi-image"):
        frames, meta = read_qi_file(p, read_metadata)
        frames = apply_vertical_flip(frames)
        return frames, meta

    # ------------------------------------------------------------
    # MINIMALIST UNIFIED ROUTE FOR TIFF / JPK
    # ------------------------------------------------------------
    if ext in (".tif", ".jpk"):
        frame = tifffile.imread(p)
        meta = read_metadata(p)
        if not (meta or {}).get("_preparatrium_vertical_flip_applied"):
            frame = apply_vertical_flip(frame)
        return np.array([frame]), meta

    # ------------------------------------------------------------
    # Unsupported format
    # ------------------------------------------------------------
    raise ValueError("Unsupported file format")


def prepare_file_frames(img, file_meta):
    """Frames of one selected file as (N, H, W); JPK frames are shifted to a zero minimum (B04)."""
    if img.ndim == 2:
        img = img[np.newaxis, ...]
    elif img.ndim != 3:
        raise ValueError(f"Invalid TIFF shape: {img.shape}")

    if (file_meta or {}).get("_source_format") == "jpk":
        img = zero_baseline_per_frame(img)
    return img


def combine_frames(all_frames, allow_mixed_sizes):
    """Concatenate the frames of the selected files. Returns (stack, None) or (None, status message)."""
    try:
        # --- Protection against different sizes ---
        if allow_mixed_sizes:
            if len(all_frames) > 1:
                return None, (
                    "Cannot concatenate multiple files when 'mixed sizes' is enabled."
                )
            # If there's only one, no problem
            new_stack = all_frames[0].astype(np.float32)
        else:
            # Strict mode: check that all frames have the same size
            shapes = [f.shape[1:] for f in all_frames]  # (H, W)
            if len(set(shapes)) != 1:
                return None, (
                    "Selected files have different sizes. Disable 'mixed sizes' to view them individually."
                )

            new_stack = np.concatenate(all_frames, axis=0).astype(np.float32)

    except Exception as e:
        return None, f"Error concatenating selected frames: {e}"

    return new_stack, None


def derive_real_fps(meta, resolve):
    """Fill meta['real_fps'] when missing (in place). `frame_time` is undefined here (bug B10)."""
    real_fps = resolve(meta, "real_fps")
    frame_rate = resolve(meta, "frame_rate")
    x_pixels = resolve(meta, "x_pixels")
    y_pixels = resolve(meta, "y_pixels")

    if real_fps is None:
        try:
            if frame_rate is not None and y_pixels not in (None, 0):
                meta["real_fps"] = float(frame_rate) / float(y_pixels)
            elif frame_time is not None:
                meta["real_fps"] = 1000.0 / float(frame_time)
            else:
                fps_alias = resolve(meta, "real_fps")
                if fps_alias is not None:
                    meta["real_fps"] = float(fps_alias)
        except Exception:
            pass


def normalize_z(new_stack, file_metas):
    """Shift heights to start at zero: one stack-wide shift for ASD, per frame otherwise (B04)."""
    stack = new_stack.astype(np.float32).copy()

    zmax_list = []
    is_asd_stack = bool(file_metas) and all(
        meta.get("_source_format") == "asd" or meta.get("asd_z_offset_corrected")
        for meta in file_metas
    )
    if is_asd_stack:
        finite_stack = np.isfinite(stack)
        if finite_stack.any():
            stack[finite_stack] -= np.min(stack[finite_stack])

    for i in range(stack.shape[0]):
        frame = stack[i]
        finite = np.isfinite(frame)
        if finite.any():
            if not is_asd_stack:
                fmin = np.min(frame[finite])
                frame[finite] -= fmin           # Preserve existing per-frame normalization.
            fmax = np.max(frame[finite])        # real height of the frame
            zmax_list.append(fmax)
        stack[i] = frame

    return stack, zmax_list, is_asd_stack


def z_range_metadata(stack, zmax_list, is_asd_stack):
    """Z range values written to the metadata after loading (same keys, same order)."""
    z_meta = {}
    finite_stack = stack[np.isfinite(stack)]
    zmin_global = float(np.min(finite_stack)) if finite_stack.size else 0.0
    zmax_global = float(np.max(finite_stack) - zmin_global) if finite_stack.size else 0.0
    z_meta["z_display_min_nm"] = 0.0
    z_meta["z_display_max_nm"] = zmax_global
    z_meta["z_max_height_nm"] = zmax_global
    if is_asd_stack:
        z_meta["z_scale_min_nm"] = 0.0
        z_meta["z_scale_max_nm"] = zmax_global

    grayscale_auto = float(np.median(zmax_list))
    z_meta["z_auto_display_max_nm"] = grayscale_auto
    return z_meta, zmax_global

