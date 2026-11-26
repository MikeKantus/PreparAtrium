"""Writing AVI videos and their metadata JSON.

Moved from gui/afm_loader.py (save_metadata_and_video) during the reorganization (code unchanged).
The frames are rendered by the GUI (overlays, palette) and passed in already as BGR images.
"""
import json

import cv2
import numpy as np


def write_metadata_json(meta_path, meta):
    """Metadata sidecar of the loader exports (indent 2, non-JSON values as str)."""
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, default=str)


def write_avi(path, fourcc, fps, size, frames):
    """Write BGR `frames` (iterable) to `path`; raise OSError if the writer cannot be opened."""
    writer = cv2.VideoWriter(path, fourcc, float(fps), size, True)
    if not writer.isOpened():
        raise OSError(f"Could not open video writer for {path}")
    for frame in frames:
        writer.write(frame)
    writer.release()


# ------------------------------------------------------------------
# Drift panel export (was gui/drift_panel.py save_fine_aligned_video / _save_alpha_frames)
# ------------------------------------------------------------------
def open_xvid_writer(path, fps, size):
    """XVID AVI writer for RGB frames; the caller checks isOpened() and releases it."""
    return cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"XVID"),
        fps,
        size,
        True  # Always write RGB frames
    )


def json_default(value):
    """JSON fallback for numpy values in the drift export metadata."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_export_metadata(metadata_path, export_metadata):
    """Drift export metadata JSON (metadata_path is a pathlib.Path)."""
    with metadata_path.open("w", encoding="utf-8") as metadata_file:
        json.dump(export_metadata, metadata_file, indent=2, default=json_default)


def write_alpha_png(folder, index, bgr, mask, layout):
    """One BGRA PNG frame where the alignment padding (mask == 0) is transparent."""
    alpha = np.full(bgr.shape[:2], 255, dtype=np.uint8)
    x, y, w, h = layout["img_x"], layout["img_y"], layout["img_w"], layout["img_h"]
    m = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    alpha[y:y + h, x:x + w] = m * 255
    if not cv2.imwrite(str(folder / f"frame_{index:05d}.png"), np.dstack((bgr, alpha))):
        raise OSError(f"Could not write frame {index} to {folder}")
