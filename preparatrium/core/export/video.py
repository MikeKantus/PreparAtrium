"""Writing AVI videos and their metadata JSON.

Moved from gui/afm_loader.py (save_metadata_and_video) during the reorganization (code unchanged).
The frames are rendered by the GUI (overlays, palette) and passed in already as BGR images.
"""
import json

import cv2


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
