"""Saving one displayed frame (PNG/TIFF) and its metadata JSON.

Moved from gui/afm_loader.py (save_frame_and_metadata) during the reorganization (code unchanged).
"""
import json
import os

import cv2


def write_frame_image(path, image):
    """Write the rendered BGR frame; raise OSError if OpenCV cannot write it."""
    if not cv2.imwrite(path, image):
        raise OSError(f"Could not write {path}")


def frame_metadata(meta, idx):
    """Metadata of the session plus the index (and per-frame metadata) of the saved frame."""
    meta_out = dict(meta)
    meta_out["saved_frame_index"] = idx
    fm = meta.get("frame_metadata")
    if isinstance(fm, list) and idx < len(fm):
        meta_out["saved_frame_metadata"] = fm[idx]
    return meta_out


def write_frame_metadata(path, meta_out):
    """`<image name>_metadata.json` next to the saved frame."""
    with open(os.path.splitext(path)[0] + "_metadata.json", "w") as f:
        json.dump(meta_out, f, indent=2, default=str)
