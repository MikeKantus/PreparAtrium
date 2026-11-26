"""Reading selected files into frames.

Moved from gui/afm_loader.py during the reorganization (code unchanged).
"""
import os
import numpy as np
import tifffile
from AFMReader.asd import load_asd

from preparatrium.core.io.asd import read_asd_cache, zero_asd_z_offset
from preparatrium.core.io.jpk_qi import read_qi_file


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
            return cached[0], cached[1]
        result = load_asd(p, channel="TP")
        frames, meta = zero_asd_z_offset(result[0], dict(result[2] or {}))
        return frames, meta

    # ------------------------------------------------------------
    # SPECIAL ROUTE FOR .jpk-qi-image → convert to TIFF + JSON
    # ------------------------------------------------------------
    if p.lower().endswith(".jpk-qi-image"):
        return read_qi_file(p, read_metadata)

    # ------------------------------------------------------------
    # MINIMALIST UNIFIED ROUTE FOR TIFF / JPK
    # ------------------------------------------------------------
    if ext in (".tif", ".jpk"):
        frame = tifffile.imread(p)
        meta = read_metadata(p)
        return np.array([frame]), meta

    # ------------------------------------------------------------
    # Unsupported format
    # ------------------------------------------------------------
    raise ValueError("Unsupported file format")
