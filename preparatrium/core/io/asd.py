"""ASD (high-speed AFM) files: Z offset removal and TIFF/JSON cache.

Moved from gui/afm_loader.py during the reorganization (code unchanged).
"""
import os
import json
import numpy as np
import tifffile
from AFMReader.asd import load_asd
from playnano.processing.filters import vertical_flip

from preparatrium.core.io.tiff import natural_path_key


import logging

logger = logging.getLogger(__name__)


def zero_asd_z_offset(frames, metadata):
    """Remove one ASD stack-wide Z offset and record its actual height range."""
    normalized = np.asarray(frames, dtype=np.float32).copy()
    finite = np.isfinite(normalized)
    if finite.any():
        z_min = float(np.min(normalized[finite]))
        z_max = float(np.max(normalized[finite]))
        normalized[finite] -= z_min
        height_range = z_max - z_min
    else:
        z_min = height_range = 0.0
    metadata.update({
        "_source_format": "asd",
        "asd_z_offset_corrected": True,
        "asd_z_offset_nm": z_min,
        "z_scale_min_nm": 0.0,
        "z_scale_max_nm": height_range,
        "z_display_min_nm": 0.0,
        "z_display_max_nm": height_range,
        "z_max_height_nm": height_range,
    })
    return normalized, metadata


def find_asd_cache(path):
    """Find an ASD sidecar JSON and its existing frame TIFFs without reading image data."""
    base = os.path.splitext(path)[0]
    json_path = base + ".json"
    if not os.path.isfile(json_path):
        return None
    prefix = os.path.basename(base) + "_frame"
    folder = os.path.dirname(path)
    tif_paths = sorted(
        (os.path.join(folder, name) for name in os.listdir(folder)
         if name.startswith(prefix) and name.lower().endswith(".tif")),
        key=natural_path_key,
    )
    if not tif_paths:
        return None
    with open(json_path, "r", encoding="utf-8") as f:
        metadata = dict(json.load(f))
    metadata["_source_format"] = "asd"
    return metadata, tif_paths


def read_asd_cache(path):
    """Return cached ASD frames and metadata when a JSON and any matching TIFF exist."""
    cache = find_asd_cache(path)
    if cache is None:
        return None
    metadata, tif_paths = cache
    frames = [np.asarray(tifffile.imread(tif_path), dtype=np.float32) for tif_path in tif_paths]
    stack = np.stack(frames, axis=0)
    return stack, metadata, tif_paths


def load_and_cache_asd(path):
    """Load an ASD file, remove its stack-wide Z offset, and refresh its TIFF cache."""
    result = load_asd(path, channel="TP")
    frames = result[0]
    metadata = dict(result[2] or {})
    frames, metadata = zero_asd_z_offset(frames, metadata)
    if "x_range_nm" not in metadata and "x_nm" in metadata:
        metadata["x_range_nm"] = float(metadata["x_nm"])
    if "y_range_nm" not in metadata and "y_nm" in metadata:
        metadata["y_range_nm"] = float(metadata["y_nm"])
    if "pixel_size_nm" not in metadata and "x_range_nm" in metadata and metadata.get("x_pixels"):
        metadata["pixel_size_nm"] = metadata["x_range_nm"] / metadata["x_pixels"]
    if "real_fps" not in metadata and metadata.get("frame_time"):
        metadata["real_fps"] = 1000.0 / metadata["frame_time"]
    metadata.setdefault("channel1", "TP")

    base = os.path.splitext(path)[0]
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    if frames.ndim == 2:
        frames = frames[np.newaxis, ...]
    tif_paths = []
    for i, frame in enumerate(frames):
        frame = vertical_flip(frame)  # Apply vertical flip before saving
        tif_path = f"{base}_frame{i:04d}.tif"
        tifffile.imwrite(tif_path, frame.astype(np.float32))
        tif_paths.append(tif_path)
    return tif_paths, metadata


def convert_asd_folder(path, asd_files):
    generated_tiffs = []

    for fname in asd_files:
        full = os.path.join(path, fname)
        cached = find_asd_cache(full)
        if cached is not None:
            generated_tiffs.extend(cached[1])
            continue

        # 3) Load ASD, remove its Z offset, and refresh the TIFF cache.
        tiffs, meta = load_and_cache_asd(full)
        logger.debug(f"Debug: real_fps = {meta.get('real_fps', 'N/A')}")
        generated_tiffs.extend(tiffs)

    return generated_tiffs
