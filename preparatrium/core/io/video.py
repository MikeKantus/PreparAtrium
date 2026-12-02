"""Video (AVI/MP4) frames and sidecar metadata for the AFM loader.

Moved from gui/afm_loader.py during the reorganization (code unchanged).
"""
import os
import json
import numpy as np
import cv2


def find_video_sidecar(path):
    base = os.path.splitext(path)[0]
    return next((p for p in (base + "_metadata.json", base + ".json")
                 if os.path.isfile(p)), None)


def read_video_sidecar(sidecar):
    with open(sidecar, encoding="utf-8") as fh:
        metadata = json.load(fh)
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be a JSON object")
    if "source_metadata" in metadata:
        metadata = metadata["source_metadata"]
        if not isinstance(metadata, dict):
            raise ValueError("source_metadata must be a JSON object")
    return metadata


def read_video_frames(path):
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise ValueError("Could not open video")
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if not frames:
            raise ValueError("Video contains no readable frames")
        stack = np.stack(frames).astype(np.float32)
    finally:
        cap.release()
    return stack, fps


def parse_video_calibration(metadata, resolve):
    x_range = resolve(metadata, "x_range_nm")
    y_range = resolve(metadata, "y_range_nm")
    pixel_size = resolve(metadata, "pixel_size_nm")
    source_width = resolve(metadata, "x_pixels")
    source_height = resolve(metadata, "y_pixels")
    numeric_metadata = {}
    for key in ("real_fps", "frame_rate"):
        value = resolve(metadata, key)
        if value is not None:
            value = float(value)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be positive and finite")
            numeric_metadata[key] = value
    if x_range is None and pixel_size is not None and source_width:
        x_range = float(pixel_size) * float(source_width)
    if y_range is None and pixel_size is not None and source_height:
        y_range = float(pixel_size) * float(source_height)
    if x_range is not None:
        x_range = float(x_range)
        if not np.isfinite(x_range) or x_range <= 0:
            raise ValueError("X range must be positive and finite")
    if y_range is not None:
        y_range = float(y_range)
        if not np.isfinite(y_range) or y_range <= 0:
            raise ValueError("Y range must be positive and finite")
    return x_range, y_range, numeric_metadata


def build_video_meta(metadata, templates, path, stack, numeric_metadata, fps, x_range, y_range, aliases):
    meta = dict(metadata)
    meta["video_source_metadata"] = dict(metadata)
    meta["processing_templates"] = templates
    meta["processing_history"] = []
    meta["_source_format"] = "video"
    meta["video_intensity_only"] = True
    meta["source_filename"] = path
    meta["source_files"] = [path]
    meta["num_imgs"] = len(stack)
    meta["total_frames"] = len(stack)
    meta["y_pixels"], meta["x_pixels"] = stack.shape[1:]
    # Encoded video pixels are display intensities, not recoverable AFM heights.
    for key in list(meta):
        if key.startswith("z_"):
            del meta[key]
    meta["z_display_min_nm"] = 0.0
    meta["z_display_max_nm"] = 255.0
    meta["z_auto_display_max_nm"] = 255.0
    for key in ("real_fps", "frame_rate"):
        for alias in aliases[key]:
            meta.pop(alias, None)
        if key in numeric_metadata:
            meta[key] = numeric_metadata[key]
    if "real_fps" not in meta and np.isfinite(fps) and fps > 0:
        meta["real_fps"] = float(fps)
    for alias in aliases["pixel_size_nm"]:
        meta.pop(alias, None)
    if x_range is not None:
        meta["x_range_nm"] = x_range
        meta["pixel_size_nm"] = x_range / stack.shape[2]
    if y_range is not None:
        meta["y_range_nm"] = y_range
    return meta


# Drift panel video reader (was gui/drift_panel.py read_avi_frames)
def read_avi_frames(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frames.append(gray)
    cap.release()
    return np.array(frames)
