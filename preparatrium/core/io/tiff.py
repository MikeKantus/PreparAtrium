"""TIFF frames with sidecar metadata; natural file ordering.

Moved from gui/afm_loader.py during the reorganization (code unchanged).
"""
import os
import re
import json
import tifffile
from playnano.processing.filters import vertical_flip


def natural_path_key(path):
    """Sort frame files consistently, including numeric portions of their names."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", os.path.basename(path))]


def load_tiff_with_metadata(tiff_path, read_metadata):
    frame = tifffile.imread(tiff_path)

    base = os.path.splitext(tiff_path)[0]


    # --- Possible original files ---
    jpk_path = base + ".jpk"
    qi_path  = base + ".jpk-qi-image"
    asd_path = base + ".asd"

    # --- JSON global ---
    json_path = base + ".json"

    # 1) If JSON exists → use it
    if os.path.exists(json_path):
        with open(json_path, "r") as f:
            meta = json.load(f)

    # 2) If JPK file exists → read JPK metadata (original)
    elif os.path.exists(jpk_path):
        meta = read_metadata(jpk_path)

    # 3) If JPK-QI-IMAGE file exists → read JPK metadata
    elif os.path.exists(qi_path):
        meta = read_metadata(qi_path)

    # 4) If ASD file exists → read ASD metadata
    elif os.path.exists(asd_path):
        meta = read_metadata(asd_path)

    # 5) If nothing exists → empty
    else:
        meta = {}

    meta = dict(meta or {})
    if not meta.get("_preparatrium_vertical_flip_applied"):
        frame = vertical_flip(frame)

    # --- Mark source format ---
    if os.path.isfile(jpk_path):
        meta["_source_format"] = "jpk"
    elif os.path.isfile(qi_path):
        meta["_source_format"] = "jpk"
    elif os.path.isfile(asd_path):
        meta["_source_format"] = "asd"

    return frame, meta
