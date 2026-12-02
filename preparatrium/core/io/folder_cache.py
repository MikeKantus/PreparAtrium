"""Folder conversion when a folder is entered (double click).

Moved from gui/afm_loader.py during the reorganization (code unchanged).
"""
import os
import json


import logging

logger = logging.getLogger(__name__)


def preprocess_folder_if_needed(folder, read_file_to_frames):
    supported = [
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpk-qi-image", ".jpk"))
    ]

    if not supported:
        return

    import random
    sample = random.choice(supported)
    sample_path = os.path.join(folder, sample)
    base = os.path.splitext(sample_path)[0]

    json_path = base + ".json"

    # --- TIFF depending on the type ---
    if sample.lower().endswith(".asd"):
        tif_path = base + "_frame0000.tif"

    elif sample.lower().endswith(".jpk-qi-image"):
        tif_path = base + ".tif"

        # ⭐ Additional check for qi:
        # If JSON exists and there is AT LEAST ONE TIFF in the folder → folder already preprocessed
        any_tiff = any(
            f.lower().endswith(".tif")
            for f in os.listdir(folder)
        )

        # Caches without the calibration flag hold wrong heights → regenerate
        cache_ok = False
        if os.path.exists(json_path) and any_tiff:
            try:
                with open(json_path, "r") as f:
                    cache_ok = bool(json.load(f).get("qi_height_calibrated"))
            except Exception:
                cache_ok = False

        if cache_ok:
            logger.info("Folder already preprocessed (QI).")
            return

    else:  # .jpk
        tif_path = None

    # --- Standard detection ---
    if sample.lower().endswith(".jpk"):
        already_converted = os.path.exists(json_path)
    else:
        already_converted = os.path.exists(json_path) and os.path.exists(tif_path)

    if already_converted:
        logger.info("Folder already preprocessed.")
        return

    logger.info("Folder NOT preprocessed. Converting all supported files...")

    for fname in supported:
        full_path = os.path.join(folder, fname)
        try:
            frames, meta = read_file_to_frames(full_path)
        except Exception as e:
            logger.warning(f"Error preprocessing {fname}: {e}")
