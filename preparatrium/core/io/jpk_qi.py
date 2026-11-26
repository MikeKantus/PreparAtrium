"""JPK QI images: calibrated height channel, TIFF/JSON cache.

Moved from gui/afm_loader.py during the reorganization (code unchanged).
"""
import os
import json
import numpy as np
import tifffile


import logging

logger = logging.getLogger(__name__)


def read_qi_file(p, read_metadata):
    base = os.path.splitext(p)[0]
    out_json = base + ".json"
    tif_name = os.path.basename(base) + ".tif"
    tif_path = os.path.join(os.path.dirname(p), tif_name)

    # ------------------------------------------------------------
    # If TIFF and JSON already exist → do not reprocess
    # ------------------------------------------------------------
    if os.path.exists(tif_path) and os.path.exists(out_json):
        with open(out_json, "r") as f:
            meta = json.load(f)
        # Caches written before the calibration fix hold wrong heights
        if meta.get("qi_height_calibrated"):
            frame = tifffile.imread(tif_path)
            return np.array([frame]), meta

    # ------------------------------------------------------------
    # Read metadata from the original .jpk-qi-image file
    # ------------------------------------------------------------
    meta = read_metadata(p)
    # ------------------------------------------------------------
    # Use the "Height" channel with its own linear calibration:
    # height_m = raw * multiplier + offset  (JPK tags 33076/33077)
    # ------------------------------------------------------------
    with tifffile.TiffFile(p) as tif:
        def _slot(pg):
            for mult, off in ((33076, 33077), (33028, 33029), (33004, 33005)):
                if mult in pg.tags and off in pg.tags:
                    m, o = pg.tags[mult].value, pg.tags[off].value
                    if isinstance(m, (int, float)) and isinstance(o, (int, float)):
                        return float(m), float(o)
            return None

        candidates = [pg for pg in tif.pages
                      if pg.dtype.kind in "iu" and pg.dtype.itemsize >= 2 and _slot(pg)]
        named = [pg for pg in candidates
                 if pg.tags.get(32848) is not None and str(pg.tags[32848].value) == "height"]
        best_page = (named or candidates or [None])[0]
        if best_page is None:
            raise ValueError("No calibrated height channel found in QI file")

        raw = best_page.asarray().astype(np.float64)
        mult, off = _slot(best_page)
        frame_nm = (raw * mult + off) * 1e9
        # Relative height: lowest point at 0 nm
        frame = (frame_nm - np.nanmin(frame_nm)).astype(np.float32)
        meta["qi_height_calibrated"] = True
        logger.debug("DEBUG QI HEIGHT RANGE (nm): %s %s", float(np.nanmin(frame)), float(np.nanmax(frame)))



    # ------------------------------------------------------------
    # Save TIFF without _frameXXXX
    # ------------------------------------------------------------
    tifffile.imwrite(tif_path, frame.astype(np.float32))

    # ------------------------------------------------------------
    # Save JSON with complete metadata
    # ------------------------------------------------------------
    with open(out_json, "w") as f:
        json.dump(meta, f, indent=2)

    return np.array([frame]), meta


def convert_qi_folder(path, qi_files, read_file_to_frames):
    generated_tiffs = []

    for fname in qi_files:
        full = os.path.join(path, fname)
        base = os.path.splitext(full)[0]
        out_json = base + ".json"

        # 1) Check if TIFFs and JSON already exist
        tiffs = [
            os.path.join(path, f)
            for f in os.listdir(path)
            if f == os.path.basename(base) + ".tif"
        ]

        if os.path.exists(out_json) and tiffs:
            try:
                with open(out_json, "r") as jf:
                    cache_ok = bool(json.load(jf).get("qi_height_calibrated"))
            except Exception:
                cache_ok = False
            if cache_ok:
                generated_tiffs.extend(tiffs)
                continue

        # 2) Convert using _read_file_to_frames
        try:
            frames, meta = read_file_to_frames(full)
        except Exception as e:
            logger.warning(f"Error preprocessing {fname}: {e}")
            continue

        # 3) Save generated TIFFs (one per QI)
        tif_path = base + ".tif"
        tifffile.imwrite(tif_path, frames[0].astype(np.float32))
        generated_tiffs.append(tif_path)

    return generated_tiffs
