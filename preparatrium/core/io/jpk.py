"""Metadata of JPK files (and their generated JSON/TIFF caches).

Moved from gui/afm_loader.py during the reorganization (code unchanged).
"""
import os
import re
import json
import tifffile


import logging

logger = logging.getLogger(__name__)


def read_metadata_jpk(path):
    """
    Read metadata from generated JPK, ASD, STP/SPM, and TIFF files.
    Always returns a dictionary.
    """
    meta = {}

    path_lower = path.lower()
    base = os.path.splitext(path)[0]
    json_path = base + ".json"


    # 1) If associated JSON exists → use it directly
    if os.path.exists(json_path):
        try:
            with open(json_path, "r") as f:
                return json.load(f)
        except Exception as e:
            logger.debug("DEBUG error reading JSON: %s", e)

    # 2) STP/SPM → generated JSON in preview_folder_contents
    if path_lower.endswith((".stp", ".spm", ".stm")):
        return {}

    # 3) ASD → generated JSON in preview_folder_contents
    if path_lower.endswith(".asd"):
        return {}

    # 4) Normal TIFF → try to read global JSON
    if path_lower.endswith(".tif"):
        out_json = base + ".json"
        if os.path.exists(out_json):
            try:
                with open(out_json, "r") as f:
                    return json.load(f)
            except Exception as e:
                logger.debug("DEBUG error reading JSON: %s", e)
                return {}
        frame_match = re.match(r"^(.*)_frame\d+$", base, re.IGNORECASE)
        if frame_match and os.path.exists(frame_match.group(1) + ".asd"):
            global_json = frame_match.group(1) + ".json"
            if os.path.exists(global_json):
                try:
                    with open(global_json, "r") as f:
                        return json.load(f)
                except Exception as e:
                    logger.debug("DEBUG error reading ASD JSON: %s", e)
        return {}

    # 5) JPK and JPK-QI-IMAGE → original full logic
    if path_lower.endswith(".jpk") or path_lower.endswith(".jpk-qi-image"):
        scan_fields = {
            "x_origin_nm": 32832,
            "y_origin_nm": 32833,
            "x_range_nm": 32834,
            "y_range_nm": 32835,
            "x_pixels": 32838,
            "y_pixels": 32839,
            "frame_rate": 32841,
        }

        cantilever_keys = {
            "amplitude",
            "calibration-environment",
            "cantilever-id",
            "cantilever-name",
            "defined",
            "frequency",
            "geometry",
            "qFactor",
            "sensitivity",
            "spring-constant",
        }

        feedback_keys = {
            "setpoint-feedback-settings.relative-setpoint"
        }


        def extract_scan(tags):
            scan = {}
            for key, code in scan_fields.items():
                value = tags.get(code)
                if value is None:
                    continue
                try:
                    if "nm" in key:
                        val = float(value)
                        scan[key] = val * 1e9 if val < 1 else val
                    elif "pixels" in key:
                        scan[key] = int(value)
                    else:
                        scan[key] = float(value)
                except Exception:
                    pass
            return scan

        def extract_cantilever_and_feedback(text):
            cantilever = {}
            feedback = {}
            for line in text.splitlines():
                if ":" not in line:
                    continue
                key, value = line.split(":", 1)
                key = key.strip()
                value = value.strip()
                if key.startswith("cantilever-calibration-info."):
                    short = key.replace("cantilever-calibration-info.", "")
                    if short in cantilever_keys:
                        cantilever[short] = value
                if key.startswith("feedback-mode.setpoint-feedback-settings."):
                    short = key.replace("feedback-mode.setpoint-feedback-settings.", "")
                    full_key = f"setpoint-feedback-settings.{short}"
                    if full_key in feedback_keys:
                        feedback[full_key] = value
            return cantilever, feedback

        try:
            with tifffile.TiffFile(path) as tif:
                scan = {}
                cantilever = {}
                feedback = {}

                for page in tif.pages:
                    tags = {tag.code: tag.value for tag in page.tags.values()}

                    if not scan:
                        scan = extract_scan(tags)

                    for value in tags.values():
                        if isinstance(value, str) and "cantilever-calibration-info" in value:
                            c, f = extract_cantilever_and_feedback(value)
                            cantilever.update(c)
                            feedback.update(f)

                meta.update(scan)
                meta.update(cantilever)
                meta.update(feedback)

                if "channel" not in meta and "channel1" in meta:
                    meta["channel"] = meta["channel1"]
                elif "channel" not in meta and "channel1" not in meta:
                    meta["channel"] = None

                # --- Convert Z only if it comes from JPK-QI-IMAGE ---
                if path_lower.endswith(".jpk-qi-image"):
                    if "z_piezo_extension" in meta:
                        ext = float(meta["z_piezo_extension"])
                        gain = float(meta.get("z_piezo_gain", 1.0))

                        # Convert to nm once
                        ext_nm = ext * 1e9

                        # Store extension but DO NOT override display range
                        meta["z_piezo_extension"] = ext_nm
                        logger.debug("DEBUG QI META: %s", meta)
                        logger.debug("DEBUG Z PIEZO EXTENSION (nm): %s", ext_nm)
                        logger.debug("DEBUG Z PIEZO GAIN: %s", gain)

                logger.debug("DEBUG META AFTER QI PROCESS: %s", meta)

                return meta

        except Exception:
            return {}

    # 6) Other formats → no metadata
    return {}
