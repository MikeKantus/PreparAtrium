"""STP/SPM files: conversion to TIFF + JSON (see bug B26).

Moved from gui/afm_loader.py during the reorganization (code unchanged).
"""
import os
import json
import numpy as np
import tifffile
from AFMReader.spm import load_spm

from preparatrium.core.io.metadata import persist_z_scale_metadata


def convert_stp_folder(path, stp_files):
    generated_tiffs = []
    for fname in stp_files:
        full = os.path.join(path, fname)
        base = os.path.splitext(full)[0]
        out_json = base + ".json"

        if os.path.exists(out_json):
            with open(out_json, "r", encoding="utf-8") as metadata_file:
                meta = json.load(metadata_file)
            tiffs = sorted([
                os.path.join(path, f)
                for f in os.listdir(path)
                if f.startswith(os.path.basename(base) + "_frame") and f.lower().endswith(".tif")
            ])
            if len(tiffs) == 1:
                if "z_scale_max_nm" not in meta:
                    meta = persist_z_scale_metadata(meta, tifffile.imread(tiffs[0]), out_json)
                generated_tiffs.extend(tiffs)
                continue

        image, px_nm = load_spm(full, channel="Height")
        frames = image[np.newaxis, :]

        meta = {
            "pixel_size_nm": px_nm,
            "x_pixels": frames.shape[2],
            "y_pixels": frames.shape[1],
            "x_range_nm": frames.shape[2] * px_nm,
            "y_range_nm": frames.shape[1] * px_nm,
            "frame_rate": None,
            "channel": "Height",
            "num_imgs": frames.shape[0]
        }
        meta = persist_z_scale_metadata(meta, frames, out_json)

        for i, frame in enumerate(frames):
            tif_path = f"{base}_frame{i}.tif"
            if not os.path.exists(tif_path):
                tifffile.imwrite(tif_path, frame.astype(np.float32))
            generated_tiffs.append(tif_path)

    return generated_tiffs
