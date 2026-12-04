import os
import json
import hashlib
import shutil
import tempfile
import numpy as np
import tifffile
from playnano.io.loader import load_afm_stack

import logging

logger = logging.getLogger(__name__)


def preload_hsafm_folder(folder, output_folder, read_metadata_fn):
    jpk_files = sorted([
        f for f in os.listdir(folder)
        if f.lower().endswith(".jpk")
    ])

    if not jpk_files:
        raise RuntimeError("No .jpk files found in HS-AFM folder.")

    sources = []
    for name in jpk_files:
        stat = os.stat(os.path.join(folder, name))
        sources.append((name, stat.st_size, stat.st_mtime_ns))
    fingerprint = [os.path.realpath(folder), sources]
    digest = hashlib.sha256(json.dumps(fingerprint, ensure_ascii=False).encode("utf-8")).hexdigest()
    cache_root = os.path.join(output_folder, ".preparatrium-jpk-flipped-v2")
    cache_dir = os.path.join(cache_root, digest)
    expected_tiffs = [os.path.join(cache_dir, name[:-4] + ".tif") for name in jpk_files]
    manifest_path = os.path.join(cache_dir, "manifest.json")
    expected_json = [os.path.join(cache_dir, name[:-4] + ".json") for name in jpk_files]
    if os.path.isfile(manifest_path) and all(os.path.isfile(path) for path in expected_tiffs + expected_json):
        return expected_tiffs
    if os.path.exists(cache_dir):
        raise RuntimeError(f"Incomplete JPK cache at {cache_dir}; remove it or choose another output folder.")

    afm = load_afm_stack(folder)
    frames = afm.data
    if len(frames) != len(jpk_files):
        raise RuntimeError(
            f"JPK decoder returned {len(frames)} frames for {len(jpk_files)} source files."
        )

    os.makedirs(cache_root, exist_ok=True)
    temp_dir = tempfile.mkdtemp(prefix=".pending-", dir=cache_root)
    try:
        for name, frame in zip(jpk_files, frames):
            tifffile.imwrite(os.path.join(temp_dir, name[:-4] + ".tif"), np.flip(frame, axis=0))
            meta = dict(read_metadata_fn(os.path.join(folder, name)) or {})
            meta["_source_format"] = "jpk"
            meta["_preparatrium_vertical_flip_applied"] = True
            with open(os.path.join(temp_dir, name[:-4] + ".json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
        for name, size, mtime in sources:
            stat = os.stat(os.path.join(folder, name))
            if (stat.st_size, stat.st_mtime_ns) != (size, mtime):
                raise RuntimeError(f"JPK source changed during conversion: {name}")
        with open(os.path.join(temp_dir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump({"orientation": "vertical-flip", "sources": sources}, f, indent=2)
        os.rename(temp_dir, cache_dir)
    finally:
        if os.path.isdir(temp_dir):
            shutil.rmtree(temp_dir)

    logger.info("PRELOADER: Completed.")
    return expected_tiffs

