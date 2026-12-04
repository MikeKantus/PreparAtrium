import json
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from preparatrium.core.io import jpk_folder


def test_flipped_cache_is_separate_and_reused(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    jpk = source / "frame.jpk"
    jpk.write_bytes(b"source")
    old_tiff = source / "frame.tif"
    old_tiff.write_bytes(b"existing data")
    image = np.array([[1, 2], [3, 4]], dtype=np.float32)
    calls = []

    def load(folder):
        calls.append(folder)
        return SimpleNamespace(data=np.array([image]))

    monkeypatch.setattr(jpk_folder, "load_afm_stack", load)
    paths = jpk_folder.preload_hsafm_folder(str(source), str(source), lambda _: {"sample": 1})
    assert old_tiff.read_bytes() == b"existing data"
    np.testing.assert_array_equal(tifffile.imread(paths[0]), np.flip(image, axis=0))
    with open(paths[0][:-4] + ".json", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["sample"] == 1
    assert meta["_source_format"] == "jpk"
    assert meta["_preparatrium_vertical_flip_applied"] is True
    from preparatrium.core.io.stack_loading import read_file_to_frames
    from preparatrium.core.io.tiff import load_tiff_with_metadata
    frames, _ = read_file_to_frames(paths[0], lambda _: meta)
    np.testing.assert_array_equal(frames[0], np.flip(image, axis=0))
    frame, _ = load_tiff_with_metadata(paths[0], lambda _: {})
    np.testing.assert_array_equal(frame, np.flip(image, axis=0))
    assert jpk_folder.preload_hsafm_folder(str(source), str(source), lambda _: {}) == paths
    assert len(calls) == 1

    jpk.write_bytes(b"changed source")
    changed = jpk_folder.preload_hsafm_folder(str(source), str(source), lambda _: {})
    assert changed != paths
    assert len(calls) == 2
    assert old_tiff.read_bytes() == b"existing data"


def test_incomplete_cache_is_not_reused(tmp_path, monkeypatch):
    (tmp_path / "frame.jpk").write_bytes(b"source")
    monkeypatch.setattr(jpk_folder, "load_afm_stack", lambda _: SimpleNamespace(data=np.zeros((1, 2, 2))))
    paths = jpk_folder.preload_hsafm_folder(str(tmp_path), str(tmp_path), lambda _: {})
    import os
    os.remove(paths[0][:-4] + ".json")
    with pytest.raises(RuntimeError, match="Incomplete JPK cache"):
        jpk_folder.preload_hsafm_folder(str(tmp_path), str(tmp_path), lambda _: {})
