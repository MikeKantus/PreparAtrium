"""Shared fixtures for the reorganization baseline.

All tests work on temporary copies of the example data: the app writes cache
files (.tif/.json) next to raw files, so the repository data must never be
opened directly.
"""
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest

import baseline_store

# ------------------------------------------------------------------
# Example data sets: name -> (source folder, raw-file globs, cached-file globs)
# "raw" copies only instrument files, so the app must convert them.
# "cached" also copies the .tif/.json caches committed with the examples.
# ------------------------------------------------------------------
DATASETS = {
    "jpk_series": ("examples/jpk_series_small", ["Exp 005*.jpk"], ["Exp 005*.jpk", "Exp 005*.tif", "Exp 005*.json"]),
    "jpk_mixed_sizes": ("examples/jpk_series_small", ["*.jpk"], ["*.jpk", "*.tif", "*.json"]),
    "jpk_mixed_folder": ("examples/jpk_series_small/Other files", ["*"], ["*"]),
    "qi": ("examples/jpk_qi", ["*.jpk-qi-image"], ["*.jpk-qi-image", "*.tif", "*.json"]),
    "asd": ("examples/asd", ["2026-03-110132.asd"],
            ["2026-03-110132.asd", "2026-03-110132.json", "2026-03-110132_frame*.tif"]),
    "asd_small": ("examples/jpk_series_small/Other files", ["010420250047.asd"], ["010420250047.asd"]),
    "stp": ("examples/jpk_series_small/Other files", ["*.stp"], ["*.stp"]),
    "tiff_stack": ("examples/jpk_hsafm_1-SP5-5", ["SP5-6.tiff"], ["SP5-6.tiff"]),
    "avi_sidecar": ("examples/video_with_metadata", ["*"], ["*"]),
    "avi_plain": ("examples/video", ["X.avi"], ["X.avi"]),
    "analyticum_csv": ("examples/analyticum", ["Exp003*.csv"], ["Exp003*.csv"]),
    "templates": ("Templates", ["*.json"], ["*.json"]),
}


def copy_dataset(name, variant, dest_root):
    src_rel, raw_globs, cached_globs = DATASETS[name]
    src = ROOT / src_rel
    dest = Path(dest_root) / f"{name}_{variant}"
    dest.mkdir(parents=True, exist_ok=True)
    globs = raw_globs if variant == "raw" else cached_globs
    copied = 0
    for pattern in globs:
        for p in sorted(src.glob(pattern)):
            if p.is_file():
                shutil.copy2(p, dest / p.name)
                copied += 1
    assert copied, f"example data missing for {name} ({src_rel}/{globs})"
    return dest


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """Temp working dir (movitrack_settings.json), temp QSettings, path placeholders."""
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)

    from PySide6.QtCore import QSettings
    ini = str(tmp_path / "qsettings.ini")
    import preparatrium.core.session as session_name
    import preparatrium.gui.widgets.file_dialogs as file_dialogs
    monkeypatch.setattr(file_dialogs, "_settings", lambda: QSettings(ini, QSettings.IniFormat))
    session_name.set_session_name("")

    baseline_store._PATH_SUBSTITUTIONS.clear()
    baseline_store.register_path(tmp_path, "<TMP>")
    baseline_store.register_path(ROOT, "<REPO>")
    yield tmp_path
    session_name.set_session_name("")
    _release_gui_objects()


def _release_gui_objects():
    """Close the windows a test left open and collect garbage now, not at a random later point (B29).

    Test harness only: the app is not changed. Without this, Python sometimes collected Qt / matplotlib
    objects of an earlier test in the middle of a later one and the process crashed (see docs/bugs/B29).
    """
    import gc
    if "matplotlib.pyplot" in sys.modules:
        sys.modules["matplotlib.pyplot"].close("all")
    if "PySide6.QtWidgets" in sys.modules:
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance()
        if app is not None:
            for w in app.topLevelWidgets():
                w.close()
                w.deleteLater()
            app.processEvents()
            from PySide6.QtCore import QCoreApplication, QEvent
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    gc.collect()


@pytest.fixture
def data(tmp_path):
    """data("asd", "raw") -> Path of a fresh temporary copy."""
    def make(name, variant="cached"):
        return copy_dataset(name, variant, tmp_path / "data")
    return make


# ------------------------------------------------------------------
# Synthetic stacks (deterministic) for tracking/polymer analyses
# ------------------------------------------------------------------
def blob_stack(n=30, size=120, seed=0):
    """Three moving disks, one disappears for frames 12-14 (same as t_msd.py)."""
    rng = np.random.default_rng(seed)
    img = np.zeros((n, size, size), np.float32)
    pos = np.array([[40, 40], [80, 60], [60, 90]], float)
    yy, xx = np.mgrid[:size, :size]
    for f in range(n):
        pos += rng.normal(0, 2, pos.shape)
        for k, (y, x) in enumerate(pos):
            if k == 1 and 12 <= f < 15:
                continue
            img[f] += 4 * (((yy - y) ** 2 + (xx - x) ** 2) < 81)
    return img


def polymer_stack(seed=0):
    """Translating, bending rod with a 3-frame gap (as in test_polymer_track.py)."""
    from preparatrium.core.polymers.skeleton import draw_centerline_mask
    T, H, W = 25, 96, 96

    def centerline(f):
        ys = np.linspace(15, 75, 61)
        xs = np.full_like(ys, 20.0 + f * 1.0)
        pts = np.column_stack([ys, xs])
        if f >= 10:
            joint = np.array([45.0, 20.0 + f * 1.0])
            ang = np.radians((f - 10) * 3.0)
            top = ys < 45.0
            rel = pts[top] - joint
            c, s = np.cos(ang), np.sin(ang)
            pts[top] = joint + np.column_stack([c * rel[:, 0] - s * rel[:, 1],
                                                s * rel[:, 0] + c * rel[:, 1]])
        return pts

    rng = np.random.default_rng(seed)
    frames = np.zeros((T, H, W), dtype=np.float32)
    masks = np.zeros((T, H, W), dtype=bool)
    for f in range(T):
        noise = rng.normal(0.0, 0.05, size=(H, W)).astype(np.float32)
        if 12 <= f <= 14:
            frames[f] = noise
            continue
        m = draw_centerline_mask((H, W), centerline(f), width=3)
        masks[f] = m
        frames[f] = noise + 5.0 * m
    return frames, masks
