"""Characterization (baseline) tests for the reorganization.

These tests do not judge whether results are *right*; they pin down what the
current code produces so every reorganization step can prove that nothing
changed. Outputs are stored in tests/baseline/ (see baseline_store.py).

Record:   PREPARATRIUM_BASELINE=record pytest tests/test_baseline.py
Compare:  pytest tests/test_baseline.py

Tests that document a known bug are marked xfail with the bug ID (docs/bugs/).
"""
import json
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import Qt, QItemSelectionModel
from PySide6.QtWidgets import QListWidgetItem, QMessageBox, QFileDialog

from baseline_store import check, folder_digest
from conftest import blob_stack, polymer_stack

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning",
                                        "ignore::PendingDeprecationWarning")


# ==================================================================
#                   Helpers driving the AFM Loader
# ==================================================================
def make_loader(qapp):
    from preparatrium.gui.loader.loader_panel import AFMLoaderWidget
    return AFMLoaderWidget()


def folder_item(folder):
    item = QListWidgetItem(Path(folder).name)
    item.setData(Qt.UserRole, str(folder))
    return item


def list_names(loader):
    return [loader.list_files.item(i).text() for i in range(loader.list_files.count())]


def select(loader, n=None):
    """Select the first n files of the file list (all if None) and load them."""
    lst = loader.list_files
    count = lst.count() if n is None else min(n, lst.count())
    blocked = lst.blockSignals(True)
    lst.clearSelection()
    for i in range(count):
        lst.item(i).setSelected(True)
    if count:
        lst.selectionModel().setCurrentIndex(lst.indexFromItem(lst.item(0)), QItemSelectionModel.NoUpdate)
    lst.blockSignals(blocked)
    loader.on_list_selection_changed()


def loader_state(loader):
    return {
        "files": list_names(loader),
        "meta": {k: v for k, v in loader.meta.items() if k != "processing_templates"},
        "status": loader.status_label.text(),
        "history": [loader.list_history.item(i).text() for i in range(loader.list_history.count())],
    }


def open_and_load(loader, folder, n=None):
    loader.preview_folder_contents(folder_item(folder))
    select(loader, n)


def snapshot(name, loader, folder=None):
    check(f"{name}__state", loader_state(loader))
    stack = loader.current_stack
    check(f"{name}__stack", np.asarray(stack) if stack is not None else None)
    if folder is not None:
        check(f"{name}__written_files", folder_digest(folder))


# ==================================================================
#                   1. File reading (loader)
# ==================================================================
@pytest.mark.parametrize("variant", ["raw", "cached"])
def test_load_jpk_series(qapp, data, variant):
    folder = data("jpk_series", variant)
    loader = make_loader(qapp)
    open_and_load(loader, folder)
    snapshot(f"load_jpk_series_{variant}", loader, folder)


@pytest.mark.xfail(reason="B24: a JPK folder with images of different sizes cannot be opened",
                   strict=True)
@pytest.mark.parametrize("variant", ["raw", "cached"])
def test_load_jpk_mixed_sizes(qapp, data, variant):
    folder = data("jpk_mixed_sizes", variant)
    loader = make_loader(qapp)
    open_and_load(loader, folder)
    assert loader.current_stack is not None


def test_load_jpk_mixed_folder_single_click(qapp, data):
    """Folder with .jpk + .asd + .stp: only the JPK branch runs (see B08)."""
    folder = data("jpk_mixed_folder", "raw")
    loader = make_loader(qapp)
    open_and_load(loader, folder)
    snapshot("load_jpk_mixed_folder", loader, folder)


@pytest.mark.parametrize("variant", ["raw", "cached"])
def test_load_qi(qapp, data, variant):
    folder = data("qi", variant)
    loader = make_loader(qapp)
    loader.preview_folder_contents(folder_item(folder))
    check(f"load_qi_{variant}__written_files", folder_digest(folder))
    for i, name in enumerate(list_names(loader)):
        lst = loader.list_files
        lst.blockSignals(True)
        lst.clearSelection()
        lst.item(i).setSelected(True)
        lst.setCurrentItem(lst.item(i))
        lst.blockSignals(False)
        loader.on_list_selection_changed()
        check(f"load_qi_{variant}__{i}__state", loader_state(loader))
        check(f"load_qi_{variant}__{i}__stack", loader.current_stack)


@pytest.mark.parametrize("variant", ["raw", "cached"])
def test_load_asd(qapp, data, variant):
    folder = data("asd", variant)
    loader = make_loader(qapp)
    open_and_load(loader, folder, n=40)
    snapshot(f"load_asd_{variant}", loader, folder)


def test_load_asd_small(qapp, data):
    folder = data("asd_small", "raw")
    loader = make_loader(qapp)
    open_and_load(loader, folder)
    snapshot("load_asd_small", loader, folder)


@pytest.mark.xfail(reason="B26: reading the example .stp never returns (AFMReader load_spm loops)",
                   strict=True)
def test_load_stp_finishes(data):
    """Run in a subprocess with a time limit: in-process the call hangs forever."""
    import subprocess, sys
    stp = sorted(data("stp", "raw").glob("*.stp"))[0]
    code = ("import sys; from AFMReader.spm import load_spm; "
            "load_spm(sys.argv[1], channel='Height')")
    try:
        subprocess.run([sys.executable, "-c", code, str(stp)], timeout=60, check=True,
                       capture_output=True)
    except subprocess.TimeoutExpired:
        pytest.fail("load_spm did not finish within 60 s")


def test_load_tiff_with_metadata(qapp, data):
    folder = data("tiff_stack")
    loader = make_loader(qapp)
    frame, meta = loader.load_tiff_with_metadata(str(folder / "SP5-6.tiff"))
    check("load_tiff_with_metadata__frame", frame)
    check("load_tiff_with_metadata__meta", meta)


@pytest.mark.xfail(reason="B23: .tiff files are not listed or read by the loader", strict=True)
def test_tiff_extension_listed_and_readable(qapp, data):
    folder = data("tiff_stack")
    loader = make_loader(qapp)
    loader.preview_folder_contents(folder_item(folder))
    assert list_names(loader), "folder with a .tiff shows an empty file list"
    loader._read_file_to_frames(str(folder / "SP5-6.tiff"))


@pytest.mark.parametrize("name", ["avi_sidecar", "avi_plain"])
def test_load_video(qapp, data, monkeypatch, name):
    folder = data(name)
    video = sorted(folder.glob("*.avi"))[0]
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(video), ""))
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warnings.append(a[-1]))
    loader = make_loader(qapp)
    loader.load_video()
    check(f"load_video_{name}__state", {**loader_state(loader), "warnings": warnings})
    check(f"load_video_{name}__stack", loader.current_stack)


def test_read_file_to_frames_asd_direct(qapp, data):
    folder = data("asd_small", "raw")
    loader = make_loader(qapp)
    frames, meta = loader._read_file_to_frames(str(folder / "010420250047.asd"))
    check("read_file_asd_direct__frames", frames)
    check("read_file_asd_direct__meta", meta)


@pytest.mark.xfail(reason="B03: _load_stp_spm/_load_hdf5/_load_avi are not defined", strict=True)
@pytest.mark.parametrize("name,pattern", [("stp", "*.stp"), ("avi_plain", "*.avi")])
def test_read_single_file_formats(qapp, data, name, pattern):
    folder = data(name)
    loader = make_loader(qapp)
    loader._read_file_to_frames(str(sorted(folder.glob(pattern))[0]))


@pytest.mark.xfail(reason="B16: double-click / enter_folder on an unconverted JPK folder lists no files",
                   strict=True)
def test_enter_folder_converts_jpk(qapp, data):
    folder = data("jpk_series", "raw")
    loader = make_loader(qapp)
    loader.enter_folder(folder_item(folder))
    assert list_names(loader)


def test_enter_folder_jpk_characterization(qapp, data):
    """Current behaviour of double-click on raw and cached JPK folders (B16)."""
    out = {}
    for variant in ("raw", "cached"):
        folder = data("jpk_series", variant)
        loader = make_loader(qapp)
        loader.enter_folder(folder_item(folder))
        out[variant] = {"files": list_names(loader), "written": folder_digest(folder)}
    check("enter_folder_jpk", out)


# ==================================================================
#                   2. Loader processing (filters, templates)
# ==================================================================
@pytest.fixture
def jpk_loader(qapp, data):
    """Loader with the cached JPK series loaded (base stack for every filter)."""
    loader = make_loader(qapp)
    open_and_load(loader, data("jpk_series", "cached"))
    assert loader.current_stack is not None
    return loader


def reset_advanced(loader):
    loader.chk_plane_level.setChecked(False)
    loader.combo_line_level.setCurrentIndex(0)  # "No line leveling"
    loader.chk_median_filter.setChecked(False)
    loader.chk_despike.setChecked(False)
    loader.combo_smooth.setCurrentText("None")


def processed(name, loader):
    check(f"{name}__processed", loader.processed_stack)
    check(f"{name}__pending_history", list(loader._pending_history))
    check(f"{name}__zmeta", {k: loader.meta.get(k) for k in
                             ("z_display_min_nm", "z_display_max_nm", "z_max_height_nm",
                              "z_auto_display_max_nm")})


@pytest.mark.parametrize("level,flatten", [
    ("Plane", "None"), ("Line", "None"), ("None", "Histogram"), ("None", "Polynomial"),
    ("Plane", "Polynomial")])
def test_basic_filters(jpk_loader, level, flatten):
    jpk_loader.combo_level.setCurrentText(level)
    jpk_loader.combo_flatten.setCurrentText(flatten)
    jpk_loader.apply_filters()
    processed(f"basic_{level}_{flatten}", jpk_loader)


ADVANCED_CASES = {
    "plane_o1_i2": lambda w: (w.chk_plane_level.setChecked(True), w.spin_plane_order.setValue(1),
                              w.spin_plane_iterations.setValue(2)),
    "plane_o3_i5": lambda w: (w.chk_plane_level.setChecked(True), w.spin_plane_order.setValue(3),
                              w.spin_plane_iterations.setValue(5)),
    "median_3": lambda w: (w.chk_median_filter.setChecked(True), w.spin_median_size.setValue(3)),
    "median_7": lambda w: (w.chk_median_filter.setChecked(True), w.spin_median_size.setValue(7)),
    "despike": lambda w: (w.chk_despike.setChecked(True), w.spin_despike_sigma.setValue(3),
                          w.spin_despike_neighborhood.setValue(3)),
    "smooth_gaussian": lambda w: (w.combo_smooth.setCurrentText("Gaussian smooth"),
                                  w.spin_smooth_sigma.setValue(1.5)),
    "smooth_mean": lambda w: (w.combo_smooth.setCurrentText("Kernel (mean) smooth"),
                              w.spin_smooth_size.setValue(5)),
    "smooth_savgol": lambda w: (w.combo_smooth.setCurrentText("Savitzky-Golay smooth"),
                                w.spin_smooth_size.setValue(7), w.spin_smooth_order.setValue(2)),
    "all_combined": lambda w: (w.chk_plane_level.setChecked(True), w.combo_line_level.setCurrentIndex(1),
                               w.chk_median_filter.setChecked(True), w.chk_despike.setChecked(True),
                               w.combo_smooth.setCurrentText("Gaussian smooth")),
}


@pytest.mark.parametrize("case", list(ADVANCED_CASES))
def test_advanced_filters(jpk_loader, case):
    reset_advanced(jpk_loader)
    ADVANCED_CASES[case](jpk_loader)
    jpk_loader.apply_advanced_pipeline(jpk_loader.current_stack)
    processed(f"advanced_{case}", jpk_loader)


@pytest.mark.parametrize("index", [1, 2, 3, 4])
def test_line_leveling_modes(jpk_loader, index):
    reset_advanced(jpk_loader)
    jpk_loader.combo_line_level.setCurrentIndex(index)
    name = jpk_loader.combo_line_level.currentText().replace(" ", "_")
    jpk_loader.apply_advanced_pipeline(jpk_loader.current_stack)
    processed(f"line_level_{name}", jpk_loader)


@pytest.mark.parametrize("all_frames", [True, False])
def test_remove_lines(jpk_loader, all_frames):
    jpk_loader.chk_lines_all_frames.setChecked(all_frames)
    jpk_loader.current_frame = 1
    jpk_loader._line_points = [20, 23]
    jpk_loader._apply_remove_lines()
    processed(f"remove_lines_all{all_frames}", jpk_loader)


def test_segmentation_and_masked_ops(jpk_loader):
    check("segment_frame0__mask", jpk_loader._segment_frame(jpk_loader.current_stack[0]))
    jpk_loader._apply_advanced_flatten()
    processed("advanced_flatten", jpk_loader)
    jpk_loader.processed_stack = None
    jpk_loader._apply_fft_clean()
    processed("fft_clean", jpk_loader)


@pytest.mark.parametrize("method", ["Otsu", "Li", "Triangle", "Mean + k*std", "Local (adaptive)"])
def test_segmentation_methods(jpk_loader, method):
    jpk_loader.combo_detect_method.setCurrentText(method)
    jpk_loader.combo_detect_background.setCurrentText("Plane")
    check(f"segment_{method.replace(' ', '_').replace('*', 'x').replace('+', 'p')}__mask",
          jpk_loader._segment_frame(jpk_loader.current_stack[0]))


def test_example_template(jpk_loader, data):
    template = json.loads((data("templates") / "Template_Operations.json").read_text())
    jpk_loader._apply_template(template)
    processed("template_example", jpk_loader)


@pytest.mark.parametrize("label", [
    "Plane leveling", "Line leveling", "Histogram flatten", "Polynomial flatten", "Advanced flatten",
    "Median filter", "Despike outliers", "Smooth filter", "FFT clean", "Set grayscale Z max",
    "Robust plane leveling (current settings)", "Despike (current settings)",
    "Smooth (current settings)", "Detect objects (MaskEditor)"])
def test_each_template_operation(jpk_loader, label):
    op = jpk_loader.template_operations[label]
    jpk_loader._apply_template([list(op)])
    processed("template_op_" + "".join(c if c.isalnum() else "_" for c in label), jpk_loader)


@pytest.mark.xfail(reason="B18: 'despike_current'/'smooth_current' template operations are ignored",
                   strict=True)
@pytest.mark.parametrize("label", ["Despike (current settings)", "Smooth (current settings)"])
def test_current_settings_template_ops_change_stack(jpk_loader, label):
    jpk_loader.combo_smooth.setCurrentText("Gaussian smooth")
    jpk_loader._apply_template([list(jpk_loader.template_operations[label])])
    assert not np.array_equal(jpk_loader.processed_stack, jpk_loader.current_stack.astype(np.float32))


@pytest.mark.xfail(reason="B19: template 'despike'/'smooth' ignore their saved parameters", strict=True)
def test_template_smooth_uses_saved_parameters(jpk_loader):
    jpk_loader.combo_smooth.setCurrentText("None")
    jpk_loader._apply_template([["smooth", {"method": "Gaussian smooth", "sigma": 2.0, "size": 3,
                                            "polyorder": 2}]])
    assert not np.array_equal(jpk_loader.processed_stack, jpk_loader.current_stack.astype(np.float32))


def test_accept_and_restart(jpk_loader):
    jpk_loader.combo_level.setCurrentText("Plane")
    jpk_loader.apply_filters()
    jpk_loader.accept_preview()
    check("accept__current_stack", jpk_loader.current_stack)
    check("accept__state", loader_state(jpk_loader))
    jpk_loader.restart_editing()
    check("restart__current_stack", jpk_loader.current_stack)
    check("restart__state", loader_state(jpk_loader))


@pytest.mark.xfail(reason="B04: per-frame zero shift on load is not recorded in processing_history",
                   strict=True)
def test_zero_shift_recorded_in_history(jpk_loader):
    assert jpk_loader.meta.get("processing_history"), "load-time Z shift missing from history"


@pytest.mark.xfail(reason="B02: loader never stores pixel_size_nm for JPK data", strict=True)
def test_loader_stores_pixel_size(jpk_loader):
    assert "pixel_size_nm" in jpk_loader.meta


# ==================================================================
#                   3. Drift correction
# ==================================================================
@pytest.fixture
def drift_input(qapp, data):
    loader = make_loader(qapp)
    open_and_load(loader, data("asd", "cached"), n=20)
    return loader.current_stack.copy(), dict(loader.meta)


def make_drift(stack, meta):
    from preparatrium.gui.drift.drift_panel import DriftWindow
    return DriftWindow(stack, meta)


def drift_result(name, win):
    check(f"{name}__processed", win.processed_stack)
    check(f"{name}__masks", None if win.processed_masks is None else np.asarray(win.processed_masks))
    check(f"{name}__drifts", None if win.processed_drifts is None else np.asarray(win.processed_drifts))
    win.accept_preview()
    check(f"{name}__accepted", win.current_stack)
    check(f"{name}__accepted_masks", win.current_masks)


@pytest.mark.parametrize("method", ["align_initial_ecc", "align_initial_ecc_sequential",
                                    "align_template_matching", "align_template_matching_sequential"])
def test_drift_methods(qapp, drift_input, method):
    win = make_drift(*drift_input)
    getattr(win, method)()
    drift_result(f"drift_{method}", win)
    if method == "align_template_matching":
        check("drift_tm_smoothed", {"drifts": np.asarray(win.tm_drifts), "segments": win.tm_segments})


def test_drift_particle_tracking(qapp, drift_input):
    win = make_drift(*drift_input)
    win.align_template_matching()
    win.particle_points = [(30.0, 30.0), (50.0, 45.0)]
    win.particle_radii = [10.0, 12.0]
    win.align_particle_tracking()
    check("drift_particle__confidence", np.asarray(win.particle_confidence))
    drift_result("drift_particle", win)


def test_drift_trim(qapp, drift_input):
    win = make_drift(*drift_input)
    win.trim_start.setValue(3)
    win.trim_end.setValue(15)
    win.apply_trim()
    check("drift_trim__current", win.current_stack)


def test_drift_ecc_final_core(drift_input):
    from preparatrium.core.drift.ecc import ecc_align_final, ecc_transforms_to_drifts
    frames = drift_input[0][:10].astype(np.float32)
    aligned, masks, transforms = ecc_align_final(frames, None)
    check("drift_ecc_final__aligned", aligned)
    check("drift_ecc_final__masks", masks)
    check("drift_ecc_final__drifts", ecc_transforms_to_drifts(transforms))


def test_drift_optical_flow_finish(qapp, drift_input):
    """Optical-flow drift has no button any more; finish_optical_flow is characterized directly (B01)."""
    stack, meta = drift_input
    win = make_drift(stack, meta)
    pad = np.zeros((len(stack), stack.shape[1] + 10, stack.shape[2] + 10), np.float32)
    masks = np.zeros(pad.shape, np.uint8)
    pad[:, 5:-5, 5:-5] = stack
    masks[:, 5:-5, 5:-5] = 1
    win.finish_optical_flow(pad, masks, np.zeros((len(stack), 2)))
    check("drift_optical_flow_finish__frames", win.drift_frames)
    check("drift_optical_flow_finish__masks", win.drift_masks)


def test_drift_save_video(qapp, drift_input, tmp_path, monkeypatch):
    win = make_drift(*drift_input)
    win.align_template_matching()
    win.accept_preview()
    out = tmp_path / "export" / "aligned.avi"
    out.parent.mkdir()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    win.save_fine_aligned_video()
    check("drift_save_video__files", sorted(p.name for p in out.parent.rglob("*")))
    check("drift_save_video__metadata", json.loads(out.with_suffix(".json").read_text()))
    import cv2
    cap = cv2.VideoCapture(str(out.with_name("aligned_raw.avi")))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    check("drift_save_video__raw_decoded", np.asarray(frames))


@pytest.mark.xfail(reason="B21: exported video cannot be reloaded with its metadata", strict=True)
def test_exported_video_reload_keeps_calibration(qapp, data, tmp_path, monkeypatch):
    loader = make_loader(qapp)
    open_and_load(loader, data("asd", "cached"), n=5)
    out = tmp_path / "exp" / "clip.avi"
    out.parent.mkdir()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    loader.save_metadata_and_video()
    raw = out.with_name("clip_raw.avi")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(raw), ""))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    loader2 = make_loader(qapp)
    loader2.load_video()
    assert loader2.meta.get("x_range_nm") == loader.meta.get("x_range_nm")


# ==================================================================
#                   4. Kymographs
# ==================================================================
@pytest.fixture
def kymo_model(jpk_loader):
    from preparatrium.core.kymograph.model import KymoModel
    return KymoModel(jpk_loader.current_stack, dict(jpk_loader.meta))


LINE = [(10, 20), (60, 70), (120, 90)]


def test_kymograph_extract(kymo_model):
    for radius, method in [(0, "mean"), (2, "mean"), (2, "median"), (2, "max")]:
        r = kymo_model.generate_kymograph(LINE, radius_px=radius, method=method)
        check(f"kymo_extract_r{radius}_{method}", {"kymo": r["kymo"], "x": r["axis_x_nm"],
                                                   "t": r["axis_t_s"]})
    check("kymo_extract_r0_mean__kymo", kymo_model.generate_kymograph(LINE)["kymo"])
    check("kymo_model_physical", {"pixel_size_nm": kymo_model.pixel_size_nm,
                                  "real_fps": kymo_model.real_fps,
                                  "time_per_frame": kymo_model.time_per_frame})


def test_kymograph_core_subpixel(jpk_loader):
    from preparatrium.core.kymograph.extract import extract_kymograph
    kymo, x, t = extract_kymograph(jpk_loader.current_stack, LINE, dict(jpk_loader.meta),
                                   radius_px=1, subpixel=True)
    check("kymo_core_subpixel", {"kymo": kymo, "x": x, "t": t})


def test_kymograph_panorama_and_polymers(kymo_model):
    check("kymo_panorama_max", kymo_model.build_panorama("max"))
    check("kymo_panorama_mean", kymo_model.build_panorama("mean"))
    kymo_model.detect_polymers(min_size_px=20, frame_idx=0)
    check("kymo_detect_polymers", [{k: v for k, v in p.items()} for p in kymo_model.polymers])


@pytest.fixture
def kymo_controller(kymo_model):
    from preparatrium.gui.kymograph.kymo_analyzer import KymoAnalyzer
    from preparatrium.core.kymograph.controller import KymoController
    ctrl = KymoController(KymoAnalyzer(None, None))
    kymo = kymo_model.generate_kymograph(LINE, radius_px=1)["kymo"]
    ctrl.load_kymo_array(kymo, pixel_size=kymo_model.pixel_size_nm, time_per_frame=0.5)
    return ctrl


def test_kymograph_edges_and_rates(kymo_controller):
    ys, left, right, extra = kymo_controller.detect_polymer_edges()
    check("kymo_edges", {"ys": ys, "left": left, "right": right, "extra": extra})
    if ys is not None and left is not None and right is not None:
        ys_a = np.asarray(ys, float)
        length = (np.asarray(right, float) - np.asarray(left, float)) * kymo_controller.pixel_size
        check("kymo_slope_segments", kymo_controller.detect_slope_segments(ys_a, length))
        check("kymo_rate", kymo_controller.compute_disassembly_rate(ys_a, length))
        if len(ys_a) > 3:
            check("kymo_fit", kymo_controller.compute_fit_for_segment(ys_a, length, 0, len(ys_a) - 1))
    check("kymo_classify", [kymo_controller.classify_phase(s) for s in (-0.5, 0.0, 0.5)])


@pytest.mark.parametrize("mode", ["Gaussian", "Median", "None"])
def test_kymograph_smoothing(kymo_controller, mode):
    kymo_controller.set_smoothing_mode(mode)
    kymo_controller.apply_smoothing()
    check(f"kymo_smoothing_{mode}", kymo_controller.kymo_smooth)


@pytest.mark.xfail(reason="B17: kymograph time axis uses the JPK line rate as frame rate", strict=True)
def test_kymograph_time_axis_uses_frame_rate(kymo_model):
    t = kymo_model.generate_kymograph(LINE)["axis_t_s"]
    assert t[1] == pytest.approx(1.0 / kymo_model.meta["real_fps"])


def _meta_1sp5():
    """JPK sidecar of 1-SP5-5 (150 nm / 128 px), read-only from the repository."""
    from conftest import ROOT
    path = sorted((ROOT / "examples" / "jpk_hsafm_1-SP5-5").glob("*.json"))[0]
    return json.loads(path.read_text())


@pytest.mark.xfail(reason="B02: kymograph falls back to 1 nm/px when pixel_size_nm is missing",
                   strict=True)
def test_kymograph_pixel_size_from_scan_range():
    from preparatrium.core.kymograph.model import KymoModel
    meta = _meta_1sp5()
    model = KymoModel(np.zeros((3, 128, 128), np.float32), meta)
    assert model.pixel_size_nm == pytest.approx(meta["x_range_nm"] / meta["x_pixels"])


def test_kymograph_1sp5_meta_characterization():
    from preparatrium.core.kymograph.model import KymoModel
    stack = np.random.default_rng(1).random((6, 128, 128)).astype(np.float32)
    model = KymoModel(stack, _meta_1sp5())
    r = model.generate_kymograph(LINE)
    check("kymo_1sp5_meta", {"pixel_size_nm": model.pixel_size_nm, "x": r["axis_x_nm"],
                             "t": r["axis_t_s"], "kymo": r["kymo"]})


# ==================================================================
#                   5. MoviTrack
# ==================================================================
@pytest.fixture
def movitrack_input(drift_input):
    return drift_input


def make_movitrack(stack, meta):
    from preparatrium.gui.movitrack.movitrack_window import MoviTrackWindow
    return MoviTrackWindow(stack=stack, meta=meta)


def test_movitrack_heatmaps(qapp, movitrack_input):
    win = make_movitrack(*movitrack_input)
    check("movitrack_uint8_stack", win.stack)
    win.compute_heatmap(False)
    check("movitrack_heatmap", win.residence_last)
    win.compute_heatmap(True)
    check("movitrack_heatmap_static_masked", win.residence_last)
    check("movitrack_static_mask", win._static_mask())


@pytest.mark.parametrize("flow_index", [0, 1])
def test_movitrack_vector_field(qapp, movitrack_input, flow_index):
    win = make_movitrack(*movitrack_input)
    win.combo_flow.setCurrentIndex(flow_index)
    win.compute_vectors(False)
    check(f"movitrack_vectors_flow{flow_index}", win.vector_data)
    win.compute_vectors(True)
    check(f"movitrack_vectors_masked_flow{flow_index}", win.vector_data)


def test_movitrack_particle_vectors(qapp):
    frames, masks = polymer_stack()
    win = make_movitrack(frames, {"x_range_nm": 96.0, "y_range_nm": 96.0, "x_pixels": 96,
                                  "y_pixels": 96, "real_fps": 2.0})
    win._set_custom_mask(masks)
    win.compute_particle_vectors()
    check("movitrack_particle_vectors", win.vector_data)
    win.compute_heatmap(True)
    check("movitrack_heatmap_custom_mask", win.residence_last)


def test_mask_editor_segmentation_and_polymers(qapp):
    from preparatrium.gui.movitrack.mask_editor import MaskEditorDialog
    frames, _ = polymer_stack()
    dlg = MaskEditorDialog(frames, px_x_nm=2.0, px_y_nm=2.0, dt_s=0.5)
    dlg._segment_all()
    check("mask_editor_segment_all", np.asarray(dlg.masks))
    dlg._set_frame(0)
    dlg._detect()
    keep = ("kind", "frame", "centerline", "length", "width", "height", "height_max",
            "persistence_length", "lp_min", "lp_max", "circularity", "tortuosity", "n_pixels",
            "widths", "heights", "arc")
    check("mask_editor_polymers", [{k: it.get(k) for k in keep} for it in dlg.items])


def test_msd_tracking_and_tracers(qapp):
    from preparatrium.gui.movitrack.mask_editor import MaskEditorDialog
    img = blob_stack()
    dlg = MaskEditorDialog(img, px_x_nm=2, px_y_nm=2, dt_s=0.5)
    p = dlg.msd_panel
    p._run_tracking()
    check("msd_tracks", p.tracks)
    check("msd_res_obj", p.res_obj)
    p.check_drift.setChecked(True)
    p.cb_source.setCurrentIndex(1)
    p._run_tracers()
    check("msd_tracers", p.tracers)
    check("msd_res_tracers", p.res_tr)


def test_msd_core():
    from preparatrium.core.movitrack.tracking import extract_objects, link_objects
    from preparatrium.core.movitrack.msd import analyze
    masks = blob_stack() > 0
    dets = [extract_objects(m, 20, 5) for m in masks]
    tracks = link_objects(dets, 15.0, 3)
    check("msd_core_tracks", tracks)
    check("msd_core_analysis", analyze(tracks, "pos", px_x=2.0, px_y=2.0, dt=0.5, fit_frac=0.25,
                                       max_lag=10, drift=False, n_frames=len(masks)))


# ==================================================================
#                   6. Polymers
# ==================================================================
def test_polymer_core_measurements():
    from preparatrium.core.polymers.skeleton import detect_polymers_from_skeleton
    from preparatrium.core.polymers.measurements import (
        measure_diameter,
        polyline_length,
        sample_along,
    )
    from preparatrium.core.polymers.persistence import persistence_stats
    frames, masks = polymer_stack()
    found = detect_polymers_from_skeleton(masks[0], min_length_px=10, min_width_px=1)
    check("polymer_detect", found)
    cl = found[0]["centerline"]
    check("polymer_measure", {"diameter": measure_diameter(frames[0], cl),
                              "heights": sample_along(frames[0], cl),
                              "length": polyline_length(cl, 2.0, 2.0),
                              "persistence": persistence_stats(cl, 2.0, 2.0)})


def test_polymer_track_end_to_end():
    from preparatrium.core.polymers.segment_motion import analyze_selected_polymer
    frames, masks = polymer_stack()
    res = analyze_selected_polymer(frames, masks, masks[0], seed_frame=0, n_segments=5,
                                   px_x=2.0, px_y=2.0, dt=0.5)
    check("polymer_track", res)


def test_kymo_polymer_dialog_preview(qapp, kymo_model):
    from preparatrium.gui.polymers.polymer_dialog import PolymerDetectionDialog
    from preparatrium.gui.kymograph.kymo_panel import KymoPanel
    panel = KymoPanel(kymo_model.stack, kymo_model.meta)
    dlg = PolymerDetectionDialog(panel)
    dlg.run_preview()
    check("kymo_polymer_dialog_preview", [{k: v for k, v in p.items()} for p in panel.model.polymers])


# ==================================================================
#                   7. Analyticum
# ==================================================================
def test_analyticum_stats(data):
    from preparatrium.core.analyticum import load_many, stats_table
    loaded, errors = load_many(sorted(str(p) for p in data("analyticum_csv").glob("*.csv")))
    check("analyticum_stats", {"rows": stats_table(loaded), "errors": errors})


# ==================================================================
#                   Added in step 3.5a (recorded on the code before 3.5a)
# ==================================================================
def test_stp_folder_with_cache(qapp, data):
    """STP branch of the single-click conversion, using an existing cache (B26 blocks the raw path)."""
    import tifffile
    folder = data("stp", "raw")
    stp = sorted(folder.glob("*.stp"))[0]
    base = stp.with_suffix("")
    (folder / (base.name + ".json")).write_text(json.dumps({"pixel_size_nm": 2.0, "channel": "Height"}))
    tifffile.imwrite(str(folder / (base.name + "_frame0.tif")),
                     np.arange(64, dtype=np.float32).reshape(8, 8))
    loader = make_loader(qapp)
    open_and_load(loader, folder)
    snapshot("stp_folder_with_cache", loader, folder)


@pytest.mark.parametrize("name", ["qi", "asd_small"])
def test_enter_folder_converts(qapp, data, name):
    folder = data(name, "raw")
    loader = make_loader(qapp)
    loader.enter_folder(folder_item(folder))
    check(f"enter_folder_{name}", {"files": list_names(loader), "written": folder_digest(folder)})


@pytest.mark.parametrize("allow_mixed", [False, True])
def test_selection_of_different_sizes(qapp, monkeypatch, allow_mixed):
    """Two selected files of different size: strict and 'mixed sizes' messages (step 3.5b)."""
    loader = make_loader(qapp)
    sizes = {"a.tif": (8, 8), "b.tif": (6, 6)}
    monkeypatch.setattr(loader, "_read_file_to_frames",
                        lambda p: (np.ones(sizes[Path(p).name], np.float32), {}))
    lst = loader.list_files
    for name in sizes:
        it = QListWidgetItem(name)
        it.setData(Qt.UserRole, f"/nonexistent/{name}")
        lst.addItem(it)
    loader.chk_allow_mixed_sizes.blockSignals(True)
    loader.chk_allow_mixed_sizes.setChecked(allow_mixed)
    loader.chk_allow_mixed_sizes.blockSignals(False)
    select(loader)
    check(f"selection_different_sizes_mixed{allow_mixed}", loader_state(loader))


@pytest.mark.parametrize("lo,hi", [(5, 95), (60, 40)])
def test_histogram_slider_preview(jpk_loader, lo, hi):
    """Histogram sliders preview (step 3.5c)."""
    jpk_loader.slider_lower.blockSignals(True)
    jpk_loader.slider_upper.blockSignals(True)
    jpk_loader.slider_lower.setValue(lo)
    jpk_loader.slider_upper.setValue(hi)
    jpk_loader.slider_lower.blockSignals(False)
    jpk_loader.slider_upper.blockSignals(False)
    jpk_loader.on_histogram_slider_changed()
    check(f"histogram_slider_{lo}_{hi}", {"processed": jpk_loader.processed_stack,
                                         "status": jpk_loader.status_label.text(),
                                         "pending": list(getattr(jpk_loader, "_pending_history", []))})


def test_template_save_and_load(jpk_loader, tmp_path, monkeypatch):
    """Template builder save + load round trip (step 3.5c)."""
    for label in ("Plane leveling", "Smooth filter", "Set grayscale Z max"):
        jpk_loader.cb_template_op.setCurrentText(label)
        jpk_loader._add_template_operation()
    path = tmp_path / "tpl.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
    jpk_loader._save_current_template()
    saved = json.loads(path.read_text())
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    jpk_loader.current_template = []
    jpk_loader._load_template()
    jpk_loader._apply_current_template()
    check("template_save_load", {"saved": saved, "loaded": jpk_loader.current_template,
                                 "processed": jpk_loader.processed_stack,
                                 "pending": list(jpk_loader._pending_history)})


def _decode_avi(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return np.asarray(frames)


def test_loader_save_video_and_frame(qapp, data, tmp_path, monkeypatch):
    """Loader exports: video (raw + overlays + metadata) and single frame (step 3.5d)."""
    import cv2
    loader = make_loader(qapp)
    open_and_load(loader, data("asd", "cached"), n=6)
    out = tmp_path / "exp"
    out.mkdir()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out / "clip.avi"), ""))
    loader.save_metadata_and_video()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out / "frame.png"), ""))
    loader.current_frame = 2
    loader.save_frame_and_metadata()
    check("loader_save__files", sorted(p.name for p in out.iterdir()))
    check("loader_save__video_metadata", json.loads((out / "clip_metadata.json").read_text()))
    check("loader_save__frame_metadata", json.loads((out / "frame_metadata.json").read_text()))
    check("loader_save__raw_decoded", _decode_avi(out / "clip_raw.avi"))
    check("loader_save__overlay_decoded", _decode_avi(out / "clip_with_overlays.avi"))
    check("loader_save__frame_png", cv2.imread(str(out / "frame.png"), cv2.IMREAD_UNCHANGED))


def test_drift_load_video_and_alpha_export(qapp, data, drift_input, tmp_path, monkeypatch):
    """Drift panel: load AVI with metadata; transparent PNG frames of the export (step 3.6)."""
    import cv2
    folder = data("avi_sidecar")
    video = sorted(folder.glob("*.avi"))[0]
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(video), ""))
    win = make_drift(*drift_input)
    win.load_video()
    check("drift_load_video", {"frames": win.frames, "meta": win.meta, "status": win.status_label.text()})

    win = make_drift(*drift_input)
    win.align_initial_ecc()
    win.accept_preview()
    win.current_masks = np.ones(win.current_stack.shape, dtype=bool)
    win.current_masks[:, :3, :] = False  # force the transparent-padding path
    out = tmp_path / "exp" / "ecc.avi"
    out.parent.mkdir()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    win.save_fine_aligned_video()
    pngs = sorted((out.parent / "ecc_with_overlays_alpha_png").glob("*.png"))
    check("drift_alpha_png", {"names": [p.name for p in pngs],
                              "frames": np.asarray([cv2.imread(str(p), cv2.IMREAD_UNCHANGED) for p in pngs])})
    check("drift_ecc_export_overlay_decoded", _decode_avi(out.with_name("ecc_with_overlays.avi")))


def _csv_texts(folder):
    return {p.name: p.read_text() for p in sorted(Path(folder).glob("*.csv"))}


def test_movitrack_exports_files(qapp, tmp_path, monkeypatch):
    """MoviTrack exports: masked video, heatmap/vector CSVs, profiles, MSD, polymer track (step 3.8)."""
    from preparatrium.gui.movitrack.mask_editor import MaskEditorDialog
    from preparatrium.gui.polymers.polymer_tracker_dialog import PolymerTrackerDialog
    from preparatrium.core.polymers.segment_motion import analyze_selected_polymer
    out = tmp_path / "exp"
    out.mkdir()
    saves = iter([])

    def save_name(*a, **k):
        return (str(out / next(saves)), "")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", save_name)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)

    frames, masks = polymer_stack()
    meta = {"x_range_nm": 192.0, "y_range_nm": 192.0, "x_pixels": 96, "y_pixels": 96, "real_fps": 2.0,
            "source_filename": "synthetic.tif"}
    win = make_movitrack(frames, meta)
    win._set_custom_mask(masks)
    saves = iter(["masked.npz"])
    win.save_masked_video()
    with np.load(out / "masked.npz", allow_pickle=False) as d:
        check("mt_export_npz", {"frames": d["frames"], "masks": d["masks"], "meta": str(d["meta"])})
    check("mt_export_preview_avi", _decode_avi(out / "masked_preview.avi"))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(out / "masked.npz"), ""))
    win2 = make_movitrack(np.zeros((2, 8, 8), np.float32), {})
    win2.load_masked_video()
    check("mt_load_masked", {"stack": win2.stack, "raw": win2.raw_stack, "meta": win2.meta,
                             "mask": np.asarray(win2.custom_mask), "status": win2.status_label.text()})

    win.compute_heatmap(True)
    saves = iter(["heat"])
    win.export_heatmap_combined()
    win.compute_vectors(False)
    saves = iter(["vec"])
    win.export_vectors_combined()
    saves = iter(["heat_only.csv"])
    win.export_heatmap_csv()

    dlg = MaskEditorDialog(frames, px_x_nm=2.0, px_y_nm=2.0, dt_s=0.5, source_filename="synthetic.tif")
    dlg._segment_all()
    dlg._set_frame(0)
    dlg._detect()
    dlg._save_all_items()
    saves = iter(["profiles.csv"])
    dlg._export_csv()
    p = dlg.msd_panel
    p._run_tracking()
    saves = iter(["msd.csv"])
    p._export()

    tr = PolymerTrackerDialog(win.stack, win.raw_stack, masks, meta=meta)
    tr.result = analyze_selected_polymer(win.raw_stack, masks, masks[0], seed_frame=0, n_segments=4,
                                         px_x=2.0, px_y=2.0, dt=0.5)
    saves = iter(["track.csv"])
    tr.export_csvs()
    check("mt_export_csvs", _csv_texts(out))
    check("mt_export_status", {"win": win.status_label.text(), "editor": dlg.status_label.text(),
                               "msd": p.summary.text(), "tracker": tr.status.text()})


def test_polymer_tracker_run(qapp):
    """Polymer tracker *Run*: tracking result and the summary in the status line (step 3.9)."""
    from preparatrium.gui.polymers.polymer_tracker_dialog import PolymerTrackerDialog
    frames, masks = polymer_stack()
    meta = {"x_range_nm": 192.0, "y_range_nm": 192.0, "x_pixels": 96, "y_pixels": 96, "real_fps": 2.0}
    u8 = np.clip(frames / max(float(frames.max()), 1e-9) * 255, 0, 255).astype(np.uint8)
    tr = PolymerTrackerDialog(u8, frames, masks, meta=meta)
    tr.seed_mask = masks[0].copy()
    tr.spin_seed_frame.setValue(0)
    tr.run()
    check("polymer_tracker_run", {"status": tr.status.text(), "result": tr.result})
