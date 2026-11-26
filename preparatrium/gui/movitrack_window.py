# MoviTrack
"""MoviTrack tools (residence heatmap and motion vector field) for PreparAtrium.

Works on an already drift-corrected stack, so no alignment is done here.
"""
import json
import warnings
import os
from dataclasses import asdict

import cv2
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.colors import hsv_to_rgb
from matplotlib.figure import Figure

from PySide6.QtCore import Qt, QTimer, QEvent
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QPushButton,
    QSizePolicy, QSlider, QSpinBox, QSplitter, QVBoxLayout, QWidget, QProgressDialog,
)

from preparatrium.gui.styles.app_theme import section_title
from preparatrium.core.session import get_session_name, default_filename
from preparatrium.gui.widgets.file_dialogs import save_dialog, open_dialog
from preparatrium.core.annotations import COLOR_PALETTES
from preparatrium.core.movitrack.particle_vectors import SkeletonDetectionParams, particle_vector_map_with_tracks

VECTOR_STEP = 20
GRID_PRESETS = {"32 x 32": (32, 32), "64 x 64": (64, 64)}
FLOW_FIRST_LAST = "First → last frame (total displacement)"
FLOW_CONSECUTIVE = "Consecutive frames (mean per frame step)"


ANGLE_PALETTES = ["hsv", "twilight", "twilight_shifted", "turbo", "viridis",
                  "plasma", "jet", "rainbow", "coolwarm", "cividis"]


def _new_figure(pano=None, below=False):
    """Figure with the panoramic image beside (or below) the returned axes (result map)."""
    if below:
        fig = Figure(figsize=(5, 10), dpi=200)
        FigureCanvasAgg(fig)
        ax, ax_pano = fig.subplots(2, 1)
    else:
        fig = Figure(figsize=(10, 5), dpi=200)
        FigureCanvasAgg(fig)
        ax_pano, ax = fig.subplots(1, 2)
    if pano is not None:
        ax_pano.imshow(pano, cmap="gray")
    ax_pano.set_title("Panoramic image")
    return fig, ax


def _to_uint8(stack, lo=None, hi=None):
    arr = np.asarray(stack)
    if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
        if arr.dtype == np.uint8:
            return arr
        lo, hi = np.nanmin(arr), np.nanmax(arr)
    arr = np.nan_to_num(arr.astype(np.float32), nan=lo)
    return (np.clip((arr - lo) / ((hi - lo) or 1.0), 0, 1) * 255.0).astype(np.uint8)


def _meta_z_range(meta):
    """Z display range (nm) chosen in AFM Loader, or (None, None)."""
    try:
        return float(meta.get("z_display_min_nm")), float(meta.get("z_display_max_nm"))
    except (TypeError, ValueError, AttributeError):
        return None, None


def _skeleton_params_from_meta(meta):
    if not isinstance(meta, dict):
        raise ValueError("metadata must be an object")
    value = meta.get("particle_skeleton_params")
    if value is None:
        return SkeletonDetectionParams()
    if not isinstance(value, dict):
        raise ValueError("skeleton parameters must be an object")
    length = value.get("min_length_px")
    width = value.get("min_width_px")
    branching = value.get("allow_branching")
    if (type(length) is not int or not 1 <= length <= 5000 or
            type(width) is not int or not 1 <= width <= 200 or type(branching) is not bool):
        raise ValueError("invalid skeleton detection parameters")
    return SkeletonDetectionParams(length, width, branching)


def _particle_skeleton_figure(tracks, background):
    fig = Figure(figsize=(10, 5))
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    colors = hsv_to_rgb(np.column_stack((
        np.arange(len(tracks)) / len(tracks),
        np.full(len(tracks), 0.85), np.ones(len(tracks)))))
    for ax, title in zip(axes, ("First skeleton per track", "Last skeleton per track")):
        ax.imshow(background, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
    for track, color in zip(tracks, colors):
        for ax, skeleton, points, frame, branches in (
                (axes[0], track.first_skeleton, track.first_points, track.first_frame, track.first_branches),
                (axes[1], track.last_skeleton, track.last_points, track.last_frame, track.last_branches)):
            ax.plot(skeleton[:, 1], skeleton[:, 0], color=color, linewidth=2)
            for branch in branches:
                ax.plot(branch[:, 1], branch[:, 0], color=color, linewidth=1.5, linestyle="--")
            ax.plot(points[:, 1], points[:, 0], "o", color=color, markersize=4)
            ax.annotate(f"{track.particle_id} (frame {frame})",
                        (skeleton[0, 1], skeleton[0, 0]), color=color, fontsize=8,
                        bbox={"facecolor": "black", "alpha": 0.65, "edgecolor": "none", "pad": 1})
    fig.tight_layout()
    return fig


def sample_mask_otsu(frame):
    blur = cv2.GaussianBlur(frame, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask // 255


def clean_mask(mask):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def motion_vector_grid(flow, n_cols, n_rows, roi=None, mask=None, keep_empty=False):
    """Average the flow in an n_cols x n_rows grid over roi=(x0, y0, x1, y1).

    Returns rows of (x, y, dx, dy) in pixels. Cells without valid pixels are skipped, or kept
    at the cell centre with NaN flow when keep_empty is set (fixed layout across calls).
    """
    H, W = flow.shape[:2]
    x0, y0, x1, y1 = roi if roi else (0, 0, W, H)
    x0, x1 = max(0, x0), min(W, x1)
    y0, y1 = max(0, y0), min(H, y1)
    xe = np.round(np.linspace(x0, x1, n_cols + 1)).astype(int)
    ye = np.round(np.linspace(y0, y1, n_rows + 1)).astype(int)
    vectors = []
    for j in range(n_rows):
        for i in range(n_cols):
            ya, yb, xa, xb = ye[j], ye[j + 1], xe[i], xe[i + 1]
            if yb <= ya or xb <= xa:
                continue
            block = flow[ya:yb, xa:xb]
            if mask is None:
                valid = np.ones(block.shape[:2], dtype=bool)
            else:
                valid = mask[ya:yb, xa:xb] > 0
                if not np.any(valid):
                    if keep_empty:
                        vectors.append(((xa + xb) / 2, (ya + yb) / 2, np.nan, np.nan))
                    continue
            dx = block[..., 0][valid].mean()
            dy = block[..., 1][valid].mean()
            if mask is None or keep_empty:
                cx, cy = (xa + xb) / 2, (ya + yb) / 2
            else:
                my, mx = np.nonzero(valid)
                cx, cy = xa + mx.mean() + 0.5, ya + my.mean() + 0.5
            vectors.append((cx, cy, dx, dy))
    return np.asarray(vectors, dtype=np.float32).reshape(-1, 4)


def _pixel_size_nm(meta, shape):
    """Return (px_x_nm, px_y_nm) from metadata, or None if not calibrated."""
    meta = meta or {}
    H, W = shape
    base = meta.get("pixel_size_nm") or meta.get("pixel_size") or meta.get("pixel_size_x")
    px_x = float(base) if base else None
    px_y = float(base) if base else None
    # Scan range / original pixel count; the current stack may have been cropped by drift correction.
    if meta.get("x_range_nm") and meta.get("x_pixels"):
        px_x = float(meta["x_range_nm"]) / float(meta["x_pixels"])
    if meta.get("y_range_nm") and meta.get("y_pixels"):
        px_y = float(meta["y_range_nm"]) / float(meta["y_pixels"])
    if px_x is None and meta.get("x_range_nm"):
        px_x = float(meta["x_range_nm"]) / W
    if px_y is None and meta.get("y_range_nm"):
        px_y = float(meta["y_range_nm"]) / H
    if px_x is None or px_y is None:
        return None
    return px_x, px_y


class MoviTrackWindow(QWidget):
    def __init__(self, stack, meta=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("PreparAtrium – MoviTrack")
        self.resize(1500, 800)

        self.meta = dict(meta) if meta else {}
        self._skeleton_params = _skeleton_params_from_meta(self.meta)
        self.stack = _to_uint8(stack, *_meta_z_range(self.meta))
        self.raw_stack = np.asarray(stack, dtype=np.float32)
        self.custom_mask = None
        self._static_cache = None
        self.roi = None
        self.residence_last = None
        self.residence_masked = False
        self.residence_mask = None
        self.vector_data = None
        self.vector_filename = "vector_field.csv"
        self.vector_masked = False
        self._last_fig_pixmap = None
        self._vector_fig_pixmap = None
        self._particle_tracks = []
        self._particle_background = None
        self.current_vector_type = None  # "vectors", "particle_vectors"

        self.btn_heatmap = QPushButton("Heatmap")
        self.btn_heatmap_masked = QPushButton("Heatmap (masked)")
        self.btn_vectors = QPushButton("Vector field")
        self.btn_vectors_masked = QPushButton("Vector field (masked)")
        self.btn_particle_vectors = QPushButton("Particle vector map")
        self.spin_particle_points = QSpinBox()
        self.spin_particle_points.setRange(1, 50)
        self.spin_particle_points.setValue(3)

        self.btn_export_heatmap = QPushButton("Export heatmap")
        self.btn_export_vectors = QPushButton("Export vector field")
        self.btn_export_particle_vectors = QPushButton("Export particle vectors")
        
        # Keep separate button references for backward compatibility in methods
        self.btn_export_heatmap_csv = self.btn_export_heatmap
        self.btn_export_vector_image = self.btn_export_vectors
        self.btn_track_polymer = QPushButton("Track selected polymer...")

        self.btn_export_heatmap.setEnabled(False)
        self.btn_export_vectors.setEnabled(False)
        self.btn_export_particle_vectors.setEnabled(False)

        self.display = QLabel("No result yet")
        self.display.setAlignment(Qt.AlignCenter)
        self.display.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.display.setMinimumSize(120, 120)
        self.status_label = QLabel()

        controls = QGridLayout()
        
        # Tools overlay: Computation buttons in one row
        self.check_pano_below = QCheckBox("Panoramic image below")
        tools_row = QHBoxLayout()
        tools_row.addWidget(self.btn_heatmap)
        tools_row.addWidget(self.btn_heatmap_masked)
        tools_row.addWidget(self.btn_vectors)
        tools_row.addWidget(self.btn_vectors_masked)
        tools_row.addWidget(self.btn_particle_vectors, 1)
        tools_row.addWidget(QLabel("Points per particle:"))
        tools_row.addWidget(self.spin_particle_points)
        tools_row.addWidget(self.check_pano_below)
        tools_row.addWidget(self.btn_track_polymer)
        controls.addLayout(tools_row, 0, 0, 1, 2)
        
        # Export overlay: Export buttons in one row
        export_row = QHBoxLayout()
        export_row.addWidget(self.btn_export_heatmap)
        export_row.addWidget(self.btn_export_vectors)
        export_row.addWidget(self.btn_export_particle_vectors)
        export_row.addStretch()
        controls.addLayout(export_row, 1, 0, 1, 2)
        self.btn_edit_mask = QPushButton("Edit mask / profiles...")
        self.btn_clear_mask = QPushButton("Clear custom mask")
        self.btn_clear_mask.setEnabled(False)
        self.mask_label = QLabel("Mask: automatic (Otsu, first frame)")
        mask_row = QHBoxLayout()
        mask_row.addWidget(self.btn_edit_mask)
        mask_row.addWidget(self.btn_clear_mask)

        self.btn_save_masked = QPushButton("Save masked video...")
        self.btn_load_masked = QPushButton("Load masked video...")
        self.btn_save_masked.setEnabled(False)
        mask_row.addWidget(self.btn_save_masked)
        mask_row.addWidget(self.btn_load_masked)
        video_row = QHBoxLayout()
        video_row.addWidget(self.mask_label, 1)
        self.combo_grid = QComboBox()
        self.combo_grid.addItems(["Auto (20 px blocks)", *GRID_PRESETS, "Custom"])
        self.spin_cols = QSpinBox()
        self.spin_rows = QSpinBox()
        for s in (self.spin_cols, self.spin_rows):
            s.setRange(1, 512)
            s.setValue(16)
            s.setEnabled(False)
        self.check_roi = QCheckBox("Restrict to region")
        self.btn_roi = QPushButton("Select region...")
        self.btn_roi.setEnabled(False)
        self.roi_label = QLabel("Full frame")
        self.btn_show_particle_skeletons = QPushButton("Show particle skeletons...")
        self.btn_show_particle_skeletons.setEnabled(False)
        grid_row = QHBoxLayout()
        grid_row.addWidget(QLabel("Vector grid:"))
        grid_row.addWidget(self.combo_grid)
        grid_row.addWidget(QLabel("cols"))
        grid_row.addWidget(self.spin_cols)
        grid_row.addWidget(QLabel("rows"))
        grid_row.addWidget(self.spin_rows)
        grid_row.addWidget(self.check_roi)
        grid_row.addWidget(self.btn_roi)
        grid_row.addWidget(self.roi_label, 1)
        grid_row.addWidget(self.btn_show_particle_skeletons)

        self.combo_flow = QComboBox()
        self.combo_flow.addItems([FLOW_FIRST_LAST, FLOW_CONSECUTIVE])
        flow_row = QHBoxLayout()
        flow_row.addWidget(QLabel("Vector flow:"))
        flow_row.addWidget(self.combo_flow, 1)
        self.combo_angle_palette = QComboBox()
        self.combo_angle_palette.addItems(ANGLE_PALETTES)
        flow_row.addWidget(QLabel("Arrow colors (angle):"))
        flow_row.addWidget(self.combo_angle_palette)

        layout = QVBoxLayout(self)
        layout.addLayout(mask_row)
        layout.addLayout(video_row)
        layout.addLayout(grid_row)
        layout.addLayout(flow_row)
        layout.addLayout(controls)
        layout.addWidget(self._build_video_area(), 1)
        row = QHBoxLayout()
        row.addWidget(self.status_label, 1)
        layout.addLayout(row)

        self.btn_heatmap.clicked.connect(lambda: self.compute_heatmap(False))
        self.btn_heatmap_masked.clicked.connect(lambda: self.compute_heatmap(True))
        self.btn_vectors.clicked.connect(lambda: self.compute_vectors(False))
        self.btn_vectors_masked.clicked.connect(lambda: self.compute_vectors(True))
        self.btn_particle_vectors.clicked.connect(self.compute_particle_vectors)
        self.btn_show_particle_skeletons.clicked.connect(self.show_particle_skeletons)
        self.btn_export_heatmap.clicked.connect(self.export_heatmap_combined)
        self.btn_export_vectors.clicked.connect(self.export_vectors_combined)
        self.btn_export_particle_vectors.clicked.connect(self.export_particle_vectors_combined)
        self.btn_edit_mask.clicked.connect(self.edit_mask)
        self.btn_clear_mask.clicked.connect(self.clear_custom_mask)
        self.btn_save_masked.clicked.connect(self.save_masked_video)
        self.btn_load_masked.clicked.connect(self.load_masked_video)
        self.combo_grid.currentTextChanged.connect(
            lambda t: [s.setEnabled(t == "Custom") for s in (self.spin_cols, self.spin_rows)])
        self.check_roi.toggled.connect(self.btn_roi.setEnabled)
        self.check_roi.toggled.connect(self._update_roi_label)
        self.btn_roi.clicked.connect(self.select_roi)
        self.btn_track_polymer.clicked.connect(self.track_polymer)

        calib = _pixel_size_nm(self.meta, self.stack.shape[1:])
        if calib:
            self.status_label.setText(f"Calibration: {calib[0]:.3f} x {calib[1]:.3f} nm/px")
        else:
            self.status_label.setText("No XY calibration in metadata: magnitude_nm will be empty")

    # ------------------------------------------------------------
    def _static_mask(self):
        """Otsu mask of the first frame, used when no per-frame masks were made."""
        if self._static_cache is None:
            self._static_cache = clean_mask(sample_mask_otsu(self.stack[0]))
        return self._static_cache

    def _mask_for(self, f):
        if self.custom_mask is not None:
            return self.custom_mask[f].astype(np.uint8)
        return self._static_mask()

    def save_masked_video(self):
        """Save the stack with the background removed, plus its masks and calibration (.npz)."""
        if self.custom_mask is None:
            self.status_label.setText("Create the per-frame masks first (Edit mask / profiles)")
            return
        path = save_dialog(
            self, "movitrack_masked_video", "Save masked video", default_filename("masked_video.npz", "_masked_video.npz"), "Masked video (*.npz)")[0]
        if not path:
            return
        if not path.lower().endswith(".npz"):
            path += ".npz"
        masked = np.where(self.custom_mask, self.raw_stack, self.raw_stack.min()).astype(np.float32)
        try:
            np.savez_compressed(path, frames=masked, masks=self.custom_mask,
                                meta=json.dumps(self.meta, default=str))
            # Lossy AVI preview only; analysis must use the .npz.
            fps = float(self.meta.get("real_fps") or self.meta.get("fps") or 20.0)
            h, w = self.stack.shape[1:]
            out = cv2.VideoWriter(path[:-4] + "_preview.avi", cv2.VideoWriter_fourcc(*"XVID"),
                                  fps, (w, h), False)
            for f, m in zip(self.stack, self.custom_mask):
                out.write(np.where(m, f, 0).astype(np.uint8))
            out.release()
        except OSError as exc:
            self.status_label.setText(f"Could not save masked video: {exc}")
            return
        self.status_label.setText("Masked video saved (.npz for analysis, _preview.avi for viewing)")

    def load_masked_video(self):
        path = open_dialog(
            self, "movitrack_load_masked", "Load masked video", "", "Masked video (*.npz)")[0]
        if not path:
            return
        try:
            with np.load(path, allow_pickle=False) as data:
                frames, masks = data["frames"], data["masks"]
                meta = json.loads(str(data["meta"]))
            params = _skeleton_params_from_meta(meta)
        except (OSError, KeyError, ValueError) as exc:
            self.status_label.setText(f"Not a valid masked video: {exc}")
            return
        self.raw_stack = np.asarray(frames, dtype=np.float32)
        self.meta = meta
        self._skeleton_params = params
        self.stack = _to_uint8(self.raw_stack, *_meta_z_range(meta))
        self._static_cache = None
        self.roi = None
        self.residence_last = None
        self.vector_data = None
        self._vector_fig_pixmap = None
        self.btn_export_vectors.setEnabled(False)
        self.btn_export_particle_vectors.setEnabled(False)
        self._set_custom_mask(masks)
        self._update_roi_label()
        note = (" Skeleton detection uses default settings; adjust them in Edit mask / profiles."
                if "particle_skeleton_params" not in meta else "")
        self.status_label.setText(f"Loaded masked video: {len(frames)} frames. " + self._calibration_text() + note)

    def _calibration_text(self):
        calib = _pixel_size_nm(self.meta, self.stack.shape[1:])
        if calib:
            return f"Calibration: {calib[0]:.3f} x {calib[1]:.3f} nm/px"
        return "No XY calibration in metadata: magnitude_nm will be empty"

    def _analysis_frame(self, f, masked):
        """Frame with the background zeroed when masked analysis is requested."""
        if masked and self.custom_mask is not None:
            return np.where(self.custom_mask[f], self.stack[f], 0).astype(np.uint8)
        return self.stack[f]

    def _build_video_area(self):
        """Result image on the left; original and masked video (synchronized) on the right."""
        def video_label():
            lab = QLabel()
            lab.setAlignment(Qt.AlignCenter)
            lab.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
            lab.setMinimumSize(80, 60)
            return lab

        self.video_label = video_label()
        self.masked_label = video_label()
        self.video_slider = QSlider(Qt.Horizontal)
        self.btn_play = QPushButton("Play")
        self.btn_play.setCheckable(True)
        self.video_frame_label = QLabel("Frame 0")
        self.combo_palette = QComboBox()
        self.combo_palette.addItems(list(COLOR_PALETTES))
        self.combo_palette.currentTextChanged.connect(lambda _t: self._show_video_frame(self.video_slider.value()))
        self._video_timer = QTimer(self)
        self.video_slider.valueChanged.connect(self._show_video_frame)
        self.btn_play.toggled.connect(self._toggle_video)
        self._video_timer.timeout.connect(self._next_video_frame)

        controls = QHBoxLayout()
        controls.addWidget(self.btn_play)
        controls.addWidget(self.video_slider, 1)
        controls.addWidget(self.video_frame_label)
        controls.addWidget(QLabel("Palette"))
        controls.addWidget(self.combo_palette)
        video_col = QVBoxLayout()
        video_col.addWidget(section_title("Video"))
        video_col.addWidget(self.video_label, 1)
        video_col.addWidget(section_title("Masked video"))
        video_col.addWidget(self.masked_label, 1)
        video_col.addLayout(controls)
        video_w = QWidget()
        video_w.setLayout(video_col)

        result_col = QVBoxLayout()
        result_col.addWidget(section_title("Heatmap / vector field"))
        result_col.addWidget(self.display, 1)
        result_w = QWidget()
        result_w.setLayout(result_col)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(result_w)
        splitter.addWidget(video_w)
        splitter.setSizes([800, 500])
        self._refresh_video()
        for w in (self.display, self.video_label, self.masked_label):
            w.installEventFilter(self)
        return splitter

    def _video_interval_ms(self):
        fps = self.meta.get("real_fps") or self.meta.get("fps") or self.meta.get("frame_rate_fps") or 10
        try:
            return max(20, int(round(1000.0 / float(fps))))
        except (TypeError, ValueError, ZeroDivisionError):
            return 100

    def _toggle_video(self, on):
        self.btn_play.setText("Pause" if on else "Play")
        if on:
            self._video_timer.start(self._video_interval_ms())
        else:
            self._video_timer.stop()

    def _next_video_frame(self):
        self.video_slider.setValue((self.video_slider.value() + 1) % len(self.stack))

    def _refresh_video(self):
        """Re-sync the player after the stack or the masks changed."""
        self.video_slider.setRange(0, len(self.stack) - 1)
        self._show_video_frame(self.video_slider.value())

    def _show_video_frame(self, f):
        f = max(0, min(int(f), len(self.stack) - 1))
        original = self.stack[f]
        keep = self._mask_for(f) > 0
        masked = np.where(keep, original, 0).astype(np.uint8)
        cv_palette = COLOR_PALETTES.get(self.combo_palette.currentText())
        for label, gray in ((self.video_label, original), (self.masked_label, masked)):
            g = np.ascontiguousarray(gray)
            h, w = g.shape
            if cv_palette is None:
                qimg = QImage(g.data, w, h, w, QImage.Format_Grayscale8).copy()
            else:
                rgb = cv2.cvtColor(cv2.applyColorMap(g, cv_palette), cv2.COLOR_BGR2RGB)
                if label is self.masked_label:
                    rgb[~keep] = 0
                rgb = np.ascontiguousarray(rgb)
                qimg = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy()
            label.setPixmap(QPixmap.fromImage(qimg).scaled(
                label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.video_frame_label.setText(f"Frame {f} / {len(self.stack) - 1}")

    def edit_mask(self):
        from preparatrium.gui.movitrack_mask_editor import MaskEditorDialog
        calib = _pixel_size_nm(self.meta, self.stack.shape[1:])
        z_amp = None if self.meta.get("video_intensity_only") else (
            self.meta.get("z_display_max_nm") or self.meta.get("z_scale_max_nm"))
        fps = self.meta.get("real_fps") or self.meta.get("fps") or self.meta.get("frame_rate_fps")
        source_files = self.meta.get("source_files") or []
        dlg = MaskEditorDialog(
            self.raw_stack,
            px_x_nm=calib[0] if calib else None, px_y_nm=calib[1] if calib else None,
            z_amp_nm=z_amp, mask=self.custom_mask, dt_s=1.0 / float(fps) if fps else None,
            parent=self, source_filename=self.meta.get("source_filename") or (
                source_files[0] if source_files else None))
        dlg.combo_color_palette.setCurrentText(self.combo_palette.currentText())
        dlg.combo_color_palette.currentTextChanged.connect(self.combo_palette.setCurrentText)
        dlg.set_skeleton_detection_params(self._skeleton_params)

        def apply_mask(masks):
            self._skeleton_params = dlg.skeleton_detection_params()
            self.meta["particle_skeleton_params"] = asdict(self._skeleton_params)
            self._set_custom_mask(masks)

        dlg.mask_applied.connect(apply_mask)
        dlg.exec()

    def _set_custom_mask(self, masks):
        self._clear_particle_skeletons()
        self.custom_mask = np.asarray(masks, dtype=bool)
        self.btn_clear_mask.setEnabled(True)
        self.btn_save_masked.setEnabled(True)
        area = self.custom_mask.reshape(len(self.custom_mask), -1).sum(axis=1)
        self.mask_label.setText(
            f"Mask: custom per frame (mean {area.mean():.0f} px, {area.min()}-{area.max()})")
        self.combo_flow.setCurrentText(FLOW_CONSECUTIVE)
        self._refresh_video()

    def clear_custom_mask(self):
        self._clear_particle_skeletons()
        self.custom_mask = None
        self.btn_clear_mask.setEnabled(False)
        self.mask_label.setText("Mask: automatic (Otsu, first frame)")
        self._refresh_video()

    def select_roi(self):
        from preparatrium.gui.movitrack_mask_editor import RoiPickerDialog
        dlg = RoiPickerDialog(self.raw_stack.mean(axis=0), parent=self)
        if dlg.exec() and dlg.roi:
            self.roi = dlg.roi
        self._update_roi_label()

    def _analysis_masks(self):
        """Per-frame bool masks: the edited custom masks if present, else per-frame Otsu."""
        if self.custom_mask is not None:
            return np.asarray(self.custom_mask, dtype=bool)
        return np.stack([clean_mask(sample_mask_otsu(f)) > 0 for f in self.stack])

    def track_polymer(self):
        """Open the selected-polymer tracker: click a polymer, split it into segments,
        follow each segment and decompose the motion (see core/polymer_track.py)."""
        from preparatrium.gui.polymer_tracker_dialog import PolymerTrackerDialog
        dlg = PolymerTrackerDialog(self.stack, self.raw_stack, self._analysis_masks(),
                                   meta=self.meta, parent=self)
        dlg.exec()

    def _update_roi_label(self, *_):
        if self.check_roi.isChecked() and self.roi:
            x0, y0, x1, y1 = self.roi
            self.roi_label.setText(f"x {x0}-{x1}, y {y0}-{y1}")
        else:
            self.roi_label.setText("Full frame")

    def _grid_shape(self):
        H, W = self.stack.shape[1:]
        roi = self.roi if self.check_roi.isChecked() else None
        x0, y0, x1, y1 = roi if roi else (0, 0, W, H)
        choice = self.combo_grid.currentText()
        if choice in GRID_PRESETS:
            cols, rows = GRID_PRESETS[choice]
        elif choice == "Custom":
            cols, rows = self.spin_cols.value(), self.spin_rows.value()
        else:
            cols = int(np.ceil((x1 - x0) / VECTOR_STEP))
            rows = int(np.ceil((y1 - y0) / VECTOR_STEP))
        return max(1, min(cols, x1 - x0)), max(1, min(rows, y1 - y0)), roi

    def _show_figure(self, fig):
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        img = np.asarray(fig.canvas.buffer_rgba()).reshape(h, w, 4)[:, :, :3].copy()
        qimg = QImage(img.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self._last_fig_pixmap = QPixmap.fromImage(qimg)
        self._refresh_display()

    def _refresh_display(self):
        if self._last_fig_pixmap is not None:
            self.display.setPixmap(self._last_fig_pixmap.scaled(
                self.display.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Resize and obj in (
                getattr(self, "display", None), getattr(self, "video_label", None),
                getattr(self, "masked_label", None)):
            QTimer.singleShot(0, self._rescale_images)
        return super().eventFilter(obj, event)

    def _rescale_images(self):
        self._refresh_display()
        self._show_video_frame(self.video_slider.value())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh_display()
        self._show_video_frame(self.video_slider.value())

    # ------------------------------------------------------------
    def _panorama(self, masked):
        pano = np.mean(self.stack, axis=0).astype(np.uint8)
        if masked:
            region = (self.custom_mask.any(axis=0) if self.custom_mask is not None
                      else self._static_mask() > 0)
            pano = np.where(region, pano, 0)
        return pano

    def _heatmap_figure(self, residence, masked):
        fig, ax = _new_figure(self._panorama(masked), self.check_pano_below.isChecked())
        im = ax.imshow(residence, cmap="inferno", vmin=0, vmax=1)
        ax.set_title("Residence heatmap" + (" (masked)" if masked else ""))
        fig.colorbar(im, ax=ax).set_label("Residence")
        return fig

    def compute_heatmap(self, masked):
        if masked and self.custom_mask is not None:
            # The per-frame masks are the segmentation: residence = fraction of frames covered.
            residence = self.custom_mask.mean(axis=0).astype(np.float32)
        else:
            mask = self._static_mask() if masked else None
            segs = []
            for f in self.stack:
                src = f * mask if masked else f
                seg = (sample_mask_otsu(src) > 0).astype(np.float32)
                if masked:
                    seg[mask == 0] = 0
                segs.append(seg)
            residence = np.mean(segs, axis=0)
        self.residence_last = residence
        self.residence_masked = masked
        self._show_figure(self._heatmap_figure(residence, masked))
        self.btn_export_heatmap.setEnabled(True)
        self.status_label.setText("Masked heatmap computed" if masked else "Heatmap computed")

    def export_heatmap_csv(self):
        if self.residence_last is None:
            return
        suffix = "_heatmap_masked.csv" if self.residence_masked else "_heatmap.csv"
        path = save_dialog(
            self,
            "movitrack_heatmap_csv",
            "Save heatmap matrix",
            self._default_name_from_source(suffix),
            "CSV Files (*.csv)"
        )[0]
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        try:
            np.savetxt(path, self.residence_last, delimiter=",", fmt="%.6f")
        except OSError as exc:
            self.status_label.setText(f"Could not save heatmap matrix: {exc}")
            return
        self.status_label.setText("Heatmap matrix saved as CSV")

    def export_heatmap(self):
        if self.residence_last is None:
            return
        suffix = "_heatmap_masked.png" if self.residence_masked else "_heatmap.png"
        path = save_dialog(
                self,
                "movitrack_heatmap",
                "Save heatmap",
                self._default_name_from_source(suffix),
                "PNG Files (*.png)"
            )[0]

        if not path:
            return
        fig = self._heatmap_figure(self.residence_last, self.residence_masked)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        self.status_label.setText("Heatmap exported (panoramic image + heatmap)")

    def export_heatmap_combined(self):
        """Export heatmap as both PNG and CSV."""
        if self.residence_last is None:
            return
        
        # Get base path for saving
        suffix = "_heatmap_masked" if self.residence_masked else "_heatmap"
        default_base = self._default_name_from_source(suffix)
        base_path = save_dialog(
            self,
            "movitrack_heatmap_combined",
            "Save heatmap (PNG + CSV)",
            default_base,
            "All Files (*.*)"
        )[0]
        
        if not base_path:
            return
        
        # Remove any extension from base_path
        base_path = os.path.splitext(base_path)[0]
        
        # Export PNG
        png_path = base_path + ".png"
        try:
            fig = self._heatmap_figure(self.residence_last, self.residence_masked)
            fig.savefig(png_path, dpi=300, bbox_inches="tight")
        except OSError as exc:
            self.status_label.setText(f"Could not save heatmap PNG: {exc}")
            return
        
        # Export CSV
        csv_path = base_path + ".csv"
        try:
            np.savetxt(csv_path, self.residence_last, delimiter=",", fmt="%.6f")
        except OSError as exc:
            self.status_label.setText(f"Could not save heatmap CSV: {exc}")
            return
        
        self.status_label.setText("Heatmap exported as PNG and CSV")

    # ------------------------------------------------------------
    @staticmethod
    def _farneback(a, b):
        return cv2.calcOpticalFlowFarneback(
            np.ascontiguousarray(a), np.ascontiguousarray(b), None, pyr_scale=0.5, levels=3,
            winsize=21, iterations=5, poly_n=7, poly_sigma=1.5, flags=0)

    def compute_vectors(self, masked):
        if len(self.stack) < 2:
            self.status_label.setText("At least two frames are required")
            return
        n = len(self.stack)
        cols, rows, roi = self._grid_shape()
        consecutive = self.combo_flow.currentText() == FLOW_CONSECUTIVE
        if consecutive:
            per_step = []
            for f in range(n - 1):
                flow = self._farneback(self._analysis_frame(f, masked), self._analysis_frame(f + 1, masked))
                per_step.append(motion_vector_grid(
                    flow, cols, rows, roi, self._mask_for(f) if masked else None, keep_empty=True))
            stacked = np.stack(per_step)
            if not np.isfinite(stacked[..., 2:]).any():
                self.status_label.setText("No vectors inside the mask")
                return
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                with np.errstate(all="ignore"):
                    vectors = np.nanmean(stacked, axis=0)
            vectors[:, :2] = stacked[0, :, :2]
            vectors = vectors[np.isfinite(vectors[:, 2])]
        else:
            mask = self._mask_for(0) if masked else None
            vectors = motion_vector_grid(
                self._farneback(self._analysis_frame(0, masked), self._analysis_frame(n - 1, masked)),
                cols, rows, roi, mask)
        if len(vectors) == 0:
            self.status_label.setText("No vectors inside the mask")
            return
        title = ("Masked vector field" if masked else "Vector field") + (
            " (per frame step)" if consecutive else "")
        self.current_vector_type = "vectors"
        self._present_vectors(vectors, masked, title,
                              "masked_vector_field.csv" if masked else "vector_field.csv")

    def compute_particle_vectors(self):
        if self.custom_mask is None:
            self.status_label.setText(
                "Create a mask first (Edit mask / profiles): detect the skeletons and apply them as mask")
            return
        if len(self.custom_mask) < 2:
            self.status_label.setText("At least two frames are required")
            return
        n_points = self.spin_particle_points.value()
        dlg = QProgressDialog("Tracking particles...", None, 0, len(self.custom_mask), self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(300)
        try:
            vectors, tracks = particle_vector_map_with_tracks(
                self.custom_mask, n_points, progress=dlg.setValue, params=self._skeleton_params)
        finally:
            dlg.close()
        if len(vectors) == 0:
            self._clear_particle_skeletons()
            self.status_label.setText("No particles could be tracked across frames")
            return
        self._particle_tracks = tracks
        self._particle_background = self._panorama(False)
        self.btn_show_particle_skeletons.setEnabled(True)
        self.current_vector_type = "particle_vectors"
        self._present_vectors(vectors[:, 1:], True,
                              f"Particle vector map ({n_points} pts/particle, summed)",
                              "particle_vector_map.csv", ids=vectors[:, 0])

    def _clear_particle_skeletons(self):
        self._particle_tracks = []
        self._particle_background = None
        self.btn_show_particle_skeletons.setEnabled(False)
        if self.current_vector_type == "particle_vectors":
            self.vector_data = None
            self._vector_fig_pixmap = None
            self.current_vector_type = None
            self.btn_export_particle_vectors.setEnabled(False)

    def show_particle_skeletons(self):
        if not self._particle_tracks or self._particle_background is None:
            self.status_label.setText("Compute the particle vector map first")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Particle skeletons")
        dialog.resize(1100, 650)
        layout = QVBoxLayout(dialog)
        fig = _particle_skeleton_figure(self._particle_tracks, self._particle_background)
        canvas = FigureCanvasQTAgg(fig)
        layout.addWidget(NavigationToolbar2QT(canvas, dialog))
        layout.addWidget(canvas)
        layout.addWidget(QLabel(
            "Colors identify tracks; labels show particle ID and frame. Dots are sampled on the main path; "
            "dashed lines are detected branches."))
        dialog.exec()

    def _present_vectors(self, vectors, masked, title, filename, ids=None):
        xs, ys, dx, dy = vectors.T
        if ids is None:
            ids = self._mask_labels_at(xs, ys) if masked else np.zeros(len(xs))
        mag_px = np.hypot(dx, dy)
        angle = np.degrees(np.arctan2(dy, dx)) % 360.0
        calib = _pixel_size_nm(self.meta, self.stack.shape[1:])
        if calib:
            mag_nm = np.hypot(dx * calib[0], dy * calib[1])
        else:
            mag_nm = np.full_like(mag_px, np.nan)
        self.vector_data = np.column_stack((ids, xs, ys, dx, dy, mag_px, mag_nm, angle))
        self.vector_filename = filename
        
        # Store vector type metadata for export suffix
        self.vector_masked = masked
        
        # Enable/disable buttons based on current vector type
        if self.current_vector_type == "particle_vectors":
            self.btn_export_particle_vectors.setEnabled(True)
            self.btn_export_vectors.setEnabled(False)
        else:
            self.btn_export_vectors.setEnabled(True)
            self.btn_export_particle_vectors.setEnabled(False)
        pano = self._panorama(masked)
        fig, ax = _new_figure(pano, self.check_pano_below.isChecked())
        ax.imshow(pano, cmap="gray")
        ax.set_title(title)
        if mag_px.max() > 1e-6:
            from matplotlib.colors import Normalize
            q = ax.quiver(xs, ys, dx, dy, angle, cmap=self.combo_angle_palette.currentText(),
                          norm=Normalize(0, 360), angles="xy", scale_units="xy",
                          scale=mag_px.max() / (VECTOR_STEP * 0.7))
            cbar = fig.colorbar(q, ax=ax, ticks=list(range(0, 361, 45)), fraction=0.046, pad=0.03)
            cbar.set_label("Angle (°, clockwise from right)")
        self._show_figure(fig)
        self._vector_fig_pixmap = self._last_fig_pixmap

        unit = f"max |v| = {np.nanmax(mag_nm):.2f} nm" if calib else f"max |v| = {mag_px.max():.2f} px"
        self.status_label.setText(f"Vector field computed ({unit})")

    def _mask_labels_at(self, xs, ys):
        """Connected-component label (first frame mask) under each vector origin; 0 = none."""
        mask = self._mask_for(0)
        _, labels = cv2.connectedComponents((np.asarray(mask) > 0).astype(np.uint8))
        xi = np.clip(np.rint(xs).astype(int), 0, labels.shape[1] - 1)
        yi = np.clip(np.rint(ys).astype(int), 0, labels.shape[0] - 1)
        return labels[yi, xi].astype(np.float32)

    def _default_name_from_source(self, suffix):
        """Generate default filename based on the original source filename."""
        name = get_session_name()
        if name:
            return default_filename("", suffix)
        name = self.meta.get("source_filename")
        if name:
            base = os.path.splitext(name)[0]
            return f"{base}{suffix}"
        return f"output{suffix}"

    def export_vectors(self):
        if self.vector_data is None:
            return
        
        # Build suffix: vector_map + _masked + _Xpx + _FirstLast or _consecutive + .csv
        suffix_parts = ["vector_map"]
        if self.vector_masked:
            suffix_parts.append("masked")
        
        cols, rows, _ = self._grid_shape()
        grid_px = cols * rows
        suffix_parts.append(f"{grid_px}px")
        
        if self.combo_flow.currentText() == FLOW_FIRST_LAST:
            suffix_parts.append("FirstLast")
        else:
            suffix_parts.append("consecutive")
        
        suffix = "_" + "_".join(suffix_parts) + ".csv"
        
        path = save_dialog(
            self,
            "movitrack_vector_csv",
            "Save vector field",
            self._default_name_from_source(suffix),
            "CSV Files (*.csv)"
        )[0]

        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        try:
            np.savetxt(
                path, self.vector_data, delimiter=",", comments="", fmt=["%d"] + ["%.6f"] * 7,
                header="particle_id,x_px,y_px,dx_px,dy_px,magnitude_px,magnitude_nm,angle_deg_clockwise_from_right")
        except OSError as exc:
            self.status_label.setText(f"Could not save vector output: {exc}")
            return
        self.status_label.setText("Vector field saved as CSV")
    
    def export_vector_image(self):
        if self._last_fig_pixmap is None:
            self.status_label.setText("No vector field image to export")
            return

        # Build suffix: vector_map + _masked + _Xpx + _FirstLast or _consecutive
        suffix_parts = ["vector_map"]
        if self.vector_masked:
            suffix_parts.append("masked")
        
        cols, rows, _ = self._grid_shape()
        grid_px = cols * rows
        suffix_parts.append(f"{grid_px}px")
        
        if self.combo_flow.currentText() == FLOW_FIRST_LAST:
            suffix_parts.append("FirstLast")
        else:
            suffix_parts.append("consecutive")
        
        suffix = "_" + "_".join(suffix_parts) + ".png"
        
        path = save_dialog(
            self,
            "movitrack_vector_image",
            "Save vector field image",
            self._default_name_from_source(suffix),
            "PNG Files (*.png)"
        )[0]

        if not path:
            return

        if not path.lower().endswith(".png"):
            path += ".png"

        try:
            self._last_fig_pixmap.save(path, "PNG")
            self.status_label.setText("Vector field image exported")
        except Exception as exc:
            self.status_label.setText(f"Could not save vector field image: {exc}")

    def export_vectors_combined(self):
        """Export vector field as both PNG and CSV."""
        if self.vector_data is None:
            self.status_label.setText("Compute the vector field first")
            return
        
        # Build suffix: vector_map + _masked + _Xpx + _FirstLast or _consecutive
        suffix_parts = ["vector_map"]
        if self.vector_masked:
            suffix_parts.append("masked")
        
        # Get grid size in pixels
        cols, rows, _ = self._grid_shape()
        grid_px = cols * rows
        suffix_parts.append(f"{grid_px}px")
        
        # Get flow type
        if self.combo_flow.currentText() == FLOW_FIRST_LAST:
            suffix_parts.append("FirstLast")
        else:
            suffix_parts.append("consecutive")
        
        suffix = "_" + "_".join(suffix_parts)
        
        # Get base path for saving
        default_base = self._default_name_from_source(suffix)
        base_path = save_dialog(
            self,
            "movitrack_vector_combined",
            "Save vector field (PNG + CSV)",
            default_base,
            "All Files (*.*)"
        )[0]
        
        if not base_path:
            return
        
        # Remove any extension from base_path
        base_path = os.path.splitext(base_path)[0]
        
        # Export PNG: use the pixmap captured when the vector field was computed
        # (_vector_fig_pixmap); _last_fig_pixmap may hold a later heatmap.
        png_path = base_path + ".png"
        pix = self._vector_fig_pixmap if self._vector_fig_pixmap is not None else self._last_fig_pixmap
        if pix is None:
            self.status_label.setText("No vector field image to export")
            return
        try:
            if not pix.save(png_path, "PNG"):
                self.status_label.setText(f"Could not save vector field PNG: {png_path}")
                return
        except Exception as exc:
            self.status_label.setText(f"Could not save vector field PNG: {exc}")
            return
        
        # Export CSV
        csv_path = base_path + ".csv"
        try:
            np.savetxt(
                csv_path, self.vector_data, delimiter=",", comments="", fmt=["%d"] + ["%.6f"] * 7,
                header="particle_id,x_px,y_px,dx_px,dy_px,magnitude_px,magnitude_nm,angle_deg_clockwise_from_right")
        except OSError as exc:
            self.status_label.setText(f"Could not save vector field CSV: {exc}")
            return
        
        self.status_label.setText("Vector field exported as PNG and CSV")

    def export_particle_vectors_combined(self):
        """Export particle vector map as both PNG and CSV."""
        if self.vector_data is None:
            self.status_label.setText("Compute the particle vector map first")
            return
        
        # Build suffix: particle_vectors + _Npts where N is points per profile
        n_points = self.spin_particle_points.value()
        suffix = f"_particle_vectors_{n_points}pts"
        
        source_files = self.meta.get("source_files") or []
        source = self.meta.get("source_filename") or (source_files[0] if source_files else "")
        source_base = os.path.splitext(source)[0] if source else "output"
        default_base = os.path.join(
            os.path.dirname(source_base),
            default_filename(os.path.basename(source_base) + suffix, suffix),
        )
        base_path = save_dialog(
            self,
            "movitrack_particle_combined",
            "Save particle vectors (PNG + CSV)",
            default_base,
            "All Files (*.*)"
        )[0]
        
        if not base_path:
            return
        
        if os.path.splitext(base_path)[1].lower() in (".png", ".csv"):
            base_path = os.path.splitext(base_path)[0]
        
        # Export PNG
        png_path = base_path + ".png"
        if self._vector_fig_pixmap is None:
            self.status_label.setText("No particle vector image to export")
            return
        if not self._vector_fig_pixmap.save(png_path, "PNG"):
            self.status_label.setText(f"Could not save particle vectors PNG: {png_path}")
            return
        
        # Export CSV
        csv_path = base_path + ".csv"
        try:
            np.savetxt(
                csv_path, self.vector_data, delimiter=",", comments="", fmt=["%d"] + ["%.6f"] * 7,
                header="particle_id,x_px,y_px,dx_px,dy_px,magnitude_px,magnitude_nm,angle_deg_clockwise_from_right")
        except OSError as exc:
            self.status_label.setText(f"Could not save particle vectors CSV: {exc}")
            return
        
        self.status_label.setText("Particle vectors exported as PNG and CSV")
