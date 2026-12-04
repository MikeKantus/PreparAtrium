"""MoviTrack vector field and particle vectors: computing and showing them.

Part of MoviTrackWindow: methods split from gui/movitrack_window.py during the reorganization (code unchanged).
"""
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QLabel, QVBoxLayout, QProgressDialog
from preparatrium.core.movitrack.particle_vectors import particle_vector_map_with_tracks
from preparatrium.core.movitrack.frames import pixel_size_nm
from preparatrium.core.movitrack.vector_field import (
    motion_vector_grid, farneback, mean_step_vectors, vector_table, mask_labels_at,
)
from preparatrium.gui.movitrack.constants import VECTOR_STEP, FLOW_CONSECUTIVE
from preparatrium.gui.movitrack.figures import _new_figure, _particle_skeleton_figure


class MoviTrackVectorsMixin:
    """MoviTrack vector field and particle vectors: computing and showing them."""

    # ------------------------------------------------------------
    @staticmethod
    def _farneback(a, b):
        return farneback(a, b)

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
            vectors = mean_step_vectors(per_step)
            if vectors is None:
                self.status_label.setText("No vectors inside the mask")
                return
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
        self._computed_vector_suffix = (
            f"_VF_{cols * rows}px_{'Consecutive' if consecutive else 'FirstLast'}"
            f"{'_masked' if masked else ''}"
        )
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
        self.track_polymer(particle_mode=True, modal=False)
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
        self._particle_points = n_points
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
        calib = pixel_size_nm(self.meta, self.stack.shape[1:])
        self.vector_data, mag_px, mag_nm, angle = vector_table(ids, xs, ys, dx, dy, calib)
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
        return mask_labels_at(self._mask_for(0), xs, ys)
