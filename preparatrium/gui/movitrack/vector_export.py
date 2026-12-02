"""MoviTrack vector exports: CSV, image and combined exports.

Part of MoviTrackWindow: methods split from gui/movitrack_window.py during the reorganization (code unchanged).
"""
import os
from preparatrium.core.session import get_session_name, default_filename
from preparatrium.gui.widgets.file_dialogs import save_dialog
from preparatrium.core.movitrack.export import write_vector_csv
from preparatrium.gui.movitrack.constants import FLOW_FIRST_LAST


class MoviTrackVectorExportMixin:
    """MoviTrack vector exports: CSV, image and combined exports."""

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
            write_vector_csv(path, self.vector_data)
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
            write_vector_csv(csv_path, self.vector_data)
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
            write_vector_csv(csv_path, self.vector_data)
        except OSError as exc:
            self.status_label.setText(f"Could not save particle vectors CSV: {exc}")
            return
        
        self.status_label.setText("Particle vectors exported as PNG and CSV")
