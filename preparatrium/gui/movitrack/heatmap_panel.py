"""MoviTrack residence heatmap: computing, showing and exporting it.

Part of MoviTrackWindow: methods split from gui/movitrack_window.py during the reorganization (code unchanged).
"""
import os
from preparatrium.gui.widgets.file_dialogs import save_dialog
from preparatrium.core.movitrack.heatmap import residence_map, panorama
from preparatrium.core.movitrack.export import write_heatmap_csv
from preparatrium.gui.movitrack.figures import _new_figure


class MoviTrackHeatmapMixin:
    """MoviTrack residence heatmap: computing, showing and exporting it."""

    # ------------------------------------------------------------
    def _panorama(self, masked):
        return panorama(self.stack, self.custom_mask, self._static_mask, masked)

    def _heatmap_figure(self, residence, masked):
        fig, ax = _new_figure(self._panorama(masked), self.check_pano_below.isChecked())
        im = ax.imshow(residence, cmap="inferno", vmin=0, vmax=1)
        ax.set_title("Residence heatmap" + (" (masked)" if masked else ""))
        fig.colorbar(im, ax=ax).set_label("Residence")
        return fig

    def compute_heatmap(self, masked):
        residence = residence_map(self.stack, self.custom_mask, self._static_mask, masked)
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
            write_heatmap_csv(path, self.residence_last)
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
            write_heatmap_csv(csv_path, self.residence_last)
        except OSError as exc:
            self.status_label.setText(f"Could not save heatmap CSV: {exc}")
            return
        
        self.status_label.setText("Heatmap exported as PNG and CSV")
