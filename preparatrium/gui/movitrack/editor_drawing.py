"""Mask editor drawing: mouse painting and paths, overlays, palettes, redrawing the viewer.

Part of MaskEditorDialog: methods split from gui/movitrack_mask_editor.py during the reorganization (code unchanged).
"""
import cv2
import numpy as np
from scipy.optimize import curve_fit
from matplotlib.colors import ListedColormap
from skimage.draw import disk as draw_disk
from preparatrium.core.annotations import COLOR_PALETTES
from preparatrium.gui.movitrack.editor_constants import COLORS


class EditorDrawingMixin:
    """Mask editor drawing: mouse painting and paths, overlays, palettes, redrawing the viewer."""

    # ------------------------------------------------------------
    #                     Mouse interaction
    # ------------------------------------------------------------
    def _on_press(self, ev):
        if ev.inaxes is not self.ax or ev.xdata is None or self.toolbar.mode:
            return
        y, x = float(ev.ydata), float(ev.xdata)
        if self.mode in ("paint", "erase"):
            self._push_undo()
            self._painting = True
            self._paint(y, x)
        elif self.mode == "path":
            if ev.button == 3 or ev.dblclick:
                self._finish_path()
                return
            self._pending.append((y, x))
            self._redraw()
        elif self.mode == "section":
            self._pending.append((y, x))
            if len(self._pending) == 2:
                self.items.append(self._new_item("section", p0=self._pending[0], p1=self._pending[1]))
                self._pending = []
                self._refresh_table()
            self._redraw()

    def _on_motion(self, ev):
        if self._painting and ev.inaxes is self.ax and ev.xdata is not None:
            self._paint(float(ev.ydata), float(ev.xdata))

    def _on_release(self, _ev):
        if self._painting:
            self._painting = False
            self._redraw()

    def _paint(self, y, x):
        rr, cc = draw_disk((y, x), self.sp_brush.value() + 0.5, shape=self.shape)
        sl = self._scope()
        self.masks[sl][:, rr, cc] = self.mode == "paint"
        self._counts[sl] = -1
        self._overlay.set_data(self._overlay_rgba())
        self._masked_im.set_data(self._masked_frame())
        self.canvas.draw_idle()

    def _finish_path(self):
        if len(self._pending) >= 2:
            self.items.append(self._new_polymer(self._pending, "manual"))
            self._refresh_table()
        self._pending = []
        self._redraw()

        def exp_decay(x, Lp):
            return np.exp(-x / Lp)

        try:
            popt, _ = curve_fit(exp_decay, s, C, p0=[50])
            return float(popt[0])
        except Exception:
            return np.nan

    # ------------------------------------------------------------
    #                          Drawing
    # ------------------------------------------------------------
    def _overlay_rgba(self):
        rgba = np.zeros(self.shape + (4,), dtype=float)
        rgba[self.mask] = (1.0, 0.0, 0.0, 0.35)
        return rgba

    def _masked_frame(self):
        return np.ma.array(self._display_img(), mask=~self.mask)

    def _palette(self):
        palette = COLOR_PALETTES[self.combo_color_palette.currentText()]
        ramp = np.arange(256, dtype=np.uint8).reshape(-1, 1)
        bgr = cv2.cvtColor(ramp, cv2.COLOR_GRAY2BGR) if palette is None else cv2.applyColorMap(ramp, palette)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).reshape(256, 3)
        cmap = ListedColormap(rgb / 255.0)
        cmap.set_bad("black")
        return cmap

    def _change_palette(self, *_):
        cmap = self._palette()
        self._frame_im.set_cmap(cmap)
        self._masked_im.set_cmap(cmap)
        self.canvas.draw_idle()

    def _redraw(self):
        ax, axm = self.ax, self.ax_masked
        if self._view is not None:
            self._view = (ax.get_xlim(), ax.get_ylim())
        ax.clear()
        axm.clear()
        lo, hi = self._vrange
        cmap = self._palette()
        self._frame_im = ax.imshow(self._display_img(), cmap=cmap, vmin=lo, vmax=hi)
        self._overlay = ax.imshow(self._overlay_rgba())
        self._masked_im = axm.imshow(self._masked_frame(), cmap=cmap, vmin=lo, vmax=hi)
        sel = set(self._selected_rows())
        for i, it in enumerate(self.items):
            if it["frame"] != self.frame:
                continue
            color = COLORS[i % len(COLORS)]
            lw = 3 if i in sel else 1.5
            if it["kind"] == "section":
                ax.plot([it["p0"][1], it["p1"][1]], [it["p0"][0], it["p1"][0]], "--", color=color, lw=lw)
                pos = it["p0"]
            else:
                cl = it["centerline"]
                ax.plot(cl[:, 1], cl[:, 0], "-", color=color, lw=lw)
                for b in it.get("branches", []):
                    ax.plot(b[:, 1], b[:, 0], "-", color=color, lw=lw)
                pos = cl[0]
            ax.text(pos[1], pos[0], str(i), color=color, fontsize=9, weight="bold")
        if self._pending:
            p = np.asarray(self._pending)
            ax.plot(p[:, 1], p[:, 0], "o-", color="cyan", ms=4)
        if self.msd_panel is not None:
            self.msd_panel.draw_tracks(ax, self.frame)
        flag = " (edited)" if self.frame in self.edited else ""
        ax.set_title(f"Frame {self.frame}: mask {int(self.mask.sum())} px{flag}", fontsize=9)
        axm.set_title(f"Frame {self.frame} with mask applied", fontsize=9)
        if self._view is not None:
            ax.set_xlim(self._view[0])
            ax.set_ylim(self._view[1])
        else:
            self._view = (ax.get_xlim(), ax.get_ylim())
        self.fig.tight_layout()
        self.canvas.draw_idle()
        self._update_bottom()
