# gui/kymo_canvas.py
# Canvas for visualizing kymograph data, including frames, manual lines, and detected polymers.
import numpy as np
from PySide6.QtWidgets import QWidget
from PySide6.QtGui import (
    QPainter, QPen, QColor, QPixmap, QImage
)
from PySide6.QtCore import Qt, QPointF

from preparatrium.gui.widgets.qimage import frame_to_qimage_safe


import logging

logger = logging.getLogger(__name__)


class KymoCanvas(QWidget):
    """
    Canvas visual para el panel de kymogramas.
    - Dibuja frames del vídeo ECC final
    - Dibuja líneas manuales
    - Dibuja polímeros detectados (centerlines)
    - Permite edición avanzada (añadir/mover puntos)
    - Permite zoom/pan fluido
    """

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.panel = None


        # Visualization state
        self.current_frame = 0
        self.panorama_overlay = False
        self.zoom = 1.0
        self.pan_x = 0
        self.pan_y = 0

        # Line editing state
        self.active_line = []          # line currently being edited by the user
        self.selected_kymo_line_index = None
        self.selected_point = None     # index of the selected point
        self.dragging = False

        # Right-button panning state
        self._right_drag = False
        self._last_mouse_pos = None

        # Visual parameters
        self.line_width = 2
        self.manual_color = QColor(255, 0, 0)
        self.polymer_color = QColor(255, 255, 0)  # polymers: yellow
        self.active_color = QColor(0, 200, 255)

        self.setMouseTracking(True)

    # ============================================================
    #                   DIBUJO PRINCIPAL
    # ============================================================

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # --- draw frame ---
        frame = self.model.get_frame(self.current_frame)
        qimg = frame_to_qimage_safe(frame)
        pix = QPixmap.fromImage(qimg)

        # aplicar zoom
        pix = pix.scaled(pix.width() * self.zoom, pix.height() * self.zoom,
                         Qt.KeepAspectRatio, Qt.SmoothTransformation)
        image_x = self.pan_x + max(0, (self.width() - pix.width()) / 2)
        image_y = self.pan_y + max(0, (self.height() - pix.height()) / 2)
        painter.drawPixmap(int(image_x), int(image_y), pix)

        # --- draw panorama overlay if it exists and is enabled ---
        if self.panorama_overlay:
            pano = self.model.build_panorama()
            try:
                qimg_p = frame_to_qimage_safe(pano)
                pix_p = QPixmap.fromImage(qimg_p)

                # Calcular escala y offsets si el panorama tiene dimensiones distintas al frame
                pano_h, pano_w = pano.shape
                frame_h, frame_w = frame.shape

                # Offset relativo del panorama respecto al frame original
                min_x = getattr(self.model, '_pano_min_x', 0)
                min_y = getattr(self.model, '_pano_min_y', 0)

                scaled_w = pano_w * self.zoom
                scaled_h = pano_h * self.zoom

                pix_p = pix_p.scaled(int(scaled_w), int(scaled_h), Qt.KeepAspectRatio, Qt.SmoothTransformation)

                # Posicionar el panorama respetando la alineación/drift en el canvas
                pano_x = image_x + (min_x * self.zoom)
                pano_y = image_y + (min_y * self.zoom)

                painter.setOpacity(0.8)
                painter.drawPixmap(int(pano_x), int(pano_y), pix_p)
                painter.setOpacity(1.0)
            except Exception as e:
                logger.warning("Error drawing panorama overlay: %s", e)

        # --- draw detected polymers ---
        for poly in self.model.polymers:
            # draw mask as semi-transparent overlay
            mask = poly.get('mask')
            if mask is not None:
                try:
                    h, w = mask.shape
                    img_data = np.ascontiguousarray((mask.astype('uint8') * 255))
                    qimg_m = QImage(img_data.data, w, h, w, QImage.Format_Grayscale8)
                    pix_m = QPixmap.fromImage(qimg_m)
                    pix_m = pix_m.scaled(pix.width(), pix.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
                    painter.setOpacity(0.3)
                    painter.drawPixmap(int(image_x), int(image_y), pix_m)
                    painter.setOpacity(1.0)
                except Exception:
                    pass

            # draw centerline
            cline = poly.get('centerline', [])
            if len(cline) >= 2:
                pen = QPen(self.polymer_color)
                pen.setWidth(2)
                painter.setPen(pen)
                for i in range(len(cline) - 1):
                    x0, y0 = cline[i]
                    x1, y1 = cline[i+1]
                    cx0 = x0 * self.zoom + image_x
                    cy0 = y0 * self.zoom + image_y
                    cx1 = x1 * self.zoom + image_x
                    cy1 = y1 * self.zoom + image_y
                    painter.drawLine(int(cx0), int(cy0), int(cx1), int(cy1))

            # draw tag text near centroid
            centroid = poly.get('centroid')
            label_text = poly.get('label', '')
            if centroid is not None and label_text:
                cy, cx = centroid
                tx = cx * self.zoom + image_x
                ty = cy * self.zoom + image_y
                painter.setPen(QPen(QColor(0, 229, 255)))
                painter.drawText(int(tx) + 4, int(ty) - 4, str(label_text))

        # --- draw manual lines ---
        for index, line in enumerate(self.model.manual_lines):
            color = QColor(0, 200, 0) if index == self.selected_kymo_line_index else self.manual_color
            self._draw_line(painter, line, color)

        # --- draw active line ---
        if self.active_line:
            self._draw_line(painter, self.active_line, self.active_color)

    # ============================================================
    #                   DRAWING LINES
    # ============================================================

    def _draw_line(self, painter, pts, color):
        if len(pts) < 2:
            return

        pen = QPen(color)
        pen.setWidth(self.line_width)
        painter.setPen(pen)

        for i in range(len(pts) - 1):
            x0, y0 = self._to_canvas(pts[i])
            x1, y1 = self._to_canvas(pts[i + 1])
            painter.drawLine(int(x0), int(y0), int(x1), int(y1))

        # dibujar puntos
        for p in pts:
            x, y = self._to_canvas(p)
            painter.drawEllipse(QPointF(x, y), 3, 3)

    # ============================================================
    #                   COORDINATES
    # ============================================================

    def _to_canvas(self, pt):
        """
        Convert image coordinates → canvas (zoom + pan).
        """
        frame = self.model.get_frame(self.current_frame)
        x = pt[0] * self.zoom + self.pan_x + max(0, (self.width() - frame.shape[1] * self.zoom) / 2)
        y = pt[1] * self.zoom + self.pan_y + max(0, (self.height() - frame.shape[0] * self.zoom) / 2)
        return x, y

    def _from_canvas(self, x, y):
        """
        Convert canvas coordinates → image.
        """
        frame = self.model.get_frame(self.current_frame)
        offset_x = self.pan_x + max(0, (self.width() - frame.shape[1] * self.zoom) / 2)
        offset_y = self.pan_y + max(0, (self.height() - frame.shape[0] * self.zoom) / 2)
        ix = (x - offset_x) / self.zoom
        iy = (y - offset_y) / self.zoom
        return ix, iy

    # ============================================================
    #                   MOUSE INTERACTION
    # ============================================================

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            img_x, img_y = self._from_canvas(event.x(), event.y())
            frame = self.model.get_frame(self.current_frame)
            if not (0 <= img_x < frame.shape[1] and 0 <= img_y < frame.shape[0]):
                return

            # Are we editing an active line?
            if self.active_line:
                idx = self._find_nearest_point(self.active_line, img_x, img_y)
                if idx is not None:
                    self.selected_point = idx
                    self.dragging = True
                else:
                    # add new point
                    self.active_line.append([img_x, img_y])
                    self.update()
            else:
                # start a new line
                self.active_line = [[img_x, img_y]]
                self.update()

        elif event.button() == Qt.RightButton:
            # start panning
            self._right_drag = True
            self._right_drag_moved = False
            self._last_mouse_pos = event.position() if hasattr(event, 'position') else event.pos()

    def mouseMoveEvent(self, event):
        if self._right_drag and self._last_mouse_pos is not None:
            pos = event.position() if hasattr(event, 'position') else event.pos()
            dx = pos.x() - self._last_mouse_pos.x()
            dy = pos.y() - self._last_mouse_pos.y()
            if abs(dx) > 3 or abs(dy) > 3:
                self._right_drag_moved = True
            self.pan_x += dx
            self.pan_y += dy
            self._last_mouse_pos = pos
            self.update()
            return

        if self.dragging and self.selected_point is not None:
            img_x, img_y = self._from_canvas(event.x(), event.y())
            frame = self.model.get_frame(self.current_frame)
            img_x = max(0, min(frame.shape[1] - 1, img_x))
            img_y = max(0, min(frame.shape[0] - 1, img_y))
            self.active_line[self.selected_point] = [img_x, img_y]
            self.update()
            if self.panel:
                self.panel.update_preview()


    def mouseReleaseEvent(self, event):
        if event.button() == Qt.RightButton:
            if not getattr(self, '_right_drag_moved', False):
                # Simple right click (no drag): finish active profile if present
                if self.active_line:
                    if self.panel and hasattr(self.panel, 'finish_profile_from_canvas'):
                        self.panel.finish_profile_from_canvas()
                    elif self.panel and hasattr(self.panel, 'end_profile'):
                        self.panel.end_profile()
            self._right_drag = False
            self._last_mouse_pos = None
            return
        self.dragging = False
        self.selected_point = None

    # ============================================================
    #                   ZOOM / PAN
    # ============================================================

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        # position may be in QPointF or QPoint depending on Qt version
        pos = event.position() if hasattr(event, 'position') else event.pos()
        before_x, before_y = self._from_canvas(pos.x(), pos.y())
        if delta > 0:
            self.zoom *= 1.1
        else:
            self.zoom /= 1.1

        self.zoom = max(0.1, min(self.zoom, 20))
        after_x, after_y = self._from_canvas(pos.x(), pos.y())
        # adjust pan so that the point under cursor stays fixed
        self.pan_x += (before_x - after_x) * self.zoom
        self.pan_y += (before_y - after_y) * self.zoom
        self.update()

    def keyPressEvent(self, event):
        step = 20
        if event.key() == Qt.Key_Left:
            self.pan_x += step
        elif event.key() == Qt.Key_Right:
            self.pan_x -= step
        elif event.key() == Qt.Key_Up:
            self.pan_y += step
        elif event.key() == Qt.Key_Down:
            self.pan_y -= step
        self.update()

    # ============================================================
    #                   UTILIDADES
    # ============================================================

    def _find_nearest_point(self, pts, x, y, tol=10):
        """
        Devuelve el índice del punto más cercano a (x,y) en coords imagen.
        """
        best = None
        best_dist = tol

        for i, (px, py) in enumerate(pts):
            d = np.hypot(px - x, py - y)
            if d < best_dist:
                best_dist = d
                best = i

        return best
