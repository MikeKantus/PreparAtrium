import sys
import os
import json
import numpy as np
import tifffile

from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QPushButton,
    QLabel, QFileDialog, QTextEdit
)
from PySide6.QtGui import QPixmap, QImage
from AFMReader.h5_jpk import load_h5jpk
from AFMReader.general_loader import LoadFile



# ------------------------------------------------------------
# TU FUNCIÓN COMPLETA _read_metadata_jpk
# ------------------------------------------------------------
def read_metadata_jpk(path):
    """
    Lee metadatos de archivos JPK, ASD, STP/SPM y TIFF generados.
    Devuelve SIEMPRE un diccionario.
    """

    meta = {}

    path_lower = path.lower()
    base = os.path.splitext(path)[0]
    json_path = base + ".json"

    # 1) Si existe JSON asociado → usarlo directamente
    if os.path.exists(json_path):
        try:
            with open(json_path, "r") as f:
                return json.load(f)
        except Exception as e:
            print("DEBUG error reading JSON:", e)

    # 2) STP/SPM → JSON generado en preview_folder_contents
    if path_lower.endswith((".stp", ".spm", ".stm")):
        return {}

    # 3) ASD → JSON generado en preview_folder_contents
    if path_lower.endswith(".asd"):
        return {}

    # 4) TIFF normal → intentar leer JSON global
    if path_lower.endswith(".tif"):
        out_json = base + ".json"
        if os.path.exists(out_json):
            try:
                with open(out_json, "r") as f:
                    return json.load(f)
            except Exception as e:
                print("DEBUG error leyendo JSON:", e)
                return {}
        return {}

    # 5) JPK → lógica completa original
    # 5) JPK → lógica completa original + DEBUG para QI
    if path_lower.endswith(".jpk") or path_lower.endswith(".jpk-qi-image"):
        scan_fields = {
            "x_origin_nm": 32832,
            "y_origin_nm": 32833,
            "x_range_nm": 32834,
            "y_range_nm": 32835,
            "x_pixels": 32838,
            "y_pixels": 32839,
            "frame_rate": 32841,
        }

        cantilever_keys = {
            "amplitude",
            "calibration-environment",
            "cantilever-id",
            "cantilever-name",
            "defined",
            "frequency",
            "geometry",
            "qFactor",
            "sensitivity",
            "spring-constant",
        }

        feedback_keys = {
            "setpoint-feedback-settings.relative-setpoint"
        }

        def extract_scan(tags):
            scan = {}
            for key, code in scan_fields.items():
                value = tags.get(code)
                if value is None:
                    continue
                try:
                    if "nm" in key:
                        val = float(value)
                        scan[key] = val * 1e9 if val < 1 else val
                    elif "pixels" in key:
                        scan[key] = int(value)
                    else:
                        scan[key] = float(value)
                except Exception:
                    pass
            return scan

        def extract_cantilever_and_feedback(text):
            cantilever = {}
            feedback = {}
            for line in text.splitlines():
                if ":" not in line:
                    continue
                key, value = line.split(":", 1)
                key = key.strip()
                value = value.strip()
                if key.startswith("cantilever-calibration-info."):
                    short = key.replace("cantilever-calibration-info.", "")
                    if short in cantilever_keys:
                        cantilever[short] = value
                if key.startswith("feedback-mode.setpoint-feedback-settings."):
                    short = key.replace("feedback-mode.setpoint-feedback-settings.", "")
                    full_key = f"setpoint-feedback-settings.{short}"
                    if full_key in feedback_keys:
                        feedback[full_key] = value
            return cantilever, feedback

        try:
            with tifffile.TiffFile(path) as tif:
                scan = {}
                cantilever = {}
                feedback = {}

                    # Extract cantilever + feedback
                for value in tags.values():
                    if isinstance(value, str) and "cantilever-calibration-info" in value:
                        c, f = extract_cantilever_and_feedback(value)
                        cantilever.update(c)
                        feedback.update(f)

                meta.update(scan)
                meta.update(cantilever)
                meta.update(feedback)

                if "channel" not in meta and "channel1" in meta:
                    meta["channel"] = meta["channel1"]
                elif "channel" not in meta and "channel1" not in meta:
                    meta["channel"] = None

                print("DEBUG META AFTER QI PROCESS:", meta)
                return meta

        except Exception:
            return {}


    # 6) Otros formatos → sin metadatos
    return {}


# ------------------------------------------------------------
# TIFF reader
# ------------------------------------------------------------
def try_load_tiff(path):
    try:
        with tifffile.TiffFile(path) as tif:
            arr = tif.pages[0].asarray()
            return arr
    except Exception:
        return None


def numpy_to_qimage(arr):
    if arr.ndim == 2:
        arr_rgb = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] in (3, 4):
        arr_rgb = arr[:, :, :3]
    else:
        raise ValueError("Unsupported image shape")

    h, w, _ = arr_rgb.shape
    qimg = QImage(arr_rgb.data, w, h, 3 * w, QImage.Format_RGB888)
    return qimg.copy()


# ------------------------------------------------------------
# GUI
# ------------------------------------------------------------
class MinimalReader(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Minimal JPK-QI Reader + Metadata")

        layout = QVBoxLayout(self)

        self.btn = QPushButton("Open file")
        self.btn.clicked.connect(self.open_file)
        layout.addWidget(self.btn)

        self.label = QLabel("No image loaded")
        self.label.setStyleSheet("font-size: 14px;")
        layout.addWidget(self.label)

        self.img_label = QLabel()
        layout.addWidget(self.img_label)

        self.meta_view = QTextEdit()
        self.meta_view.setReadOnly(True)
        self.meta_view.setPlaceholderText("Metadata will appear here...")
        layout.addWidget(self.meta_view)
    

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open file", "", "All Files (*.*)")
        if not path:
            return

        lower = path.lower()

        # --- CASE A: formatos AFM soportados por AFMReader ---
        try:
            loader = LoadFile(path, channel="height_trace")
            image, px_nm = loader.load()

            if isinstance(image, Exception):
                raise ValueError("AFMReader could not load this file.")

            print("\n=== DEBUG AFMReader ===")
            print(f"Loaded via AFMReader: {path}")
            print(f"DEBUG: image shape = {image.shape}")
            print(f"DEBUG: pixel size (nm) = {px_nm}")

            # Mostrar imagen
            qimg = numpy_to_qimage(image if image.ndim == 2 else image[0])
            self.img_label.setPixmap(QPixmap.fromImage(qimg))

            # Mostrar metadatos
            meta = {
                "pixel_size_nm": px_nm,
                "height_min_nm": float(np.nanmin(image)),
                "height_max_nm": float(np.nanmax(image)),
            }
            self.meta_view.setText(json.dumps(meta, indent=2))
            return

        except Exception:
            pass  # No es un formato AFMReader → intentar TIFF


        # --- CASE B: TIFF (QI o cualquier otro TIFF) ---
        print("\n=== DEBUG TIFF ===")
        print(f"Loading TIFF: {path}")

        arr = try_load_tiff(path)
        if arr is None:
            self.label.setText("❌ Could not load TIFF.")
            return

        qimg = numpy_to_qimage(arr)
        self.img_label.setPixmap(QPixmap.fromImage(qimg))

        meta = read_metadata_jpk(path)
        if not meta:
            self.meta_view.setText("Height is relative (a.u.)")
        else:
            self.meta_view.setText(json.dumps(meta, indent=2))

        
   
if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = MinimalReader()
    w.resize(600, 600)
    w.show()
    sys.exit(app.exec())