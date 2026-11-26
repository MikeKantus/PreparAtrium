import sys
import traceback

import numpy as np
from PySide6.QtWidgets import QApplication

app = QApplication([])
from gui.movitrack_mask_editor import MaskEditorDialog

rng = np.random.default_rng(0)
n = 30
img = np.zeros((n, 120, 120), np.float32)
pos = np.array([[40, 40], [80, 60], [60, 90]], float)
yy, xx = np.mgrid[:120, :120]
for f in range(n):
    pos += rng.normal(0, 2, pos.shape)
    for k, (y, x) in enumerate(pos):
        if k == 1 and 12 <= f < 15:
            continue
        img[f] += 4 * (((yy - y) ** 2 + (xx - x) ** 2) < 81)
d = MaskEditorDialog(img, px_x_nm=2, px_y_nm=2, dt_s=0.5)
p = d.msd_panel
try:
    p._run_tracking()
    print("tracks", [(t["id"], len(t["frames"])) for t in p.tracks])
    print(p.summary.text())
    p.check_drift.setChecked(True)
    p.cb_source.setCurrentIndex(1)
    p._run_tracers()
    print(p.summary.text(), len(p.tracers))
    p.table.selectRow(0)
    d.slider.setValue(10)
    p._delete()
    print("ok")
except Exception:
    traceback.print_exc(file=sys.stdout)
