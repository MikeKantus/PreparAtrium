# run_analyticum.py
# Entry point for Analyticum: load and compare exported CSVs (vector field,
# particle vectors, MSD tracks) with statistics and plots.
# Install dependencies once with: pip install -r requirements.txt
import sys

from PySide6.QtWidgets import QApplication
from preparatrium.gui.analyticum.analyticum_window import AnalyticumWindow
from preparatrium.gui.styles.app_theme import apply_theme

app = QApplication(sys.argv)
apply_theme(app)
win = AnalyticumWindow()
win.show()
sys.exit(app.exec())
