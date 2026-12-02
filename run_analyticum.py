# run_analyticum.py
# Entry point for Analyticum: load and compare exported CSVs (vector field,
# particle vectors, MSD tracks) with statistics and plots.
# Install dependencies once with: pip install -r requirements.txt
import logging
import sys

# Messages of the app (formerly print statements) go to the terminal as before, as plain text.
# Configured before the app modules are imported because some of them log at import time.
logging.basicConfig(level=logging.WARNING, format="%(message)s")
logging.getLogger("preparatrium").setLevel(logging.DEBUG)

from PySide6.QtWidgets import QApplication  # noqa: E402
from preparatrium.gui.analyticum.analyticum_window import AnalyticumWindow  # noqa: E402
from preparatrium.gui.styles.app_theme import apply_theme  # noqa: E402

app = QApplication(sys.argv)
apply_theme(app)
win = AnalyticumWindow()
win.show()
sys.exit(app.exec())
