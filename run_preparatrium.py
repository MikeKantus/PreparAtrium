# run_preparatrium.py
# Entry point for the PreparAtrium application: launches the main window.
# Install dependencies once with: pip install -r requirements.txt
import sys

from PySide6.QtWidgets import QApplication
from preparatrium.gui.main_window import MainWindow
from preparatrium.gui.styles.app_theme import apply_theme

app = QApplication(sys.argv)
apply_theme(app)
win = MainWindow()
win.showMaximized()
sys.exit(app.exec())
