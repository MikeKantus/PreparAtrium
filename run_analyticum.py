# run_analyticum.py
# Entry point for Analyticum: load and compare exported CSVs (vector field,
# particle vectors, MSD tracks) with statistics and plots.
from pathlib import Path
import subprocess
import sys

subprocess.call("clear" if sys.platform != "win32" else "cls", shell=True)
def ensure_dependencies() -> None:
	requirements_file = Path(__file__).with_name("Requirements.txt")
	subprocess.check_call([
		sys.executable,
		"-m",
		"pip",
		"install",
		"-r",
		str(requirements_file),
	])

ensure_dependencies()

from PySide6.QtWidgets import QApplication
from gui.analyticum_window import AnalyticumWindow
from gui.styles.app_theme import apply_theme

app = QApplication(sys.argv)
apply_theme(app)
win = AnalyticumWindow()
win.show()
sys.exit(app.exec())
