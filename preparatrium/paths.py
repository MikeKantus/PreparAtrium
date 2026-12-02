"""Fixed locations inside the repository, independent of where a module lives."""
import os

# Repository root (the folder that contains run_preparatrium.py).
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Processing templates are saved here (unchanged location: <repo>/Templates).
TEMPLATES_DIR = os.path.join(PROJECT_ROOT, "Templates")
