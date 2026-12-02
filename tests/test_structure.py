"""Structural rules of the code base (checked statically, no imports executed)."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Application code: entry points + packages (excluding archive/, legacy/, tests/).
APP_DIRS = ["preparatrium"]
ENTRY_POINTS = ["run_preparatrium.py", "run_analyticum.py"]


def _app_files():
    files = [ROOT / e for e in ENTRY_POINTS]
    for d in APP_DIRS:
        if (ROOT / d).is_dir():
            files += sorted((ROOT / d).rglob("*.py"))
    return files


def _imported_modules(path):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            yield node.module


def test_nothing_imports_legacy_or_archive():
    offenders = [(str(f.relative_to(ROOT)), m) for f in _app_files() for m in _imported_modules(f)
                 if m.split(".")[0] in ("legacy", "archive")]
    assert not offenders, offenders


def test_legacy_photosynthesis_present():
    assert (ROOT / "legacy" / "photosynthesis" / "README.md").is_file()
    assert (ROOT / "legacy" / "README.md").is_file()


def test_core_has_no_qt_and_no_gui_imports():
    """Back end rule: preparatrium/core never imports Qt or the front end."""
    offenders = []
    for f in sorted((ROOT / "preparatrium" / "core").rglob("*.py")):
        for m in _imported_modules(f):
            if m.split(".")[0] in ("PySide6", "PyQt5", "PyQt6", "qtpy") or m.startswith("preparatrium.gui"):
                offenders.append((str(f.relative_to(ROOT)), m))
    assert not offenders, offenders
