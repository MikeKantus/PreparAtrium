import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pytest

from preparatrium.gui.widgets.file_dialogs import last_dir, remember_dir


def test_remember_dir_from_file_and_folder(tmp_path):
    key = "test_dir_key_file"
    f = tmp_path / "movie.avi"
    f.write_text("x")
    remember_dir(key, str(f))
    assert last_dir(key) == str(tmp_path)
    remember_dir(key, str(tmp_path))
    assert last_dir(key) == str(tmp_path)


def test_last_dir_unknown_or_deleted_returns_empty(tmp_path):
    assert last_dir("test_dir_key_missing_zzz") == ""
    key = "test_dir_key_deleted"
    gone = tmp_path / "gone"
    gone.mkdir()
    remember_dir(key, str(gone))
    assert last_dir(key) == str(gone)
    gone.rmdir()
    assert last_dir(key) == ""


def test_open_dialog_helpers_exist_and_signatures():
    import inspect
    from preparatrium.gui.widgets import file_dialogs as session_name
    for name in ("open_dialog", "open_files_dialog", "save_dialog", "folder_dialog"):
        fn = getattr(session_name, name)
        params = list(inspect.signature(fn).parameters)
        assert params[:2] == ["parent", "key"], (name, params)
