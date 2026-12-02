"""File dialogs that remember the last folder per purpose (QSettings).

Moved unchanged from preparatrium.core.session_name during the reorganization.
"""
import os


def _settings():
    from PySide6.QtCore import QSettings
    return QSettings("PreparAtrium", "PreparAtrium")


def last_dir(key):
    d = _settings().value(f"last_dir/{key}", "")
    return d if d and os.path.isdir(d) else ""


def remember_dir(key, path):
    d = path if os.path.isdir(path) else os.path.dirname(path)
    if d:
        _settings().setValue(f"last_dir/{key}", d)


def save_dialog(parent, key, caption, default="", filter=""):
    """QFileDialog.getSaveFileName whose start folder is the last one used with `key`.

    Returns (path, selected_filter) like Qt. Only the file name of `default` is kept.
    """
    from PySide6.QtWidgets import QFileDialog
    start = os.path.basename(default) if default else ""
    d = last_dir(key) or (os.path.dirname(default) if default else "")
    if d:
        start = os.path.join(d, start)
    path, flt = QFileDialog.getSaveFileName(parent, caption, start, filter)
    if path:
        remember_dir(key, path)
    return path, flt


def open_dialog(parent, key, caption, default="", filter=""):
    """QFileDialog.getOpenFileName that starts in (and remembers) the last folder used with `key`."""
    from PySide6.QtWidgets import QFileDialog
    d = last_dir(key)
    if d:
        start = os.path.join(d, os.path.basename(default)) if default else d
    else:
        start = default
    path, flt = QFileDialog.getOpenFileName(parent, caption, start, filter)
    if path:
        remember_dir(key, path)
    return path, flt


def open_files_dialog(parent, key, caption, default="", filter=""):
    """QFileDialog.getOpenFileNames that starts in (and remembers) the last folder used with `key`."""
    from PySide6.QtWidgets import QFileDialog
    d = last_dir(key)
    if d:
        start = os.path.join(d, os.path.basename(default)) if default else d
    else:
        start = default
    paths, flt = QFileDialog.getOpenFileNames(parent, caption, start, filter)
    if paths:
        remember_dir(key, paths[0])
    return paths, flt


def folder_dialog(parent, key, caption):
    """QFileDialog.getExistingDirectory that starts in the last folder used with `key`."""
    from PySide6.QtWidgets import QFileDialog
    folder = QFileDialog.getExistingDirectory(parent, caption, last_dir(key))
    if folder:
        remember_dir(key, folder)
    return folder
