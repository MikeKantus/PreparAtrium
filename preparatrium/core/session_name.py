"""Shared session name used as the default prefix of every saved file."""
import os
import re

_name = ""


def get_session_name():
    return _name


def set_session_name(name):
    global _name
    _name = (name or "").strip()


def name_from_path(path):
    return os.path.splitext(os.path.basename(path))[0] if path else ""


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


def default_filename(fallback, suffix=""):
    """Return '<session name><suffix>' if a name is set, else `fallback`.

    `fallback` is a complete file name (with extension); `suffix` includes the
    extension, e.g. '_vector_field.png'.
    """
    if not _name:
        return fallback
    safe = re.sub(r'[<>:"/\\|?*]', "_", _name)
    return safe + suffix
