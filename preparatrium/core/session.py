"""Shared session name used as the default prefix of every saved file.

Moved unchanged from preparatrium.core.session_name during the reorganization.
"""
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


def default_filename(fallback, suffix=""):
    """Return '<session name><suffix>' if a name is set, else `fallback`.

    `fallback` is a complete file name (with extension); `suffix` includes the
    extension, e.g. '_vector_field.png'.
    """
    if not _name:
        return fallback
    safe = re.sub(r'[<>:"/\\|?*]', "_", _name)
    return safe + suffix
