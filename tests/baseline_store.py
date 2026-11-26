"""Record / compare characterization outputs for the reorganization baseline.

Every value checked with `check(name, value)` is stored under tests/baseline/:

* numpy arrays -> <name>.json with SHA-256 of (dtype, shape, bytes) plus summary
  statistics, and <name>.npy when the array is small (<= NPY_MAX_BYTES).
* everything else (dicts, lists, numbers, strings) -> <name>.json, canonical JSON.

Comparison is exact (bit-identical hashes, exact JSON equality).

Run with PREPARATRIUM_BASELINE=record to (re)write the files. Without it, a
missing baseline file is a test failure, never a silent re-record.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

BASELINE_DIR = Path(__file__).with_name("baseline")
NPY_MAX_BYTES = 256 * 1024
RECORD = os.environ.get("PREPARATRIUM_BASELINE", "").lower() == "record"

# Path prefixes replaced by placeholders so baselines do not depend on tmp dirs.
_PATH_SUBSTITUTIONS: list[tuple[str, str]] = []


def register_path(real: str | os.PathLike, placeholder: str) -> None:
    real = str(real)
    _PATH_SUBSTITUTIONS.append((real, placeholder))
    # Longest first so nested roots are replaced correctly.
    _PATH_SUBSTITUTIONS.sort(key=lambda item: len(item[0]), reverse=True)


def array_digest(arr) -> str:
    a = np.ascontiguousarray(np.asarray(arr))
    h = hashlib.sha256()
    h.update(a.dtype.str.encode())
    h.update(repr(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def _float(v):
    v = float(v)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return v


def _summary(a: np.ndarray) -> dict:
    out = {"dtype": a.dtype.str, "shape": list(a.shape), "sha256": array_digest(a)}
    if a.size and a.dtype.kind in "fiub":
        finite = a[np.isfinite(a)] if a.dtype.kind == "f" else a
        out["n_nonfinite"] = int(a.size - finite.size)
        if finite.size:
            out.update(min=_float(finite.min()), max=_float(finite.max()),
                       mean=_float(finite.astype(np.float64).mean()))
    return out


def normalize(value):
    """Convert to plain JSON types; replace registered tmp paths by placeholders."""
    if isinstance(value, dict):
        return {str(k): normalize(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [normalize(v) for v in value]
    if isinstance(value, np.ndarray):
        if value.size <= 64 and value.dtype.kind in "fiub":
            return {"__array__": normalize(value.tolist()), "dtype": value.dtype.str}
        return {"__array_summary__": _summary(value)}
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return _float(value)
    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    if isinstance(value, str):
        for real, placeholder in _PATH_SUBSTITUTIONS:
            value = value.replace(real, placeholder)
        return value
    if value is None or isinstance(value, int):
        return value
    import dataclasses
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {"__dataclass__": type(value).__name__,
                **{f.name: normalize(getattr(value, f.name)) for f in dataclasses.fields(value)}}
    text = repr(value)
    assert " at 0x" not in text, f"non-deterministic repr stored in baseline: {text[:80]}"
    return text


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def check(name: str, value) -> None:
    """Record (record mode) or assert equality with the stored baseline."""
    json_path = BASELINE_DIR / f"{name}.json"
    if isinstance(value, np.ndarray) or (
            isinstance(value, (list, tuple)) and value and all(isinstance(v, np.ndarray) for v in value)
            and len({v.shape for v in value}) == 1):
        arr = np.asarray(value)
        payload = {"kind": "array", **_summary(arr)}
        npy_path = BASELINE_DIR / f"{name}.npy"
        if RECORD:
            _write(json_path, payload)
            if arr.nbytes <= NPY_MAX_BYTES and arr.dtype.kind != "O":
                np.save(npy_path, arr, allow_pickle=False)
            elif npy_path.exists():
                npy_path.unlink()
            return
        assert json_path.exists(), f"No baseline for {name!r}; run with PREPARATRIUM_BASELINE=record"
        expected = json.loads(json_path.read_text(encoding="utf-8"))
        assert payload == expected, f"{name}: array differs from baseline\nnow: {payload}\nwas: {expected}"
        return

    payload = {"kind": "json", "value": normalize(value)}
    # Round-trip so tuples/lists compare identically.
    payload = json.loads(json.dumps(payload, sort_keys=True))
    if RECORD:
        _write(json_path, payload)
        return
    assert json_path.exists(), f"No baseline for {name!r}; run with PREPARATRIUM_BASELINE=record"
    expected = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload == expected, f"{name}: value differs from baseline\nnow: {payload}\nwas: {expected}"


def folder_digest(folder: Path, exclude=()) -> dict:
    """{relative path: sha256 of file bytes} for every file in folder (outputs written by the app)."""
    out = {}
    for p in sorted(Path(folder).rglob("*")):
        if p.is_file() and p.name not in exclude:
            data = p.read_bytes()
            if p.suffix.lower() == ".json":
                # JSON may embed absolute tmp paths: hash its normalized content instead.
                try:
                    data = json.dumps(normalize(json.loads(data)), sort_keys=True).encode()
                except ValueError:
                    pass
            out[str(p.relative_to(folder))] = hashlib.sha256(data).hexdigest()
    return out
