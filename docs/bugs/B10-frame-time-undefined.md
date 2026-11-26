# B10: FPS fallback uses an undefined variable frame_time

**Severity:** Low
**Area:** loader
**Labels:** bug, loader, low
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** `gui/afm_loader.py`, `on_list_selection_changed`, lines 2381–2393
**Now:** `preparatrium/gui/loader/file_selection.py` `FileSelectionMixin.on_list_selection_changed`

## What happens
When `real_fps` is missing and `frame_rate`/`y_pixels` are not usable, the code reads `frame_time`, which is never defined. The `NameError` is swallowed by `except Exception: pass`.

## Steps to reproduce
1. Load files whose metadata has neither `real_fps` nor (`frame_rate` and `y_pixels`).

## Expected
FPS derived from `frame_time` in the metadata (ms per frame) if present.

## Actual
`real_fps` silently stays unset.

## Effect on results
Time axes then fall back to defaults (see B17); usability/metadata only.

## Notes
Related: B12.
