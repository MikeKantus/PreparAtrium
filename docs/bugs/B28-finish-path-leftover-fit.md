# B28: Mask editor runs a leftover persistence-length fit with undefined variables after every drawn path

**Severity:** Low
**Area:** movitrack
**Labels:** bug, movitrack, low
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** `preparatrium/gui/movitrack/editor_drawing.py`, `MaskEditorDialog._finish_path` (mixin `EditorDrawingMixin`) (end of the method, `curve_fit(exp_decay, s, C, p0=[50])`; before the reorganization `gui/movitrack_mask_editor.py` line 846)
**Now:** `preparatrium/gui/movitrack/editor_drawing.py` `EditorDrawingMixin._finish_path`

## What happens
After a drawn path (manual polymer or cross section) is finished, `_finish_path` continues with a block that
looks copied from a persistence-length fit: it defines `exp_decay` and calls `curve_fit(exp_decay, s, C, ...)`.
`s` and `C` are not defined in that method, so a `NameError` is raised and immediately swallowed by
`except Exception: return np.nan`.

## Steps to reproduce
1. Open MoviTrack → *Edit mask / profiles*.
2. Draw a polymer path or a cross section and release the mouse.
3. (Or run `flake8 --select=F821 preparatrium/gui/movitrack/editor_drawing.py`.)

## Expected
`_finish_path` ends after redrawing; no fitting code.

## Actual
`NameError: name 's' is not defined` is raised and hidden; the method returns `nan`. The return value is not
used by its caller (`_on_release`).

## Effect on results
None on results (the item is already measured before this block); only dead, misleading code and a hidden error.

## Notes
Found by flake8 (`F821 undefined name 's'`, `'C'`) during reorganization step 3.8. Related: B12 (broad
`except Exception`).
