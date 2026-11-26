# B07: 'Mixed sizes' mode allows only one file at a time

**Severity:** Low
**Area:** loader
**Labels:** bug, loader, low
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** `gui/afm_loader.py`: `_on_toggle_mixed_sizes` (2462–2476), `on_list_selection_changed` (2328–2335)
**Now:** `preparatrium/gui/loader/file_selection.py` `FileSelectionMixin._on_toggle_mixed_sizes`; `preparatrium/gui/loader/file_selection.py` `FileSelectionMixin.on_list_selection_changed`

## What happens
Enabling *Allow mixed sizes* switches the file list to single selection and refuses to combine files.

## Steps to reproduce
1. Tick *Allow mixed sizes*.
2. Try to select two files of different sizes.

## Expected
Files of different sizes can be inspected (e.g. one after the other or padded), as the option name suggests.

## Actual
Only one file can be selected; with more the status shows "Cannot concatenate multiple files…".

## Effect on results
Usability only.

## Notes
-
