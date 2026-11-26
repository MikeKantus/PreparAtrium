# B08: Folder conversion checks one randomly chosen file; mixed-format folders can be skipped

**Severity:** Medium
**Area:** loader
**Labels:** bug, loader, medium
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** `gui/afm_loader.py`, `_preprocess_folder_if_needed`, lines 1385–1457 (`random.choice` at 1404); `preview_folder_contents` 1242–1383 (first matching format wins)
**Now:** `preparatrium/gui/loader/file_browser.py` `FileBrowserMixin._preprocess_folder_if_needed`; `preparatrium/gui/loader/file_browser.py` `FileBrowserMixin.preview_folder_contents`

## What happens
When a folder is entered by double-click, one supported file is chosen at random; if *it* is already converted, the whole folder is treated as converted. On single click, `preview_folder_contents` handles only the first format found (JPK > QI > ASD > STP), so the other formats in the same folder are never converted or listed. ASD files are now checked one by one (changed since the earlier review).

## Steps to reproduce
1. Copy `examples/jpk_series_small/Other files/` (4 `.jpk`, 1 `.asd`, 1 `.stp`) and single-click it.

## Expected
All supported files in the folder are converted and listed.

## Actual
Only the JPK frames are listed; the `.asd` and `.stp` files are ignored. With double-click the result depends on the random choice.

## Effect on results
Usability; data can be silently missing from a session.

## Notes
Characterized in `test_load_jpk_mixed_folder_single_click`. Related: B16.
