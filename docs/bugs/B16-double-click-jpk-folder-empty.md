# B16: Double-click on an unconverted JPK folder shows an empty file list

**Severity:** Medium
**Area:** loader
**Labels:** bug, loader, medium
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where:** `gui/afm_loader.py`: `enter_folder` (1459–1498) → `_preprocess_folder_if_needed` (1385–1457) → `_read_file_to_frames` for `.jpk` (2075–2078) does not write TIFFs; `open_folder_or_files` (1513–1560)

## What happens
Only the single-click path (`preview_folder_contents`) converts JPK files to TIFF. Double-click runs `_read_file_to_frames` on every `.jpk`, which reads but writes nothing, and then lists only `.tif`/`.avi`. *Open folder* converts JPK into a `_preloaded/` subfolder and fails for non-JPK folders ("No .jpk files found"). ASD and QI now work on double-click (changed since the earlier review).

## Steps to reproduce
1. Copy a folder with only `.jpk` files.
2. Double-click it in the folder list.

## Expected
Frames listed, same as single click.

## Actual
Empty file list.

## Effect on results
Usability only.

## Notes
Tests: `test_enter_folder_converts_jpk` (xfail), characterization `test_enter_folder_jpk_characterization`. Related: B08.
