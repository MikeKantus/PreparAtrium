# B24: A raw JPK folder with images of different sizes cannot be opened

**Severity:** Medium
**Area:** loader
**Labels:** bug, loader, medium
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** `core/preloader_hsafm.py` `preload_hsafm_folder` (line 31, `load_afm_stack(folder)`); called without error handling from `gui/afm_loader.py` `preview_folder_contents` (line 1251)
**Now:** `preparatrium/core/io/jpk_folder.py` `preload_hsafm_folder`; `preparatrium/gui/loader/file_browser.py` `FileBrowserMixin.preview_folder_contents`

## What happens
The whole folder is decoded by playNano as one stack; if the `.jpk` files have different pixel sizes playNano raises and the exception escapes the click handler.

## Steps to reproduce
1. Copy `examples/jpk_series_small/*.jpk` (five 150×150 + one 128×128 image) without the cached `.tif` files.
2. Single-click the folder.

## Expected
Files are converted individually; size filtering happens later (strict mode / mixed sizes).

## Actual
`ValueError: Inconsistent image shape in …Z-SP5 S3 … .jpk`; nothing is converted or listed.

## Effect on results
Usability; the folder cannot be used until it is split by hand.

## Notes
Test: `test_load_jpk_mixed_sizes_raw` (xfail). With existing caches the folder opens (`test_load_jpk_mixed_sizes_cached`).
