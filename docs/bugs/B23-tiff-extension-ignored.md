# B23: Files with the .tiff extension are not listed or read by the loader

**Severity:** Low
**Area:** loader
**Labels:** bug, loader, low
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** `gui/afm_loader.py`: list filters `endswith((".tif", ".avi"))` in `preview_folder_contents` (1361), `enter_folder` (1484), `_populate_from_folder` (1574); `_read_file_to_frames` (`ext in (".tif", ".jpk")`, 2075)
**Now:** `preparatrium/gui/loader/file_browser.py` `FileBrowserMixin.preview_folder_contents`; `preparatrium/gui/loader/file_browser.py` `FileBrowserMixin.enter_folder`; `preparatrium/gui/loader/file_selection.py` `FileSelectionMixin._populate_from_folder`; `preparatrium/gui/loader/metadata_panel.py` `MetadataPanelMixin._read_file_to_frames`

## What happens
`.tiff` does not end with `.tif`, so such files are never shown, and reading one raises "Unsupported file format".

## Steps to reproduce
1. Open `examples/jpk_hsafm_1-SP5-5/` (contains `SP5-6.tiff`, `BeforeIrr_raw.tiff`).

## Expected
`.tiff` stacks listed and loadable.

## Actual
Not listed; `ValueError: Unsupported file format` when read directly.

## Effect on results
Usability only.

## Notes
Test: `test_tiff_extension_listed_and_readable` (xfail).
