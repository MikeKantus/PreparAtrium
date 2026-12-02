# B26: Opening a folder with the example .stp file freezes the app

**Severity:** Medium
**Area:** loader
**Labels:** bug, loader, medium
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** `gui/afm_loader.py` `preview_folder_contents`, STP branch (lines 1316–1356, `load_spm(full, channel="Height")`); the loop is inside `AFMReader.spm.load_spm` (AFMReader 0.0.8)
**Now:** `preparatrium/gui/loader/file_browser.py` `FileBrowserMixin.preview_folder_contents`

## What happens
`load_spm` is called on `.stp` files (WSxM format) although AFMReader's `load_spm` reads Bruker `.spm`. On the example file it never returns (repeated file reads at 100 % CPU), so the GUI freezes.

## Steps to reproduce
1. Copy `examples/jpk_series_small/Other files/*.stp` alone into a folder.
2. Single-click the folder in the loader.

## Expected
STP image converted to TIFF + JSON, or a clear "unsupported format" message.

## Actual
The call does not return (stopped after 12 minutes in the test run; >60 s in isolation).

## Effect on results
Usability: the app hangs and must be killed. STP data cannot be analysed.

## Notes
Test: `test_load_stp_finishes` (xfail, runs `load_spm` in a subprocess with a 60 s limit). Because of this there is no STP baseline. Related: B03.
