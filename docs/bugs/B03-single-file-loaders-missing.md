# B03: Opening a single .stp/.spm/.h5/.avi file fails: loader methods are not defined

**Severity:** Medium
**Area:** loader
**Labels:** bug, loader, medium
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** `gui/afm_loader.py`, `AFMLoaderWidget._read_file_to_frames`, lines 1991–1998
**Now:** `preparatrium/gui/loader/metadata_panel.py` `MetadataPanelMixin._read_file_to_frames`

## What happens
`_read_file_to_frames` calls `self._load_stp_spm`, `self._load_hdf5` and `self._load_avi`, which do not exist anywhere in the code.

## Steps to reproduce
1. Call `_read_file_to_frames` with a `.stp` (e.g. `examples/jpk_series_small/Other files/*.stp`) or an `.avi` path, or select such a file directly in the file list.

## Expected
The file is read into frames.

## Actual
`AttributeError: 'AFMLoaderWidget' object has no attribute '_load_stp_spm'` (resp. `_load_avi`, `_load_hdf5`).

## Effect on results
Usability only (STP folders still work through the folder conversion; videos through *Load from > Video*). HDF5 cannot be opened at all.

## Notes
Test: `test_read_single_file_formats` (xfail). No `.spm`, `.h5` example file exists in the repository.
