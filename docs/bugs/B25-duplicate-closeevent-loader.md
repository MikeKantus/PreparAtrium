# B25: AFMLoaderWidget defines closeEvent twice; the thread-stopping version is never used

**Severity:** Low
**Area:** loader
**Labels:** bug, loader, low
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** `gui/afm_loader.py`, `AFMLoaderWidget.closeEvent`, lines 2559 and 3543
**Now:** `preparatrium/gui/loader/loader_panel.py` `AFMLoaderWidget.closeEvent`

## What happens
The first `closeEvent` stops a background `_thread`; the second (saving settings) replaces it, so the first never runs.

## Steps to reproduce
1. Read the class; only the version at line 3543 is active.

## Expected
One `closeEvent` doing both.

## Actual
Thread shutdown code is dead.

## Effect on results
None known today (no `_thread` is started in the current code); risk if threading is re-added.

## Notes
Related: B11.
