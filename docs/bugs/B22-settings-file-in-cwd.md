# B22: Loader saves its whole metadata dict to movitrack_settings.json in the current working directory

**Severity:** Low
**Area:** loader
**Labels:** bug, loader, low
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** `gui/afm_loader.py`: `_load_settings` (3537–3541), `closeEvent` (3543–3550)
**Now:** `preparatrium/gui/loader/loader_panel.py` `AFMLoaderWidget._load_settings`; `preparatrium/gui/loader/loader_panel.py` `AFMLoaderWidget.closeEvent`

## What happens
On close, the loader writes all of `self.meta` (including the last session's scan metadata) to `movitrack_settings.json` in whatever directory the app was started from, and reads it back into `meta` at the next start.

## Steps to reproduce
1. Start the app from a data folder, load data, close.
2. A `movitrack_settings.json` appears there.

## Expected
Only preferences (templates, last folders) stored in a per-user location.

## Actual
Full metadata written to the working directory and re-loaded on start.

## Effect on results
Usually reset on the next file selection, but stale metadata can leak into a new session before that.

## Notes
Tests run in a temporary working directory for this reason.
