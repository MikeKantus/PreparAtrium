# B09: Kymograph panel opened from the main window crashes without a stack and is never shown

**Severity:** Medium
**Area:** kymograph
**Labels:** bug, kymograph, medium
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** `gui/main_window.py`, `MainWindow.open_kymo_panel`, lines 411–436
**Now:** `preparatrium/gui/panel_switching.py` `PanelSwitchingMixin.open_kymo_panel` (part of `MainWindow`)

## What happens
`extend_meta_with_stack_info` and `KymoPanel(...)` are called *before* the `afm_stack is None` check, and `self.kymo_panel` is assigned immediately, so the branch that adds the panel to the layout (`if self.kymo_panel is None`) never runs.

## Steps to reproduce
1. Start the app.
2. Click *Kymograph analysis* before loading data.
3. Load data, send it, then click *Kymograph analysis* again.

## Expected
Message "Load and send an AFM stack first"; with data, the panel appears in the right panel.

## Actual
Without data: `TypeError: object of type 'NoneType' has no len()`. With data: the panel is created but never added to any layout (invisible).

## Effect on results
Usability only. The working kymograph path is via the drift panel.

## Notes
Tests: `tests/test_gui_smoke.py::test_main_window_kymo_without_stack`, `test_main_window_kymo_with_stack` (xfail).
