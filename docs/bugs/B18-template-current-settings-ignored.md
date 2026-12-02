# B18: Template operations 'Despike (current settings)' and 'Smooth (current settings)' are silently ignored

**Severity:** Medium
**Area:** loader
**Labels:** bug, loader, medium
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** `gui/afm_loader.py`: offered in `template_operations` (lines 940–942), missing in `_apply_template` (3348–3425)
**Now:** `preparatrium/gui/loader/templates_panel.py` `TemplatesPanelMixin._apply_template`

## What happens
`despike_current` and `smooth_current` can be added to a template but `_apply_template` has no branch for them, so they do nothing. The example template `Templates/Template_Operations.json` ends with `despike_current`, which is therefore skipped, while the history says the template was applied.

## Steps to reproduce
1. Load data.
2. Apply the example template, or a template containing *Despike (current settings)*.

## Expected
The despike step is applied.

## Actual
The stack is unchanged by that step; no message.

## Effect on results
**Changes results** of every template that uses these steps.

## Notes
Test: `test_current_settings_template_ops_change_stack` (xfail).
