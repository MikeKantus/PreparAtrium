# B19: Template 'despike' and 'smooth' steps ignore their saved parameters

**Severity:** Medium
**Area:** loader
**Labels:** bug, loader, medium
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** `gui/afm_loader.py`, `_apply_template`, lines 3362–3378
**Now:** `preparatrium/gui/loader/templates_panel.py` `TemplatesPanelMixin._apply_template`

## What happens
The `despike` and `smooth` branches read the current widget values (`spin_despike_*`, `combo_smooth`, `spin_smooth_*`) instead of the `params` stored in the template.

## Steps to reproduce
1. Save a template with *Smooth filter* (Gaussian, sigma 1).
2. Set the smoothing combo to *None*.
3. Apply the template.

## Expected
Gaussian smoothing with sigma 1, as stored.

## Actual
No smoothing (current combo value).

## Effect on results
**Changes results**: the same template gives different output depending on the panel state; processing is not reproducible from the saved template.

## Notes
Test: `test_template_smooth_uses_saved_parameters` (xfail). `plane_current` uses current settings by name, which is intended.
