# B15: pip install runs on every launch

**Severity:** Low
**Area:** setup
**Labels:** bug, setup, low
**Status:** Fixed in reorganization step 3.1 (commit "Clean up: archive unused code, tidy requirements, no pip install on launch")
**Where (original code, `main` at 12493ee):** `run_preparatrium.py`, `run_analyticum.py` (`ensure_dependencies`)
**Now:** fixed in step 3.1: no `ensure_dependencies` any more

## What happens
Each start runs `pip install -r Requirements.txt` (and clears the terminal).

## Steps to reproduce
1. `python run_preparatrium.py`

## Expected
Start without network access or package changes.

## Actual
Slow start; needs network; can change installed versions silently.

## Effect on results
Reproducibility of results across sessions.

## Notes
Allowed to fix in this round (reorganization step 1).
