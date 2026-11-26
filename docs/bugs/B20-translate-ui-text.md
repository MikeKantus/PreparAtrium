# B20: Translate UI text: some status messages are in Spanish

**Severity:** Low
**Area:** loader
**Labels:** bug, loader, low
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where:** `gui/afm_loader.py` lines 1637, 2472, 2475 (status messages); comments/docstrings in Spanish are translated in reorganization step 11

## What happens
Some user-visible messages are Spanish while the rest of the UI is English: "Modo estricto: no se encontraron imágenes con el mismo tamaño.", "Modo tamaños mixtos: selección múltiple desactivada", "Modo estricto: selección múltiple activada".

## Steps to reproduce
1. Toggle *Allow mixed sizes*.

## Expected
English message.

## Actual
Spanish message.

## Effect on results
Usability only.

## Notes
UI text was deliberately not changed during the reorganization.
