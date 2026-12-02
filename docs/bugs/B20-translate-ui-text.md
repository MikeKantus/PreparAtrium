# B20: Translate UI text: status messages and the polymer detection dialog are in Spanish

**Severity:** Low
**Area:** loader, kymograph
**Labels:** bug, loader, kymograph, low
**Status:** Open, not fixed (found during reorganization, 2026-11-26)
**Where (original code, `main` at 12493ee):** `gui/afm_loader.py` lines 1637, 2472, 2475 (status messages); `gui/polymer_dialog.py` (whole dialog)
**Now:** `preparatrium/gui/loader/file_selection.py` `FileSelectionMixin.on_list_selection_changed`, `_on_toggle_mixed_sizes`; `preparatrium/gui/polymers/polymer_dialog.py` `PolymerDetectionDialog`

## What happens
Part of the user interface is in Spanish while the rest is English. Comments and docstrings are translated in
reorganization step 3.11; the texts the user sees were deliberately left unchanged. Complete list:

**Loader (status line):**
- "Modo estricto: no se encontraron imágenes con el mismo tamaño."
- "Modo tamaños mixtos: selección múltiple desactivada"
- "Modo estricto: selección múltiple activada"

**Kymograph → polymer detection dialog (`PolymerDetectionDialog`):**
- Window title "Detección de Polímeros y Filtros"; group "Parámetros de Filtro y Segmentación"
- Labels "Filtro Gaussiano (σ):", "Método de Umbral:", "Sensibilidad:", "Tamaño Mínimo (px):", "Elongación Mínima (L/W):"
- Tooltips "Desviación estándar (σ) del filtro Gaussiano para suavizar ruido antes del umbralizado.",
  "Método para calcular el umbral de binarización.", "Factor de sensibilidad. Valores más altos detectan más estructuras.",
  "Área mínima en píxeles para considerar una región como polímero.", "Relación mínima de elongación (Eje Mayor / Eje Menor)."
- Check box "Previsualizar en tiempo real en el video"
- Status "Polímeros detectados: N", "Error en detección: …"
- Button "Extraer quimogramas de polímeros detectados" with tooltip "Añade los polímeros detectados como líneas de quimograma a la lista."
- Buttons "Aplicar", "Cancelar"
- Threshold method entry **"Percentil"** (see the warning below)

## Steps to reproduce
1. Loader: toggle *Allow mixed sizes*, or select files of different sizes in strict mode.
2. Kymograph panel → *Detect polymers*: the dialog opens in Spanish.

## Expected
English text.

## Actual
Spanish text.

## Effect on results
Usability only, **but** when translating: the method entry "Percentil" is not only a label. Its text is passed as
`threshold_method` to `preparatrium/core/kymograph/polymer_detection.py` `detect_polymers`, which checks
`if threshold_method == "Percentil"` and otherwise uses Otsu. Renaming the entry to "Percentile" without changing
that comparison would silently switch every percentile detection to Otsu.

## Notes
UI text was deliberately not changed during the reorganization.
