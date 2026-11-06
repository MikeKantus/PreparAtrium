# MoviTrack Button Layout Reorganization

## Summary of Changes

The MoviTrack interface buttons have been reorganized into two compact horizontal overlays to maximize video display area.

## Layout Changes

### BEFORE
```
Grid Layout (4 rows × 2 columns):
Row 0, Col 0: Heatmap           | Row 0, Col 1: Heatmap (masked)
Row 1, Col 0: Vector field      | Row 1, Col 1: Vector field (masked)
Row 2, Col 0: Export heatmap (CSV) | Row 2, Col 1: Export vector field (CSV)
Row 3, Col 0: Export heatmap (PNG) | Row 3, Col 1: Export vector field (PNG)
Row 4, Col 0-1: Panoramic image below [checkbox]
Row 5, Col 0-1: Particle vector map | Points per particle: [spinner]
```

### AFTER
```
Row 0 - "Tools" Overlay (horizontal):
[Heatmap] [Heatmap (masked)] [Vector field] [Vector field (masked)] 
[Particle vector map] Points per particle: [spinner] [Panoramic image below]

Row 1 - "Export" Overlay (horizontal):
[Export heatmap] [Export vector field] [Export particle vectors] [stretch]
```

## Key Improvements

1. **Compact Layout**: All tools are now in single horizontal rows instead of taking up multiple grid rows
2. **Space Efficiency**: Video display area is significantly larger
3. **Better Organization**: Computation buttons (Tools) and export buttons are clearly separated
4. **Combined Exports**: Export buttons now save both PNG and CSV formats simultaneously:
   - **Export heatmap** → saves `.png` + `.csv`
   - **Export vector field** → saves `.png` + `.csv`
   - **Export particle vectors** → saves `.png` + `.csv`

## Implementation Details

### New Methods
- `export_heatmap_combined()` - Exports heatmap as PNG + CSV
- `export_vectors_combined()` - Exports vector field as PNG + CSV
- `export_particle_vectors_combined()` - Exports particle vectors as PNG + CSV

### Button Changes
| Before | After |
|--------|-------|
| "Export heatmap (PNG)" | "Export heatmap" |
| "Export heatmap (CSV)" | (removed - combined) |
| "Export vector field (CSV)" | "Export vector field" |
| "Export vector field (PNG)" | (removed - combined) |
| (none) | "Export particle vectors" |

### Smart Export Button Management
- Only **"Export vector field"** button is enabled after computing vector field
- Only **"Export particle vectors"** button is enabled after computing particle vectors
- **"Export heatmap"** button is enabled after computing any heatmap

## File Changes
- **Modified**: `gui/movitrack_window.py`
  - Added `import os`
  - Added `current_vector_type` tracking variable
  - Reorganized button layout into two horizontal overlays
  - Created three new combined export methods
  - Updated button connections
  - Smart button enable/disable logic

## User Experience

### Before
Users had to:
1. Compute heatmap
2. Click "Export heatmap (PNG)" → select path
3. Click "Export heatmap (CSV)" → select path again

### After
Users only need to:
1. Compute heatmap
2. Click "Export heatmap" → select path once → both PNG and CSV are saved

This significantly reduces clicks and dialog interactions while keeping videos larger on screen.
