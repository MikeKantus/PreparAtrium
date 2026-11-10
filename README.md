# PreparAtrium

A small starter project for building a Python application.

## Quick start

```bash
python -m pytest
```

In MoviTrack, use **Palette** to change the colors of the original and masked
video previews. The **Video palette** selector in **Edit mask / profiles**
controls both image views and stays synchronized with MoviTrack. Palette changes
only affect display, not the underlying frames, masks, or analysis.

The particle-vector export saves a PNG and CSV using the source filename plus
`_particle_vectors` by default. It starts in the source folder unless a previous
particle-vector export folder has been remembered.

After computing a particle vector map, **Show particle skeletons** displays each
tracked particle's first and last detected skeleton over the panorama. Matching
colors and particle IDs identify the tracks, labels show their frame numbers,
and dots mark the sampled points used to calculate the vectors. A track can
start or end between the first and last video frames. Particle detection uses the
minimum skeleton length, minimum width and branching settings that were applied
with the mask in **Edit mask / profiles**. Branches are shown as dashed lines;
vectors follow sampled points on the main path. These detection settings are
preserved when saving and loading a masked video. Older masked videos without
settings use the editor defaults.

In AFM Loader, processing operations are added to the history only when
**Accept preview** is pressed. A new filter preview replaces an unaccepted
filter preview; accepted operations remain in the history. Removing lines can
be repeated and undone within a preview before accepting it.

In AFM Loader, **Load from > Video** opens AVI or MP4 files and lists their
frames for selection. It reads a same-named `_metadata.json` or `.json` sidecar;
without one, frame dimensions and playback FPS are taken from the video and a
calibration warning is shown. **Video calibration** lets you edit scan ranges,
FPS, line rate and channel. Video frames contain display intensities, not
recoverable physical heights; colour palettes, annotations and lossy compression
cannot be reversed. Measurements of video intensity are therefore in arbitrary
units, even when a metadata file is available.
