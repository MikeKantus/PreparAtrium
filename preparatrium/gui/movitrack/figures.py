"""Matplotlib figures of the MoviTrack window: result map beside the panoramic image, particle skeletons.

Moved from preparatrium/gui/movitrack/movitrack_window.py during the reorganization (code unchanged).
"""
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import hsv_to_rgb
from matplotlib.figure import Figure


def _new_figure(pano=None, below=False):
    """Figure with the panoramic image beside (or below) the returned axes (result map)."""
    if below:
        fig = Figure(figsize=(5, 10), dpi=200)
        FigureCanvasAgg(fig)
        ax, ax_pano = fig.subplots(2, 1)
    else:
        fig = Figure(figsize=(10, 5), dpi=200)
        FigureCanvasAgg(fig)
        ax_pano, ax = fig.subplots(1, 2)
    if pano is not None:
        ax_pano.imshow(pano, cmap="gray")
    ax_pano.set_title("Panoramic image")
    return fig, ax


def _particle_skeleton_figure(tracks, background):
    fig = Figure(figsize=(10, 5))
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    colors = hsv_to_rgb(np.column_stack((
        np.arange(len(tracks)) / len(tracks),
        np.full(len(tracks), 0.85), np.ones(len(tracks)))))
    for ax, title in zip(axes, ("First skeleton per track", "Last skeleton per track")):
        ax.imshow(background, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
    for track, color in zip(tracks, colors):
        for ax, skeleton, points, frame, branches in (
                (axes[0], track.first_skeleton, track.first_points, track.first_frame, track.first_branches),
                (axes[1], track.last_skeleton, track.last_points, track.last_frame, track.last_branches)):
            ax.plot(skeleton[:, 1], skeleton[:, 0], color=color, linewidth=2)
            for branch in branches:
                ax.plot(branch[:, 1], branch[:, 0], color=color, linewidth=1.5, linestyle="--")
            ax.plot(points[:, 1], points[:, 0], "o", color=color, markersize=4)
            ax.annotate(f"{track.particle_id} (frame {frame})",
                        (skeleton[0, 1], skeleton[0, 0]), color=color, fontsize=8,
                        bbox={"facecolor": "black", "alpha": 0.65, "edgecolor": "none", "pad": 1})
    fig.tight_layout()
    return fig
