"""Particle vector map: net displacement of evenly spaced skeleton points of each particle."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from preparatrium.core.polymers.skeleton import detect_polymers_from_skeleton


def resample_polyline(points, n):
    """n points evenly spaced by arc length along an ordered (N, 2) polyline."""
    pts = np.asarray(points, dtype=float)
    if n == 1:
        return pts[len(pts) // 2][None]
    if len(pts) == 1:
        return np.repeat(pts, n, axis=0)
    arc = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    if arc[-1] == 0:
        return np.repeat(pts[:1], n, axis=0)
    t = np.linspace(0.0, arc[-1], n)
    return np.column_stack([np.interp(t, arc, pts[:, 0]), np.interp(t, arc, pts[:, 1])])


@dataclass(frozen=True)
class SkeletonDetectionParams:
    min_length_px: int = 50
    min_width_px: int = 2
    allow_branching: bool = True


@dataclass(frozen=True)
class ParticleTrack:
    particle_id: int
    first_frame: int
    last_frame: int
    first_skeleton: np.ndarray
    last_skeleton: np.ndarray
    first_points: np.ndarray
    last_points: np.ndarray
    first_branches: tuple
    last_branches: tuple


def _frame_particle_details(mask, n_points, params):
    found = detect_polymers_from_skeleton(
        np.asarray(mask, dtype=bool), min_length_px=params.min_length_px,
        min_width_px=params.min_width_px, allow_branching=params.allow_branching)
    return [(resample_polyline(d["centerline"], n_points), d["length"],
             np.asarray(d["centerline"], dtype=float).copy(),
             tuple(np.asarray(branch, dtype=float).copy() for branch in d["branches"])) for d in found]


def frame_particles(mask, n_points, params=None):
    """Skeleton points (y, x) of every particle in a binary mask, as (n_points, 2) arrays with length."""
    return [(points, length) for points, length, _, _ in
            _frame_particle_details(mask, n_points, params or SkeletonDetectionParams())]


def particle_vector_map(masks, n_points=3, progress=None, *, params=None):
    """Track every particle across frames and sum its per-step point displacements.

    Each particle is reduced to n_points skeleton points evenly spaced by arc length. Particles are
    matched between consecutive frames by centroid distance, and point k of one frame is paired with
    point k of the next (the order is flipped when that matches better). The vector of each point is
    the sum of its frame-to-frame displacements, so a particle that wanders and comes back gives ~0.

    Returns an (M, 5) float32 array of (particle_id, x, y, dx, dy); x, y in pixels is the point's first position.
    """
    return particle_vector_map_with_tracks(masks, n_points, progress, params=params)[0]


def particle_vector_map_with_tracks(masks, n_points=3, progress=None, *, params=None):
    """Return vector rows and the actual first and last skeletons for each matched track."""
    tracks = []
    params = params or SkeletonDetectionParams()
    active = []
    for f, mask in enumerate(masks):
        particles = _frame_particle_details(mask, n_points, params)
        matched = {}
        if particles and active:
            prev_c = np.array([tracks[t]["last"].mean(axis=0) for t in active])
            cur_c = np.array([p.mean(axis=0) for p, _, _, _ in particles])
            cost = np.hypot(*(prev_c[:, None, :] - cur_c[None, :, :]).transpose(2, 0, 1))
            for r, c in zip(*linear_sum_assignment(cost)):
                gate = max(10.0, 0.5 * particles[c][1])
                if cost[r, c] <= gate:
                    matched[c] = active[r]
        new_active = []
        for c, (pts, _, skeleton, branches) in enumerate(particles):
            if c in matched:
                tr = tracks[matched[c]]
                if (np.linalg.norm(pts[::-1] - tr["last"], axis=1).sum()
                        < np.linalg.norm(pts - tr["last"], axis=1).sum()):
                    pts = pts[::-1]
                    skeleton = skeleton[::-1]
                tr["disp"] += pts - tr["last"]
                tr["last"] = pts
                tr["last_skeleton"] = skeleton
                tr["last_branches"] = branches
                tr["last_frame"] = f
                tr["steps"] += 1
                new_active.append(matched[c])
            else:
                tracks.append({"start": pts.copy(), "last": pts, "disp": np.zeros_like(pts), "steps": 0,
                               "first_skeleton": skeleton, "last_skeleton": skeleton,
                               "first_branches": branches, "last_branches": branches,
                               "first_frame": f, "last_frame": f})
                new_active.append(len(tracks) - 1)
        active = new_active
        if progress:
            progress(f + 1)

    rows = [np.column_stack((np.full(len(t["start"]), i + 1), t["start"][:, 1], t["start"][:, 0],
                             t["disp"][:, 1], t["disp"][:, 0]))
            for i, t in enumerate(tracks) if t["steps"] > 0]
    vectors = np.vstack(rows).astype(np.float32) if rows else np.empty((0, 5), dtype=np.float32)
    snapshots = [
        ParticleTrack(i + 1, t["first_frame"], t["last_frame"],
                      t["first_skeleton"].copy(), t["last_skeleton"].copy(),
                      t["start"].copy(), t["last"].copy(),
                      tuple(b.copy() for b in t["first_branches"]),
                      tuple(b.copy() for b in t["last_branches"]))
        for i, t in enumerate(tracks) if t["steps"] > 0
    ]
    return vectors, snapshots
