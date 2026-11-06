"""Particle vector map: net displacement of evenly spaced skeleton points of each particle."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from core.polymer_tools import detect_polymers_from_skeleton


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


def frame_particles(mask, n_points):
    """Skeleton points (y, x) of every particle in a binary mask, as (n_points, 2) arrays with length."""
    found = detect_polymers_from_skeleton(
        np.asarray(mask, dtype=bool), min_length_px=1, min_width_px=0, allow_branching=False)
    return [(resample_polyline(d["centerline"], n_points), d["length"]) for d in found]


def particle_vector_map(masks, n_points=3, progress=None):
    """Track every particle across frames and sum its per-step point displacements.

    Each particle is reduced to n_points skeleton points evenly spaced by arc length. Particles are
    matched between consecutive frames by centroid distance, and point k of one frame is paired with
    point k of the next (the order is flipped when that matches better). The vector of each point is
    the sum of its frame-to-frame displacements, so a particle that wanders and comes back gives ~0.

    Returns an (M, 5) float32 array of (particle_id, x, y, dx, dy); x, y in pixels is the point's first position.
    """
    tracks = []
    active = []
    for f, mask in enumerate(masks):
        particles = frame_particles(mask, n_points)
        matched = {}
        if particles and active:
            prev_c = np.array([tracks[t]["last"].mean(axis=0) for t in active])
            cur_c = np.array([p.mean(axis=0) for p, _ in particles])
            cost = np.hypot(*(prev_c[:, None, :] - cur_c[None, :, :]).transpose(2, 0, 1))
            for r, c in zip(*linear_sum_assignment(cost)):
                gate = max(10.0, 0.5 * particles[c][1])
                if cost[r, c] <= gate:
                    matched[c] = active[r]
        new_active = []
        for c, (pts, _) in enumerate(particles):
            if c in matched:
                tr = tracks[matched[c]]
                if (np.linalg.norm(pts[::-1] - tr["last"], axis=1).sum()
                        < np.linalg.norm(pts - tr["last"], axis=1).sum()):
                    pts = pts[::-1]
                tr["disp"] += pts - tr["last"]
                tr["last"] = pts
                tr["steps"] += 1
                new_active.append(matched[c])
            else:
                tracks.append({"start": pts.copy(), "last": pts, "disp": np.zeros_like(pts), "steps": 0})
                new_active.append(len(tracks) - 1)
        active = new_active
        if progress:
            progress(f + 1)

    rows = [np.column_stack((np.full(len(t["start"]), i + 1), t["start"][:, 1], t["start"][:, 0],
                             t["disp"][:, 1], t["disp"][:, 0]))
            for i, t in enumerate(tracks) if t["steps"] > 0]
    return np.vstack(rows).astype(np.float32) if rows else np.empty((0, 5), dtype=np.float32)
