"""Calibrated USD-camera geometry used by the host and the RGB-only agent."""

import math

import numpy as np


def project_point(camera, xyz):
    k, t = (np.asarray(camera[name], dtype=float) for name in ("intrinsic_matrix", "extrinsic_matrix"))
    x, y, z = t[:3, :3].T @ (np.asarray(xyz, dtype=float) - t[:3, 3])
    if z >= -1e-6:
        return None
    uv = [k[0, 2] + k[0, 0] * x / -z, k[1, 2] - k[1, 1] * y / -z]
    return [float(v) for v in uv]


def triangulate_n_views(views, *, max_reproj_px=6.0, min_angle_deg=4.0):
    """Intersect 2–12 calibrated rays. Reject poor baselines and mismatched pixels."""
    if not 2 <= len(views) <= 12:
        raise ValueError("Triangulation requires 2–12 views")
    origins, dirs, cameras, pixels = [], [], [], []
    for view in views:
        cam = view.get("camera", view)
        k, t = (np.asarray(cam[name], dtype=float) for name in ("intrinsic_matrix", "extrinsic_matrix"))
        pixel = np.asarray(view["uv"], dtype=float)
        if k.shape != (3, 3) or t.shape != (4, 4) or pixel.shape != (2,) or not all(np.isfinite(a).all() for a in (k, t, pixel)):
            raise ValueError("Invalid triangulation calibration or pixel")
        if min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError("Invalid focal length")
        u, v = pixel
        d = t[:3, :3] @ [(u - k[0, 2]) / k[0, 0], (k[1, 2] - v) / k[1, 1], -1.0]
        if np.linalg.norm(d) < 1e-8:
            raise ValueError("Degenerate camera transform")
        dirs.append(d / np.linalg.norm(d))
        origins.append(t[:3, 3])
        cameras.append(cam)
        pixels.append(pixel)
    angles = [
        math.degrees(math.acos(min(1.0, abs(float(a @ b)))))
        for i, a in enumerate(dirs) for b in dirs[i + 1:]
    ]
    best_angle = max(angles)
    projectors = [np.eye(3) - np.outer(d, d) for d in dirs]
    a = sum(projectors)
    b = sum(p @ o for p, o in zip(projectors, origins))
    xyz = np.linalg.lstsq(a, b, rcond=None)[0]
    uv = [project_point(cam, xyz) for cam in cameras]
    err = [math.dist(c, p) if c is not None else None for c, p in zip(uv, pixels)]
    max_err = max(err) if all(e is not None for e in err) else None
    forward = all(float((xyz - o) @ d) > 0 for o, d in zip(origins, dirs))
    ok = best_angle >= min_angle_deg and forward and max_err is not None and max_err <= max_reproj_px
    return {
        "gated_ok": ok, "xyz": xyz.round(5).tolist() if forward and best_angle >= min_angle_deg else None,
        "ray_angle_deg": round(best_angle, 3), "pairwise_ray_angles_deg": [round(v, 3) for v in angles],
        "reprojected_uv": uv, "reproj_err_px": [round(e, 3) if e is not None else None for e in err],
        "max_reproj_err_px": round(max_err, 3) if max_err is not None else None,
        "ray_distance_mm": [round(float(np.linalg.norm(p @ (xyz - o))) * 1000, 2)
                            for p, o in zip(projectors, origins)],
    }


def parallel_slot_pose(centers, *, endpoints=None):
    """Compute jaw-opening yaw from two adjacent parallel slots in world XY."""
    a, b = np.asarray(centers, dtype=float)
    across = b - a
    separation = float(np.linalg.norm(across[:2]))
    if not .015 <= separation <= .15 or abs(across[2]) > .02:
        return {"ok": False, "reason": "inconsistent_slot_centers"}

    def yaw(axis):
        return (math.degrees(math.atan2(axis[1], axis[0])) + 90) % 180 - 90

    parallel = np.array([-across[1], across[0]])
    if endpoints is not None:
        c, d = np.asarray(endpoints, dtype=float)
        end_axis = (d - c)[:2]
        length = float(np.linalg.norm(end_axis))
        if length < .02 or abs(float((end_axis @ across[:2]) / (separation * length))) > math.sin(math.radians(18)):
            return {"ok": False, "reason": "slot_edges_not_parallel"}
        parallel = end_axis
        across = np.array([parallel[1], -parallel[0]])
    return {"ok": True, "jaw_yaw_deg": round(yaw(across), 2), "slot_long_axis_deg": round(yaw(parallel), 2),
            "slot_centers_xyz": [a.tolist(), b.tolist()], "slot_separation_mm": round(separation * 1000, 2)}
