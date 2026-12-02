"""Zero-dependency client for the host-side non-privileged perception gateway (/perception.sock)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

try:
    from robot_rpc import PerceptionClient
    from view_geometry import parallel_slot_pose, project_point, triangulate_n_views
except ImportError:
    from robodojo_rua.bridge.rpc import PerceptionClient
    from robodojo_rua.agent.workspace_template.view_geometry import parallel_slot_pose, project_point, triangulate_n_views

RUN_DIR = Path(__file__).resolve().parent
_ENV = json.loads((RUN_DIR / ".robot_env.json").read_text()) if (RUN_DIR / ".robot_env.json").is_file() else {}
PERCEPTION_SOCK = _ENV.get("perception_socket")
_CLIENT = PerceptionClient(PERCEPTION_SOCK) if PERCEPTION_SOCK else None


def available() -> bool:
    return bool(PERCEPTION_SOCK) and Path(PERCEPTION_SOCK).is_socket()


def _call(operation: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    if not available():
        raise RuntimeError("Perception gateway is not enabled in this session")
    return _CLIENT.call(operation, params=params or {})


def ping() -> dict[str, Any]:
    return _call("ping")


def scene() -> dict:
    return _call("scene")


def upsert_box(id_, center_xyz, size_xyz, *, yaw_deg=0):
    return _call("upsert_box", dict(id=id_, center_xyz=list(center_xyz), size_xyz=list(size_xyz), yaw_deg=yaw_deg))


def upsert_rod(id_, p0, p1, radius_m):
    return _call("upsert_rod", dict(id=id_, p0=list(p0), p1=list(p1), radius_m=radius_m))


def upsert_points(id_, points_xyz, *, padding_m=.008):
    return _call("upsert_points", dict(id=id_, points_xyz=[list(p) for p in points_xyz], padding_m=padding_m))


def exclude(id_, enabled=True):
    return _call("exclude", dict(id=id_, enabled=enabled))


def remove_manual(ids):
    return _call("remove_manual", dict(ids=list(ids)))


def segment(
    frame: str,
    queries: str | Sequence[str],
    *,
    camera: dict[str, Any] | None = None,
    aux_views: Sequence[dict[str, Any]] | None = None,
    box_threshold: float = 0.22,
    text_threshold: float = 0.20,
    save_overlay: str | None = None,
    depth_hint: bool = True,
    observation_id: int | None = None,
    as_obstacles: bool = False,
) -> dict[str, Any]:
    return _call(
        "segment",
        {
            "frame": frame,
            "queries": list(queries) if not isinstance(queries, str) else queries,
            "camera": camera,
            "aux_views": list(aux_views) if aux_views else None,
            "box_threshold": float(box_threshold),
            "text_threshold": float(text_threshold),
            "save_overlay": save_overlay,
            "depth_hint": depth_hint,
            "observation_id": observation_id,
            "as_obstacles": as_obstacles,
        },
    )


def segment_points(
    frame: str,
    points_uv: Sequence[Sequence[float]],
    *,
    camera: dict[str, Any] | None = None,
    aux_views: Sequence[dict[str, Any]] | None = None,
    save_overlay: str | bool | None = None,
    depth_hint: bool = True,
) -> dict[str, Any]:
    return _call(
        "segment_points",
        {
            "frame": frame,
            "points_uv": [[float(p[0]), float(p[1])] for p in points_uv],
            "camera": camera,
            "aux_views": list(aux_views) if aux_views else None,
            "save_overlay": save_overlay,
            "depth_hint": bool(depth_hint),
        },
    )


def depth_3d(
    frame: str,
    points_uv: Sequence[Sequence[float]],
    *,
    camera: dict[str, Any],
    aux_views: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return _call(
        "depth_3d",
        {
            "frame": frame,
            "points_uv": [[float(p[0]), float(p[1])] for p in points_uv],
            "camera": camera,
            "aux_views": list(aux_views) if aux_views else None,
        },
    )


def query_points(
    frame: str,
    points_uv: Sequence[Sequence[float]],
    *,
    camera: dict[str, Any],
    aux_views: Sequence[dict[str, Any]] | None = None,
    save_overlay: str | None = None,
    **kwargs,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "frame": frame,
        "points_uv": [[float(p[0]), float(p[1])] for p in points_uv],
        "camera": camera,
        "aux_views": list(aux_views) if aux_views else None,
        "save_overlay": save_overlay,
    }
    payload.update({k: v for k, v in kwargs.items() if v is not None})
    return _call("query_points", payload)


def triangulate(
    uv_a: Sequence[float],
    cam_a: dict[str, Any],
    uv_b: Sequence[float],
    cam_b: dict[str, Any],
    *,
    max_reproj_px: float = 8.0,
) -> dict[str, Any]:
    return _call(
        "triangulate",
        {
            "obs_a": {
                "uv": [float(uv_a[0]), float(uv_a[1])],
                "intrinsic_matrix": cam_a["intrinsic_matrix"],
                "extrinsic_matrix": cam_a["extrinsic_matrix"],
            },
            "obs_b": {
                "uv": [float(uv_b[0]), float(uv_b[1])],
                "intrinsic_matrix": cam_b["intrinsic_matrix"],
                "extrinsic_matrix": cam_b["extrinsic_matrix"],
            },
            "max_reproj_px": float(max_reproj_px),
        },
    )


def visual_diff(
    before_frame: str,
    after_frame: str,
    *,
    roi_xyxy: Sequence[float] | None = None,
    pixel_threshold: float = 18.0,
    save_overlay: str | None = None,
) -> dict[str, Any]:
    return _call(
        "visual_diff",
        {
            "before_frame": before_frame,
            "after_frame": after_frame,
            "roi_xyxy": [float(v) for v in roi_xyxy] if roi_xyxy is not None else None,
            "pixel_threshold": float(pixel_threshold),
            "save_overlay": save_overlay,
        },
    )


def overlay_candidates(
    frame: str,
    candidates: Sequence[dict[str, Any]],
    *,
    save_overlay: str | None = None,
) -> dict[str, Any]:
    return _call(
        "overlay_candidates",
        {
            "frame": frame,
            "candidates": list(candidates),
            "save_overlay": save_overlay,
        },
    )


def measure_container(
    frame: str,
    *,
    query: str = "cardboard box",
    camera: dict[str, Any],
    aux_views: Sequence[dict[str, Any]] | None = None,
    safe_margin_m: float = 0.028,
    box_threshold: float = 0.20,
    save_overlay: str | None = None,
) -> dict[str, Any]:
    return _call(
        "measure_container",
        {
            "frame": frame,
            "query": query,
            "camera": camera,
            "aux_views": list(aux_views) if aux_views else None,
            "safe_margin_m": float(safe_margin_m),
            "box_threshold": float(box_threshold),
            "save_overlay": save_overlay,
        },
    )


def measure_rims(
    frame: str,
    *,
    query: str = "bowl",
    camera: dict[str, Any],
    box_threshold: float = 0.25,
    save_overlay: str | None = None,
) -> dict[str, Any]:
    return _call(
        "measure_rims",
        {
            "frame": frame,
            "query": query,
            "camera": camera,
            "box_threshold": float(box_threshold),
            "save_overlay": save_overlay,
        },
    )


def measure_physical_size(
    frame: str,
    *,
    query: str | Sequence[str] = "object",
    camera: dict[str, Any],
    aux_views: Sequence[dict[str, Any]] | None = None,
    box_threshold: float = 0.22,
    save_overlay: str | None = None,
) -> dict[str, Any]:
    return _call(
        "measure_physical_size",
        {
            "frame": frame,
            "query": list(query) if not isinstance(query, str) else query,
            "camera": camera,
            "aux_views": list(aux_views) if aux_views else None,
            "box_threshold": float(box_threshold),
            "save_overlay": save_overlay,
        },
    )


def _draw_image(image, out, fallback):
    import cv2
    folder = RUN_DIR / "_perception"
    folder.mkdir(exist_ok=True)
    name = Path(out or fallback).name
    if not name.lower().endswith((".jpg", ".jpeg", ".png")):
        name += ".jpg"
    path = folder / name
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot write {path}")
    return str(path)


def annotate_3d_on_cameras(obs, waypoints_3d=None, scene=None, *, targets=None,
                           show="head left_wrist right_wrist", out_prefix="preview"):
    """Draw preview TCP paths, targets and registered geometry on calibrated RGB frames."""
    import cv2
    import numpy as np

    preview_paths = waypoints_3d or {}
    colors = {"left": (255, 210, 0), "right": (0, 170, 255)}
    items = (scene or {}).get("obstacles", [])
    cameras = {"head": (obs["frame"], obs["camera"])}
    for arm, path in obs.get("wrist_frames", {}).items():
        calibration = obs["camera"].get("wrist_cameras", {}).get(arm)
        if calibration:
            cameras[f"{arm}_wrist"] = path, calibration
    result = {}
    aliases = {"top": "head", "left": "left_wrist", "right": "right_wrist"}
    for view in show.split() if isinstance(show, str) else show:
        view = aliases.get(view, view)
        if view not in cameras:
            continue
        path, cam = cameras[view]
        image = cv2.imread(str(path))
        if image is None:
            raise OSError(f"Cannot read {path}")

        def draw_line(a, b, color, width=2):
            uv = [project_point(cam, p) for p in (a, b)]
            if all(v is not None and max(abs(x) for x in v) < 100000 for v in uv):
                p0, p1 = (tuple(int(round(x)) for x in v) for v in uv)
                cv2.line(image, p0, p1, color, width, cv2.LINE_AA)

        def cross(point, color, label):
            uv = project_point(cam, point)
            if uv and 0 <= uv[0] < image.shape[1] and 0 <= uv[1] < image.shape[0]:
                center = tuple(int(round(x)) for x in uv)
                cv2.drawMarker(image, center, color, cv2.MARKER_CROSS, 15, 2)
                cv2.putText(image, label, (center[0] + 6, center[1] - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1, cv2.LINE_AA)

        for arm, points in preview_paths.items():
            color = colors.get(arm, (255, 255, 0))
            for a, b in zip(points, points[1:]):
                draw_line(a, b, color)
            if points:
                cross(points[-1], color, f"{arm} TCP")
        for id_, point in (targets or {}).items():
            cross(point[:3], (0, 255, 25), str(id_))
            if len(point) == 7:
                try:
                    from arx5_kinematics import quat_to_rot
                except ImportError:
                    from robodojo_rua.agent.workspace_template.arx5_kinematics import quat_to_rot
                origin = np.asarray(point[:3])
                for axis, color in zip(quat_to_rot(point[3:]).T, ((0, 0, 255), (0, 255, 0), (255, 0, 0))):
                    draw_line(origin, origin + .025 * axis, color)
        for obj in items:
            color = (215, 120, 255)
            if obj["kind"] == "box":
                half = np.asarray(obj["size_xyz"]) * .5
                theta = np.deg2rad(obj.get("yaw_deg", 0))
                c, sn = np.cos(theta), np.sin(theta)
                rot = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])
                corners = [np.asarray(obj["center_xyz"]) + rot @ (half * [x, y, z])
                           for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
                for i, a in enumerate(corners):
                    for bit in (1, 2, 4):
                        if not i & bit:
                            draw_line(a, corners[i | bit], color, 1)
                cross(obj["center_xyz"], color, obj["id"])
            else:
                draw_line(obj["p0"], obj["p1"], color, 3)
                cross(obj["p1"], color, obj["id"])
        result[view] = _draw_image(image, f"{out_prefix}_{obs.get('step', 0):04d}_{view}.jpg", None)
    return result


def zoom_crop_with_grid(frame, uv, *, width=96, height=96, scale=4, grid_px=10, out=None):
    """Magnify a camera patch with labels in the original pixel coordinates."""
    import cv2

    image = cv2.imread(str(frame))
    if image is None:
        raise OSError(f"Cannot read {frame}")
    w, h, scale, spacing = int(width), int(height), int(scale), int(grid_px)
    if w < 5 or h < 5 or not 1 <= scale <= 12 or spacing < 2:
        raise ValueError("Invalid crop geometry")
    u, v = (int(round(x)) for x in uv)
    x0, y0 = max(0, u - w // 2), max(0, v - h // 2)
    x1, y1 = min(image.shape[1], u + (w + 1) // 2), min(image.shape[0], v + (h + 1) // 2)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Crop is outside the image")
    crop = cv2.resize(image[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    color = (65, 210, 95)
    for s in range(((x0 + spacing - 1) // spacing) * spacing, x1, spacing):
        x = (s - x0) * scale
        cv2.line(crop, (x, 0), (x, crop.shape[0]), color, 1)
        cv2.putText(crop, str(s), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, .36, color, 1)
    for s in range(((y0 + spacing - 1) // spacing) * spacing, y1, spacing):
        y = (s - y0) * scale
        cv2.line(crop, (0, y), (crop.shape[1], y), color, 1)
        cv2.putText(crop, str(s), (2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, .36, color, 1)
    return {"overlay_path": _draw_image(crop, out, f"zoom_{Path(frame).stem}_{u}_{v}.jpg"),
            "roi_xyxy": [x0, y0, x1, y1], "scale": scale}
