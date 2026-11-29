"""Pre-installed, strictly non-privileged ARX X5 manipulation library for all 11 RoboDojo tasks.

All actions go exclusively through `robotctl` on the episode's command socket.
No ground-truth object poses, labels, or live task scores are read or exposed.

Primitive families:
  - Optics & geometry: project, pixel_of, down_quat, tilt_quat, orient_quat, side_quat,
                       jaw_center, flange_for_jaw
  - Low-level control: observe, step_action, reach, reach_both, move_jaw, dual_move_jaws,
                       set_gripper, lift_clear, park, return_home
  - Pick & place:      pick, pick_world, place_world, place_at_pixel,
                       place_in_bin, place_in_bin_world, stage_drop
  - Precision/tool:    insert_vertical, slide_and_release, push_stroke, press_down,
                       strike_points, bimanual_sweep
  - Visual helpers:    grid, crop, collage
"""

from __future__ import annotations

from functools import wraps
import json
import math
from pathlib import Path
import subprocess
from typing import Iterable, Sequence

import cv2
import numpy as np

try:
    import perception_tools as _pt
except ImportError:
    _pt = None


RUN_DIR = Path(__file__).resolve().parent
_ENV = json.loads((RUN_DIR / ".robot_env.json").read_text())
CTL = _ENV["robotctl"]
SOCK = _ENV["socket"]

_INITIAL = json.loads((RUN_DIR / "initial-state.json").read_text())
K = np.asarray(_INITIAL["camera"]["intrinsic_matrix"], dtype=float)
T = np.asarray(_INITIAL["camera"]["extrinsic_matrix"], dtype=float)
TABLE_Z = float(_INITIAL["camera"].get("table_surface_z", 0.765))
HOME_ROBOT = _INITIAL["initial_robot"]
JAW_OFFSET_M = 0.1501

_LAST_STATE: dict | None = None
_OBSTACLES: dict[str, dict] = {}


def clear_obstacles() -> None:
    """Clear all registered 3D obstacle keep-out zones."""
    _OBSTACLES.clear()


def add_obstacle(
    name: str,
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    top_z: float,
    *,
    margin: float = 0.055,
) -> dict:
    """Register a 3D keep-out box (world meters) that transit motions automatically climb over or route around."""
    box = {
        "name": str(name),
        "x_min": float(min(x_min, x_max)) - float(margin),
        "y_min": float(min(y_min, y_max)) - float(margin),
        "x_max": float(max(x_min, x_max)) + float(margin),
        "y_max": float(max(y_min, y_max)) + float(margin),
        "top_z": float(top_z),
    }
    _OBSTACLES[str(name)] = box
    return box


def register_obstacle_from_detection(
    det: dict,
    *,
    name: str = "box",
    margin: float = 0.065,
    extra_z: float = 0.06,
) -> dict:
    """Register a keep-out zone directly from a non-privileged rt.segment() detection dict."""
    cx, cy = float(det["center_xyz"][0]), float(det["center_xyz"][1])
    sx, sy = det.get("size_xy_m", [0.16, 0.24])
    # Conservative axis-aligned half-extents accounting for object yaw
    ang = math.radians(float(det.get("long_axis_yaw_deg", 0.0)))
    ca, sa = abs(math.cos(ang)), abs(math.sin(ang))
    hx = 0.5 * (float(sy) * ca + float(sx) * sa)
    hy = 0.5 * (float(sy) * sa + float(sx) * ca)
    top_z = float(det.get("top_xyz", [cx, cy, TABLE_Z + 0.12])[2]) + float(extra_z)
    return add_obstacle(name, cx - hx, cy - hy, cx + hx, cy + hy, top_z, margin=margin)


def _seg_hits_rect(ax: float, ay: float, bx: float, by: float, r: dict) -> bool:
    """Liang-Barsky segment vs axis-aligned rectangle intersection test."""
    dx, dy = bx - ax, by - ay
    p = (-dx, dx, -dy, dy)
    q = (ax - r["x_min"], r["x_max"] - ax, ay - r["y_min"], r["y_max"] - ay)
    u1, u2 = 0.0, 1.0
    for pi, qi in zip(p, q):
        if abs(pi) < 1e-12:
            if qi < 0.0:
                return False
        else:
            t = qi / pi
            if pi < 0.0:
                if t > u2:
                    return False
                u1 = max(u1, t)
            else:
                if t < u1:
                    return False
                u2 = min(u2, t)
    return u1 <= u2


def _point_in_rect(x: float, y: float, r: dict) -> bool:
    return r["x_min"] <= x <= r["x_max"] and r["y_min"] <= y <= r["y_max"]


def _detour_waypoints(sx: float, sy: float, ex: float, ey: float, transit_z: float) -> list[tuple[float, float]]:
    """Return intermediate XY waypoints that route around any registered obstacle taller than transit_z."""
    if not _OBSTACLES:
        return []
    blocking = [
        r for r in _OBSTACLES.values()
        if r["top_z"] > transit_z - 0.015
        and _seg_hits_rect(sx, sy, ex, ey, r)
        and not _point_in_rect(sx, sy, r)
        and not _point_in_rect(ex, ey, r)
    ]
    if not blocking:
        return []
    r = blocking[0]
    pad = 0.015
    # Prefer front (-Y) corridor first since robot arms sit at negative Y, else shortest clear corner route
    candidates = [
        [(sx, r["y_min"] - pad), (ex, r["y_min"] - pad)],
        [(r["x_min"] - pad, sy), (r["x_min"] - pad, ey)],
        [(r["x_max"] + pad, sy), (r["x_max"] + pad, ey)],
        [(sx, r["y_max"] + pad), (ex, r["y_max"] + pad)],
    ]
    best_path = None
    best_len = float("inf")
    for idx, path in enumerate(candidates):
        pts = [(sx, sy), *path, (ex, ey)]
        if any(_seg_hits_rect(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], r) for i in range(len(pts) - 1)):
            continue
        # Keep waypoints inside reasonable tabletop workspace
        if any(abs(px) > 0.55 or py < -0.36 or py > 0.28 for px, py in path):
            continue
        length = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))
        # Prefer the front (-Y) corridor closer to the robot base over reaching behind (+Y) the obstacle
        cost = length + (0.25 if idx == 3 else 0.0)
        if cost < best_len:
            best_len = cost
            best_path = path
    return best_path or []


def _lift_in_place(arm: str, target_jaw_z: float, q: list[float], opening: float | None) -> dict:
    """Safely lift jaw vertically at current XY before lateral transit (2-stage so IK never fails at outer reach)."""
    cur = state()
    cur_jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])
    z_req = float(target_jaw_z)
    if cur_jaw[2] >= z_req - 0.008:
        # Still align orientation high if needed
        cur = _phase("lift_orient", reach(arm, [*flange_for_jaw([cur_jaw[0], cur_jaw[1], cur_jaw[2]], q), *q], opening=opening, max_steps=16, pos_tol=0.02))
        return cur
    z_safe = min(0.905, z_req)
    cur = _phase("lift_transit", reach(arm, [*flange_for_jaw([cur_jaw[0], cur_jaw[1], z_safe], q), *q], opening=opening, max_steps=16, pos_tol=0.02))
    if z_req > 0.910:
        z_hi = min(0.945, z_req)
        ok_hi, cur_hi = reach(arm, [*flange_for_jaw([cur_jaw[0], cur_jaw[1], z_hi], q), *q], opening=opening, max_steps=10, pos_tol=0.022)
        if ok_hi:
            cur = cur_hi
    return cur


def _safe_transit_to_hover(
    arm: str,
    tx: float,
    ty: float,
    hover_z: float,
    q: list[float],
    opening: float | None,
    *,
    transit_z: float | None = None,
    via_xy: Sequence[float] | None = None,
) -> dict:
    """Lift arm high FIRST at current XY, transit laterally around obstacles, then descend vertically to hover_z."""
    cur = state()
    cur_jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])
    horiz_dist = math.hypot(tx - cur_jaw[0], ty - cur_jaw[1])

    # Choose transit height: at least hover_z, and clear of nearby registered obstacles when feasible
    min_obs_clear = max((r["top_z"] + 0.02 for r in _OBSTACLES.values()), default=0.0)
    desired_transit_z = float(transit_z) if transit_z is not None else max(
        cur_jaw[2],
        hover_z,
        TABLE_Z + 0.145 if horiz_dist > 0.05 else hover_z,
        min(0.945, min_obs_clear) if min_obs_clear > 0.0 else 0.0,
    )
    desired_transit_z = min(0.945, desired_transit_z)

    # 1. Lift straight up at current XY BEFORE moving horizontally!
    if horiz_dist > 0.035 or cur_jaw[2] < hover_z - 0.01:
        cur = _lift_in_place(arm, desired_transit_z, q, opening)
        cur_jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])

    active_z = max(hover_z, min(desired_transit_z, cur_jaw[2] + 0.01))
    # 2. Compute obstacle-avoiding XY waypoints
    waypoints_xy: list[tuple[float, float]] = []
    if via_xy is not None:
        if len(via_xy) == 2 and isinstance(via_xy[0], (int, float)):
            waypoints_xy.append((float(via_xy[0]), float(via_xy[1])))
        else:
            waypoints_xy.extend((float(p[0]), float(p[1])) for p in via_xy)
    else:
        waypoints_xy.extend(_detour_waypoints(cur_jaw[0], cur_jaw[1], tx, ty, active_z))
    waypoints_xy.append((tx, ty))

    # 3. Move horizontally at active_z across waypoints, with adaptive IK-radius fallback when no tall obstacle blocks
    prev_x, prev_y = cur_jaw[0], cur_jaw[1]
    min_obs_z = max((r["top_z"] for r in _OBSTACLES.values()), default=0.0)
    for wx, wy in waypoints_xy:
        seg_dist = math.hypot(wx - prev_x, wy - prev_y)
        if seg_dist < 0.006:
            continue
        ok, cur = reach(arm, [*flange_for_jaw([wx, wy, active_z], q), *q], opening=opening, max_steps=16, pos_tol=0.018)
        for fallback_z in (0.905, 0.875):
            if ok or active_z <= fallback_z + 0.004:
                break
            if fallback_z < hover_z - 0.005 or (min_obs_z > 0.0 and fallback_z < min_obs_z + 0.015):
                continue
            active_z = fallback_z
            ok, cur = reach(arm, [*flange_for_jaw([wx, wy, active_z], q), *q], opening=opening, max_steps=16, pos_tol=0.018)
        cur = _phase("transit", (ok, cur))
        prev_x, prev_y = wx, wy

    # 4. Descend vertically to hover_z directly above (tx, ty)
    if active_z > hover_z + 0.012:
        cur = _phase("approach", reach(arm, [*flange_for_jaw([tx, ty, hover_z], q), *q], opening=opening, max_steps=12, pos_tol=0.016))
    return cur


def _sanitize(state: dict) -> dict:
    """Return only public proprioception, camera calibration, step budget, and frame paths."""
    return {
        "task": state["task"],
        "step": state["step"],
        "max_actions": state.get("max_actions", state.get("step_lim")),
        "home_reserve_steps": state.get("home_reserve_steps"),
        "grip_commands": state.get("grip_commands", {}),
        "remaining_steps": max(0, state["max_actions"] - state["step"]),
        "episode_end": bool(state.get("episode_end", False)),
        "frame": state["frame"],
        "wrist_frames": state.get("wrist_frames", {}),
        "camera": state.get("camera", _INITIAL.get("camera", {})),
        "robot": state["robot"],
    }


def _call_ctl(*args: str, timeout: int = 120) -> dict:
    global _LAST_STATE
    out = subprocess.check_output(
        [CTL, *args], stderr=subprocess.STDOUT, text=True, timeout=timeout
    )
    st = _sanitize(json.loads(out))
    _LAST_STATE = st
    return st


def observe() -> dict:
    """Read current robot state and latest camera frame names without stepping."""
    return _call_ctl("observe", "--socket", SOCK)


def state() -> dict:
    """Return the cached latest sanitized state (calling observe() if needed)."""
    return _LAST_STATE if _LAST_STATE is not None else observe()


def step_action(action: dict) -> dict:
    """Send one raw RoboDojo action dict via robotctl act."""
    cur = state()
    if cur["episode_end"] or cur["remaining_steps"] <= 0:
        raise MotionStopped("act", cur)
    return _call_ctl("act", "--socket", SOCK, "--action", json.dumps(action, allow_nan=False))


# ---------------------------------------------------------------------------
# Quaternions, kinematics, and camera projection
# ---------------------------------------------------------------------------

def quat_mul(a: Iterable[float], b: Iterable[float]) -> list[float]:
    w, x, y, z = a
    p, q, r, s = b
    return [
        w * p - x * q - y * r - z * s,
        w * q + x * p + y * s - z * r,
        w * r - x * s + y * p + z * q,
        w * s + x * r - y * q + z * p,
    ]


def _quat_norm(q: Iterable[float]) -> list[float]:
    q = [float(v) for v in q]
    n = math.hypot(*q)
    if n < 1e-9:
        raise ValueError("Zero-norm quaternion")
    return [v / n for v in q]


def _axis_angle_quat(axis: tuple[float, float, float], deg: float) -> list[float]:
    a = math.radians(deg) / 2.0
    s = math.sin(a)
    ax, ay, az = axis
    return [math.cos(a), ax * s, ay * s, az * s]


def rotate_vec(q: Iterable[float], v: Iterable[float]) -> list[float]:
    q = list(q)
    inv = [q[0], -q[1], -q[2], -q[3]]
    return quat_mul(quat_mul(q, [0.0, *v]), inv)[1:]


def down_quat(yaw_deg: float = 0.0) -> list[float]:
    """Exact downward link6 wxyz quaternion; yaw_deg=0 opens jaws along world X."""
    a = math.radians(yaw_deg) / 2.0
    c, s = math.cos(a), math.sin(a)
    return [(c - s) / 2.0, -(c + s) / 2.0, (c - s) / 2.0, (c + s) / 2.0]


def tilt_quat(yaw_deg: float = 0.0, pitch_deg: float = 0.0) -> list[float]:
    """Downward quaternion tilted forward (+Y jaw reach) around world X by pitch_deg."""
    return _quat_norm(quat_mul(_axis_angle_quat((1.0, 0.0, 0.0), pitch_deg), down_quat(yaw_deg)))


def orient_quat(yaw_deg: float = 0.0, pitch_deg: float = 0.0, roll_deg: float = 0.0) -> list[float]:
    """General downward-referenced quaternion: yaw around world Z, pitch around world X, roll around world Y."""
    q = down_quat(yaw_deg)
    if pitch_deg:
        q = quat_mul(_axis_angle_quat((1.0, 0.0, 0.0), pitch_deg), q)
    if roll_deg:
        q = quat_mul(_axis_angle_quat((0.0, 1.0, 0.0), roll_deg), q)
    return _quat_norm(q)


def side_quat(approach_yaw_deg: float = 0.0, roll_deg: float = 0.0) -> list[float]:
    """Horizontal side-approach quaternion (link6 +X points along +Y at approach_yaw_deg=0).

    Useful for grasping upright tubes, mugs, or bread slices from the side, or pressing horizontally.
    """
    # At home, q = [sqrt(2)/2, 0, 0, sqrt(2)/2] points link6 +X along world +Y.
    q = _axis_angle_quat((0.0, 0.0, 1.0), 90.0 + approach_yaw_deg)
    if roll_deg:
        # Roll around link6 +X (tool approach axis)
        q = quat_mul(q, _axis_angle_quat((1.0, 0.0, 0.0), roll_deg))
    return _quat_norm(q)


def radial_approach_yaw(arm: str, target_xy: Sequence[float]) -> float:
    """Compute shoulder-radial approach_yaw_deg for side_quat so link6 +X points from shoulder to target_xy.

    Keeps wrist joints J5/J6 near zero (singularity-free, max reach) on ARX X5 in both sim and real hardware.
    """
    sx = float(HOME_ROBOT[f"{arm}_ee_pose"][0])
    sy = float(HOME_ROBOT[f"{arm}_ee_pose"][1]) - 0.10
    vx = float(target_xy[0]) - sx
    vy = float(target_xy[1]) - sy
    if math.hypot(vx, vy) < 1e-4:
        return 0.0
    # side_quat(ay) points link6 +X along [-sin(ay), cos(ay), 0]
    ay = math.degrees(math.atan2(-vx, vy))
    return round(max(-75.0, min(75.0, ay)), 1)


def grasp_yaw_for_top_dir(top_dir_xy: Sequence[float]) -> float:
    """Return downward grasp yaw_deg so link6 +Z aligns with desired object top direction (dx, dy).

    When an elongated horizontal object is grasped with this yaw, pitching up to side_quat(ay, roll=0)
    automatically puts its top end (e.g. tube cap) straight UP (+Z) with zero J6 flip!
    """
    dx, dy = float(top_dir_xy[0]), float(top_dir_xy[1])
    if math.hypot(dx, dy) < 1e-6:
        return 0.0
    # down_quat(yaw) has link6 +Z = [-sin(yaw), cos(yaw), 0]
    return round(math.degrees(math.atan2(-dx, dy)), 1)


def slerp_quat(q0: Sequence[float], q1: Sequence[float], t: float) -> list[float]:
    """Shortest-arc spherical linear interpolation between two wxyz unit quaternions."""
    a = _quat_norm(q0)
    b = _quat_norm(q1)
    dot = sum(x * y for x, y in zip(a, b))
    if dot < 0.0:
        b = [-y for y in b]
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        return _quat_norm([x + t * (y - x) for x, y in zip(a, b)])
    theta = math.acos(dot)
    sin_t = math.sin(theta)
    w0 = math.sin((1.0 - t) * theta) / sin_t
    w1 = math.sin(t * theta) / sin_t
    return _quat_norm([w0 * x + w1 * y for x, y in zip(a, b)])


def quat_angle_deg(q0: Sequence[float], q1: Sequence[float]) -> float:
    """Angular distance in degrees between two wxyz unit quaternions."""
    a = _quat_norm(q0)
    b = _quat_norm(q1)
    dot = min(1.0, abs(sum(x * y for x, y in zip(a, b))))
    return math.degrees(2.0 * math.acos(dot))


def jaw_center(ee_pose: Iterable[float]) -> list[float]:
    pose = list(ee_pose)
    off = rotate_vec(pose[3:], [JAW_OFFSET_M, 0.0, 0.0])
    return [pose[i] + off[i] for i in range(3)]


def flange_for_jaw(jaw_xyz: Iterable[float], quat_wxyz: Iterable[float]) -> list[float]:
    jaw = list(jaw_xyz)
    off = rotate_vec(quat_wxyz, [JAW_OFFSET_M, 0.0, 0.0])
    return [jaw[i] - off[i] for i in range(3)]


def tool_contact_offset(ee_pose: Iterable[float], local_offset_m: Iterable[float]) -> list[float]:
    """Compute world 3D contact point from link6 pose and a local offset relative to jaw center."""
    jaw = jaw_center(ee_pose)
    off = rotate_vec(list(ee_pose)[3:], list(local_offset_m))
    return [jaw[i] + off[i] for i in range(3)]


def camera_info(cam: str = "head", st: dict | None = None) -> dict:
    """Return public intrinsics/extrinsics/shape and table_surface_z for head or live wrist camera."""
    st = st or state()
    cam_dict = st.get("camera") or _INITIAL.get("camera", {})
    table_z = float(cam_dict.get("table_surface_z", TABLE_Z))
    if cam == "head":
        return {
            "intrinsic_matrix": cam_dict.get("intrinsic_matrix", K.tolist()),
            "extrinsic_matrix": cam_dict.get("extrinsic_matrix", T.tolist()),
            "shape": cam_dict.get("shape"),
            "table_surface_z": table_z,
        }
    side = cam.replace("_wrist", "")
    wcam = (cam_dict.get("wrist_cameras") or {}).get(side)
    if not wcam:
        raise ValueError(f"Wrist camera calibration unavailable for {cam!r}")
    return {
        "intrinsic_matrix": wcam["intrinsic_matrix"],
        "extrinsic_matrix": wcam["extrinsic_matrix"],
        "shape": wcam.get("shape"),
        "table_surface_z": table_z,
    }


def _frame_for_cam(cam: str = "head", st: dict | None = None) -> str:
    st = st or state()
    if cam == "head":
        return st["frame"]
    side = cam.replace("_wrist", "")
    wf = st.get("wrist_frames", {})
    if side not in wf:
        raise ValueError(f"Wrist camera frame unavailable for {cam!r}")
    return wf[side]


def project_cam(u: float, v: float, plane_z: float = TABLE_Z, cam: str = "head", st: dict | None = None) -> list[float]:
    """Intersect calibrated pixel (u, v) ray from 'head', 'left_wrist', or 'right_wrist' with z=plane_z."""
    info = camera_info(cam, st)
    Kc = np.asarray(info["intrinsic_matrix"], dtype=float)
    Tc = np.asarray(info["extrinsic_matrix"], dtype=float)
    fx, fy, cx, cy = Kc[0, 0], Kc[1, 1], Kc[0, 2], Kc[1, 2]
    ray = np.array([(u - cx) / fx, (cy - v) / fy, -1.0], dtype=float)
    d = Tc[:3, :3] @ ray
    o = Tc[:3, 3]
    if abs(d[2]) < 1e-8:
        raise ValueError("Ray is parallel to target plane")
    dist = (plane_z - o[2]) / d[2]
    if dist <= 0:
        raise ValueError("Plane intersection is behind camera")
    pt = o + dist * d
    return [float(pt[0]), float(pt[1]), float(pt[2])]


def pixel_of_cam(xyz: Iterable[float], cam: str = "head", st: dict | None = None) -> tuple[float, float]:
    """Project a 3D world point into pixel coordinates (u, v) of 'head', 'left_wrist', or 'right_wrist'."""
    info = camera_info(cam, st)
    Kc = np.asarray(info["intrinsic_matrix"], dtype=float)
    Tc = np.asarray(info["extrinsic_matrix"], dtype=float)
    p = np.asarray(list(xyz), dtype=float)
    pc = Tc[:3, :3].T @ (p - Tc[:3, 3])
    fx, fy, cx, cy = Kc[0, 0], Kc[1, 1], Kc[0, 2], Kc[1, 2]
    return (float(fx * pc[0] / (-pc[2]) + cx), float(cy - fy * pc[1] / (-pc[2])))


def project(u: float, v: float, plane_z: float = TABLE_Z) -> list[float]:
    """Intersect calibrated head pixel (u, v) ray with horizontal plane z=plane_z."""
    return project_cam(u, v, plane_z=plane_z, cam="head")


def pixel_of(xyz: Iterable[float]) -> tuple[float, float]:
    """Project a 3D world point back into head image pixel coordinates (u, v)."""
    return pixel_of_cam(xyz, cam="head")


def vertical_line_z(u: float, v: float, x_world: float, y_world: float, *, cam: str = "head", st: dict | None = None) -> float:
    """Estimate exact world Z of pixel (u, v) known to lie on a vertical line at (x_world, y_world).

    Ideal for thin vertical poles/stands/racks where monocular depth smooths thin foreground structures
    into the background table: computes closest point on the calibrated camera ray to the vertical line.
    """
    info = camera_info(cam, st)
    Kc = np.asarray(info["intrinsic_matrix"], dtype=float)
    Tc = np.asarray(info["extrinsic_matrix"], dtype=float)
    fx, fy, cx, cy = Kc[0, 0], Kc[1, 1], Kc[0, 2], Kc[1, 2]
    ray = np.array([(float(u) - cx) / fx, (cy - float(v)) / fy, -1.0], dtype=float)
    d = Tc[:3, :3] @ ray
    o = Tc[:3, 3]
    horiz_sq = float(d[0] * d[0] + d[1] * d[1])
    if horiz_sq < 1e-8:
        raise ValueError("Camera ray is nearly vertical; cannot intersect vertical line reliably")
    t = ((float(x_world) - float(o[0])) * float(d[0]) + (float(y_world) - float(o[1])) * float(d[1])) / horiz_sq
    if t <= 0.0:
        raise ValueError("Vertical line intersection is behind camera")
    return float(o[2] + t * d[2])


# ---------------------------------------------------------------------------
# Compact JPEG verification & visual precision helpers (OpenCV-backed; zero PIL needed)
# ---------------------------------------------------------------------------

def _read_bgr(frame_ref: str) -> np.ndarray:
    p = Path(frame_ref)
    if not p.is_absolute():
        p = RUN_DIR / p
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {p}")
    return img


def _write_img(dst: Path, bgr: np.ndarray, quality: int = 82) -> None:
    if dst.suffix.lower() == ".png":
        cv2.imwrite(str(dst), bgr)
    else:
        cv2.imwrite(str(dst), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])


def _draw_label(img: np.ndarray, text: str, x: int, y: int, fg=(100, 255, 0)) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
    cv2.rectangle(img, (x, y), (x + tw + 6, y + th + 6), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 3, y + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, fg, 1, cv2.LINE_AA)


def _save_verify_jpg(st: dict, arm: str | None = None, out: str = "verify_latest.jpg") -> str:
    """Save one compact JPEG (head, or head+working-wrist side-by-side) to keep VLM context light."""
    dst = RUN_DIR / out
    head = _read_bgr(st["frame"])
    h, w = head.shape[:2]
    if arm and arm in st.get("wrist_frames", {}):
        wrist = cv2.resize(_read_bgr(st["wrist_frames"][arm]), (w // 2, h // 2), interpolation=cv2.INTER_LINEAR)
        head_s = cv2.resize(head, (w // 2, h // 2), interpolation=cv2.INTER_LINEAR)
        canvas = np.concatenate([head_s, wrist], axis=1)
        _draw_label(canvas, "HEAD", 2, 2)
        _draw_label(canvas, f"{arm.upper()}_WRIST", w // 2 + 2, 2)
        _write_img(dst, canvas, quality=82)
    else:
        _write_img(dst, head, quality=82)
    return str(dst)


def summary(st: dict | None = None, *, label: str = "", verify_arm: str | None = None, save_verify: bool = False) -> dict:
    """Build and print a concise, non-privileged status summary."""
    st = st or state()
    r = st["robot"]
    info = {
        "label": label,
        "remaining_steps": st["remaining_steps"],
        "home_reserve_steps": st.get("home_reserve_steps"),
        "step": st["step"],
        "max_actions": st["max_actions"],
        "episode_end": st["episode_end"],
        "frame": st["frame"],
        "wrist_frames": st["wrist_frames"],
        "left_jaw": [round(v, 4) for v in jaw_center(r["left_ee_pose"])],
        "left_grip": round(float(r["left_ee_joint_state"][0]), 3),
        "right_jaw": [round(v, 4) for v in jaw_center(r["right_ee_pose"])],
        "right_grip": round(float(r["right_ee_joint_state"][0]), 3),
    }
    if save_verify:
        info["verify_image"] = _save_verify_jpg(st, verify_arm, f"verify_step_{st['step']:04d}.jpg")
    print(json.dumps(info, ensure_ascii=False), flush=True)
    return info


def grid(frame: str | None = None, out: str = "head_grid.jpg", step: int = 40, *, cam: str = "head") -> str:
    """Render a compact JPEG with a labeled pixel coordinate grid on any camera frame."""
    frame_name = frame or _frame_for_cam(cam)
    dst = RUN_DIR / out
    img = _read_bgr(frame_name)
    h, w = img.shape[:2]
    for u in range(0, w, step):
        cv2.line(img, (u, 0), (u, h - 1), (80, 230, 0), 1)
        _draw_label(img, str(u), u + 1, 1)
    for v in range(0, h, step):
        cv2.line(img, (0, v), (w - 1, v), (80, 230, 0), 1)
        _draw_label(img, str(v), 1, v + 1)
    _write_img(dst, img, quality=82)
    print(f"GRID: {dst}", flush=True)
    return str(dst)


def crop(
    u: float,
    v: float,
    radius: int = 60,
    *,
    frame: str | None = None,
    cam: str = "head",
    out: str = "crop.jpg",
    scale: int = 2,
    grid_step: int = 10,
) -> str:
    """Crop and zoom around pixel (u, v) on any camera with original-coordinate grid ticks."""
    frame_name = frame or _frame_for_cam(cam)
    dst = RUN_DIR / out
    img = _read_bgr(frame_name)
    h, w = img.shape[:2]
    x0 = max(0, int(round(u)) - radius)
    y0 = max(0, int(round(v)) - radius)
    x1 = min(w, int(round(u)) + radius)
    y1 = min(h, int(round(v)) + radius)
    patch = img[y0:y1, x0:x1]
    zoom = cv2.resize(patch, ((x1 - x0) * scale, (y1 - y0) * scale), interpolation=cv2.INTER_NEAREST)
    zh, zw = zoom.shape[:2]
    for gx in range(((x0 + grid_step - 1) // grid_step) * grid_step, x1, grid_step):
        px = (gx - x0) * scale
        cv2.line(zoom, (px, 0), (px, zh - 1), (80, 220, 0), 1)
        if gx % (grid_step * 2) == 0:
            _draw_label(zoom, str(gx), px + 1, 1)
    for gy in range(((y0 + grid_step - 1) // grid_step) * grid_step, y1, grid_step):
        py = (gy - y0) * scale
        cv2.line(zoom, (0, py), (zw - 1, py), (80, 220, 0), 1)
        if gy % (grid_step * 2) == 0:
            _draw_label(zoom, str(gy), 1, py + 1)
    cx, cy = int(round((u - x0) * scale)), int(round((v - y0) * scale))
    cv2.line(zoom, (cx - 8, cy), (cx + 8, cy), (60, 60, 255), 2)
    cv2.line(zoom, (cx, cy - 8), (cx, cy + 8), (60, 60, 255), 2)
    _write_img(dst, zoom, quality=82)
    print(f"CROP: {dst} (orig box x=[{x0},{x1}] y=[{y0},{y1}])", flush=True)
    return str(dst)


def collage(
    points: Sequence[tuple[float, float]],
    *,
    radius: int = 55,
    frame: str | None = None,
    cam: str = "head",
    out: str = "collage.jpg",
    scale: int = 2,
    cols: int = 4,
) -> str:
    """Pack multiple zoomed crops with coordinate grids into ONE compact JPEG to save context budget."""
    frame_name = frame or _frame_for_cam(cam)
    tiles = []
    for idx, (u, v) in enumerate(points):
        tmp = f"_tile_{idx}.jpg"
        p = Path(crop(u, v, radius=radius, frame=frame_name, out=tmp, scale=scale))
        tiles.append(_read_bgr(str(p)))
        p.unlink(missing_ok=True)
    if not tiles:
        raise ValueError("Need at least one point for collage")
    th = max(t.shape[0] for t in tiles)
    tw = max(t.shape[1] for t in tiles)
    rows = math.ceil(len(tiles) / cols)
    c_cols = min(cols, len(tiles))
    canvas = np.full((th * rows, tw * c_cols, 3), 20, dtype=np.uint8)
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, cols)
        h_t, w_t = tile.shape[:2]
        canvas[r * th:r * th + h_t, c * tw:c * tw + w_t] = tile
    dst = RUN_DIR / out
    _write_img(dst, canvas, quality=80)
    print(f"COLLAGE: {dst} ({len(tiles)} crops)", flush=True)
    return str(dst)


# ---------------------------------------------------------------------------
# Low-level motion primitives (single-arm and bimanual)
# ---------------------------------------------------------------------------

class MotionStopped(RuntimeError):
    def __init__(self, phase, snapshot):
        self.phase = phase
        self.snapshot = snapshot
        reason = ("episode_end" if snapshot["episode_end"] else
                  "budget_exhausted" if snapshot["remaining_steps"] == 0 else "motion_failed")
        self.reason = reason
        super().__init__(f"{phase}: {reason}")


def _composite(func):
    @wraps(func)
    def checked(*args, **kwargs):
        try:
            current = state()
            if current["episode_end"] or current["remaining_steps"] == 0:
                raise MotionStopped("start", current)
            return func(*args, **kwargs)
        except MotionStopped as exc:
            result = summary(exc.snapshot, label=func.__name__, save_verify=True)
            return {**result, "ok": False, "failed_phase": exc.phase, "reason": exc.reason}
    return checked


def _phase(name, outcome, *, released_arm=None):
    ok, snapshot = outcome
    if released_arm and snapshot["robot"][f"{released_arm}_ee_joint_state"][0] < 0.8:
        ok = False
    if not ok or snapshot["episode_end"] or snapshot["remaining_steps"] <= 0:
        raise MotionStopped(name, snapshot)
    return snapshot


def _opening(snapshot, arm):
    return snapshot.get("grip_commands", {}).get(arm, snapshot["robot"][f"{arm}_ee_joint_state"][0])


def _settled(measured: list[float], target: list[float], pos_tol: float, ori_tol: float) -> bool:
    align = abs(sum(a * b for a, b in zip(measured[3:], target[3:])))
    return math.dist(measured[:3], target[:3]) <= pos_tol and align >= ori_tol


def reach(
    arm: str,
    target_pose: list[float],
    opening: float | None = None,
    *,
    max_steps: int = 16,
    min_steps: int = 4,
    pos_tol: float = 0.014,
    ori_tol: float = 0.996,
    wait_gripper: bool = False,
    abort_on_stall: bool = False,
) -> tuple[bool, dict]:
    """Drive one arm to an absolute link6 pose while holding the other arm fixed."""
    cur = state()
    robot = cur["robot"]
    other = "right" if arm == "left" else "left"
    grip_val = _opening(cur, arm) if opening is None else float(opening)
    other_grip = _opening(cur, other)
    action = {
        f"{arm}_ee_pose": [float(v) for v in target_pose],
        f"{other}_ee_pose": list(robot[f"{other}_ee_pose"]),
        f"{arm}_ee_joint_state": [grip_val],
        f"{other}_ee_joint_state": [other_grip],
    }
    settled_cnt = 0
    stall_cnt = 0
    prev_pos = list(robot[f"{arm}_ee_pose"][:3])
    for step_idx in range(max_steps):
        if cur["episode_end"] or cur["remaining_steps"] <= 0:
            return False, cur
        previous_grip = cur["robot"][f"{arm}_ee_joint_state"][0]
        cur = step_action(action)
        if cur["episode_end"] or cur["remaining_steps"] <= 0:
            return False, cur
        meas_pose = cur["robot"][f"{arm}_ee_pose"]
        pos_err = math.dist(meas_pose[:3], target_pose[:3])
        ok = _settled(meas_pose, target_pose, pos_tol, ori_tol)
        if wait_gripper:
            measured = cur["robot"][f"{arm}_ee_joint_state"][0]
            ok = ok and abs(measured - previous_grip) < 0.02
            if grip_val >= 0.8:
                ok = ok and measured >= grip_val - 0.1
            elif grip_val == 0.0:
                ok = ok and measured < 0.95
        settled_cnt = settled_cnt + 1 if ok else 0
        if step_idx + 1 >= min_steps and settled_cnt >= 2:
            return True, cur
        # Contact/blockage detection: if arm stopped moving while still far from target, abort safely
        moved = math.dist(meas_pose[:3], prev_pos)
        prev_pos = list(meas_pose[:3])
        if abort_on_stall and step_idx >= 3 and pos_err > max(pos_tol * 1.4, 0.020) and moved < 0.0022:
            stall_cnt += 1
            if stall_cnt >= 2:
                return False, cur
        else:
            stall_cnt = 0
    ok = _settled(cur["robot"][f"{arm}_ee_pose"], target_pose, pos_tol, ori_tol)
    return ok and (not wait_gripper or settled_cnt >= 2), cur


def _stream_pose_path(
    arm: str,
    goal_jaw: Sequence[float],
    goal_q: Sequence[float],
    opening: float | None = None,
    *,
    max_step_m: float = 0.011,
    max_step_deg: float = 8.0,
    settle_steps: int = 8,
    pos_tol: float = 0.015,
    ori_tol: float = 0.994,
    abort_on_stall: bool = False,
    check_drop: bool = True,
) -> tuple[bool, dict, bool, str]:
    """Stream a continuous S-curve (cosine-eased) pose trajectory without stop-and-go jerking.

    Instead of braking to a full stop at every intermediate waypoint (which shakes slick objects
    loose), sends 1 smooth interpolated command per control step (<=1.1 cm and <=8 deg/step,
    comfortably inside continuous-IK limits), then settles cleanly ONLY at the final endpoint.
    Returns (ok, state, dropped, error_reason).
    """
    cur = state()
    other = "right" if arm == "left" else "left"
    cur_pose = cur["robot"][f"{arm}_ee_pose"]
    start_jaw = jaw_center(cur_pose)
    start_q = _quat_norm(cur_pose[3:])
    end_jaw = [float(v) for v in goal_jaw]
    end_q = _quat_norm(goal_q)

    grip_val = _opening(cur, arm) if opening is None else float(opening)
    other_grip = _opening(cur, other)
    other_pose = list(cur["robot"][f"{other}_ee_pose"])
    holding = check_drop and (float(cur["robot"][f"{arm}_ee_joint_state"][0]) >= 0.014) and (grip_val < 0.8)

    dist = math.dist(start_jaw, end_jaw)
    ang = quat_angle_deg(start_q, end_q)
    # Cosine ease-in-out peak velocity is pi/2 * average, so scale steps by ~1.35x for gentle accel/decel
    n_steps = max(1, int(math.ceil(1.35 * max(dist / max(max_step_m, 0.004), ang / max(max_step_deg, 3.0)))))
    n_steps = min(n_steps, 48)

    prev_pos = list(cur_pose[:3])
    stall_cnt = 0
    for i in range(1, n_steps + 1):
        if cur["episode_end"] or cur["remaining_steps"] <= 0:
            return False, cur, False, "budget_exhausted"
        u = i / n_steps
        # Smooth cosine S-curve: zero velocity at u=0 and u=1, zero jerk spikes!
        s = 0.5 * (1.0 - math.cos(math.pi * u))
        ji = [start_jaw[k] + (end_jaw[k] - start_jaw[k]) * s for k in range(3)]
        qi = slerp_quat(start_q, end_q, s)
        target_pose = [*flange_for_jaw(ji, qi), *qi]
        action = {
            f"{arm}_ee_pose": target_pose,
            f"{other}_ee_pose": other_pose,
            f"{arm}_ee_joint_state": [grip_val],
            f"{other}_ee_joint_state": [other_grip],
        }
        try:
            cur = step_action(action)
        except subprocess.CalledProcessError as exc:
            return False, cur, False, (exc.output or str(exc)).strip()
        if cur["episode_end"] or cur["remaining_steps"] <= 0:
            return False, cur, False, "episode_end"
        if holding and float(cur["robot"][f"{arm}_ee_joint_state"][0]) < 0.008:
            return False, cur, True, "object_dropped"
        meas_pose = cur["robot"][f"{arm}_ee_pose"]
        if abort_on_stall and i >= 4:
            moved = math.dist(meas_pose[:3], prev_pos)
            err_now = math.dist(meas_pose[:3], target_pose[:3])
            if err_now > 0.024 and moved < 0.0018:
                stall_cnt += 1
                if stall_cnt >= 3:
                    return False, cur, False, "blocked"
            else:
                stall_cnt = 0
        prev_pos = list(meas_pose[:3])

    # Settle cleanly at the final endpoint only
    final_pose = [*flange_for_jaw(end_jaw, end_q), *end_q]
    try:
        ok, cur = reach(
            arm,
            final_pose,
            opening=grip_val,
            max_steps=max(4, int(settle_steps)),
            min_steps=2,
            pos_tol=pos_tol,
            ori_tol=ori_tol,
            abort_on_stall=abort_on_stall,
        )
    except subprocess.CalledProcessError as exc:
        return False, cur, False, (exc.output or str(exc)).strip()
    if holding and float(cur["robot"][f"{arm}_ee_joint_state"][0]) < 0.008:
        return False, cur, True, "object_dropped"
    return ok, cur, False, ("" if ok else "did_not_settle")


def reach_both(
    left_pose: list[float],
    left_opening: float,
    right_pose: list[float],
    right_opening: float,
    *,
    max_steps: int = 18,
    min_steps: int = 4,
    pos_tol: float = 0.015,
    ori_tol: float = 0.996,
) -> tuple[bool, dict]:
    """Drive both arms simultaneously to absolute link6 poses."""
    action = {
        "left_ee_pose": [float(v) for v in left_pose],
        "right_ee_pose": [float(v) for v in right_pose],
        "left_ee_joint_state": [float(left_opening)],
        "right_ee_joint_state": [float(right_opening)],
    }
    cur = state()
    settled_cnt = 0
    for step_idx in range(max_steps):
        if cur["episode_end"] or cur["remaining_steps"] <= 0:
            return False, cur
        cur = step_action(action)
        if cur["episode_end"] or cur["remaining_steps"] <= 0:
            return False, cur
        ok = (
            _settled(cur["robot"]["left_ee_pose"], left_pose, pos_tol, ori_tol)
            and _settled(cur["robot"]["right_ee_pose"], right_pose, pos_tol, ori_tol)
        )
        settled_cnt = settled_cnt + 1 if ok else 0
        if step_idx + 1 >= min_steps and settled_cnt >= 2:
            return True, cur
    ok = (
        _settled(cur["robot"]["left_ee_pose"], left_pose, pos_tol, ori_tol)
        and _settled(cur["robot"]["right_ee_pose"], right_pose, pos_tol, ori_tol)
    )
    return ok, cur


def move_jaw(
    arm: str,
    jaw_xyz: Iterable[float],
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    opening: float | None = None,
    *,
    roll_deg: float = 0.0,
    quat: list[float] | None = None,
    max_steps: int = 16,
    pos_tol: float = 0.015,
) -> tuple[bool, dict]:
    """Position the gripping jaw center at jaw_xyz with explicit yaw/pitch/roll or custom quat."""
    q = _quat_norm(quat) if quat is not None else orient_quat(yaw_deg, pitch_deg, roll_deg)
    flange = flange_for_jaw(jaw_xyz, q)
    return reach(arm, [*flange, *q], opening=opening, max_steps=max_steps, pos_tol=pos_tol)


def dual_move_jaws(
    left_xyz: Iterable[float],
    left_yaw: float,
    left_opening: float,
    right_xyz: Iterable[float],
    right_yaw: float,
    right_opening: float,
    *,
    left_pitch: float = 0.0,
    left_roll: float = 0.0,
    right_pitch: float = 0.0,
    right_roll: float = 0.0,
    max_steps: int = 18,
    pos_tol: float = 0.016,
) -> dict:
    """Simultaneously move both jaw centers in world coordinates."""
    lq = orient_quat(left_yaw, left_pitch, left_roll)
    rq = orient_quat(right_yaw, right_pitch, right_roll)
    lpose = [*flange_for_jaw(left_xyz, lq), *lq]
    rpose = [*flange_for_jaw(right_xyz, rq), *rq]
    ok, cur = reach_both(lpose, left_opening, rpose, right_opening, max_steps=max_steps, pos_tol=pos_tol)
    res = summary(cur, label="dual_move_jaws_done", save_verify=True)
    res["ok"] = bool(ok)
    return res


@_composite
def set_gripper(arm: str, opening: float, steps: int = 8) -> dict:
    """Open or close one gripper in place without moving either arm."""
    cur = state()
    pose = list(cur["robot"][f"{arm}_ee_pose"])
    cur = _phase("gripper", reach(arm, pose, opening=opening, max_steps=steps, min_steps=steps, pos_tol=0.03, wait_gripper=True))
    if opening >= 0.8 and cur["robot"][f"{arm}_ee_joint_state"][0] < 0.8:
        raise MotionStopped("gripper", cur)
    res = summary(cur, label=f"gripper_{arm}_{opening:.1f}", verify_arm=arm, save_verify=True)
    res["ok"] = True
    return res


@_composite
def lift_clear(arm: str, flange_z: float = 1.06, opening: float | None = None) -> dict:
    """Lift an arm straight up to clear baskets/obstacles."""
    cur = state()
    p = list(cur["robot"][f"{arm}_ee_pose"])
    p[2] = max(p[2], flange_z)
    cur = _phase("lift", reach(arm, p, opening=opening, max_steps=12, pos_tol=0.02))
    return {**summary(cur, label=f"lift_clear_{arm}", save_verify=True), "ok": True}


def _clear_for_home(arm, cur):
    pose = list(cur["robot"][f"{arm}_ee_pose"])
    if pose[1] > -0.28:
        for height, steps in ((1.055, 8), (1.100, 6)):
            if pose[2] < height - 0.01:
                pose[2] = height
                cur = _phase("clearance", reach(arm, pose, max_steps=steps, pos_tol=0.018))
                pose = list(cur["robot"][f"{arm}_ee_pose"])
    return cur


def _at_home(robot, arm):
    target = HOME_ROBOT[f"{arm}_ee_pose"]
    return _settled(robot[f"{arm}_ee_pose"], target, 0.15, math.cos(math.radians(10)))


def _fold(arms, *, release, max_steps):
    cur = state()
    for arm in arms:
        cur = _clear_for_home(arm, cur)
    action = {}
    for arm in ("left", "right"):
        field = f"{arm}_arm_joint_state"
        action[field] = (HOME_ROBOT if arm in arms else cur["robot"])[field]
        action[f"{arm}_ee_joint_state"] = [1.0 if arm in arms and release else _opening(cur, arm)]
    for _ in range(max_steps):
        if cur["episode_end"] or cur["remaining_steps"] <= 0:
            break
        cur = step_action(action)
        if all(_at_home(cur["robot"], arm) and
               (not release or cur["robot"][f"{arm}_ee_joint_state"][0] >= 0.8) for arm in arms):
            return {**summary(cur, label="home_reached", save_verify=True), "ok": True}
    raise MotionStopped("fold", cur)


@_composite
def park(arm: str) -> dict:
    """Clear obstacles and fold one arm, preserving both gripper commands."""
    return _fold((arm,), release=False, max_steps=18)


@_composite
def return_home() -> dict:
    """Clear obstacles, open both grippers and return to the initial flange poses."""
    return _fold(("left", "right"), release=True, max_steps=24)


# ---------------------------------------------------------------------------
# Pick, place, staging, and container placement primitives
# ---------------------------------------------------------------------------

@_composite
def pick_world(
    arm: str,
    x: float,
    y: float,
    jaw_z: float = 0.79,
    yaw_deg: float = 0.0,
    *,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    quat: list[float] | None = None,
    approach_dz: float = 0.08,
    lift_dz: float = 0.15,
    pre_open: float = 1.0,
    transit_z: float | None = None,
    via_xy: Sequence[float] | None = None,
) -> dict:
    """Safe lift-first pick: lift high -> transit clear of obstacles -> hover -> descend vertically -> close -> lift."""
    q = _quat_norm(quat) if quat is not None else orient_quat(yaw_deg, pitch_deg, roll_deg)
    hover_z = min(0.920, max(jaw_z + approach_dz, TABLE_Z + 0.095))
    grasp = [*flange_for_jaw([x, y, jaw_z], q), *q]
    lift_z = min(0.940, max(jaw_z + lift_dz, TABLE_Z + 0.145))

    # Open gripper in place if currently closed before lifting/transiting
    cur = state()
    if pre_open >= 0.8 and float(cur["robot"][f"{arm}_ee_joint_state"][0]) < 0.7:
        p_now = list(cur["robot"][f"{arm}_ee_pose"])
        cur = _phase("pre_open", reach(arm, p_now, opening=pre_open, max_steps=8, pos_tol=0.025))

    # Lift high at current XY FIRST, route around registered obstacles, then descend vertically to hover_z
    cur = _safe_transit_to_hover(arm, x, y, hover_z, q, pre_open, transit_z=transit_z, via_xy=via_xy)

    cur = _phase("descend", reach(arm, grasp, opening=pre_open, max_steps=12, pos_tol=0.022))
    cur = _phase("close", reach(arm, grasp, opening=0.0, max_steps=7, min_steps=7, pos_tol=0.03, wait_gripper=True))
    post_close_grip = float(cur["robot"][f"{arm}_ee_joint_state"][0])
    # Thin-walled objects (bowl/mug rims, flat handles) settle around 0.015-0.04; do not discard them as empty!
    holding = post_close_grip >= 0.014

    # Butter-smooth continuous S-curve vertical lift (zero stop-and-go jerking that pops slick mugs/bowls loose!)
    lift_primary = min(0.905, lift_z)
    ok_lift, cur, dropped, lift_err = _stream_pose_path(
        arm,
        [x, y, lift_primary],
        q,
        opening=0.0,
        max_step_m=0.010,
        settle_steps=6,
        pos_tol=0.018,
        check_drop=holding,
    )
    if not dropped:
        _phase("lift", (ok_lift, cur))
    if not dropped and lift_z > 0.910:
        ok_hi, cur_hi, drop_hi, _ = _stream_pose_path(
            arm,
            [x, y, lift_z],
            q,
            opening=0.0,
            max_step_m=0.010,
            settle_steps=5,
            pos_tol=0.022,
            check_drop=holding,
        )
        if drop_hi:
            dropped = True
            cur = cur_hi
        elif ok_hi:
            cur = cur_hi

    grip = float(cur["robot"][f"{arm}_ee_joint_state"][0])
    res = summary(cur, label=f"pick_{arm}_done", verify_arm=arm, save_verify=True)
    res["ok"] = not dropped
    if dropped:
        res["failed_phase"] = "lift"
    res["dropped"] = dropped
    res["requested_target_world"] = res["target_world"] = [round(x, 4), round(y, 4), round(jaw_z, 4)]
    res["grasped_hint"] = grip >= 0.014
    print(f"  -> {arm} grip={grip:.3f} grasped_hint={res['grasped_hint']} dropped={dropped} verify_image={res['verify_image']}", flush=True)
    return res


def pick(
    arm: str,
    u: float,
    v: float,
    jaw_z: float = 0.79,
    yaw_deg: float = 0.0,
    *,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    approach_dz: float = 0.055,
    lift_dz: float = 0.14,
    pre_open: float = 1.0,
) -> dict:
    """Project head pixel (u, v) onto plane z=jaw_z and execute a complete 4-phase pick."""
    x, y, z = project(u, v, jaw_z)
    return pick_world(
        arm, x, y, z, yaw_deg,
        pitch_deg=pitch_deg, roll_deg=roll_deg,
        approach_dz=approach_dz, lift_dz=lift_dz, pre_open=pre_open,
    )


@_composite
def place_world(
    arm: str,
    x: float,
    y: float,
    jaw_z: float,
    yaw_deg: float = 0.0,
    *,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    quat: list[float] | None = None,
    carry_z: float | None = None,
    release_lift: float = 0.08,
    gentle_dz: float = 0.035,
    via_xy: Sequence[float] | None = None,
) -> dict:
    """Gentle oriented placement: carry high -> align above target -> descend gently -> open -> lift straight up.

    Ideal for stack_blocks, stack_bowls_random, sort_nesting_dolls_by_size, and pack_objects_into_box.
    """
    q = _quat_norm(quat) if quat is not None else orient_quat(yaw_deg, pitch_deg, roll_deg)
    cur = state()
    cur_jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])
    init_grip = float(cur["robot"][f"{arm}_ee_joint_state"][0])
    holding = init_grip >= 0.014
    # Cap carry height at 0.905 m (flange ~1.055 m) so midline stays inside IK;
    # for open-gripper straight-up retract, use 2-stage retract: guaranteed 0.905 first, then up to 0.945 to clear tall objects!
    high_jaw_z = min(0.910, carry_z) if carry_z is not None else min(0.905, max(cur_jaw[2], jaw_z + 0.075))
    retract_z1 = min(0.905, jaw_z + release_lift)
    retract_z2 = min(0.945, jaw_z + release_lift)

    # Rotate and raise in place first so orientation changes happen cleanly high above obstacles/box walls.
    # Allow up to 28 steps so continuous 180-deg in-hand turns (12 deg/step) settle in one phase.
    min_obs_clear = max((r["top_z"] + 0.02 for r in _OBSTACLES.values()), default=0.0)
    desired_carry_z = min(0.945, carry_z) if carry_z is not None else min(
        0.945, max(cur_jaw[2], jaw_z + 0.11, min_obs_clear)
    )
    high_jaw_z = min(0.910, desired_carry_z)
    cur = _phase("raise", reach(arm, [*flange_for_jaw([cur_jaw[0], cur_jaw[1], high_jaw_z], q), *q], opening=None, max_steps=28, pos_tol=0.02))
    if desired_carry_z > 0.912:
        ok_hi, cur_hi = reach(arm, [*flange_for_jaw([cur_jaw[0], cur_jaw[1], desired_carry_z], q), *q], opening=None, max_steps=8, pos_tol=0.022)
        if ok_hi:
            cur = cur_hi
            high_jaw_z = desired_carry_z

    # Smooth interpolated horizontal carry (~1.4 cm increments) with explicit via_xy or auto obstacle detour + live drop detection!
    carry_legs: list[tuple[float, float, float, float]] = []
    if via_xy is not None:
        vx, vy = float(via_xy[0]), float(via_xy[1])
        carry_legs.append((cur_jaw[0], cur_jaw[1], vx, vy))
        carry_legs.append((vx, vy, x, y))
    else:
        detour = _detour_waypoints(cur_jaw[0], cur_jaw[1], x, y, high_jaw_z)
        pts_xy = [(cur_jaw[0], cur_jaw[1]), *detour, (x, y)]
        for i in range(len(pts_xy) - 1):
            carry_legs.append((pts_xy[i][0], pts_xy[i][1], pts_xy[i + 1][0], pts_xy[i + 1][1]))
    for leg_idx, (sx, sy, ex, ey) in enumerate(carry_legs):
        horiz_dist = math.hypot(ex - sx, ey - sy)
        n_carry = max(1, min(18, int(math.ceil(horiz_dist / 0.012))))
        for i in range(1, n_carry + 1):
            t = i / n_carry
            cx = sx + (ex - sx) * t
            cy = sy + (ey - sy) * t
            is_last = (leg_idx == len(carry_legs) - 1) and (i == n_carry)
            ok, cur = reach(
                arm,
                [*flange_for_jaw([cx, cy, high_jaw_z], q), *q],
                opening=None,
                max_steps=10 if is_last else 4,
                min_steps=3 if is_last else 2,
                pos_tol=0.016 if is_last else 0.020,
            )
            if not ok and high_jaw_z > 0.880 and (min_obs_clear == 0.0 or min_obs_clear <= 0.880):
                # Expand horizontal IK radius slightly when carrying over open tabletop (no tall obstacle)
                low_carry = max(jaw_z + 0.055, 0.875)
                if low_carry < high_jaw_z - 0.005:
                    high_jaw_z = low_carry
                    ok, cur = reach(
                        arm,
                        [*flange_for_jaw([cx, cy, high_jaw_z], q), *q],
                        opening=None,
                        max_steps=10 if is_last else 6,
                        min_steps=3 if is_last else 2,
                        pos_tol=0.018 if is_last else 0.022,
                    )
            _phase("carry", (ok, cur))
            if holding and float(cur["robot"][f"{arm}_ee_joint_state"][0]) < 0.008:
                res = summary(cur, label=f"place_world_{arm}_dropped_in_carry", verify_arm=arm, save_verify=True)
                res["ok"] = False
                res["failed_phase"] = "carry"
                res["dropped"] = True
                return res

    # Smooth staged vertical descent (~2.5 cm increments) before final gentle touch-down
    desc_start = high_jaw_z
    desc_end = min(high_jaw_z, jaw_z + gentle_dz) if gentle_dz > 0 else jaw_z
    desc_span = max(0.0, desc_start - desc_end)
    if desc_span > 0.005:
        n_desc = max(1, min(6, int(math.ceil(desc_span / 0.025))))
        for i in range(1, n_desc + 1):
            zi = desc_start - desc_span * (i / n_desc)
            is_last = (i == n_desc)
            cur = _phase("descend", reach(
                arm,
                [*flange_for_jaw([x, y, zi], q), *q],
                opening=None,
                max_steps=8 if is_last else 4,
                min_steps=2,
                pos_tol=0.016 if is_last else 0.022,
            ))
    cur = _phase("final_descend", reach(arm, [*flange_for_jaw([x, y, jaw_z], q), *q], opening=None, max_steps=10, pos_tol=0.018))
    cur = _phase("release", reach(arm, [*flange_for_jaw([x, y, jaw_z], q), *q], opening=1.0, max_steps=9, min_steps=7, pos_tol=0.025), released_arm=arm)
    cur = _phase("retract", reach(arm, [*flange_for_jaw([x, y, retract_z1], q), *q], opening=1.0, max_steps=10, pos_tol=0.02))
    if retract_z2 > retract_z1 + 0.01:
        cur = _phase("retract", reach(arm, [*flange_for_jaw([x, y, retract_z2], q), *q], opening=1.0, max_steps=6, pos_tol=0.02))

    res = summary(cur, label=f"place_world_{arm}_done", save_verify=True)
    res["ok"] = True
    res["requested_target_world"] = res["target_world"] = [round(x, 4), round(y, 4), round(jaw_z, 4)]
    return res


def place_at_pixel(
    arm: str,
    u: float,
    v: float,
    jaw_z: float,
    yaw_deg: float = 0.0,
    *,
    plane_z: float | None = None,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    carry_z: float | None = None,
    release_lift: float = 0.12,
) -> dict:
    """Project head pixel (u, v) onto plane_z (default jaw_z) and perform a gentle oriented placement."""
    x, y, _ = project(u, v, jaw_z if plane_z is None else plane_z)
    return place_world(
        arm, x, y, jaw_z, yaw_deg,
        pitch_deg=pitch_deg, roll_deg=roll_deg, carry_z=carry_z, release_lift=release_lift,
    )


def _lean_forward(arm: str) -> tuple[bool, dict]:
    cur = state()
    pose = cur["robot"][f"{arm}_ee_pose"]
    pivot = jaw_center(pose)
    disp = [pivot[i] - pose[i] for i in range(3)]
    for deg in (15, 30, 45, 55):
        a = math.radians(deg) / 2.0
        tilt = [math.cos(a), math.sin(a), 0.0, 0.0]
        q = quat_mul(tilt, pose[3:])
        off = rotate_vec(tilt, disp)
        target = [*(pivot[i] - off[i] for i in range(3)), *q]
        ok, cur = reach(arm, target, opening=None, max_steps=10, pos_tol=0.016)
        if not ok:
            return False, cur
    return True, cur


@_composite
def place_in_bin_world(
    arm: str,
    tx: float,
    ty: float,
    rim_z: float = 0.865,
    *,
    carry_clearance: float = 0.065,
    drop_clearance: float = 0.035,
    lean: bool = True,
) -> dict:
    """Transport a held object over explicit world (tx, ty) at rim_z, lower, release, and retract clear."""
    if lean:
        ok, cur = _lean_forward(arm)
        if not ok:
            res = summary(cur, label=f"place_{arm}_lean_failed", verify_arm=arm, save_verify=True)
            res["failed_phase"] = "lean"
            res["ok"] = False
            return res
    else:
        cur = state()

    pose = cur["robot"][f"{arm}_ee_pose"]
    jaw = jaw_center(pose)
    dx, dy = tx - jaw[0], ty - jaw[1]
    carry_z = pose[2] + max(0.0, rim_z + carry_clearance - jaw[2])
    carry = [pose[0] + dx, pose[1] + dy, carry_z, *pose[3:]]

    for phase, wp, steps in (("raise", [pose[0], pose[1], carry_z, *pose[3:]], 16), ("carry", carry, 20)):
        ok, cur = reach(arm, wp, opening=None, max_steps=steps, pos_tol=0.018)
        if not ok:
            res = summary(cur, label=f"place_{arm}_{phase}_failed", verify_arm=arm, save_verify=True)
            res["failed_phase"] = phase
            res["ok"] = False
            return res

    drop = [carry[0], carry[1], carry_z - (carry_clearance - drop_clearance), *carry[3:]]
    cur = _phase("descend", reach(arm, drop, opening=None, max_steps=12, pos_tol=0.02))
    cur = _phase("release", reach(arm, drop, opening=1.0, max_steps=10, min_steps=8, pos_tol=0.025), released_arm=arm)
    cur = _phase("retract", reach(arm, [carry[0], carry[1], carry_z + 0.03, *carry[3:]], opening=1.0, max_steps=12, pos_tol=0.02))

    res = summary(cur, label=f"place_{arm}_done", save_verify=True)
    res["ok"] = True
    res["requested_target_world"] = res["target_world"] = [round(tx, 4), round(ty, 4), round(rim_z, 4)]
    return res


def place_in_bin(
    arm: str,
    u: float,
    v: float,
    rim_z: float = 0.865,
    *,
    carry_clearance: float = 0.065,
    drop_clearance: float = 0.035,
    lean: bool = True,
) -> dict:
    """Project head pixel (u, v) onto rim plane z=rim_z and place inside a rear bin."""
    tx, ty, _ = project(u, v, rim_z)
    return place_in_bin_world(
        arm, tx, ty, rim_z=rim_z,
        carry_clearance=carry_clearance, drop_clearance=drop_clearance, lean=lean,
    )


def stage_drop(
    arm: str,
    x: float = 0.0,
    y: float = -0.16,
    jaw_z: float = 0.795,
    yaw_deg: float = 0.0,
) -> dict:
    """Place a held object cleanly onto a tabletop staging point (e.g. center handover zone)."""
    return place_world(arm, x, y, jaw_z, yaw_deg, carry_z=max(0.96, jaw_z + 0.16), release_lift=0.14)


# ---------------------------------------------------------------------------
# Precision insertion, hanging, pushing, pressing, striking & bimanual sweep
# ---------------------------------------------------------------------------

@_composite
def reorient_in_hand(
    arm: str,
    target_quat: Sequence[float],
    *,
    target_jaw_xyz: Sequence[float] | None = None,
    step_deg: float = 16.0,
    step_m: float = 0.020,
    opening: float | None = None,
) -> dict:
    """Smooth, continuous-IK-safe SE(3) wrist reorientation while holding an object.

    Automatically breaks downward->horizontal (uprighting) turns into two singularity-free stages:
      1) Pure axial J6 yaw alignment while still pointing downward;
      2) Smooth vertical pitch-up in the arm's shoulder plane (keeps J5 near zero!).
    Never crashes on IK limit errors; returns structured phase status and slip detection.
    """
    cur = state()
    cur_pose = cur["robot"][f"{arm}_ee_pose"]
    cur_jaw = jaw_center(cur_pose)
    cur_q = _quat_norm(cur_pose[3:])
    goal_q = _quat_norm(target_quat)
    goal_jaw = [float(v) for v in target_jaw_xyz] if target_jaw_xyz is not None else list(cur_jaw)
    init_grip = float(cur["robot"][f"{arm}_ee_joint_state"][0])
    holding = init_grip >= 0.014

    def _run_segment(q_start, q_end, j_start, j_end, phase_name):
        nonlocal cur
        ok, cur, dropped, err = _stream_pose_path(
            arm,
            j_end,
            q_end,
            opening=opening,
            max_step_m=min(step_m, 0.012),
            max_step_deg=min(step_deg, 8.5),
            settle_steps=8,
            pos_tol=0.016,
            ori_tol=0.994,
            check_drop=holding,
        )
        if dropped:
            return False, phase_name, "object_dropped"
        return ok, phase_name, err

    # Check if this is a downward -> horizontal-side uprighting turn; if so, decompose cleanly!
    cur_x = rotate_vec(cur_q, [1.0, 0.0, 0.0])
    goal_x = rotate_vec(goal_q, [1.0, 0.0, 0.0])
    goal_z = rotate_vec(goal_q, [0.0, 0.0, 1.0])
    if cur_x[2] < -0.82 and abs(goal_x[2]) < 0.35 and abs(goal_z[2]) > 0.85:
        # Target horizontal approach angle in world XY: goal_x ~ [-sin(ay), cos(ay), 0]
        ay = math.degrees(math.atan2(-goal_x[0], goal_x[1]))
        # Determine whether goal_z is +Z (roll=0) or -Z (roll=180):
        # For down_quat(yaw), pitching up by +90 around local Y puts link6 +Z -> +Z when yaw == ay,
        # and link6 +Z -> -Z when yaw == ay + 180!
        align_yaw = ay if goal_z[2] > 0 else (((ay + 180.0 + 180.0) % 360.0) - 180.0)
        q_mid = down_quat(align_yaw)
        # Keep jaw at a comfortable mid-reach height during the 90-deg pitch-up
        mid_jaw = [
            0.5 * (cur_jaw[0] + goal_jaw[0]),
            0.5 * (cur_jaw[1] + goal_jaw[1]),
            max(cur_jaw[2], goal_jaw[2], TABLE_Z + 0.16),
        ]
        mid_jaw[2] = min(0.95, mid_jaw[2])
        ok1, ph1, err1 = _run_segment(cur_q, q_mid, cur_jaw, mid_jaw, "axial_yaw_align")
        if not ok1:
            res = summary(cur, label=f"reorient_{arm}_failed", verify_arm=arm, save_verify=True)
            res.update({"ok": False, "failed_phase": ph1, "reason": err1, "dropped": err1 == "object_dropped"})
            return res
        cur_pose = cur["robot"][f"{arm}_ee_pose"]
        ok2, ph2, err2 = _run_segment(_quat_norm(cur_pose[3:]), goal_q, jaw_center(cur_pose), goal_jaw, "pitch_up")
        if not ok2:
            res = summary(cur, label=f"reorient_{arm}_failed", verify_arm=arm, save_verify=True)
            res.update({"ok": False, "failed_phase": ph2, "reason": err2, "dropped": err2 == "object_dropped"})
            return res
    else:
        ok, ph, err = _run_segment(cur_q, goal_q, cur_jaw, goal_jaw, "reorient")
        if not ok:
            res = summary(cur, label=f"reorient_{arm}_failed", verify_arm=arm, save_verify=True)
            res.update({"ok": False, "failed_phase": ph, "reason": err, "dropped": err == "object_dropped"})
            return res

    res = summary(cur, label=f"reorient_{arm}_done", verify_arm=arm, save_verify=True)
    res["ok"] = True
    res["dropped"] = False
    res["final_quat"] = [round(v, 4) for v in cur["robot"][f"{arm}_ee_pose"][3:]]
    return res


@_composite
def stand_upright(
    arm: str,
    *,
    target_xy: Sequence[float] | None = None,
    flip_top: bool = False,
    height_z: float = 0.94,
) -> dict:
    """Stand a horizontally held elongated object (tube, bottle, bread) strictly upright (+Z) with shoulder-radial side_quat.

    Automatically picks a singularity-free mid-workspace transition pose and shoulder-radial approach_yaw
    so J5 stays near zero. Inspect the returned head/wrist image to confirm the desired end faces up;
    pass `flip_top=True` if the held object's top/cap points along -link6_Z instead of +link6_Z.
    """
    cur = state()
    cur_jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])
    ref_xy = [float(target_xy[0]), float(target_xy[1])] if target_xy is not None else [cur_jaw[0], cur_jaw[1]]
    ay = radial_approach_yaw(arm, ref_xy)
    roll = 180.0 if flip_top else 0.0
    q_goal = side_quat(ay, roll_deg=roll)
    # Place upright jaw in a comfortable mid-workspace position before final carry
    sx = float(HOME_ROBOT[f"{arm}_ee_pose"][0])
    sy = float(HOME_ROBOT[f"{arm}_ee_pose"][1])
    goal_jaw = [
        max(-0.38, min(0.38, 0.55 * cur_jaw[0] + 0.45 * sx)),
        max(-0.24, min(0.08, 0.65 * cur_jaw[1] + 0.35 * (sy + 0.20))),
        min(0.96, max(TABLE_Z + 0.16, float(height_z))),
    ]
    res = reorient_in_hand(arm, q_goal, target_jaw_xyz=goal_jaw)
    res["approach_yaw_deg"] = ay
    res["roll_deg"] = roll
    return res


@_composite
def pick_and_stand_upright(
    arm: str,
    x: float,
    y: float,
    jaw_z: float,
    top_dir_xy: Sequence[float],
    *,
    target_xy: Sequence[float] | None = None,
    min_grip: float = 0.018,
    approach_dz: float = 0.07,
    lift_dz: float = 0.14,
    stand_height_z: float = 0.94,
) -> dict:
    """General 1-call primitive: grasp a horizontal elongated object and stand it strictly upright (+Z).

    - Uses `grasp_yaw_for_top_dir(top_dir_xy)` so `link6 +Z` points along the desired top end (e.g. cap).
    - Fail-fast gate: immediately inspects measured gripper opening & drop flag after lift; if empty/slipped,
      short-circuits without wasting steps on an empty 90-degree wrist turn!
    - When solidly held, executes singularity-free `stand_upright(arm, target_xy=...)` into shoulder-radial
      `side_quat` (`J5 ≈ 0`) and returns head+wrist verification images.
    """
    yaw_deg = grasp_yaw_for_top_dir(top_dir_xy)
    pick_res = pick_world(
        arm,
        float(x),
        float(y),
        float(jaw_z),
        yaw_deg,
        approach_dz=approach_dz,
        lift_dz=lift_dz,
    )
    grip = float(pick_res.get(f"{arm}_grip", 0.0))
    if not pick_res.get("ok") or pick_res.get("dropped") or grip < float(min_grip):
        pick_res["ok"] = False
        pick_res["stood_upright"] = False
        pick_res.setdefault("failed_phase", "pick")
        pick_res["grasp_yaw_deg"] = yaw_deg
        return pick_res

    stand_res = stand_upright(arm, target_xy=target_xy, flip_top=False, height_z=stand_height_z)
    stand_res["stood_upright"] = bool(stand_res.get("ok"))
    stand_res["grasp_yaw_deg"] = yaw_deg
    stand_res["pick_grip"] = grip
    return stand_res


@_composite
def insert_vertical(
    arm: str,
    x: float,
    y: float,
    entry_z: float,
    seat_z: float,
    yaw_deg: float = 0.0,
    *,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    quat: list[float] | None = None,
    auto_radial_side: bool = False,
    stages: int = 4,
    clearance: float = 0.055,
) -> dict:
    """Staged, continuous-IK-safe vertical insertion into a narrow opening (e.g., insert_tubes, make_toast).

    - When `auto_radial_side=True` (and `quat is None`), computes shoulder-radial `side_quat(radial_approach_yaw, roll_deg)`
      and smoothly interpolates lateral carry in <=2.2 cm steps while tracking radial approach_yaw so J5 stays near zero!
    - Descends in `stages` increments with contact-stall protection: if blocked on the rim, immediately retracts
      straight UP to `top_z` and returns `blocked=True` without forcing or toppling the object!
    """
    cur = state()
    cur_pose = cur["robot"][f"{arm}_ee_pose"]
    cur_jaw = jaw_center(cur_pose)
    cur_q = _quat_norm(cur_pose[3:])
    init_grip = float(cur["robot"][f"{arm}_ee_joint_state"][0])
    holding = init_grip >= 0.014

    if quat is not None:
        q = _quat_norm(quat)
    elif auto_radial_side:
        q = side_quat(radial_approach_yaw(arm, (x, y)), roll_deg=roll_deg)
    else:
        q = orient_quat(yaw_deg, pitch_deg, roll_deg)

    top_z = min(0.98, max(cur_jaw[2], entry_z + clearance))

    # 1. If orientation differs significantly from current, smoothly reorient in place first!
    if quat_angle_deg(cur_q, q) > 12.0:
        ro = reorient_in_hand(arm, q, target_jaw_xyz=[cur_jaw[0], cur_jaw[1], top_z])
        if not ro.get("ok"):
            return ro
        cur = state()
        cur_jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])

    # 2. Smoothly interpolate raise & horizontal carry to (x, y, top_z) in <=2.2 cm steps (respects wrist_ik!)
    if abs(cur_jaw[2] - top_z) > 0.015:
        n_up = max(1, min(8, int(math.ceil(abs(top_z - cur_jaw[2]) / 0.020))))
        for i in range(1, n_up + 1):
            zi = cur_jaw[2] + (top_z - cur_jaw[2]) * (i / n_up)
            cur = _phase("raise", reach(arm, [*flange_for_jaw([cur_jaw[0], cur_jaw[1], zi], q), *q], opening=None, max_steps=6, min_steps=2, pos_tol=0.02))
        cur_jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])

    horiz = math.hypot(x - cur_jaw[0], y - cur_jaw[1])
    n_xy = max(1, min(20, int(math.ceil(horiz / 0.020))))
    for i in range(1, n_xy + 1):
        t = i / n_xy
        cx = cur_jaw[0] + (x - cur_jaw[0]) * t
        cy = cur_jaw[1] + (y - cur_jaw[1]) * t
        qi = side_quat(radial_approach_yaw(arm, (cx, cy)), roll_deg=roll_deg) if (auto_radial_side and quat is None) else q
        is_last = (i == n_xy)
        try:
            ok, cur = reach(
                arm,
                [*flange_for_jaw([cx, cy, top_z], qi), *qi],
                opening=None,
                max_steps=12 if is_last else 5,
                min_steps=2,
                pos_tol=0.012 if is_last else 0.020,
                ori_tol=0.994 if is_last else 0.988,
            )
        except subprocess.CalledProcessError as exc:
            res = summary(cur, label=f"insert_{arm}_carry_ik_failed", verify_arm=arm, save_verify=True)
            res.update({"ok": False, "failed_phase": "align", "reason": (exc.output or str(exc)).strip()})
            return res
        if not ok:
            res = summary(cur, label=f"insert_{arm}_align_failed", verify_arm=arm, save_verify=True)
            res.update({"ok": False, "failed_phase": "align"})
            return res
        if holding and float(cur["robot"][f"{arm}_ee_joint_state"][0]) < 0.008:
            res = summary(cur, label=f"insert_{arm}_dropped_in_carry", verify_arm=arm, save_verify=True)
            res.update({"ok": False, "failed_phase": "align", "dropped": True})
            return res

    # 3. Staged vertical descent with contact-stall protection (retracts UP if rim caught!)
    desc_targets = [entry_z] + [entry_z + (seat_z - entry_z) * (i / max(1, int(stages))) for i in range(1, max(1, int(stages)) + 1)]
    for idx_z, z_i in enumerate(desc_targets):
        ok_d, cur = reach(
            arm,
            [*flange_for_jaw([x, y, z_i], q), *q],
            opening=None,
            max_steps=10,
            min_steps=2,
            pos_tol=0.012 if idx_z == 0 else 0.015,
            abort_on_stall=True,
        )
        if not ok_d:
            _, cur = reach(arm, [*flange_for_jaw([x, y, top_z], q), *q], opening=None, max_steps=12, pos_tol=0.02)
            res = summary(cur, label=f"insert_{arm}_blocked_retracted", verify_arm=arm, save_verify=True)
            res.update({"ok": False, "failed_phase": "descend", "blocked": True, "stopped_z": round(z_i, 4)})
            return res

    # 4. Release and retract cleanly (open wide, then pull straight up above tube top)
    cur = _phase("release", reach(arm, [*flange_for_jaw([x, y, seat_z], q), *q], opening=1.0, max_steps=10, min_steps=7, pos_tol=0.025), released_arm=arm)
    # If holding from the side (horizontal link6 +X), retract slightly backward along -approach_dir before lifting
    # so the open fingers cannot snag the tube cap on the way up!
    fwd_vec = rotate_vec(q, [1.0, 0.0, 0.0])
    if abs(fwd_vec[2]) < 0.35:
        bx = x - 0.045 * fwd_vec[0]
        by = y - 0.045 * fwd_vec[1]
        cur = _phase("retract_back", reach(arm, [*flange_for_jaw([bx, by, seat_z], q), *q], opening=1.0, max_steps=10, pos_tol=0.02))
        cur = _phase("retract", reach(arm, [*flange_for_jaw([bx, by, top_z], q), *q], opening=1.0, max_steps=12, pos_tol=0.02))
    else:
        cur = _phase("retract", reach(arm, [*flange_for_jaw([x, y, top_z], q), *q], opening=1.0, max_steps=12, pos_tol=0.02))

    res = summary(cur, label=f"insert_{arm}_done", verify_arm=arm, save_verify=True)
    res["ok"] = True
    res["requested_target_world"] = res["target_world"] = [round(x, 4), round(y, 4), round(seat_z, 4)]
    return res


def plan_hook_hang(
    arm: str,
    mug_xy: Sequence[float],
    handle_xy: Sequence[float],
    mug_radius: float,
    peg_base_xyz: Sequence[float],
    peg_tip_xyz: Sequence[float],
    *,
    rim_z: float | None = None,
    grasp_depth_m: float = 0.018,
    handle_below_rim_m: float = 0.048,
    lead_m: float = 0.030,
    depth_m: float = 0.055,
) -> dict:
    """Pure-kinematics planner for opposite-rim down_quat mug hanging (zero GT, real-robot deployable).

    Solves the 90-degree handle-hole geometry deterministically:
    - Upright mug handle through-hole axis is perpendicular (90 deg) to handle protrusion h_dir.
    - Chooses h_target perpendicular to horizontal branch direction b_xy, pointing AWAY from the
      working arm's shoulder so: (1) handle hole aligns strictly with the branch, and (2) opposite-rim
      grasp (-h_target) faces the robot ~10-12 cm in front of the peg (clear of peg & rack pole).
    - Uses 2-finger 180-deg symmetry to pick pick_yaw_deg and hang_yaw_deg closest to J6=0.
    """
    mxy = np.asarray(list(mug_xy)[:2], dtype=float)
    hxy = np.asarray(list(handle_xy)[:2], dtype=float)
    r = max(0.020, float(mug_radius))
    h_vec = hxy - mxy
    h_norm = float(np.linalg.norm(h_vec))
    if h_norm < 1e-4:
        raise ValueError("handle_xy must differ from mug_xy")
    h_init = h_vec / h_norm
    handle_center_r = max(r + 0.010, min(r + 0.032, h_norm))

    p_base = np.asarray(list(peg_base_xyz)[:3], dtype=float)
    p_tip = np.asarray(list(peg_tip_xyz)[:3], dtype=float)
    b_vec = p_tip - p_base
    b_len = float(np.linalg.norm(b_vec))
    if b_len < 1e-4 or float(np.linalg.norm(b_vec[:2])) < 1e-4:
        raise ValueError("peg_tip_xyz must extend horizontally from peg_base_xyz")
    b_hat = b_vec / b_len
    b_xy = b_vec[:2] / float(np.linalg.norm(b_vec[:2]))

    # Two handle directions perpendicular to horizontal branch axis; pick the one away from shoulder
    sx = float(HOME_ROBOT[f"{arm}_ee_pose"][0])
    sy = float(HOME_ROBOT[f"{arm}_ee_pose"][1]) - 0.10
    v_arm = np.array([p_tip[0] - sx, p_tip[1] - sy], dtype=float)
    c1 = np.array([-b_xy[1], b_xy[0]], dtype=float)
    c2 = np.array([b_xy[1], -b_xy[0]], dtype=float)
    h_target = c1 if float(np.dot(c1, v_arm)) >= float(np.dot(c2, v_arm)) else c2

    # Solve down_quat pick_yaw_deg & hang_yaw_deg using 180-deg parallel-jaw symmetry
    theta_init = math.degrees(math.atan2(float(h_init[1]), float(h_init[0])))
    theta_target = math.degrees(math.atan2(float(h_target[1]), float(h_target[0])))
    raw_delta = ((theta_target - theta_init + 180.0) % 360.0) - 180.0
    cand_picks = [
        ((theta_init + 180.0) % 360.0) - 180.0,
        ((theta_init + 360.0) % 360.0) - 180.0,
    ]
    cand_deltas = [raw_delta, raw_delta - 360.0 if raw_delta > 0 else raw_delta + 360.0]
    best = None
    for py in cand_picks:
        for dy in cand_deltas:
            hy = py + dy
            cost = max(abs(py), abs(hy)) + 0.15 * abs(dy)
            if best is None or cost < best[0]:
                best = (cost, py, hy, dy)
    _, pick_yaw_deg, hang_yaw_deg, delta_yaw_deg = best

    grasp_xy = mxy - r * h_init
    rz = float(rim_z) if rim_z is not None else float(TABLE_Z) + 0.085
    grasp_z = max(float(TABLE_Z) + 0.025, rz - float(grasp_depth_m))

    # 3D vector from jaw center (pinching -h_target rim) to handle loop center (at +h_target)
    horiz_offset = r + handle_center_r
    dz_jaw_to_handle = -(float(handle_below_rim_m) - float(grasp_depth_m))
    jaw_to_handle = np.array(
        [horiz_offset * float(h_target[0]), horiz_offset * float(h_target[1]), dz_jaw_to_handle],
        dtype=float,
    )

    eff_depth = min(float(depth_m), max(0.025, b_len - 0.028))
    start_xyz = p_tip + float(lead_m) * b_hat - jaw_to_handle
    end_xyz = p_tip - eff_depth * b_hat - jaw_to_handle

    return {
        "arm": arm,
        "grasp_xy": [round(float(grasp_xy[0]), 4), round(float(grasp_xy[1]), 4)],
        "grasp_z": round(float(grasp_z), 4),
        "pick_yaw_deg": round(float(pick_yaw_deg), 1),
        "hang_yaw_deg": round(float(hang_yaw_deg), 1),
        "mid_yaw_deg": round(float(pick_yaw_deg + 0.5 * delta_yaw_deg), 1) if abs(delta_yaw_deg) > 130.0 else None,
        "delta_yaw_deg": round(float(delta_yaw_deg), 1),
        "needs_two_step_turn": bool(abs(delta_yaw_deg) > 130.0),
        "h_init": [round(float(h_init[0]), 3), round(float(h_init[1]), 3)],
        "h_target": [round(float(h_target[0]), 3), round(float(h_target[1]), 3)],
        "jaw_to_handle_xyz": [round(float(v), 4) for v in jaw_to_handle],
        "start_xyz": [round(float(v), 4) for v in start_xyz],
        "end_xyz": [round(float(v), 4) for v in end_xyz],
    }


@_composite
def slide_and_release(
    arm: str,
    start_xyz: Iterable[float],
    end_xyz: Iterable[float],
    yaw_deg: float = 0.0,
    *,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    quat: list[float] | None = None,
    settle_dz: float = -0.015,
    retreat_xyz: Iterable[float] | None = None,
    waypoints: int = 5,
    pause_before_slide: bool = False,
) -> dict:
    """Continuous-IK-safe hook/peg threading: auto-park idle arm -> smooth carry -> reorient -> fine slide -> support settle -> release -> clean retreat.

    Ideal for hang_mugs (sliding a mug handle onto an angled rack branch) or lateral threading.
    - Auto-parks the idle arm if it is open and extended away from home (prevents mid-corridor collisions!).
    - Smoothly streams carry to `start_xyz` in <=1.1 cm steps (respecting wrist_ik) with live drop detection.
    - Uses `abort_on_stall=True` during `slide` so bumping a peg stops safely instead of knocking the mug/rack over.
    - Default retreat lifts straight UP for top-down rim pinches (clearing the cup mouth cleanly) or pulls back/down for side grasps.
    """
    q = _quat_norm(quat) if quat is not None else orient_quat(yaw_deg, pitch_deg, roll_deg)
    s = np.asarray(list(start_xyz), dtype=float)
    e = np.asarray(list(end_xyz), dtype=float)

    cur = state()
    # Auto-park an open idle arm that was left extended (e.g. after a triangulation snapshot)
    idle_arm = "right" if arm == "left" else "left"
    idle_grip = float(cur["robot"][f"{idle_arm}_ee_joint_state"][0])
    idle_jaw = np.asarray(jaw_center(cur["robot"][f"{idle_arm}_ee_pose"]), dtype=float)
    idle_home_jaw = np.asarray(jaw_center(HOME_ROBOT[f"{idle_arm}_ee_pose"]), dtype=float)
    if idle_grip >= 0.85 and (
        float(np.linalg.norm(idle_jaw - idle_home_jaw)) > 0.12
        or float(np.linalg.norm(idle_jaw[:2] - s[:2])) < 0.28
        or float(np.linalg.norm(idle_jaw[:2] - e[:2])) < 0.28
    ):
        park(idle_arm)
        cur = state()

    cur_pose = cur["robot"][f"{arm}_ee_pose"]
    cur_jaw = jaw_center(cur_pose)
    cur_q = _quat_norm(cur_pose[3:])
    init_grip = float(cur["robot"][f"{arm}_ee_joint_state"][0])
    holding = init_grip >= 0.014

    if quat_angle_deg(cur_q, q) > 12.0:
        ro = reorient_in_hand(arm, q, target_jaw_xyz=[cur_jaw[0], cur_jaw[1], max(cur_jaw[2], float(s[2]))])
        if not ro.get("ok"):
            return ro
        cur = state()
        cur_jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])

    # 2. Butter-smooth S-curve carry to start_xyz (no stop-and-go jerking that drops low-friction mugs!)
    ok_s, cur, drop_s, err_s = _stream_pose_path(
        arm,
        s.tolist(),
        q,
        opening=None,
        max_step_m=0.011,
        max_step_deg=8.0,
        settle_steps=8,
        pos_tol=0.014,
        check_drop=holding,
    )
    if drop_s:
        res = summary(cur, label=f"slide_{arm}_dropped_before_slide", verify_arm=arm, save_verify=True)
        res.update({"ok": False, "failed_phase": "start", "dropped": True})
        return res
    if not ok_s:
        res = summary(cur, label=f"slide_{arm}_start_failed", verify_arm=arm, save_verify=True)
        res.update({"ok": False, "failed_phase": "start", "reason": err_s})
        return res

    if pause_before_slide:
        res = summary(cur, label=f"slide_{arm}_ready_at_start", verify_arm=arm, save_verify=True)
        res.update({"ok": True, "paused_at_start": True})
        return res

    # 3. Butter-smooth continuous slide along start_xyz -> end_xyz (<=0.8 cm/step) with stall protection
    ok_sl, cur, drop_sl, err_sl = _stream_pose_path(
        arm,
        e.tolist(),
        q,
        opening=None,
        max_step_m=0.008,
        max_step_deg=6.0,
        settle_steps=6,
        pos_tol=0.015,
        abort_on_stall=True,
        check_drop=holding,
    )
    if drop_sl:
        res = summary(cur, label=f"slide_{arm}_dropped_in_slide", verify_arm=arm, save_verify=True)
        res.update({"ok": False, "failed_phase": "slide", "dropped": True})
        return res
    if not ok_sl:
        res = summary(cur, label=f"slide_{arm}_blocked", verify_arm=arm, save_verify=True)
        res.update({"ok": False, "failed_phase": "slide", "blocked": True, "reason": err_sl})
        return res

    rel = e + np.array([0.0, 0.0, float(settle_dz)], dtype=float)
    if abs(settle_dz) > 1e-4:
        cur = _phase("support", reach(arm, [*flange_for_jaw(rel, q), *q], opening=None, max_steps=10, min_steps=5, pos_tol=0.018))
    cur = _phase("release", reach(arm, [*flange_for_jaw(rel, q), *q], opening=1.0, max_steps=10, min_steps=8, pos_tol=0.025), released_arm=arm)

    if retreat_xyz is not None:
        ret = np.asarray(list(retreat_xyz), dtype=float)
    else:
        x_axis = rotate_vec(q, (1.0, 0.0, 0.0))
        if float(x_axis[2]) < -0.65:
            # Top-down / rim-pinch grasp (one finger may sit inside the mug cavity):
            # lift straight UP out of the open vessel first so the inner finger cannot drag the mug off the peg!
            ret = rel + np.array([0.0, 0.0, 0.075], dtype=float)
        else:
            slide_vec = e - s
            snorm = float(np.linalg.norm(slide_vec))
            back = (-slide_vec / snorm) * 0.055 if snorm > 1e-4 else np.array([0.0, -0.055, 0.0])
            ret = rel + np.array([back[0], back[1], min(0.0, back[2]) - 0.015], dtype=float)
    cur = _phase("retract", reach(arm, [*flange_for_jaw(ret, q), *q], opening=1.0, max_steps=12, pos_tol=0.022))

    res = summary(cur, label=f"slide_{arm}_done", verify_arm=arm, save_verify=True)
    res["ok"] = True
    return res


@_composite
def push_stroke(
    arm: str,
    start_xyz: Iterable[float],
    end_xyz: Iterable[float],
    yaw_deg: float = 0.0,
    *,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    quat: list[float] | None = None,
    opening: float = 0.0,
    hover_dz: float = 0.08,
    waypoints: int = 4,
    lift_after: bool = True,
) -> dict:
    """Execute a smooth linear horizontal push/sweep stroke at fixed orientation and height.

    Ideal for align_blocks (pushing cubes with the set square) or single-arm sweeping.
    """
    q = _quat_norm(quat) if quat is not None else orient_quat(yaw_deg, pitch_deg, roll_deg)
    s = np.asarray(list(start_xyz), dtype=float)
    e = np.asarray(list(end_xyz), dtype=float)

    ok, cur = reach(arm, [*flange_for_jaw(s + np.array([0.0, 0.0, hover_dz]), q), *q], opening=opening, max_steps=16, pos_tol=0.018)
    if not ok:
        res = summary(cur, label=f"push_{arm}_hover_failed", verify_arm=arm, save_verify=True)
        res["failed_phase"] = "hover"
        res["ok"] = False
        return res
    cur = _phase("contact", reach(arm, [*flange_for_jaw(s, q), *q], opening=opening, max_steps=10, pos_tol=0.018))

    n = max(1, int(waypoints))
    for i in range(1, n + 1):
        pt = s + (e - s) * (i / n)
        cur = _phase("push", reach(arm, [*flange_for_jaw(pt, q), *q], opening=opening, max_steps=9, pos_tol=0.018))

    if lift_after:
        cur = _phase("retract", reach(arm, [*flange_for_jaw(e + np.array([0.0, 0.0, hover_dz]), q), *q], opening=opening, max_steps=10, pos_tol=0.02))

    res = summary(cur, label=f"push_{arm}_done", save_verify=True)
    res["ok"] = True
    return res


@_composite
def press_down(
    arm: str,
    x: float,
    y: float,
    top_z: float,
    bottom_z: float,
    yaw_deg: float = 0.0,
    *,
    pitch_deg: float = 0.0,
    opening: float = 0.0,
    hold_steps: int = 6,
) -> dict:
    """Press a lever or button vertically downward from top_z to bottom_z and retract straight up.

    Ideal for make_toast (pressing the toaster lever down).
    """
    q = orient_quat(yaw_deg, pitch_deg, 0.0)
    ok, cur = reach(arm, [*flange_for_jaw([x, y, top_z + 0.05], q), *q], opening=opening, max_steps=16, pos_tol=0.016)
    if not ok:
        res = summary(cur, label=f"press_{arm}_approach_failed", verify_arm=arm, save_verify=True)
        res["failed_phase"] = "approach"
        res["ok"] = False
        return res

    cur = _phase("contact", reach(arm, [*flange_for_jaw([x, y, top_z], q), *q], opening=opening, max_steps=10, pos_tol=0.015))
    mid_z = (top_z + bottom_z) / 2.0
    cur = _phase("descend", reach(arm, [*flange_for_jaw([x, y, mid_z], q), *q], opening=opening, max_steps=9, pos_tol=0.018))
    cur = _phase("press", reach(arm, [*flange_for_jaw([x, y, bottom_z], q), *q], opening=opening, max_steps=max(10, hold_steps), min_steps=hold_steps, pos_tol=0.02))
    cur = _phase("retract", reach(arm, [*flange_for_jaw([x, y, top_z + 0.08], q), *q], opening=opening, max_steps=12, pos_tol=0.02))

    res = summary(cur, label=f"press_{arm}_done", verify_arm=arm, save_verify=True)
    res["ok"] = True
    return res


@_composite
def strike_points(
    arm: str,
    points_xyz: Sequence[Iterable[float]],
    yaw_deg: float = 0.0,
    *,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    quat: list[float] | None = None,
    lift_dz: float = 0.055,
    contact_steps: int = 5,
    soft_dz: float = 0.016,
) -> dict:
    """Strike a sequence of 3D target points cleanly with explicit vertical lift (>lift_dz) between strikes.

    Uses a 2-stage cushioned descent (z + lift_dz -> z + soft_dz -> z) so held tools (e.g. mallet)
    do not bounce or slip out of the gripper on impact, and aborts early if a held tool is dropped.
    """
    q = _quat_norm(quat) if quat is not None else orient_quat(yaw_deg, pitch_deg, roll_deg)
    cur = state()
    init_grip = float(cur["robot"][f"{arm}_ee_joint_state"][0])
    holding_tool = init_grip >= 0.02
    completed = 0
    dropped_at: int | None = None

    for idx, pt in enumerate(points_xyz):
        x, y, z = (float(v) for v in pt)
        try:
            cur = _phase("approach", reach(arm, [*flange_for_jaw([x, y, z + lift_dz], q), *q], opening=None, max_steps=12, pos_tol=0.015))
            if soft_dz > 0.004 and lift_dz > soft_dz + 0.005:
                cur = _phase("descend", reach(arm, [*flange_for_jaw([x, y, z + soft_dz], q), *q], opening=None, max_steps=6, min_steps=3, pos_tol=0.016))
            cur = _phase("strike", reach(arm, [*flange_for_jaw([x, y, z], q), *q], opening=None, max_steps=max(7, contact_steps), min_steps=contact_steps, pos_tol=0.016))
            cur = _phase("lift", reach(arm, [*flange_for_jaw([x, y, z + lift_dz], q), *q], opening=None, max_steps=10, pos_tol=0.016))
        except MotionStopped as exc:
            result = summary(exc.snapshot, label="strike_stopped", verify_arm=arm, save_verify=True)
            return {**result, "ok": False, "failed_phase": exc.phase, "reason": exc.reason,
                    "completed_strikes": completed, "stopped_at_index": idx}
        completed = idx + 1
        if holding_tool and float(cur["robot"][f"{arm}_ee_joint_state"][0]) < 0.010:
            dropped_at = idx
            break
    res = summary(cur, label=f"strike_{arm}_{completed}of{len(points_xyz)}pts", verify_arm=arm, save_verify=True)
    res["ok"] = dropped_at is None and completed == len(points_xyz)
    res["completed_strikes"] = completed
    if dropped_at is not None:
        res["dropped_at_index"] = dropped_at
    return res


@_composite
def bimanual_sweep(
    pan_arm: str,
    pan_xyz: Iterable[float],
    pan_yaw: float,
    broom_arm: str,
    sweep_start_xyz: Iterable[float],
    sweep_end_xyz: Iterable[float],
    broom_yaw: float,
    *,
    pan_pitch: float = 0.0,
    pan_roll: float = 0.0,
    broom_pitch: float = 0.0,
    broom_roll: float = 0.0,
    hover_dz: float = 0.06,
    waypoints: int = 4,
) -> dict:
    """Hold the dustpan steady with pan_arm while sweeping broom_arm linearly from sweep_start to sweep_end.

    Ideal for sweep_blocks.
    """
    if pan_arm == broom_arm or pan_arm not in ("left", "right") or broom_arm not in ("left", "right"):
        raise ValueError("pan_arm and broom_arm must be opposite arms ('left' and 'right')")
    pq = orient_quat(pan_yaw, pan_pitch, pan_roll)
    bq = orient_quat(broom_yaw, broom_pitch, broom_roll)
    pan_pose = [*flange_for_jaw(pan_xyz, pq), *pq]
    s = np.asarray(list(sweep_start_xyz), dtype=float)
    e = np.asarray(list(sweep_end_xyz), dtype=float)

    def _pair(broom_pt):
        bp = [*flange_for_jaw(broom_pt, bq), *bq]
        return (pan_pose, bp) if pan_arm == "left" else (bp, pan_pose)

    cur = state()
    left_grip, right_grip = _opening(cur, "left"), _opening(cur, "right")
    lp, rp = _pair(s + np.array([0.0, 0.0, hover_dz]))
    cur = _phase("approach", reach_both(lp, left_grip, rp, right_grip, max_steps=16, pos_tol=0.018))
    lp, rp = _pair(s)
    cur = _phase("contact", reach_both(lp, left_grip, rp, right_grip, max_steps=10, pos_tol=0.018))
    n = max(1, int(waypoints))
    for i in range(1, n + 1):
        pt = s + (e - s) * (i / n)
        lp, rp = _pair(pt)
        cur = _phase("sweep", reach_both(lp, left_grip, rp, right_grip, max_steps=9, pos_tol=0.018))
    lp, rp = _pair(e + np.array([0.0, 0.0, hover_dz]))
    cur = _phase("retract", reach_both(lp, left_grip, rp, right_grip, max_steps=10, pos_tol=0.02))

    res = summary(cur, label="bimanual_sweep_done", save_verify=True)
    res["ok"] = True
    return res


@_composite
def bimanual_push(
    left_start_xyz: Iterable[float],
    left_end_xyz: Iterable[float],
    right_start_xyz: Iterable[float],
    right_end_xyz: Iterable[float],
    left_yaw: float = 90.0,
    right_yaw: float = 90.0,
    *,
    opening: float = 0.0,
    hover_dz: float = 0.07,
    waypoints: int = 12,
    lift_after: bool = True,
) -> dict:
    """Simultaneously push a straight bar/tool across the tabletop with both arms in parallel.

    Uses fine smooth waypoints (~1 cm increments) and default yaw=90 so the wide gripper rail
    approaches the tool gradually. Check the resulting block positions in the images.
    """
    lq = orient_quat(left_yaw, 0.0, 0.0)
    rq = orient_quat(right_yaw, 0.0, 0.0)
    ls = np.asarray(list(left_start_xyz), dtype=float)
    le = np.asarray(list(left_end_xyz), dtype=float)
    rs = np.asarray(list(right_start_xyz), dtype=float)
    re = np.asarray(list(right_end_xyz), dtype=float)

    dz = np.array([0.0, 0.0, hover_dz], dtype=float)
    cur = _phase("approach", reach_both(
        [*flange_for_jaw(ls + dz, lq), *lq], opening,
        [*flange_for_jaw(rs + dz, rq), *rq], opening,
        max_steps=14, min_steps=3, pos_tol=0.018,
    ))
    cur = _phase("contact", reach_both(
        [*flange_for_jaw(ls, lq), *lq], opening,
        [*flange_for_jaw(rs, rq), *rq], opening,
        max_steps=10, min_steps=3, pos_tol=0.015,
    ))
    n = max(1, int(waypoints))
    for i in range(1, n + 1):
        t = i / n
        lp = ls + (le - ls) * t
        rp = rs + (re - rs) * t
        cur = _phase("push", reach_both(
            [*flange_for_jaw(lp, lq), *lq], opening,
            [*flange_for_jaw(rp, rq), *rq], opening,
            max_steps=5, min_steps=2, pos_tol=0.012,
        ))
    if lift_after:
        cur = _phase("retract", reach_both(
            [*flange_for_jaw(le + dz, lq), *lq], opening,
            [*flange_for_jaw(re + dz, rq), *rq], opening,
            max_steps=9, min_steps=3, pos_tol=0.02,
        ))

    res = summary(cur, label="bimanual_push_done", save_verify=True)
    res["ok"] = True
    return res


# ---------------------------------------------------------------------------
# Host-side non-privileged perception & closed-loop eye-in-hand alignment
# ---------------------------------------------------------------------------

def perception_available() -> bool:
    """Return True if the host Grounded-SAM2 + Depth Anything V2 gateway is connected."""
    return _pt is not None and _pt.available()


def segment(
    queries: str | Sequence[str],
    *,
    cam: str = "head",
    frame: str | None = None,
    box_threshold: float = 0.22,
    text_threshold: float = 0.20,
    save_overlay: str | None = None,
) -> dict:
    """Run open-vocabulary Grounded-SAM2 + table-calibrated Depth Anything V2 on a public camera frame."""
    if not perception_available():
        raise RuntimeError("Perception gateway is not available in this session")
    st = state()
    frame_name = frame or _frame_for_cam(cam, st)
    cam_meta = camera_info(cam, st)
    res = _pt.segment(
        frame_name,
        queries,
        camera=cam_meta,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        save_overlay=save_overlay,
    )
    print(f"SEGMENT({cam}): count={res['count']} overlay={res['overlay_path']}", flush=True)
    return res


def segment_points(
    points_uv: Sequence[Sequence[float]],
    *,
    cam: str = "head",
    frame: str | None = None,
    save_overlay: str | None = None,
) -> dict:
    """Segment specific pixel prompts with SAM 2.1 + calibrated 3D geometry."""
    if not perception_available():
        raise RuntimeError("Perception gateway is not available in this session")
    st = state()
    frame_name = frame or _frame_for_cam(cam, st)
    cam_meta = camera_info(cam, st)
    res = _pt.segment_points(frame_name, points_uv, camera=cam_meta, save_overlay=save_overlay)
    print(f"SEGMENT_POINTS({cam}): count={res['count']} overlay={res['overlay_path']}", flush=True)
    return res


def depth_3d(
    points_uv: Sequence[Sequence[float]],
    *,
    cam: str = "head",
    frame: str | None = None,
) -> dict:
    """Return table-calibrated 3D world coordinates and heights for pixel list."""
    if not perception_available():
        raise RuntimeError("Perception gateway is not available in this session")
    st = state()
    frame_name = frame or _frame_for_cam(cam, st)
    cam_meta = camera_info(cam, st)
    return _pt.depth_3d(frame_name, points_uv, camera=cam_meta)


def triangulate(
    uv_a: Sequence[float],
    cam_a: dict,
    uv_b: Sequence[float],
    cam_b: dict,
) -> dict:
    """Triangulate a 3D world point from two calibrated camera observations (e.g. head + wrist)."""
    if not perception_available():
        raise RuntimeError("Perception gateway is not available in this session")
    return _pt.triangulate(uv_a, cam_a, uv_b, cam_b)


def visual_diff(
    before_frame: str,
    after_frame: str,
    *,
    roi_xyxy: Sequence[float] | None = None,
    pixel_threshold: float = 18.0,
    save_overlay: str | None = None,
) -> dict:
    """Quantify before/after change in an ROI and save a compact Before|After|Diff overlay."""
    if not perception_available():
        raise RuntimeError("Perception gateway is not available in this session")
    res = _pt.visual_diff(
        before_frame, after_frame, roi_xyxy=roi_xyxy, pixel_threshold=pixel_threshold, save_overlay=save_overlay
    )
    print(
        f"VISUAL_DIFF: changed={res['changed_fraction']*100:.1f}% significant={res['significant_change']} overlay={res['overlay_path']}",
        flush=True,
    )
    return res


def overlay_candidates(
    candidates: Sequence[dict],
    *,
    cam: str = "head",
    frame: str | None = None,
    save_overlay: str | None = None,
) -> dict:
    """Render MOKA/PIVOT-style numbered candidate points/orientations on a camera frame."""
    if not perception_available():
        raise RuntimeError("Perception gateway is not available in this session")
    st = state()
    frame_name = frame or _frame_for_cam(cam, st)
    return _pt.overlay_candidates(frame_name, candidates, save_overlay=save_overlay)


def measure_container(
    query: str = "cardboard box",
    *,
    cam: str = "head",
    frame: str | None = None,
    safe_margin_m: float = 0.028,
    register_obstacle: bool = True,
    obstacle_margin: float = 0.055,
    obstacle_extra_z: float = 0.04,
    save_overlay: str | None = None,
) -> dict:
    """Measure an open container's interior floor cavity vs raised outer walls/flaps (RGB + calibrated depth).

    When `register_obstacle=True`, automatically registers the container's outer bounds as an obstacle
    keep-out zone so nearby picks lift high first and route clear of the walls/flaps.
    """
    if not perception_available():
        raise RuntimeError("measure_container requires the perception gateway")
    st = state()
    frame_name = frame or _frame_for_cam(cam, st)
    cam_meta = camera_info(cam, st)
    res = _pt.measure_container(
        frame_name,
        query=query,
        camera=cam_meta,
        safe_margin_m=safe_margin_m,
        save_overlay=save_overlay,
    )
    if register_obstacle:
        ox0, oy0, ox1, oy1 = res["outer_xy_bounds"]
        add_obstacle(
            "container",
            ox0,
            oy0,
            ox1,
            oy1,
            res["rim_z"] + float(obstacle_extra_z),
            margin=obstacle_margin,
        )
    print(
        f"CONTAINER({query}): interior_center={res['interior_center_xyz']} safe_bounds={res['safe_drop_bounds']} "
        f"floor_z={res['floor_z']} rim_z={res['rim_z']} overlay={res['overlay_path']}",
        flush=True,
    )
    return res


@_composite
def place_in_container(
    arm: str,
    x: float,
    y: float,
    floor_z: float | None = None,
    yaw_deg: float = 0.0,
    *,
    container: dict | None = None,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    drop_clearance: float = 0.042,
    carry_z: float | None = None,
    clamp_to_safe: bool = True,
    via_xy: Sequence[float] | None = None,
) -> dict:
    """Safely insert and release a held object inside an open container without striking walls or flaps.

    - Optionally clamps (x, y) inside `container['safe_drop_bounds']` so release never hits a rim/flap.
    - Lifts & rotates high above the flaps (`carry_z ~ 0.94 m`) before moving horizontally over the interior.
    - Descends in stages with contact-stall protection: if blocked by a rim, stops immediately and retracts UP!
    - Releases cleanly at `floor_z + drop_clearance` and retracts straight vertically above the flaps.
    """
    before_head = state()["frame"]
    tx, ty = float(x), float(y)
    fz = float(floor_z) if floor_z is not None else (float(container["floor_z"]) if container else TABLE_Z + 0.018)
    rim_z = float(container["rim_z"]) if container and "rim_z" in container else TABLE_Z + 0.13
    clamped = False
    if container and clamp_to_safe and "safe_drop_bounds" in container:
        sx0, sy0, sx1, sy1 = [float(v) for v in container["safe_drop_bounds"]]
        nx = max(sx0, min(sx1, tx))
        ny = max(sy0, min(sy1, ty))
        if abs(nx - tx) > 1e-4 or abs(ny - ty) > 1e-4:
            print(f"  [place_in_container] Clamped ({tx:.3f},{ty:.3f}) -> safe interior ({nx:.3f},{ny:.3f})", flush=True)
            tx, ty = nx, ny
            clamped = True

    q = orient_quat(yaw_deg, pitch_deg, roll_deg)
    cur = state()
    cur_jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])
    init_grip = float(cur["robot"][f"{arm}_ee_joint_state"][0])
    holding = init_grip >= 0.014

    desired_carry = min(0.945, carry_z) if carry_z is not None else min(0.945, max(cur_jaw[2], rim_z + 0.055, 0.935))
    high_z = min(0.910, desired_carry)
    cur = _phase("raise", reach(arm, [*flange_for_jaw([cur_jaw[0], cur_jaw[1], high_z], q), *q], opening=None, max_steps=28, pos_tol=0.02))
    if desired_carry > 0.912:
        ok_hi, cur_hi = reach(arm, [*flange_for_jaw([cur_jaw[0], cur_jaw[1], desired_carry], q), *q], opening=None, max_steps=8, pos_tol=0.022)
        if ok_hi:
            cur = cur_hi
            high_z = desired_carry

    # Carry smoothly at high_z over the interior center
    cur_jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])
    legs: list[tuple[float, float, float, float]] = []
    if via_xy is not None:
        vx, vy = float(via_xy[0]), float(via_xy[1])
        legs.append((cur_jaw[0], cur_jaw[1], vx, vy))
        legs.append((vx, vy, tx, ty))
    else:
        legs.append((cur_jaw[0], cur_jaw[1], tx, ty))
    for leg_idx, (sx, sy, ex, ey) in enumerate(legs):
        dist = math.hypot(ex - sx, ey - sy)
        n_seg = max(1, min(18, int(math.ceil(dist / 0.015))))
        for i in range(1, n_seg + 1):
            t = i / n_seg
            cx, cy = sx + (ex - sx) * t, sy + (ey - sy) * t
            is_last = (leg_idx == len(legs) - 1) and (i == n_seg)
            ok, cur = reach(
                arm,
                [*flange_for_jaw([cx, cy, high_z], q), *q],
                opening=None,
                max_steps=10 if is_last else 4,
                min_steps=3 if is_last else 2,
                pos_tol=0.016 if is_last else 0.022,
            )
            _phase("carry", (ok, cur))
            if holding and float(cur["robot"][f"{arm}_ee_joint_state"][0]) < 0.02:
                res = summary(cur, label=f"place_in_container_{arm}_dropped", verify_arm=arm, save_verify=True)
                res.update({"ok": False, "failed_phase": "carry", "dropped": True})
                return res

    # Staged vertical descent with stall/rim-contact protection
    drop_z = max(fz + float(drop_clearance), TABLE_Z + 0.045)
    span = max(0.0, high_z - drop_z)
    n_desc = max(2, min(6, int(math.ceil(span / 0.025))))
    for i in range(1, n_desc + 1):
        zi = high_z - span * (i / n_desc)
        ok_d, cur = reach(
            arm,
            [*flange_for_jaw([tx, ty, zi], q), *q],
            opening=None,
            max_steps=9,
            min_steps=2,
            pos_tol=0.016,
            abort_on_stall=True,
        )
        if not ok_d:
            # Blocked on rim/object! Immediately retract straight UP without releasing or crushing!
            _, cur = reach(arm, [*flange_for_jaw([tx, ty, high_z], q), *q], opening=None, max_steps=12, pos_tol=0.022)
            res = summary(cur, label=f"place_in_container_{arm}_blocked_retracted", verify_arm=arm, save_verify=True)
            res.update({"ok": False, "failed_phase": "descend", "blocked": True, "clamped": clamped})
            return res

    cur = _phase("release", reach(arm, [*flange_for_jaw([tx, ty, drop_z], q), *q], opening=1.0, max_steps=10, min_steps=7, pos_tol=0.025), released_arm=arm)
    # Two-stage vertical retract straight up above flaps
    cur = _phase("retract", reach(arm, [*flange_for_jaw([tx, ty, min(0.905, high_z)], q), *q], opening=1.0, max_steps=10, pos_tol=0.02))
    if high_z > 0.910:
        _, cur = reach(arm, [*flange_for_jaw([tx, ty, high_z], q), *q], opening=1.0, max_steps=8, pos_tol=0.022)

    res = summary(cur, label=f"place_in_container_{arm}_done", verify_arm=arm, save_verify=True)
    res["ok"] = True
    res["clamped"] = clamped
    res["requested_target_world"] = [round(tx, 4), round(ty, 4), round(drop_z, 4)]
    if perception_available():
        try:
            u, v = pixel_of([tx, ty, fz])
            roi = [max(0.0, u - 70), max(0.0, v - 70), u + 70, v + 70]
            res["visual_diff"] = visual_diff(
                before_head, res["frame"], roi_xyxy=roi, save_overlay=f"box_diff_{res['step']:04d}.jpg"
            )
        except Exception:
            pass
    return res


@_composite
def wrist_align(
    arm: str,
    query: str | Sequence[str],
    hover_xyz: Iterable[float] | None = None,
    *,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    opening: float | None = None,
    target_plane_z: float | None = None,
    max_iters: int = 2,
    tol_m: float = 0.008,
    align_yaw: bool = False,
    box_threshold: float = 0.20,
    max_shift_m: float = 0.075,
) -> dict:
    """Closed-loop eye-in-hand XY (and optional yaw) alignment using the live wrist camera.

    Moves `arm` to `hover_xyz` (if given), runs Grounded-SAM2 on the wrist camera with live
    wrist hand-eye extrinsics, selects the detection nearest to the current jaw XY, and
    iteratively shifts the jaw over the measured object center until within `tol_m`.
    """
    if not perception_available():
        raise RuntimeError("wrist_align requires the perception gateway")
    cur = state()
    cur_jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])
    target_xy = [float(hover_xyz[0]), float(hover_xyz[1])] if hover_xyz is not None else [cur_jaw[0], cur_jaw[1]]
    hover_z = float(hover_xyz[2]) if hover_xyz is not None else max(cur_jaw[2], TABLE_Z + 0.095)
    hover_z = min(0.925, hover_z)
    cur_yaw = float(yaw_deg)
    q = orient_quat(cur_yaw, pitch_deg, roll_deg)
    cur = _safe_transit_to_hover(arm, target_xy[0], target_xy[1], hover_z, q, opening)

    best_det = None
    last_overlay = None
    aligned = False
    cam_name = f"{arm}_wrist"

    for it in range(max(1, int(max_iters))):
        jaw_now = jaw_center(cur["robot"][f"{arm}_ee_pose"])
        seg = segment(query, cam=cam_name, box_threshold=box_threshold, save_overlay=f"wrist_align_{arm}_{cur['step']:04d}.jpg")
        last_overlay = seg.get("overlay_path")
        cands = seg.get("objects") or []
        if not cands:
            break
        # Pick detection closest in world XY to current jaw center
        plane_z = target_plane_z if target_plane_z is not None else None
        scored = []
        for obj in cands:
            if "centroid_uv" in obj and plane_z is not None:
                try:
                    px, py, _ = project_cam(obj["centroid_uv"][0], obj["centroid_uv"][1], plane_z, cam=cam_name, st=cur)
                except ValueError:
                    px, py = obj.get("center_xyz", [jaw_now[0], jaw_now[1], TABLE_Z])[:2]
            elif "center_xyz" in obj:
                px, py = obj["center_xyz"][:2]
            else:
                continue
            dist = math.hypot(px - jaw_now[0], py - jaw_now[1])
            scored.append((dist, px, py, obj))
        if not scored:
            break
        scored.sort(key=lambda item: item[0])
        dist, det_x, det_y, best_det = scored[0]
        if dist > max_shift_m:
            # Guard against snapping onto a wrong distant object
            break
        if align_yaw and "grasp_yaw_deg" in best_det:
            cur_yaw = float(best_det["grasp_yaw_deg"])
        target_xy = [det_x, det_y]
        if dist <= tol_m:
            aligned = True
            break
        q = orient_quat(cur_yaw, pitch_deg, roll_deg)
        cur = _phase("servo", reach(arm, [*flange_for_jaw([det_x, det_y, hover_z], q), *q], opening=opening, max_steps=10, pos_tol=0.010))
        if it == max_iters - 1:
            jaw_after = jaw_center(cur["robot"][f"{arm}_ee_pose"])
            aligned = math.hypot(det_x - jaw_after[0], det_y - jaw_after[1]) <= max(tol_m * 1.5, 0.012)

    res = summary(cur, label=f"wrist_align_{arm}", verify_arm=arm, save_verify=True)
    res["ok"] = True
    res["aligned"] = bool(aligned)
    res["aligned_xy"] = [round(target_xy[0], 4), round(target_xy[1], 4)]
    res["aligned_yaw_deg"] = round(cur_yaw, 1)
    res["wrist_overlay"] = last_overlay
    if best_det is not None:
        res["detection"] = best_det
    return res


@_composite
def pick_aligned(
    arm: str,
    query: str | Sequence[str],
    rough_xyz: Sequence[float],
    *,
    jaw_z: float | None = None,
    yaw_deg: float | None = None,
    align_yaw: bool = True,
    hover_dz: float = 0.08,
    lift_dz: float = 0.14,
    pre_open: float = 1.0,
    max_align_iters: int = 2,
    box_threshold: float = 0.20,
) -> dict:
    """Hover over rough_xyz -> wrist-camera visual servo align -> smooth pick -> visual_diff verify."""
    before_head = state()["frame"]
    rx, ry = float(rough_xyz[0]), float(rough_xyz[1])
    rz = float(rough_xyz[2]) if len(rough_xyz) >= 3 else TABLE_Z + 0.025
    hover_z = min(0.905, max(rz + hover_dz, TABLE_Z + 0.095))
    init_yaw = 0.0 if yaw_deg is None else float(yaw_deg)

    align_res = None
    final_x, final_y, final_yaw = rx, ry, init_yaw
    final_jaw_z = jaw_z if jaw_z is not None else rz

    if perception_available():
        align_res = wrist_align(
            arm,
            query,
            [rx, ry, hover_z],
            yaw_deg=init_yaw,
            opening=pre_open,
            target_plane_z=final_jaw_z,
            max_iters=max_align_iters,
            align_yaw=align_yaw and (yaw_deg is None),
            box_threshold=box_threshold,
        )
        if align_res.get("ok") and align_res.get("detection") is not None:
            final_x, final_y = align_res["aligned_xy"]
            if align_yaw and yaw_deg is None:
                final_yaw = align_res["aligned_yaw_deg"]
            if jaw_z is None and "recommended_jaw_z" in align_res["detection"]:
                final_jaw_z = float(align_res["detection"]["recommended_jaw_z"])

    pick_res = pick_world(
        arm,
        final_x,
        final_y,
        final_jaw_z,
        final_yaw,
        approach_dz=max(0.045, hover_z - final_jaw_z),
        lift_dz=lift_dz,
        pre_open=pre_open,
    )
    if align_res is not None:
        pick_res["wrist_align"] = {
            "aligned": align_res.get("aligned", False),
            "aligned_xy": align_res.get("aligned_xy"),
            "aligned_yaw_deg": align_res.get("aligned_yaw_deg"),
            "wrist_overlay": align_res.get("wrist_overlay"),
        }
    if perception_available():
        try:
            u, v = pixel_of([final_x, final_y, final_jaw_z])
            roi = [max(0.0, u - 55), max(0.0, v - 55), u + 55, v + 55]
            pick_res["visual_diff"] = visual_diff(
                before_head, pick_res["frame"], roi_xyxy=roi, save_overlay=f"pick_diff_{pick_res['step']:04d}.jpg"
            )
        except Exception:
            pass
    return pick_res


@_composite
def place_aligned(
    arm: str,
    target_xyz: Sequence[float],
    yaw_deg: float = 0.0,
    *,
    align_query: str | Sequence[str] | None = None,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    carry_z: float | None = None,
    release_lift: float = 0.09,
    gentle_dz: float = 0.035,
    via_xy: Sequence[float] | None = None,
    box_threshold: float = 0.20,
) -> dict:
    """High carry -> optional wrist-camera alignment over base/container -> gentle release -> visual_diff."""
    before_head = state()["frame"]
    tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
    align_res = None

    if align_query is not None and perception_available():
        cur_jaw = jaw_center(state()["robot"][f"{arm}_ee_pose"])
        high_z = min(0.910, carry_z) if carry_z is not None else min(0.905, max(cur_jaw[2], tz + 0.085))
        q = orient_quat(yaw_deg, pitch_deg, roll_deg)
        _phase("raise", reach(arm, [*flange_for_jaw([cur_jaw[0], cur_jaw[1], high_z], q), *q], opening=None, max_steps=28, pos_tol=0.02))
        align_res = wrist_align(
            arm,
            align_query,
            [tx, ty, high_z],
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            opening=None,
            target_plane_z=tz,
            max_iters=1,
            align_yaw=False,
            box_threshold=box_threshold,
            max_shift_m=0.055,
        )
        if align_res.get("ok") and align_res.get("detection") is not None:
            tx, ty = align_res["aligned_xy"]

    place_res = place_world(
        arm,
        tx,
        ty,
        tz,
        yaw_deg,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        carry_z=carry_z,
        release_lift=release_lift,
        gentle_dz=gentle_dz,
        via_xy=via_xy,
    )
    if align_res is not None:
        place_res["wrist_align"] = {
            "aligned": align_res.get("aligned", False),
            "aligned_xy": align_res.get("aligned_xy"),
            "wrist_overlay": align_res.get("wrist_overlay"),
        }
    if perception_available():
        try:
            u, v = pixel_of([tx, ty, tz])
            roi = [max(0.0, u - 60), max(0.0, v - 60), u + 60, v + 60]
            place_res["visual_diff"] = visual_diff(
                before_head, place_res["frame"], roi_xyxy=roi, save_overlay=f"place_diff_{place_res['step']:04d}.jpg"
            )
        except Exception:
            pass
    return place_res


def measure_rims(
    query: str = "bowl",
    *,
    cam: str = "head",
    frame: str | None = None,
    box_threshold: float = 0.25,
    save_overlay: str | None = None,
) -> dict:
    """Detect circular/rimmed objects (bowls, cups) and return true 3D rim centers, radii, and radial grasp candidates."""
    if not perception_available():
        raise RuntimeError("measure_rims requires the perception gateway")
    st = state()
    frame_name = frame or _frame_for_cam(cam, st)
    cam_meta = camera_info(cam, st)
    res = _pt.measure_rims(
        frame_name,
        query=query,
        camera=cam_meta,
        box_threshold=box_threshold,
        save_overlay=save_overlay,
    )
    print(f"RIMS({query}): count={res['count']} overlay={res['overlay_path']}", flush=True)
    return res


def _best_symmetric_yaw(arm: str, yaw_deg: float) -> float:
    """Choose between equivalent parallel-jaw yaws (yaw vs yaw +/- 180) closest to current wrist pose."""
    cur_q = state()["robot"][f"{arm}_ee_pose"][3:]
    base = ((float(yaw_deg) + 180.0) % 360.0) - 180.0
    alt = ((base + 360.0) % 360.0) - 180.0
    if abs(alt - base) < 1e-3:
        alt = base - 180.0 if base > 0 else base + 180.0
    q1, q2 = down_quat(base), down_quat(alt)
    d1 = abs(sum(a * b for a, b in zip(cur_q, q1)))
    d2 = abs(sum(a * b for a, b in zip(cur_q, q2)))
    return base if d1 >= d2 else alt


def choose_inward_phi(arm: str, target_center_xy: Sequence[float]) -> float:
    """Return a rim angle phi_deg pointing from target_center_xy toward the arm's home shoulder.

    Grasping a bowl/cup on this inward rim ensures `target_center + rim_offset` pulls the jaw
    CLOSER to the arm's shoulder during concentric placement instead of exceeding outer IK limits.
    """
    hx, hy = float(HOME_ROBOT[f"{arm}_ee_pose"][0]), float(HOME_ROBOT[f"{arm}_ee_pose"][1])
    dx = hx - float(target_center_xy[0])
    dy = hy - float(target_center_xy[1])
    if math.hypot(dx, dy) < 1e-4:
        return -90.0
    return round(math.degrees(math.atan2(dy, dx)), 1)


@_composite
def pick_rim(
    arm: str,
    center_xy: Sequence[float],
    radius_m: float,
    rim_z: float,
    *,
    phi_deg: float | None = None,
    target_center_xy: Sequence[float] | None = None,
    pinch_depth: float = 0.022,
    pre_open: float = 0.85,
    approach_dz: float = 0.075,
    lift_dz: float = 0.125,
) -> dict:
    """Pinch a circular rim wall radially (one finger inside, one outside) and lift upright.

    If `phi_deg is None`, automatically chooses the inward rim angle toward `arm`'s shoulder
    (referenced to `target_center_xy` if provided, else `center_xy`) so concentric placement stays
    well inside the arm's IK workspace. Jaws open radially with symmetric 180-deg yaw selection.
    Returns `rim_offset_xy` so `place_concentric` can align the bowl CENTER directly onto another bowl!
    """
    before_head = state()["frame"]
    cx, cy = float(center_xy[0]), float(center_xy[1])
    rad = float(radius_m)
    chosen_phi = choose_inward_phi(arm, target_center_xy if target_center_xy is not None else (cx, cy)) if phi_deg is None else float(phi_deg)
    a = math.radians(chosen_phi)
    rx = cx + rad * math.cos(a)
    ry = cy + rad * math.sin(a)
    raw_yaw = ((chosen_phi + 90.0) % 180.0) - 90.0
    yaw_deg = _best_symmetric_yaw(arm, raw_yaw)
    jaw_z = max(TABLE_Z + 0.012, float(rim_z) - float(pinch_depth))

    res = pick_world(
        arm,
        rx,
        ry,
        jaw_z,
        yaw_deg,
        approach_dz=approach_dz,
        lift_dz=lift_dz,
        pre_open=pre_open,
    )
    res["rim_pick"] = {
        "center_xy": [round(cx, 4), round(cy, 4)],
        "rim_xy": [round(rx, 4), round(ry, 4)],
        "rim_offset_xy": [round(rx - cx, 4), round(ry - cy, 4)],
        "phi_deg": round(chosen_phi, 1),
        "yaw_deg": round(yaw_deg, 1),
        "jaw_z": round(jaw_z, 4),
    }
    if perception_available():
        try:
            u, v = pixel_of([cx, cy, rim_z])
            roi = [max(0.0, u - 70), max(0.0, v - 70), u + 70, v + 70]
            res["visual_diff"] = visual_diff(
                before_head, res["frame"], roi_xyxy=roi, save_overlay=f"rim_pick_diff_{res['step']:04d}.jpg"
            )
        except Exception:
            pass
    return res


@_composite
def place_concentric(
    arm: str,
    target_center_xy: Sequence[float],
    target_rim_z: float,
    rim_offset_xy: Sequence[float],
    yaw_deg: float,
    *,
    layer_dz: float = 0.026,
    carry_z: float | None = 0.915,
    release_lift: float = 0.11,
    via_xy: Sequence[float] | None = None,
) -> dict:
    """Nest a rim-grasped bowl/cup concentrically onto a target center by compensating `rim_offset_xy`.

    Moves the jaw to `target_center_xy + rim_offset_xy` high above the target, descends gently with
    stall protection to `target_rim_z + layer_dz`, releases cleanly, and retracts straight up.
    """
    before_head = state()["frame"]
    tcx, tcy = float(target_center_xy[0]), float(target_center_xy[1])
    ox, oy = float(rim_offset_xy[0]), float(rim_offset_xy[1])
    jx, jy = tcx + ox, tcy + oy
    drop_jaw_z = max(TABLE_Z + 0.025, float(target_rim_z) + float(layer_dz))

    res = place_world(
        arm,
        jx,
        jy,
        drop_jaw_z,
        yaw_deg,
        carry_z=carry_z,
        release_lift=release_lift,
        gentle_dz=0.04,
        via_xy=via_xy,
    )
    res["target_center_xy"] = [round(tcx, 4), round(tcy, 4)]
    res["compensated_jaw_xy"] = [round(jx, 4), round(jy, 4)]
    if perception_available():
        try:
            u, v = pixel_of([tcx, tcy, target_rim_z])
            roi = [max(0.0, u - 75), max(0.0, v - 75), u + 75, v + 75]
            res["visual_diff"] = visual_diff(
                before_head, res["frame"], roi_xyxy=roi, save_overlay=f"nest_diff_{res['step']:04d}.jpg"
            )
        except Exception:
            pass
    return res
