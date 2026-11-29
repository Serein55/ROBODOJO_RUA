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

try:
    from arx5_kinematics import ARX5Kinematics as _ARX5Kinematics
except ImportError:
    _ARX5Kinematics = None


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
KIN = _ARX5Kinematics(HOME_ROBOT, table_z=TABLE_Z) if _ARX5Kinematics is not None else None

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


def fk_links(arm: str, q: Sequence[float] | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Offline URDF forward kinematics returning world [(p_i, R_i)] for base_link and link1..link6 (0 sim steps)."""
    if KIN is None:
        raise RuntimeError("arx5_kinematics module is not available")
    if q is None:
        q = state()["robot"][f"{arm}_arm_joint_state"]
    return KIN.fk_links(arm, q)


def arm_capsules(arm: str, q: Sequence[float] | None = None) -> list[tuple[str, np.ndarray, np.ndarray, float]]:
    """Return world-frame 5-capsule (+ wrist camera) approximation of ARX X5 arm at joint state q."""
    if KIN is None:
        raise RuntimeError("arx5_kinematics module is not available")
    if q is None:
        q = state()["robot"][f"{arm}_arm_joint_state"]
    return KIN.arm_capsules(arm, q)


def check_arm_collision(
    arm: str,
    q: Sequence[float] | None = None,
    *,
    obstacles: Sequence[dict] | None = None,
    ignore_obstacles: Sequence[str] = (),
    ignore_links: Sequence[str] = (),
) -> dict:
    """Offline 5-capsule whole-arm collision check against registered 3D obstacle boxes and tabletop."""
    if KIN is None:
        return {"colliding": False, "min_clearance_m": 9.99, "worst_link": "", "worst_obstacle": "", "per_link": {}}
    if q is None:
        q = state()["robot"][f"{arm}_arm_joint_state"]
    obs = list(_OBSTACLES.values()) if obstacles is None else list(obstacles)
    return KIN.check_arm_collision(arm, q, obs, ignore_obstacles=ignore_obstacles, ignore_links=ignore_links)


def check_pose_collision(
    arm: str,
    jaw_xyz: Sequence[float],
    quat_wxyz: Sequence[float],
    *,
    q_init: Sequence[float] | None = None,
    obstacles: Sequence[dict] | None = None,
    ignore_obstacles: Sequence[str] = (),
    ignore_links: Sequence[str] = ("gripper",),
) -> dict:
    """Solve offline IK for a target jaw pose and run 5-capsule whole-arm collision check (0 sim steps)."""
    if KIN is None:
        return {"ik_ok": True, "colliding": False, "min_clearance_m": 9.99}
    if q_init is None:
        q_init = state()["robot"][f"{arm}_arm_joint_state"]
    ik = KIN.solve_ik_jaw(arm, jaw_xyz, quat_wxyz, q_init=q_init)
    if not ik["ok"]:
        return {"ik_ok": False, "colliding": True, "reason": "ik_unreachable", **ik}
    obs = list(_OBSTACLES.values()) if obstacles is None else list(obstacles)
    col = KIN.check_arm_collision(arm, ik["q"], obs, ignore_obstacles=ignore_obstacles, ignore_links=ignore_links)
    return {"ik_ok": True, **ik, **col}


def solve_best_grasp_ik(
    arm: str,
    target_jaw_xyz: Sequence[float],
    *,
    symmetry: str = "cylindrical",
    base_yaw_deg: float = 0.0,
    tilt_range_deg: Sequence[float] = (0.0, 12.0, 22.0, 32.0),
    yaw_samples: int = 8,
    obstacles: Sequence[dict] | None = None,
    ignore_obstacles: Sequence[str] = (),
    allow_180_flip: bool = True,
) -> dict:
    """Offline grasp-family batch IK optimizer (0 sim steps): tries 0..32 deg forward tilt + yaw + 180-deg flip.

    Ranks feasible grasps by: whole-arm collision-free > joint-limit margin (J6/J5/J2/J3) > minimum wrist turn.
    If unreachable even with tilt, returns `ok=False, suggest_pull_closer=True` so caller can invoke `pull_closer()`.
    """
    if KIN is None:
        q = down_quat(base_yaw_deg)
        return {"ok": True, "arm": arm, "quat": q, "yaw_deg": float(base_yaw_deg), "tilt_deg": 0.0, "colliding": False}
    cur = state()
    q_cur = cur["robot"][f"{arm}_arm_joint_state"]
    obs = list(_OBSTACLES.values()) if obstacles is None else list(obstacles)
    return KIN.solve_best_grasp_ik(
        arm,
        target_jaw_xyz,
        symmetry=symmetry,
        base_yaw_deg=base_yaw_deg,
        tilt_range_deg=tilt_range_deg,
        yaw_samples=yaw_samples,
        q_current=q_cur,
        obstacles=obs,
        ignore_obstacles=ignore_obstacles,
        allow_180_flip=allow_180_flip,
    )


def _plan_whole_arm_transit(
    arm: str,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    base_z: float,
    q_wxyz: list[float],
    q_current: Sequence[float],
    default_waypoints: list[tuple[float, float]],
) -> tuple[float, list[tuple[float, float]], dict]:
    """Offline 5-capsule whole-arm trajectory planner for obstacle-free transit (0 sim steps).

    Tries in order:
      1) Current height & default waypoints;
      2) Higher transit Z (high-elbow clearance over boxes/racks);
      3) Front (-Y), outer flank (-X/+X), and rear (+Y) detour corridors.
    Returns (chosen_z, chosen_xy_waypoints, report_dict).
    """
    if KIN is None or not _OBSTACLES:
        return base_z, default_waypoints, {"checked": False, "colliding": False}

    obs_list = list(_OBSTACLES.values())
    sx, sy = start_xy
    gx, gy = goal_xy

    def _eval_route(z_val: float, wps: list[tuple[float, float]]) -> dict:
        pts = [(sx, sy), *wps]
        q_seq: list[list[float]] = [list(q_current)]
        q_prev = q_current
        for px, py in pts[1:]:
            ik = KIN.solve_ik_jaw(arm, [px, py, z_val], q_wxyz, q_init=q_prev, pos_tol=0.005, ori_tol_deg=2.0, max_iters=26, multi_start=False)
            if not ik["ok"]:
                return {"feasible": False, "colliding": True, "min_clearance_m": -1.0, "worst_link": "", "worst_obstacle": "ik_unreachable"}
            q_seq.append(ik["q"])
            q_prev = ik["q"]
        col = KIN.check_trajectory_collision(arm, q_seq, obs_list, substeps=4)
        length = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))
        return {"feasible": True, "length": length, **col}

    # Candidate heights: current, then high-elbow steps
    cand_zs = [base_z]
    for zh in (0.935, 0.960):
        if zh > base_z + 0.012:
            cand_zs.append(zh)

    # Candidate XY waypoint sets: default first, then corridors around combined obstacle bbox
    min_x = min(r["x_min"] for r in obs_list) - 0.04
    max_x = max(r["x_max"] for r in obs_list) + 0.04
    min_y = min(r["y_min"] for r in obs_list) - 0.04
    max_y = max(r["y_max"] for r in obs_list) + 0.04
    cand_paths: list[list[tuple[float, float]]] = [list(default_waypoints)]
    outer_x = max(-0.46, min_x) if arm == "left" else min(0.46, max_x)
    for extra in (
        [(sx, max(-0.34, min_y)), (gx, max(-0.34, min_y)), (gx, gy)],
        [(outer_x, sy), (outer_x, gy), (gx, gy)],
        [(sx, min(0.24, max_y)), (gx, min(0.24, max_y)), (gx, gy)],
    ):
        # Filter duplicates / out-of-bounds
        if all(abs(px) <= 0.52 and -0.36 <= py <= 0.26 for px, py in extra):
            cand_paths.append(extra)

    best_choice: tuple[float, list[tuple[float, float]], dict] | None = None
    best_rank: tuple[int, float] | None = None

    for z_idx, z_val in enumerate(cand_zs):
        for p_idx, wps in enumerate(cand_paths):
            ev = _eval_route(z_val, wps)
            if not ev["feasible"]:
                continue
            # Immediately accept default route if completely collision-free with >1.5 cm margin!
            if z_idx == 0 and p_idx == 0 and not ev["colliding"] and ev["min_clearance_m"] >= 0.015:
                return z_val, wps, {"checked": True, "strategy": "direct", **ev}
            # Rank: collision-free (0) strictly beats colliding (1); among collision-free prefer shorter; among colliding prefer larger clearance
            if not ev["colliding"]:
                rank = (0, float(ev["length"]) + 0.08 * z_idx)
            else:
                rank = (1, -float(ev["min_clearance_m"]))
            if best_rank is None or rank < best_rank:
                best_rank = rank
                strat = "high_elbow" if (p_idx == 0 and z_idx > 0) else ("detour" if p_idx > 0 else "direct")
                best_choice = (z_val, wps, {"checked": True, "strategy": strat, **ev})

    if best_choice is not None:
        z_sel, wps_sel, rep = best_choice
        if rep.get("colliding"):
            alt = "right" if arm == "left" else "left"
            print(
                f"  [whole-arm collision warning] {arm} {rep.get('worst_link')} vs {rep.get('worst_obstacle')} "
                f"(clear={rep.get('min_clearance_m'):.3f}m); consider using {alt} arm or table_regrasp/bimanual_handoff",
                flush=True,
            )
        return z_sel, wps_sel, rep
    return base_z, default_waypoints, {"checked": True, "colliding": False, "strategy": "fallback"}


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
    """Lift arm high FIRST at current XY, verify whole-arm capsule clearance around obstacles, then descend to hover_z."""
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
    desired_transit_z = min(0.955, desired_transit_z)

    # 0. P0 Fast Empty-Handed Joint-Space Direct-to-Hover (cuts ~40 steps -> ~10-14 steps when 5-capsule clear!)
    is_empty = (opening is not None and float(opening) >= 0.8) or (
        opening is None and float(cur["robot"][f"{arm}_ee_joint_state"][0]) >= 0.85
    )
    if is_empty and KIN is not None and via_xy is None and horiz_dist > 0.04:
        q_cur = np.asarray(cur["robot"][f"{arm}_arm_joint_state"], dtype=float)
        ik_hov = KIN.solve_ik_jaw(arm, [tx, ty, hover_z], q, q_init=q_cur, pos_tol=0.005, ori_tol_deg=2.0, max_iters=32, multi_start=True)
        if ik_hov["ok"]:
            q_hov = np.asarray(ik_hov["q"], dtype=float)
            obs_list = list(_OBSTACLES.values())
            # Ensure whole arm clears obstacles AND gripper stays safely above tabletop items (>= TABLE_Z + 0.055) along arc
            col_ok = True
            if obs_list:
                col_ok = not KIN.check_trajectory_collision(arm, [q_cur, q_hov], obs_list, substeps=6)["colliding"]
            if col_ok:
                min_arc_z = min(float(KIN.fk_jaw(arm, (1.0 - t) * q_cur + t * q_hov)[0][2]) for t in (0.2, 0.4, 0.6, 0.8))
                if min_arc_z >= TABLE_Z + 0.055:
                    ok_fj, cur_fj, _, _ = _stream_joint_path(
                        arm, q_hov, opening=opening, max_joint_step_rad=0.22, settle_steps=3, check_drop=False
                    )
                    if ok_fj:
                        return cur_fj
                    cur = cur_fj
                    cur_jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])

    # 1. Lift straight up at current XY BEFORE moving horizontally!
    if horiz_dist > 0.035 or cur_jaw[2] < hover_z - 0.01:
        cur = _lift_in_place(arm, desired_transit_z, q, opening)
        cur_jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])

    active_z = max(hover_z, min(desired_transit_z, cur_jaw[2] + 0.01))
    # 2. Compute obstacle-avoiding XY waypoints (upgraded with 5-capsule whole-arm collision check!)
    waypoints_xy: list[tuple[float, float]] = []
    if via_xy is not None:
        if len(via_xy) == 2 and isinstance(via_xy[0], (int, float)):
            waypoints_xy.append((float(via_xy[0]), float(via_xy[1])))
        else:
            waypoints_xy.extend((float(p[0]), float(p[1])) for p in via_xy)
        waypoints_xy.append((tx, ty))
    else:
        waypoints_xy.extend(_detour_waypoints(cur_jaw[0], cur_jaw[1], tx, ty, active_z))
        waypoints_xy.append((tx, ty))
        if _OBSTACLES and KIN is not None and horiz_dist > 0.04:
            plan_z, plan_wps, _ = _plan_whole_arm_transit(
                arm,
                (cur_jaw[0], cur_jaw[1]),
                (tx, ty),
                active_z,
                q,
                cur["robot"][f"{arm}_arm_joint_state"],
                waypoints_xy,
            )
            if plan_z > active_z + 0.01:
                cur = _lift_in_place(arm, plan_z, q, opening)
                cur_jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])
                active_z = min(plan_z, cur_jaw[2] + 0.01)
            waypoints_xy = plan_wps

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
    def __init__(self, phase, snapshot, reason: str | None = None):
        self.phase = phase
        self.snapshot = snapshot
        if reason is None:
            reason = ("episode_end" if snapshot["episode_end"] else
                      "budget_exhausted" if snapshot["remaining_steps"] == 0 else "motion_failed")
        self.reason = reason
        super().__init__(f"{phase}: {reason}")


class GraspLostException(MotionStopped):
    """Raised immediately when the real-time slip watchdog detects gripper closure dropping to near-zero."""

    def __init__(self, phase: str, arm: str, snapshot: dict, measured_grip: float):
        self.arm = arm
        self.measured_grip = float(measured_grip)
        super().__init__(phase, snapshot, reason="grasp_lost")


def _composite(func):
    @wraps(func)
    def checked(*args, **kwargs):
        raise_on_drop = bool(kwargs.get("raise_on_drop", False))
        try:
            current = state()
            if current["episode_end"] or current["remaining_steps"] == 0:
                raise MotionStopped("start", current)
            return func(*args, **kwargs)
        except GraspLostException as exc:
            if raise_on_drop:
                raise
            result = summary(exc.snapshot, label=f"{func.__name__}_grasp_lost", verify_arm=exc.arm, save_verify=True)
            return {
                **result,
                "ok": False,
                "dropped": True,
                "grasped_hint": False,
                "failed_phase": exc.phase,
                "reason": "grasp_lost",
            }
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
    watch_drop: bool = False,
    drop_thresh: float = 0.008,
    raise_on_drop: bool = False,
) -> tuple[bool, dict]:
    """Drive one arm to an absolute link6 pose while holding the other arm fixed."""
    cur = state()
    robot = cur["robot"]
    other = "right" if arm == "left" else "left"
    grip_val = _opening(cur, arm) if opening is None else float(opening)
    other_grip = _opening(cur, other)
    watching_drop = watch_drop and (float(robot[f"{arm}_ee_joint_state"][0]) >= max(0.014, drop_thresh + 0.004)) and (grip_val < 0.8)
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
        cur_grip = float(cur["robot"][f"{arm}_ee_joint_state"][0])
        if watching_drop and cur_grip < drop_thresh:
            if raise_on_drop:
                raise GraspLostException("reach", arm, cur, cur_grip)
            return False, cur
        meas_pose = cur["robot"][f"{arm}_ee_pose"]
        pos_err = math.dist(meas_pose[:3], target_pose[:3])
        ok = _settled(meas_pose, target_pose, pos_tol, ori_tol)
        if wait_gripper:
            ok = ok and abs(cur_grip - previous_grip) < 0.02
            if grip_val >= 0.8:
                ok = ok and cur_grip >= grip_val - 0.1
            elif grip_val == 0.0:
                ok = ok and cur_grip < 0.95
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
    drop_thresh: float = 0.008,
    raise_on_drop: bool = False,
) -> tuple[bool, dict, bool, str]:
    """Stream a continuous S-curve (cosine-eased) pose trajectory with real-time slip watchdog.

    Instead of braking to a full stop at every intermediate waypoint (which shakes slick objects
    loose), sends 1 smooth interpolated command per control step (<=1.1 cm and <=8 deg/step,
    comfortably inside continuous-IK limits), then settles cleanly ONLY at the final endpoint.
    Monitors `gripper_q` every step; if it suddenly snaps below `drop_thresh` while holding,
    immediately aborts (raising `GraspLostException` when `raise_on_drop=True`).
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
    holding = check_drop and (float(cur["robot"][f"{arm}_ee_joint_state"][0]) >= max(0.014, drop_thresh + 0.004)) and (grip_val < 0.8)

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
        cur_grip = float(cur["robot"][f"{arm}_ee_joint_state"][0])
        if holding and cur_grip < drop_thresh:
            if raise_on_drop:
                raise GraspLostException("stream_carry", arm, cur, cur_grip)
            return False, cur, True, "grasp_lost"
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
            watch_drop=holding,
            drop_thresh=drop_thresh,
            raise_on_drop=raise_on_drop,
        )
    except subprocess.CalledProcessError as exc:
        return False, cur, False, (exc.output or str(exc)).strip()
    cur_grip = float(cur["robot"][f"{arm}_ee_joint_state"][0])
    if holding and cur_grip < drop_thresh:
        if raise_on_drop:
            raise GraspLostException("stream_settle", arm, cur, cur_grip)
        return False, cur, True, "grasp_lost"
    return ok, cur, False, ("" if ok else "did_not_settle")


# ---------------------------------------------------------------------------
# P0: Three-Speed Motion Modes (fast_joint / carry_smooth / precision_cart)
#     + True 14-DoF Bimanual Concurrent Streamer
# ---------------------------------------------------------------------------

MOTION_MODES = ("fast_joint", "carry_smooth", "precision_cart")


def _quintic(u: float) -> float:
    """C2-smooth quintic polynomial 10u^3 - 15u^4 + 6u^5 (zero velocity & zero acceleration at endpoints)."""
    u = max(0.0, min(1.0, float(u)))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def plan_joint_trajectory(
    arm: str,
    goal_q: Sequence[float],
    *,
    q_start: Sequence[float] | None = None,
    max_joint_step_rad: float = 0.22,
    min_steps: int = 5,
    max_steps: int = 18,
    opening: float | None = None,
) -> list[dict]:
    """Generate a C2 quintic joint-space trajectory (`fast_joint` mode) for empty transit/park/home (~8-15 steps)."""
    cur = state()
    q0 = np.asarray(cur["robot"][f"{arm}_arm_joint_state"] if q_start is None else q_start, dtype=float)
    q1 = np.asarray(list(goal_q)[:6], dtype=float)
    g = float(_opening(cur, arm) if opening is None else opening)
    max_dq = float(np.max(np.abs(q1 - q0)))
    if max_dq < 0.015:
        return [{"q": q1.tolist(), "grip": g}]
    # Quintic peak derivative is 1.875x average -> scale step count by 1.45x for smooth high speed without overshoot
    n_steps = int(math.ceil(1.45 * max_dq / max(0.05, float(max_joint_step_rad))))
    n_steps = max(int(min_steps), min(int(max_steps), n_steps))
    traj: list[dict] = []
    for i in range(1, n_steps + 1):
        s = _quintic(i / n_steps)
        qi = q0 + (q1 - q0) * s
        traj.append({"q": qi.tolist(), "grip": g})
    return traj


def plan_pose_trajectory(
    arm: str,
    goal_jaw: Sequence[float],
    goal_q: Sequence[float],
    *,
    motion_mode: str = "carry_smooth",
    opening: float | None = None,
    max_step_m: float | None = None,
    max_step_deg: float | None = None,
    q_start: Sequence[float] | None = None,
    start_jaw: Sequence[float] | None = None,
    start_q: Sequence[float] | None = None,
) -> list[dict]:
    """Generate a single-arm trajectory in one of 3 P0 speed modes:

    - `fast_joint`: offline URDF IK + 5-capsule obstacle check -> quintic joint-space stream (8-16 steps!).
      Automatically falls back to `carry_smooth` Cartesian stream if offline IK fails or straight joint path hits an obstacle.
    - `carry_smooth`: cosine S-curve Cartesian stream (<=1.1 cm/step, <=8 deg/step) for slick held objects.
    - `precision_cart`: fine linear Cartesian stream (<=0.5 cm/step, <=4 deg/step) for final 5 cm contact/insertion.
    """
    if motion_mode not in MOTION_MODES:
        raise ValueError(f"Unknown motion_mode={motion_mode!r}; expected one of {MOTION_MODES}")
    cur = state()
    cur_pose = cur["robot"][f"{arm}_ee_pose"]
    j0 = list(jaw_center(cur_pose) if start_jaw is None else start_jaw)
    q0_ori = _quat_norm(cur_pose[3:] if start_q is None else start_q)
    j1 = [float(v) for v in goal_jaw]
    q1_ori = _quat_norm(goal_q)
    g = float(_opening(cur, arm) if opening is None else opening)

    if motion_mode == "fast_joint" and KIN is not None:
        q_cur = np.asarray(cur["robot"][f"{arm}_arm_joint_state"] if q_start is None else q_start, dtype=float)
        ik = KIN.solve_ik_jaw(arm, j1, q1_ori, q_init=q_cur, pos_tol=0.004, ori_tol_deg=1.8, max_iters=32, multi_start=True)
        if ik["ok"]:
            q_goal = np.asarray(ik["q"], dtype=float)
            obs_list = list(_OBSTACLES.values())
            col = KIN.check_trajectory_collision(arm, [q_cur, q_goal], obs_list, substeps=5) if obs_list else {"colliding": False}
            if not col["colliding"]:
                return plan_joint_trajectory(arm, q_goal, q_start=q_cur, max_joint_step_rad=0.22, min_steps=5, max_steps=16, opening=g)

    # Cartesian modes: carry_smooth (<=1.1 cm, <=8 deg) or precision_cart (<=0.5 cm, <=4 deg)
    step_m = float(max_step_m) if max_step_m is not None else (0.005 if motion_mode == "precision_cart" else 0.011)
    step_deg = float(max_step_deg) if max_step_deg is not None else (4.0 if motion_mode == "precision_cart" else 8.0)
    dist = math.dist(j0, j1)
    ang = quat_angle_deg(q0_ori, q1_ori)
    scale = 1.15 if motion_mode == "precision_cart" else 1.35
    n_steps = max(1, min(48, int(math.ceil(scale * max(dist / max(step_m, 0.002), ang / max(step_deg, 2.0))))))
    traj: list[dict] = []
    for i in range(1, n_steps + 1):
        u = i / n_steps
        s = u if motion_mode == "precision_cart" else 0.5 * (1.0 - math.cos(math.pi * u))
        ji = [j0[k] + (j1[k] - j0[k]) * s for k in range(3)]
        qi = slerp_quat(q0_ori, q1_ori, s)
        traj.append({"pose": [*flange_for_jaw(ji, qi), *qi], "jaw": ji, "quat": qi, "grip": g})
    return traj


def _stream_joint_path(
    arm: str,
    goal_q: Sequence[float],
    opening: float | None = None,
    *,
    max_joint_step_rad: float = 0.22,
    settle_steps: int = 3,
    joint_tol: float = 0.045,
    check_drop: bool = False,
    drop_thresh: float = 0.008,
) -> tuple[bool, dict, bool, str]:
    """Execute a fast C2 quintic joint-space trajectory for one arm while holding the other arm fixed."""
    cur = state()
    other = "right" if arm == "left" else "left"
    other_q = list(cur["robot"][f"{other}_arm_joint_state"])
    other_g = float(_opening(cur, other))
    g = float(_opening(cur, arm) if opening is None else opening)
    holding = check_drop and (float(cur["robot"][f"{arm}_ee_joint_state"][0]) >= max(0.014, drop_thresh + 0.004)) and (g < 0.8)

    traj = plan_joint_trajectory(arm, goal_q, max_joint_step_rad=max_joint_step_rad, opening=g)
    q_goal = np.asarray(list(goal_q)[:6], dtype=float)
    for frame in traj:
        if cur["episode_end"] or cur["remaining_steps"] <= 0:
            return False, cur, False, "budget_exhausted"
        action = {
            f"{arm}_arm_joint_state": frame["q"],
            f"{other}_arm_joint_state": other_q,
            f"{arm}_ee_joint_state": [frame["grip"]],
            f"{other}_ee_joint_state": [other_g],
        }
        cur = step_action(action)
        if cur["episode_end"] or cur["remaining_steps"] <= 0:
            return False, cur, False, "episode_end"
        if holding and float(cur["robot"][f"{arm}_ee_joint_state"][0]) < drop_thresh:
            return False, cur, True, "grasp_lost"

    # Brief endpoint settle in joint space
    final_action = {
        f"{arm}_arm_joint_state": q_goal.tolist(),
        f"{other}_arm_joint_state": other_q,
        f"{arm}_ee_joint_state": [g],
        f"{other}_ee_joint_state": [other_g],
    }
    for _ in range(max(1, int(settle_steps))):
        err = float(np.max(np.abs(np.asarray(cur["robot"][f"{arm}_arm_joint_state"]) - q_goal)))
        if err <= joint_tol:
            return True, cur, False, ""
        if cur["episode_end"] or cur["remaining_steps"] <= 0:
            break
        cur = step_action(final_action)
        if holding and float(cur["robot"][f"{arm}_ee_joint_state"][0]) < drop_thresh:
            return False, cur, True, "grasp_lost"
    err = float(np.max(np.abs(np.asarray(cur["robot"][f"{arm}_arm_joint_state"]) - q_goal)))
    return (err <= max(joint_tol * 1.5, 0.08)), cur, False, ("" if err <= 0.08 else "joint_did_not_settle")


def move_arm_mode(
    arm: str,
    goal_jaw: Sequence[float],
    goal_q: Sequence[float],
    *,
    motion_mode: str = "fast_joint",
    opening: float | None = None,
    settle_steps: int = 4,
    pos_tol: float = 0.015,
    check_drop: bool = True,
    abort_on_stall: bool = False,
) -> tuple[bool, dict, bool, str]:
    """Unified single-arm motion executor for all 3 P0 speed modes (`fast_joint` | `carry_smooth` | `precision_cart`)."""
    if motion_mode == "fast_joint" and KIN is not None:
        cur = state()
        q_cur = cur["robot"][f"{arm}_arm_joint_state"]
        ik = KIN.solve_ik_jaw(arm, goal_jaw, goal_q, q_init=q_cur, pos_tol=0.004, ori_tol_deg=1.8, max_iters=32, multi_start=True)
        if ik["ok"]:
            obs_list = list(_OBSTACLES.values())
            col = KIN.check_trajectory_collision(arm, [q_cur, ik["q"]], obs_list, substeps=5) if obs_list else {"colliding": False}
            if not col["colliding"]:
                ok_j, cur_j, drop_j, err_j = _stream_joint_path(
                    arm, ik["q"], opening=opening, max_joint_step_rad=0.22, settle_steps=max(2, settle_steps), check_drop=check_drop
                )
                if ok_j or drop_j:
                    return ok_j, cur_j, drop_j, err_j
    step_m = 0.005 if motion_mode == "precision_cart" else 0.011
    step_deg = 4.0 if motion_mode == "precision_cart" else 8.0
    return _stream_pose_path(
        arm,
        goal_jaw,
        goal_q,
        opening=opening,
        max_step_m=step_m,
        max_step_deg=step_deg,
        settle_steps=max(3, settle_steps),
        pos_tol=pos_tol,
        abort_on_stall=abort_on_stall,
        check_drop=check_drop,
    )


@_composite
def execute_bimanual_streams(
    left_traj: Sequence[dict] | None = None,
    right_traj: Sequence[dict] | None = None,
    *,
    settle_steps: int = 3,
    watch_drop_left: bool = False,
    watch_drop_right: bool = False,
    drop_thresh: float = 0.008,
    raise_on_drop: bool = False,
) -> dict:
    """P0 true 14-DoF bimanual concurrent executor: streams left & right trajectories in the SAME control frames!

    Each trajectory is a list of dicts produced by `plan_joint_trajectory` / `plan_pose_trajectory`
    (containing either `{"q": [6], "grip": g}` or `{"pose": [7], "grip": g}` / `{"jaw": [3], "quat": [4], "grip": g}`).
    - Automatically pads the shorter trajectory with its final target (or holds current pose if None).
    - If both trajectories are joint-space -> native 14-DoF joint-space streaming (zero IK overhead!).
    - If either trajectory is Cartesian pose-space -> converts any joint-space frame via offline FK so BOTH
      arms STILL move concurrently in unified 14-DoF pose frames!
    """
    cur = state()
    l_list = list(left_traj) if left_traj else []
    r_list = list(right_traj) if right_traj else []
    n_frames = max(len(l_list), len(r_list))
    if n_frames == 0:
        res = summary(cur, label="bimanual_noop", save_verify=False)
        res["ok"] = True
        return res

    use_joint_space = (
        all("q" in f for f in l_list)
        and all("q" in f for f in r_list)
    )
    l_hold_q = list(cur["robot"]["left_arm_joint_state"])
    r_hold_q = list(cur["robot"]["right_arm_joint_state"])
    l_hold_pose = list(cur["robot"]["left_ee_pose"])
    r_hold_pose = list(cur["robot"]["right_ee_pose"])
    l_hold_g = float(_opening(cur, "left"))
    r_hold_g = float(_opening(cur, "right"))

    l_watch = watch_drop_left and float(cur["robot"]["left_ee_joint_state"][0]) >= max(0.014, drop_thresh + 0.004)
    r_watch = watch_drop_right and float(cur["robot"]["right_ee_joint_state"][0]) >= max(0.014, drop_thresh + 0.004)

    def _frame_to_pose(arm: str, frame: dict) -> list[float]:
        if "pose" in frame:
            return [float(v) for v in frame["pose"]]
        if "jaw" in frame and "quat" in frame:
            q_ori = _quat_norm(frame["quat"])
            return [*flange_for_jaw(frame["jaw"], q_ori), *q_ori]
        if "q" in frame and KIN is not None:
            return KIN.fk_flange_pose(arm, frame["q"])
        return l_hold_pose if arm == "left" else r_hold_pose

    last_action: dict | None = None
    for i in range(n_frames):
        if cur["episode_end"] or cur["remaining_steps"] <= 0:
            raise MotionStopped("bimanual_stream", cur)
        lf = l_list[min(i, len(l_list) - 1)] if l_list else None
        rf = r_list[min(i, len(r_list) - 1)] if r_list else None
        lg = float(lf["grip"]) if (lf and "grip" in lf) else l_hold_g
        rg = float(rf["grip"]) if (rf and "grip" in rf) else r_hold_g
        if use_joint_space:
            action = {
                "left_arm_joint_state": [float(v) for v in lf["q"]] if lf else l_hold_q,
                "right_arm_joint_state": [float(v) for v in rf["q"]] if rf else r_hold_q,
                "left_ee_joint_state": [lg],
                "right_ee_joint_state": [rg],
            }
        else:
            action = {
                "left_ee_pose": _frame_to_pose("left", lf) if lf else l_hold_pose,
                "right_ee_pose": _frame_to_pose("right", rf) if rf else r_hold_pose,
                "left_ee_joint_state": [lg],
                "right_ee_joint_state": [rg],
            }
        last_action = action
        cur = step_action(action)
        if cur["episode_end"] or cur["remaining_steps"] <= 0:
            break
        if l_watch and lg < 0.8 and float(cur["robot"]["left_ee_joint_state"][0]) < drop_thresh:
            raise GraspLostException("bimanual_stream", "left", cur, float(cur["robot"]["left_ee_joint_state"][0]))
        if r_watch and rg < 0.8 and float(cur["robot"]["right_ee_joint_state"][0]) < drop_thresh:
            raise GraspLostException("bimanual_stream", "right", cur, float(cur["robot"]["right_ee_joint_state"][0]))

    # Short concurrent endpoint settle
    if last_action is not None:
        for _ in range(max(0, int(settle_steps))):
            if cur["episode_end"] or cur["remaining_steps"] <= 0:
                break
            cur = step_action(last_action)
            if l_watch and last_action["left_ee_joint_state"][0] < 0.8 and float(cur["robot"]["left_ee_joint_state"][0]) < drop_thresh:
                raise GraspLostException("bimanual_settle", "left", cur, float(cur["robot"]["left_ee_joint_state"][0]))
            if r_watch and last_action["right_ee_joint_state"][0] < 0.8 and float(cur["robot"]["right_ee_joint_state"][0]) < drop_thresh:
                raise GraspLostException("bimanual_settle", "right", cur, float(cur["robot"]["right_ee_joint_state"][0]))

    res = summary(cur, label="bimanual_stream_done", save_verify=False)
    res["ok"] = True
    res["steps_used"] = n_frames + max(0, int(settle_steps))
    res["space"] = "joint_14dof" if use_joint_space else "pose_14dof"
    return res


@_composite
def bimanual_move_to(
    left_target: dict | str | None = None,
    right_target: dict | str | None = None,
    *,
    left_mode: str = "fast_joint",
    right_mode: str = "fast_joint",
    settle_steps: int = 3,
) -> dict:
    """High-level 14-DoF concurrent move for both arms (e.g. park one arm while approaching with the other!).

    Each target may be:
    - None (hold arm still)
    - "home" (fast quintic fold to HOME_ROBOT, opening gripper if empty)
    - {"q": [6], "opening": float|None}
    - {"jaw": [x,y,z], "quat": [w,x,y,z], "opening": float|None}
    """
    def _build(arm: str, tgt: dict | str | None, mode: str) -> list[dict] | None:
        if tgt is None:
            return None
        if tgt == "home":
            return plan_joint_trajectory(arm, HOME_ROBOT[f"{arm}_arm_joint_state"], max_joint_step_rad=0.22, opening=1.0)
        if "q" in tgt:
            return plan_joint_trajectory(arm, tgt["q"], max_joint_step_rad=0.22, opening=tgt.get("opening"))
        return plan_pose_trajectory(arm, tgt["jaw"], tgt["quat"], motion_mode=mode, opening=tgt.get("opening"))

    l_traj = _build("left", left_target, left_mode)
    r_traj = _build("right", right_target, right_mode)
    return execute_bimanual_streams(
        l_traj,
        r_traj,
        settle_steps=settle_steps,
        watch_drop_left=(left_mode != "fast_joint"),
        watch_drop_right=(right_mode != "fast_joint"),
    )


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
    # P0 Fast Concurrent Bimanual Clearance + Quintic Joint Fold (cuts return_home from ~40 steps -> ~12-16 steps!)
    if release:
        # Open requested grippers cleanly first if currently closed
        need_open = [a for a in arms if float(cur["robot"][f"{a}_ee_joint_state"][0]) < 0.8]
        if need_open:
            act_open = {
                "left_arm_joint_state": list(cur["robot"]["left_arm_joint_state"]),
                "right_arm_joint_state": list(cur["robot"]["right_arm_joint_state"]),
                "left_ee_joint_state": [1.0 if "left" in arms else _opening(cur, "left")],
                "right_ee_joint_state": [1.0 if "right" in arms else _opening(cur, "right")],
            }
            for _ in range(6):
                if cur["episode_end"] or cur["remaining_steps"] <= 0:
                    break
                cur = step_action(act_open)
                if all(float(cur["robot"][f"{a}_ee_joint_state"][0]) >= 0.85 for a in arms):
                    break

    # Concurrent upward clearance if any folding arm sits low over the tabletop (y > -0.28 and flange_z < 1.04)
    l_clr = None
    r_clr = None
    for a in arms:
        p = list(cur["robot"][f"{a}_ee_pose"])
        if p[1] > -0.28 and p[2] < 1.04:
            j = jaw_center(p)
            tgt_j = [j[0], j[1], min(0.95, j[2] + (1.05 - p[2]))]
            g_val = 1.0 if release else _opening(cur, a)
            tr = plan_pose_trajectory(a, tgt_j, p[3:], motion_mode="fast_joint", opening=g_val)
            if a == "left":
                l_clr = tr
            else:
                r_clr = tr
    if l_clr or r_clr:
        execute_bimanual_streams(l_clr, r_clr, settle_steps=1)
        cur = state()

    # Concurrent quintic joint-space fold directly to HOME_ROBOT
    l_traj = (
        plan_joint_trajectory("left", HOME_ROBOT["left_arm_joint_state"], max_joint_step_rad=0.24, min_steps=6, max_steps=min(14, max_steps), opening=(1.0 if release else None))
        if "left" in arms else None
    )
    r_traj = (
        plan_joint_trajectory("right", HOME_ROBOT["right_arm_joint_state"], max_joint_step_rad=0.24, min_steps=6, max_steps=min(14, max_steps), opening=(1.0 if release else None))
        if "right" in arms else None
    )
    execute_bimanual_streams(l_traj, r_traj, settle_steps=2)
    cur = state()
    if all(_at_home(cur["robot"], arm) and (not release or cur["robot"][f"{arm}_ee_joint_state"][0] >= 0.8) for arm in arms):
        return {**summary(cur, label="home_reached", save_verify=True), "ok": True}

    # Final fallback settle loop if an arm still needs extra steps to finish folding
    action = {}
    for arm in ("left", "right"):
        field = f"{arm}_arm_joint_state"
        action[field] = (HOME_ROBOT if arm in arms else cur["robot"])[field]
        action[f"{arm}_ee_joint_state"] = [1.0 if arm in arms and release else _opening(cur, arm)]
    for _ in range(max(4, max_steps // 2)):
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

def _progressive_close(
    arm: str,
    grasp_pose: list[float],
    *,
    pre_open: float = 1.0,
    target_open: float = 0.0,
    stages: Sequence[float] = (0.45, 0.15, 0.0),
) -> dict:
    """Close gripper progressively in 2-3 gentle stages so lightweight/cylindrical rigid bodies are not flung away."""
    cur = state()
    eff_stages = [float(s) for s in stages if float(s) < float(pre_open) - 0.05 and float(s) > float(target_open) + 0.02]
    for s_open in eff_stages:
        _, cur = reach(arm, grasp_pose, opening=s_open, max_steps=2, min_steps=2, pos_tol=0.03)
    return _phase("close", reach(arm, grasp_pose, opening=target_open, max_steps=6, min_steps=4, pos_tol=0.03, wait_gripper=True))


def verify_grasp_at_lift(
    arm: str,
    grasp_xyz: Sequence[float],
    quat_wxyz: Sequence[float],
    *,
    lift_test_dz: float = 0.014,
    grip_range: tuple[float, float] = (0.014, 0.96),
    max_retries: int = 1,
    retry_dz: float = -0.004,
    pre_open: float = 1.0,
    progressive_close: bool = True,
) -> tuple[bool, dict, float]:
    """Micro-lift 1.4 cm off tabletop right after closing and verify gripper thickness is in `grip_range`.

    If the grasp slipped or closed empty, immediately re-opens and re-grasps in place (~8 steps)
    instead of carrying an empty gripper across the workspace for 100 steps.
    Returns (grasped_ok, state, measured_grip).
    """
    q = _quat_norm(quat_wxyz)
    gx, gy, gz = float(grasp_xyz[0]), float(grasp_xyz[1]), float(grasp_xyz[2])
    lo, hi = float(grip_range[0]), float(grip_range[1])

    for attempt in range(max(0, int(max_retries)) + 1):
        test_z = gz + float(lift_test_dz)
        ok_t, cur, drop_t, _ = _stream_pose_path(
            arm,
            [gx, gy, test_z],
            q,
            opening=0.0,
            max_step_m=0.008,
            settle_steps=4,
            pos_tol=0.018,
            check_drop=False,
        )
        grip = float(cur["robot"][f"{arm}_ee_joint_state"][0])
        if (not drop_t) and (lo <= grip <= hi):
            return True, cur, grip
        if attempt >= int(max_retries) or cur["episode_end"] or cur["remaining_steps"] <= 18:
            return False, cur, grip
        # Fast in-place re-grasp right at the tabletop (~8 steps)
        gz = max(TABLE_Z + 0.012, gz + float(retry_dz))
        re_pose = [*flange_for_jaw([gx, gy, gz], q), *q]
        _, cur = reach(arm, [*flange_for_jaw([gx, gy, test_z + 0.01], q), *q], opening=pre_open, max_steps=5, min_steps=3, pos_tol=0.025)
        _, cur = reach(arm, re_pose, opening=pre_open, max_steps=6, min_steps=2, pos_tol=0.022)
        if progressive_close:
            cur = _progressive_close(arm, re_pose, pre_open=pre_open, target_open=0.0)
        else:
            cur = _phase("reclose", reach(arm, re_pose, opening=0.0, max_steps=6, min_steps=5, pos_tol=0.03, wait_gripper=True))
    return False, state(), 0.0


@_composite
def release_and_retreat(
    arm: str,
    retreat_vec: Sequence[float] | None = None,
    *,
    settle_dz: float = 0.0,
    open_settle_steps: int = 2,
    retreat_dist: float = 0.065,
    post_lift_z: float | None = None,
    opening: float = 1.0,
) -> dict:
    """Safe parameterized release & retreat: support settle -> full open + 2-step hold -> safe normal retreat.

    Prevents open jaws from snagging tubes (insert_tubes) or yanking mugs back off pegs (hang_mugs):
    - `retreat_vec`: explicit 3D world direction (normalized to `retreat_dist`) or displacement vector
      (if 0.015 <= norm <= 0.25). When None, auto-selects straight +Z for top-down rim/cavity grasps
      (x_axis[2] < -0.65) and backward/slightly-down along -approach_dir for horizontal side grasps.
    """
    cur = state()
    cur_pose = cur["robot"][f"{arm}_ee_pose"]
    cur_jaw = np.asarray(jaw_center(cur_pose), dtype=float)
    q = _quat_norm(cur_pose[3:])

    rel = cur_jaw.copy()
    if abs(float(settle_dz)) > 1e-4:
        rel[2] += float(settle_dz)
        cur = _phase("support", reach(arm, [*flange_for_jaw(rel, q), *q], opening=None, max_steps=10, min_steps=4, pos_tol=0.018))
        rel = np.asarray(jaw_center(cur["robot"][f"{arm}_ee_pose"]), dtype=float)

    rel_pose = [*flange_for_jaw(rel, q), *q]
    # 1. Open wide and wait until jaws finish moving
    cur = _phase(
        "release",
        reach(arm, rel_pose, opening=opening, max_steps=10, min_steps=5, pos_tol=0.025, wait_gripper=True),
        released_arm=arm if opening >= 0.8 else None,
    )
    # 2. Hold completely stationary for open_settle_steps (default 2) so contact fully detaches before retreating
    if int(open_settle_steps) > 0:
        _, cur = reach(arm, rel_pose, opening=opening, max_steps=int(open_settle_steps), min_steps=int(open_settle_steps), pos_tol=0.03)

    # 3. Retreat along task-specified safe normal (or auto-selected orientation-aware normal)
    if retreat_vec is not None:
        rv = np.asarray(list(retreat_vec)[:3], dtype=float)
        rn = float(np.linalg.norm(rv))
        if rn > 1e-5:
            disp = rv if (0.015 <= rn <= 0.25) else (rv / rn) * float(retreat_dist)
        else:
            disp = np.array([0.0, 0.0, float(retreat_dist)], dtype=float)
    else:
        x_axis = np.asarray(rotate_vec(q, (1.0, 0.0, 0.0)), dtype=float)
        if float(x_axis[2]) < -0.65:
            disp = np.array([0.0, 0.0, max(0.070, float(retreat_dist))], dtype=float)
        else:
            disp = -x_axis * float(retreat_dist)
            disp[2] = min(float(disp[2]), -0.012)

    ret = rel + disp
    ret[2] = max(TABLE_Z + 0.02, float(ret[2]))
    cur = _phase("retract", reach(arm, [*flange_for_jaw(ret, q), *q], opening=opening, max_steps=12, pos_tol=0.022))

    if post_lift_z is not None and float(post_lift_z) > float(ret[2]) + 0.012:
        lift_pt = [float(ret[0]), float(ret[1]), float(post_lift_z)]
        cur = _phase("post_lift", reach(arm, [*flange_for_jaw(lift_pt, q), *q], opening=opening, max_steps=12, pos_tol=0.022))

    res = summary(cur, label=f"release_retreat_{arm}", verify_arm=arm, save_verify=True)
    res["ok"] = True
    return res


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
    progressive_close: bool = True,
    verify_lift: bool = True,
    grip_range: tuple[float, float] = (0.014, 0.96),
    retry_on_slip: int = 1,
    raise_on_drop: bool = False,
) -> dict:
    """Safe lift-first pick: whole-arm clear transit -> descend -> progressive close -> 1.4 cm slip early-check -> smooth lift."""
    q = _quat_norm(quat) if quat is not None else orient_quat(yaw_deg, pitch_deg, roll_deg)
    hover_z = min(0.920, max(jaw_z + approach_dz, TABLE_Z + 0.095))
    grasp = [*flange_for_jaw([x, y, jaw_z], q), *q]
    lift_z = min(0.940, max(jaw_z + lift_dz, TABLE_Z + 0.145))

    # Open gripper in place if currently closed before lifting/transiting
    cur = state()
    if pre_open >= 0.8 and float(cur["robot"][f"{arm}_ee_joint_state"][0]) < 0.7:
        p_now = list(cur["robot"][f"{arm}_ee_pose"])
        cur = _phase("pre_open", reach(arm, p_now, opening=pre_open, max_steps=8, pos_tol=0.025))

    # Lift high at current XY FIRST, route around registered obstacles (5-capsule whole-arm checked!), then descend to hover_z
    cur = _safe_transit_to_hover(arm, x, y, hover_z, q, pre_open, transit_z=transit_z, via_xy=via_xy)

    cur = _phase("descend", reach(arm, grasp, opening=pre_open, max_steps=12, pos_tol=0.022))
    if progressive_close:
        cur = _progressive_close(arm, grasp, pre_open=pre_open, target_open=0.0)
    else:
        cur = _phase("close", reach(arm, grasp, opening=0.0, max_steps=7, min_steps=7, pos_tol=0.03, wait_gripper=True))

    # P1-3 Early 1.4 cm micro-lift slip check & fast in-place retry (never carry empty jaws 100 steps!)
    if verify_lift:
        grasped_ok, cur, micro_grip = verify_grasp_at_lift(
            arm,
            [x, y, jaw_z],
            q,
            lift_test_dz=0.014,
            grip_range=grip_range,
            max_retries=retry_on_slip,
            pre_open=pre_open,
            progressive_close=progressive_close,
        )
        if not grasped_ok:
            if raise_on_drop:
                raise GraspLostException("verify_grasp_at_lift", arm, cur, micro_grip)
            res = summary(cur, label=f"pick_{arm}_early_slip", verify_arm=arm, save_verify=True)
            res.update({
                "ok": False,
                "failed_phase": "verify_grasp_at_lift",
                "reason": "grasp_lost",
                "dropped": True,
                "grasped_hint": False,
                "requested_target_world": [round(x, 4), round(y, 4), round(jaw_z, 4)],
                "target_world": [round(x, 4), round(y, 4), round(jaw_z, 4)],
            })
            print(f"  -> {arm} EARLY SLIP/MISS grip={micro_grip:.3f} (aborted at +1.4cm) verify_image={res['verify_image']}", flush=True)
            return res
        holding = True
    else:
        post_close_grip = float(cur["robot"][f"{arm}_ee_joint_state"][0])
        holding = float(grip_range[0]) <= post_close_grip <= float(grip_range[1])

    # Butter-smooth continuous S-curve vertical lift with live drop watchdog
    drop_thr = min(0.008, float(grip_range[0]) * 0.6)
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
        drop_thresh=drop_thr,
        raise_on_drop=raise_on_drop,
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
            drop_thresh=drop_thr,
            raise_on_drop=raise_on_drop,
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
        res["reason"] = "grasp_lost"
    res["dropped"] = dropped
    res["requested_target_world"] = res["target_world"] = [round(x, 4), round(y, 4), round(jaw_z, 4)]
    res["grasped_hint"] = float(grip_range[0]) <= grip <= float(grip_range[1])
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


@_composite
def pull_closer(
    arm: str,
    obj_xy: Sequence[float],
    pull_dist: float = 0.12,
    *,
    obj_z: float | None = None,
    behind_m: float = 0.060,
    tilt_deg: float = 28.0,
) -> dict:
    """Non-prehensile fallback for extreme layouts: hook behind a far object and drag it 10-15 cm closer.

    Uses a closed gripper tilted forward along the shoulder-to-object ray (extending reach by +10-15 cm)
    to approach behind `obj_xy`, descend to `obj_z`, drag linearly toward the shoulder by `pull_dist`,
    and lift cleanly. Ideal when `solve_best_grasp_ik` reports `suggest_pull_closer=True` (e.g. far bowls).
    """
    ox, oy = float(obj_xy[0]), float(obj_xy[1])
    sx = float(HOME_ROBOT[f"{arm}_ee_pose"][0])
    sy = float(HOME_ROBOT[f"{arm}_ee_pose"][1]) - 0.10
    vx, vy = ox - sx, oy - sy
    vnorm = math.hypot(vx, vy)
    ux, uy = (vx / vnorm, vy / vnorm) if vnorm > 1e-4 else (0.0, 1.0)

    # Start behind the object along outward ray, drag inward toward shoulder
    start_x = ox + float(behind_m) * ux
    start_y = oy + float(behind_m) * uy
    end_x = ox - float(pull_dist) * ux
    end_y = oy - float(pull_dist) * uy

    # Orient jaw-opening axis perpendicular to pull direction (broad flat back of closed fingers acts as a rake!)
    # down_quat(yaw) has +Y = [-cos(yaw), -sin(yaw)], so yaw perpendicular to (ux, uy):
    perp_yaw = math.degrees(math.atan2(ux, -uy))
    q_base = down_quat(perp_yaw)
    # Forward radial tilt around axis = (0,0,-1) x (ux, uy, 0) = (uy, -ux, 0)
    if abs(float(tilt_deg)) > 1e-3:
        t_rad = math.radians(float(tilt_deg)) * 0.5
        q_tilt = [math.cos(t_rad), math.sin(t_rad) * uy, -math.sin(t_rad) * ux, 0.0]
        q = _quat_norm(quat_mul(q_tilt, q_base))
    else:
        q = q_base

    # If offline IK is available, verify start point is reachable; fall back to larger tilt or closer behind_m if needed
    if KIN is not None:
        z_probe = float(obj_z) if obj_z is not None else float(TABLE_Z) + 0.032
        for extra_t, b_scale in ((0.0, 1.0), (10.0, 1.0), (16.0, 0.75), (22.0, 0.55)):
            t_try = float(tilt_deg) + extra_t
            tr = math.radians(t_try) * 0.5
            q_try = _quat_norm(quat_mul([math.cos(tr), math.sin(tr) * uy, -math.sin(tr) * ux, 0.0], q_base))
            sx_t = ox + float(behind_m) * b_scale * ux
            sy_t = oy + float(behind_m) * b_scale * uy
            if KIN.solve_ik_jaw(arm, [sx_t, sy_t, z_probe], q_try, pos_tol=0.006, ori_tol_deg=3.0)["ok"]:
                q = q_try
                start_x, start_y = sx_t, sy_t
                break

    z_drag = float(obj_z) if obj_z is not None else float(TABLE_Z) + 0.030
    hover_z = min(0.935, z_drag + 0.10)

    # Close gripper first so fingers form a narrow rigid hook
    cur = state()
    p_now = list(cur["robot"][f"{arm}_ee_pose"])
    cur = _phase("close_hook", reach(arm, p_now, opening=0.0, max_steps=6, min_steps=4, pos_tol=0.025))
    cur = _safe_transit_to_hover(arm, start_x, start_y, hover_z, q, 0.0)
    cur = _phase("descend_behind", reach(arm, [*flange_for_jaw([start_x, start_y, z_drag], q), *q], opening=0.0, max_steps=12, pos_tol=0.022))

    # Smooth pull inward along tabletop
    ok_p, cur, _, err_p = _stream_pose_path(
        arm,
        [end_x, end_y, z_drag],
        q,
        opening=0.0,
        max_step_m=0.015,
        settle_steps=5,
        pos_tol=0.022,
        check_drop=False,
    )
    if not ok_p:
        _phase("pull", (ok_p, cur))

    # Lift straight up clear of the newly pulled object
    cur = _phase("lift_clear", reach(arm, [*flange_for_jaw([end_x, end_y, hover_z], q), *q], opening=1.0, max_steps=12, pos_tol=0.022))
    res = summary(cur, label=f"pull_closer_{arm}", verify_arm=arm, save_verify=True)
    res["ok"] = True
    res["estimated_new_xy"] = [round(ox - float(pull_dist) * ux, 4), round(oy - float(pull_dist) * uy, 4)]
    return res


@_composite
def table_regrasp(
    arm: str,
    obj_z: float,
    target_yaw_deg: float = 0.0,
    *,
    stage_xy: Sequence[float] | None = None,
    new_arm: str | None = None,
    symmetry: str = "fixed",
    grip_range: tuple[float, float] = (0.014, 0.96),
) -> dict:
    """Tabletop staging re-grasp for >120 deg turns or cross-workspace left<->right handoffs (avoids J6 limits).

    1) Smoothly sets the held object upright onto a clear tabletop staging spot `stage_xy` (auto-chosen
       in the center-front corridor away from registered obstacles if None);
    2) Releases & retreats cleanly via `release_and_retreat`;
    3) If handing off to `new_arm`, parks `arm` out of the corridor;
    4) Solves optimal collision-free IK via `solve_best_grasp_ik` and re-picks with `target_yaw_deg`.
    """
    dst_arm = new_arm or arm
    if stage_xy is not None:
        sx, sy = float(stage_xy[0]), float(stage_xy[1])
    else:
        # Pick center-front staging point clear of all registered obstacles
        candidates = [(0.0, -0.17), (0.0, -0.22), (-0.08 if dst_arm == "left" else 0.08, -0.17), (0.0, -0.12)]
        sx, sy = candidates[0]
        for cx, cy in candidates:
            if not any(_point_in_rect(cx, cy, r) for r in _OBSTACLES.values()):
                sx, sy = cx, cy
                break

    cur = state()
    cur_pose = cur["robot"][f"{arm}_ee_pose"]
    cur_q = _quat_norm(cur_pose[3:])
    # Keep object upright when setting down
    hover_z = min(0.935, max(float(obj_z) + 0.11, TABLE_Z + 0.13))
    cur = _safe_transit_to_hover(arm, sx, sy, hover_z, cur_q, None)
    ok_d, cur, dropped, _ = _stream_pose_path(
        arm, [sx, sy, float(obj_z)], cur_q, opening=None, max_step_m=0.011, settle_steps=6, pos_tol=0.016, check_drop=True
    )
    if dropped:
        res = summary(cur, label=f"table_regrasp_{arm}_dropped", verify_arm=arm, save_verify=True)
        res.update({"ok": False, "failed_phase": "stage_descend", "dropped": True, "reason": "grasp_lost"})
        return res
    _phase("stage_descend", (ok_d, cur))

    rel_res = release_and_retreat(arm, settle_dz=0.0, open_settle_steps=2, retreat_dist=0.085)
    if not rel_res.get("ok"):
        return rel_res
    if dst_arm != arm:
        park(arm)

    # Re-grasp at target_yaw_deg using offline batch IK optimizer
    ik_plan = solve_best_grasp_ik(
        dst_arm,
        [sx, sy, float(obj_z)],
        symmetry=symmetry,
        base_yaw_deg=float(target_yaw_deg),
        tilt_range_deg=(0.0, 12.0, 22.0),
    )
    q_pick = ik_plan["quat"] if ik_plan.get("ok") else down_quat(float(target_yaw_deg))
    pick_res = pick_world(
        dst_arm,
        sx,
        sy,
        jaw_z=float(obj_z),
        quat=q_pick,
        grip_range=grip_range,
        verify_lift=True,
        retry_on_slip=1,
    )
    pick_res["stage_xy"] = [round(sx, 4), round(sy, 4)]
    pick_res["handed_off"] = (dst_arm != arm)
    return pick_res


@_composite
def bimanual_handoff(
    from_arm: str,
    to_arm: str,
    *,
    handoff_xyz: Sequence[float] = (0.0, -0.14, 0.93),
    to_quat: Sequence[float] | None = None,
    grip_range: tuple[float, float] = (0.014, 0.96),
) -> dict:
    """Mid-air dual-arm handoff in the shared center corridor (avoids tabletop clutter and cross-arm collisions).

    1) Smoothly carries `from_arm` to `handoff_xyz` with drop watchdog;
    2) Approaches `to_arm` from its opposite radial side (open wide), closes progressively, verifies grip;
    3) Releases & retreats `from_arm` cleanly along its safe normal.
    """
    if from_arm == to_arm:
        raise ValueError("bimanual_handoff requires distinct from_arm and to_arm")
    hx, hy, hz = float(handoff_xyz[0]), float(handoff_xyz[1]), float(handoff_xyz[2])

    cur = state()
    from_pose = cur["robot"][f"{from_arm}_ee_pose"]
    from_q = _quat_norm(from_pose[3:])
    ok_c, cur, dropped, _ = _stream_pose_path(
        from_arm, [hx, hy, hz], from_q, opening=None, max_step_m=0.011, settle_steps=6, pos_tol=0.016, check_drop=True
    )
    if dropped:
        res = summary(cur, label=f"handoff_{from_arm}_dropped", verify_arm=from_arm, save_verify=True)
        res.update({"ok": False, "failed_phase": "carry_to_handoff", "dropped": True, "reason": "grasp_lost"})
        return res
    _phase("carry_to_handoff", (ok_c, cur))

    # Choose side approach orientation for receiving arm (perpendicular to from_arm to avoid finger-finger crash)
    if to_quat is not None:
        q_to = _quat_norm(to_quat)
    else:
        ay = radial_approach_yaw(to_arm, (hx, hy))
        q_to = side_quat(ay, roll_deg=0.0)
    fwd_to = np.asarray(rotate_vec(q_to, (1.0, 0.0, 0.0)), dtype=float)
    pre_to = [hx - 0.075 * float(fwd_to[0]), hy - 0.075 * float(fwd_to[1]), hz]

    cur = _phase("to_pre_open", reach(to_arm, [*flange_for_jaw(pre_to, q_to), *q_to], opening=1.0, max_steps=16, pos_tol=0.02))
    target_to_pose = [*flange_for_jaw([hx, hy, hz], q_to), *q_to]
    cur = _phase("to_engage", reach(to_arm, target_to_pose, opening=1.0, max_steps=12, pos_tol=0.018))
    cur = _progressive_close(to_arm, target_to_pose, pre_open=1.0, target_open=0.0)

    to_grip = float(cur["robot"][f"{to_arm}_ee_joint_state"][0])
    if not (float(grip_range[0]) <= to_grip <= float(grip_range[1])):
        # Receiving arm missed -> back off to_arm without releasing from_arm!
        _, cur = reach(to_arm, [*flange_for_jaw(pre_to, q_to), *q_to], opening=1.0, max_steps=12, pos_tol=0.022)
        res = summary(cur, label=f"handoff_{to_arm}_missed", verify_arm=to_arm, save_verify=True)
        res.update({"ok": False, "failed_phase": "to_close", "to_grip": round(to_grip, 4), "grasped_hint": False})
        return res

    # Safe release & retreat of donor arm along -from_approach
    fwd_from = np.asarray(rotate_vec(from_q, (1.0, 0.0, 0.0)), dtype=float)
    ret_vec = (-fwd_from * 0.075).tolist() if abs(float(fwd_from[2])) < 0.65 else [0.0, 0.0, 0.075]
    rel_res = release_and_retreat(from_arm, retreat_vec=ret_vec, open_settle_steps=2)
    cur = state()
    final_to_grip = float(cur["robot"][f"{to_arm}_ee_joint_state"][0])
    ok_hold = float(grip_range[0]) <= final_to_grip <= float(grip_range[1])
    res = summary(cur, label=f"handoff_{from_arm}_to_{to_arm}", verify_arm=to_arm, save_verify=True)
    res.update({
        "ok": bool(rel_res.get("ok") and ok_hold),
        "dropped": not ok_hold,
        "grasped_hint": ok_hold,
        "to_grip": round(final_to_grip, 4),
    })
    return res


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
    final_grip = float(stand_res.get(f"{arm}_grip", 0.0))
    still_held = (not stand_res.get("dropped")) and (final_grip >= float(min_grip))
    stand_res["stood_upright"] = bool(stand_res.get("ok")) and still_held
    stand_res["grasped_hint"] = bool(still_held)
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
    use_pbvs: bool = False,
    observer_arm: str | None = None,
    target_rack_z: float | None = None,
    bottom_below_jaw_m: float = 0.072,
    task_kind: str = "insert_tubes",
    compliant_search: bool = True,
) -> dict:
    """Staged, continuous-IK-safe vertical insertion with optional P2 relative PBVS + pseudo-force-control rim search.

    - Smooth S-curve carry to pre-alignment hover (saving ~20 steps vs stop-and-go loops).
    - When `use_pbvs=True`, executes closed-loop `relative_pbvs_align` (head + observer_wrist) right above
      the opening to cancel grasp eccentricity & gravity sag to ~2 mm before descending.
    - When `compliant_search=True`, monitors axial tracking residual `z_lag = meas_z - cmd_z` during
      descent; if rim contact spikes lag > 5.5 mm, backs up +6 mm and runs a fast 4-direction micro-probe
      (±4 mm) to find the clear opening automatically!
    - Finishes with P1-3 `release_and_retreat` (full open + 2-step hold + cap-safe backward pull-back).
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

    # 2. Butter-smooth continuous S-curve carry to (x, y, top_z) with live slip watchdog!
    if abs(cur_jaw[2] - top_z) > 0.015:
        ok_up, cur, drop_up, err_up = _stream_pose_path(
            arm, [cur_jaw[0], cur_jaw[1], top_z], q, opening=None, max_step_m=0.012, settle_steps=4, pos_tol=0.018, check_drop=holding
        )
        if drop_up:
            res = summary(cur, label=f"insert_{arm}_dropped_raise", verify_arm=arm, save_verify=True)
            res.update({"ok": False, "failed_phase": "raise", "dropped": True, "reason": "grasp_lost"})
            return res
        if not ok_up:
            _phase("raise", (ok_up, cur))
        cur_jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])

    ok_c, cur, drop_c, err_c = _stream_pose_path(
        arm, [x, y, top_z], q, opening=None, max_step_m=0.012, max_step_deg=8.0, settle_steps=6, pos_tol=0.012, check_drop=holding
    )
    if drop_c:
        res = summary(cur, label=f"insert_{arm}_dropped_in_carry", verify_arm=arm, save_verify=True)
        res.update({"ok": False, "failed_phase": "align", "dropped": True, "reason": "grasp_lost"})
        return res
    if not ok_c:
        res = summary(cur, label=f"insert_{arm}_align_failed", verify_arm=arm, save_verify=True)
        res.update({"ok": False, "failed_phase": "align", "reason": err_c})
        return res

    # 2b. Optional P2 closed-loop relative PBVS right above the opening (at entry_z + 0.025)
    active_x, active_y = float(x), float(y)
    pbvs_report = None
    if use_pbvs:
        pre_z = min(top_z, entry_z + 0.025)
        if abs(jaw_center(cur["robot"][f"{arm}_ee_pose"])[2] - pre_z) > 0.010:
            _, cur, drop_p, _ = _stream_pose_path(
                arm, [active_x, active_y, pre_z], q, opening=None, max_step_m=0.010, settle_steps=4, pos_tol=0.012, check_drop=holding
            )
            if drop_p:
                res = summary(cur, label=f"insert_{arm}_dropped_pbvs", verify_arm=arm, save_verify=True)
                res.update({"ok": False, "failed_phase": "pbvs_pre", "dropped": True, "reason": "grasp_lost"})
                return res
        obs_use = observer_arm
        if obs_use == "auto":
            obs_use = "right" if arm == "left" else "left"
        tgt_z = float(target_rack_z) if target_rack_z is not None else max(TABLE_Z + 0.04, entry_z - float(bottom_below_jaw_m))
        pbvs_report = relative_pbvs_align(
            arm,
            [active_x, active_y, tgt_z],
            observer_arm=obs_use,
            task_kind=task_kind,
            bottom_below_jaw_m=bottom_below_jaw_m,
            max_iters=3,
        )
        if pbvs_report.get("dropped"):
            return pbvs_report
        cur = state()
        aj = jaw_center(cur["robot"][f"{arm}_ee_pose"])
        active_x, active_y = float(aj[0]), float(aj[1])
        if auto_radial_side and quat is None:
            q = side_quat(radial_approach_yaw(arm, (active_x, active_y)), roll_deg=roll_deg)

    # 3. Staged vertical descent with P2 pseudo-force-control compliant micro-search on rim contact!
    desc_targets = [entry_z] + [entry_z + (seat_z - entry_z) * (i / max(1, int(stages))) for i in range(1, max(1, int(stages)) + 1)]
    search_used = False
    for idx_z, z_i in enumerate(desc_targets):
        cmd_pose = [*flange_for_jaw([active_x, active_y, z_i], q), *q]
        ok_d, cur = reach(
            arm,
            cmd_pose,
            opening=None,
            max_steps=9,
            min_steps=2,
            pos_tol=0.010 if idx_z == 0 else 0.013,
            abort_on_stall=True,
            watch_drop=holding,
        )
        if holding and float(cur["robot"][f"{arm}_ee_joint_state"][0]) < 0.008:
            res = summary(cur, label=f"insert_{arm}_dropped_descend", verify_arm=arm, save_verify=True)
            res.update({"ok": False, "failed_phase": "descend", "dropped": True, "reason": "grasp_lost"})
            return res

        # Check axial tracking residual z_lag = actual_z - commanded_z (> 5.5 mm indicates rim contact!)
        meas_pose = cur["robot"][f"{arm}_ee_pose"]
        z_lag = float(meas_pose[2]) - float(cmd_pose[2])
        rim_hit = (not ok_d) or (z_lag > 0.0055 and idx_z <= 2)

        if rim_hit and compliant_search and not search_used:
            search_used = True
            z_back = min(top_z, max(entry_z + 0.008, float(jaw_center(meas_pose)[2]) + 0.008))
            _, cur = reach(arm, [*flange_for_jaw([active_x, active_y, z_back], q), *q], opening=None, max_steps=6, min_steps=2, pos_tol=0.015)
            found_clear = False
            for dpx, dpy in ((0.0045, 0.0), (-0.0045, 0.0), (0.0, 0.0045), (0.0, -0.0045)):
                px, py = active_x + dpx, active_y + dpy
                _, cur = reach(arm, [*flange_for_jaw([px, py, z_back], q), *q], opening=None, max_steps=4, min_steps=2, pos_tol=0.012)
                probe_cmd = [*flange_for_jaw([px, py, z_i], q), *q]
                ok_p, cur = reach(arm, probe_cmd, opening=None, max_steps=6, min_steps=2, pos_tol=0.012, abort_on_stall=True)
                p_lag = float(cur["robot"][f"{arm}_ee_pose"][2]) - float(probe_cmd[2])
                if ok_p and p_lag <= 0.0045:
                    active_x, active_y = px, py
                    found_clear = True
                    break
                _, cur = reach(arm, [*flange_for_jaw([px, py, z_back], q), *q], opening=None, max_steps=4, min_steps=1, pos_tol=0.015)
            if not found_clear:
                _, cur = reach(arm, [*flange_for_jaw([active_x, active_y, top_z], q), *q], opening=None, max_steps=12, pos_tol=0.02)
                res = summary(cur, label=f"insert_{arm}_blocked_retracted", verify_arm=arm, save_verify=True)
                res.update({"ok": False, "failed_phase": "descend", "blocked": True, "stopped_z": round(z_i, 4), "pbvs": pbvs_report})
                return res
        elif not ok_d:
            _, cur = reach(arm, [*flange_for_jaw([active_x, active_y, top_z], q), *q], opening=None, max_steps=12, pos_tol=0.02)
            res = summary(cur, label=f"insert_{arm}_blocked_retracted", verify_arm=arm, save_verify=True)
            res.update({"ok": False, "failed_phase": "descend", "blocked": True, "stopped_z": round(z_i, 4), "pbvs": pbvs_report})
            return res

    # 4. Safe parameterized release & retreat (full open + 2-step hold + safe normal before lifting!)
    fwd_vec = rotate_vec(q, [1.0, 0.0, 0.0])
    if abs(fwd_vec[2]) < 0.35:
        ret_vec = [-0.055 * fwd_vec[0], -0.055 * fwd_vec[1], 0.0]
        rel_res = release_and_retreat(arm, retreat_vec=ret_vec, open_settle_steps=2, post_lift_z=top_z)
    else:
        rel_res = release_and_retreat(arm, retreat_vec=[0.0, 0.0, max(0.055, top_z - seat_z)], open_settle_steps=2)
    if not rel_res.get("ok"):
        return rel_res
    cur = state()

    res = summary(cur, label=f"insert_{arm}_done", verify_arm=arm, save_verify=True)
    res["ok"] = True
    res["pbvs"] = pbvs_report
    res["compliant_search_triggered"] = search_used
    res["requested_target_world"] = res["target_world"] = [round(active_x, 4), round(active_y, 4), round(seat_z, 4)]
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
    retreat_vec: Sequence[float] | None = None,
    open_settle_steps: int = 2,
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
    if retreat_vec is not None:
        rvec = list(retreat_vec)
    elif retreat_xyz is not None:
        rvec = (np.asarray(list(retreat_xyz), dtype=float) - rel).tolist()
    else:
        x_axis = rotate_vec(q, (1.0, 0.0, 0.0))
        if float(x_axis[2]) < -0.65:
            # Top-down / rim-pinch grasp: lift straight UP out of cup mouth so inner finger cannot drag mug off peg
            rvec = [0.0, 0.0, 0.075]
        else:
            slide_vec = e - s
            snorm = float(np.linalg.norm(slide_vec))
            back = (-slide_vec / snorm) * 0.055 if snorm > 1e-4 else np.array([0.0, -0.055, 0.0])
            rvec = [float(back[0]), float(back[1]), float(min(0.0, back[2]) - 0.015)]

    rel_res = release_and_retreat(
        arm,
        retreat_vec=rvec,
        settle_dz=float(settle_dz),
        open_settle_steps=int(open_settle_steps),
    )
    if not rel_res.get("ok"):
        return rel_res
    cur = state()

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


def triangulate_gated(
    uv_a: Sequence[float],
    cam_a: dict,
    uv_b: Sequence[float],
    cam_b: dict,
    *,
    max_reproj_px: float = 8.0,
    min_ray_angle_deg: float = 5.0,
) -> dict:
    """Pure-NumPy two-view triangulation with P1-2 Reprojection Error Gate (0 socket roundtrips, 0 sim steps).

    Projects the triangulated 3D midpoint back onto both cameras and rejects the point (`gated_ok=False`)
    if `max_reproj_err_px > max_reproj_px` (default 8 px) or baseline ray angle < 5 deg.
    """
    def _ray(uv, cam):
        K_c = np.asarray(cam["intrinsic_matrix"], dtype=float)
        T_c = np.asarray(cam["extrinsic_matrix"], dtype=float)
        u, v = float(uv[0]), float(uv[1])
        d_cam = np.array([(u - K_c[0, 2]) / K_c[0, 0], (K_c[1, 2] - v) / K_c[1, 1], -1.0], dtype=float)
        d_w = T_c[:3, :3] @ d_cam
        d_w = d_w / float(np.linalg.norm(d_w))
        return T_c[:3, 3].astype(float), d_w

    def _proj(xyz, cam):
        K_c = np.asarray(cam["intrinsic_matrix"], dtype=float)
        T_c = np.asarray(cam["extrinsic_matrix"], dtype=float)
        p_c = T_c[:3, :3].T @ (np.asarray(xyz, dtype=float) - T_c[:3, 3])
        z_f = -float(p_c[2])
        if z_f <= 1e-6:
            return float("nan"), float("nan")
        return float(K_c[0, 0] * (p_c[0] / z_f) + K_c[0, 2]), float(K_c[1, 2] - K_c[1, 1] * (p_c[1] / z_f))

    o1, d1 = _ray(uv_a, cam_a)
    o2, d2 = _ray(uv_b, cam_b)
    w0 = o1 - o2
    b = float(np.dot(d1, d2))
    denom = 1.0 - b * b
    if abs(denom) < 1e-8:
        return {"ok": False, "gated_ok": False, "reason": "parallel_rays", "ray_angle_deg": 0.0, "max_reproj_err_px": 999.0}
    d = float(np.dot(d1, w0))
    e = float(np.dot(d2, w0))
    t1 = (b * e - d) / denom
    t2 = (e - b * d) / denom
    if t1 <= 0.0 or t2 <= 0.0:
        return {"ok": False, "gated_ok": False, "reason": "behind_camera", "ray_angle_deg": 0.0, "max_reproj_err_px": 999.0}
    p1 = o1 + t1 * d1
    p2 = o2 + t2 * d2
    mid = 0.5 * (p1 + p2)
    residual = float(np.linalg.norm(p1 - p2))
    ray_angle_deg = math.degrees(math.acos(float(np.clip(abs(b), 0.0, 1.0))))
    ua, va = _proj(mid, cam_a)
    ub, vb = _proj(mid, cam_b)
    err_a = math.hypot(ua - float(uv_a[0]), va - float(uv_a[1])) if math.isfinite(ua) else 999.0
    err_b = math.hypot(ub - float(uv_b[0]), vb - float(uv_b[1])) if math.isfinite(ub) else 999.0
    max_err = max(err_a, err_b)
    gated_ok = (max_err <= float(max_reproj_px)) and (ray_angle_deg >= float(min_ray_angle_deg))
    return {
        "ok": True,
        "gated_ok": bool(gated_ok),
        "xyz": [round(float(mid[0]), 4), round(float(mid[1]), 4), round(float(mid[2]), 4)],
        "residual_m": round(residual, 4),
        "reproj_err_a_px": round(err_a, 2),
        "reproj_err_b_px": round(err_b, 2),
        "max_reproj_err_px": round(max_err, 2),
        "ray_angle_deg": round(ray_angle_deg, 1),
        "max_reproj_px_limit": float(max_reproj_px),
    }


def triangulate(
    uv_a: Sequence[float],
    cam_a: dict,
    uv_b: Sequence[float],
    cam_b: dict,
    *,
    max_reproj_px: float = 8.0,
) -> dict:
    """Triangulate a 3D world point from two calibrated camera observations with Reprojection Error Gate."""
    return triangulate_gated(uv_a, cam_a, uv_b, cam_b, max_reproj_px=max_reproj_px)


def measure_physical_size(
    query: str | Sequence[str] = "object",
    *,
    cam: str = "head",
    frame: str | None = None,
    box_threshold: float = 0.22,
    save_overlay: str | None = None,
) -> dict:
    """P1-2 perspective-invariant physical height (mm) & diameter (mm) via tabletop ray backprojection."""
    if not perception_available():
        raise RuntimeError("Perception gateway is not available in this session")
    st = state()
    frame_name = frame or _frame_for_cam(cam, st)
    cam_meta = camera_info(cam, st)
    res = _pt.measure_physical_size(
        frame_name,
        query=query,
        camera=cam_meta,
        box_threshold=box_threshold,
        save_overlay=save_overlay,
    )
    print(f"MEASURE_PHYSICAL_SIZE({cam}): count={res['count']} overlay={res.get('overlay_path')}", flush=True)
    return res


# ---------------------------------------------------------------------------
# P2: Active Observer Arm, Sub-Pixel OpenCV Keypoints & Relative PBVS Servo
# ---------------------------------------------------------------------------

def _wrist_cam_offset_in_link6(arm: str) -> np.ndarray | None:
    """Compute exact static 4x4 transform T_link6_to_cam from public initial_robot + initial camera extrinsics."""
    wcams = _INITIAL.get("camera", {}).get("wrist_cameras", {})
    if arm not in wcams or "extrinsic_matrix" not in wcams[arm]:
        return None
    T_cam0 = np.asarray(wcams[arm]["extrinsic_matrix"], dtype=float)
    p0 = HOME_ROBOT[f"{arm}_ee_pose"]
    q0 = _quat_norm(p0[3:])
    R_ee0 = np.column_stack([
        rotate_vec(q0, (1.0, 0.0, 0.0)),
        rotate_vec(q0, (0.0, 1.0, 0.0)),
        rotate_vec(q0, (0.0, 0.0, 1.0)),
    ])
    T_ee0 = np.eye(4, dtype=float)
    T_ee0[:3, :3] = R_ee0
    T_ee0[:3, 3] = np.asarray(p0[:3], dtype=float)
    return np.linalg.inv(T_ee0) @ T_cam0


def _rot_to_quat_wxyz(R: np.ndarray) -> list[float]:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    return _quat_norm([w, x, y, z])


@_composite
def position_observer_arm(
    obs_arm: str,
    target_xyz: Sequence[float],
    *,
    mode: str = "insert",
    slide_axis_xy: Sequence[float] | None = None,
    dist_m: float = 0.23,
    elev_deg: float = 48.0,
) -> dict:
    """P2 active side-view perception: move idle arm's wrist camera to an unobstructed vantage aimed at target_xyz.

    - mode="insert" (insert_tubes / make_toast): 45-55 deg oblique ~23 cm view from obs_arm's side,
      eliminating working-arm self-occlusion.
    - mode="hang" (hang_mugs): level orthogonal side view decoupling Z height from Y depth.
    Uses offline IK + 5-capsule collision check to pick a guaranteed reachable, corridor-clear pose.
    """
    tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
    T_ee_cam = _wrist_cam_offset_in_link6(obs_arm)
    if T_ee_cam is None:
        res = summary(state(), label=f"observer_{obs_arm}_no_wrist_cam", save_verify=False)
        res.update({"ok": False, "reason": "no_wrist_camera_calibration"})
        return res
    T_cam_ee = np.linalg.inv(T_ee_cam)

    side_sign = -1.0 if obs_arm == "left" else 1.0
    # Build candidate camera positions around target_xyz on obs_arm's clear side
    cand_offsets: list[tuple[float, float, float]] = []
    if mode == "hang" and slide_axis_xy is not None:
        sa = np.asarray(list(slide_axis_xy)[:2], dtype=float)
        sn = float(np.linalg.norm(sa))
        sa = sa / sn if sn > 1e-4 else np.array([1.0, 0.0])
        ortho = np.array([-sa[1], sa[0]])
        if ortho[1] > 0:
            ortho = -ortho
        for d in (dist_m, dist_m + 0.04, dist_m - 0.03):
            for dz in (0.01, 0.05, -0.02):
                cand_offsets.append((float(ortho[0] * d + side_sign * 0.04), float(ortho[1] * d), dz))
    else:
        el = math.radians(max(20.0, min(68.0, float(elev_deg))))
        for az_deg in (-52.0, -35.0, -68.0, -22.0):
            az = math.radians(az_deg * side_sign)
            for d in (dist_m, dist_m + 0.05, max(0.18, dist_m - 0.03)):
                r_xy = d * math.cos(el)
                dx = side_sign * abs(math.sin(az)) * r_xy
                dy = -abs(math.cos(az)) * r_xy
                dz = d * math.sin(el)
                cand_offsets.append((dx, dy, dz))

    target_pt = np.array([tx, ty, tz], dtype=float)
    chosen_flange: list[float] | None = None
    chosen_q: list[float] | None = None
    obs_list = list(_OBSTACLES.values())
    cur = state()
    q_cur = cur["robot"][f"{obs_arm}_arm_joint_state"]

    for dx, dy, dz in cand_offsets:
        cam_pos = np.array([tx + dx, ty + dy, max(TABLE_Z + 0.14, min(1.12, tz + dz))], dtype=float)
        # USD camera frame: -Z forward toward target, +Y up, +X right
        fwd = target_pt - cam_pos
        fn = float(np.linalg.norm(fwd))
        if fn < 0.10:
            continue
        z_cam = -fwd / fn
        up = np.array([0.0, 0.0, 1.0], dtype=float)
        x_cam = np.cross(up, z_cam)
        xn = float(np.linalg.norm(x_cam))
        if xn < 1e-4:
            continue
        x_cam /= xn
        y_cam = np.cross(z_cam, x_cam)
        T_cam = np.eye(4, dtype=float)
        T_cam[:3, 0], T_cam[:3, 1], T_cam[:3, 2] = x_cam, y_cam, z_cam
        T_cam[:3, 3] = cam_pos

        T_ee = T_cam @ T_cam_ee
        f_pos = T_ee[:3, 3]
        f_quat = _rot_to_quat_wxyz(T_ee[:3, :3])
        if KIN is not None:
            ik = KIN.solve_ik(obs_arm, f_pos, f_quat, q_init=q_cur, pos_tol=0.005, ori_tol_deg=2.5, max_iters=30, multi_start=True)
            if not ik["ok"]:
                continue
            col = KIN.check_arm_collision(obs_arm, ik["q"], obs_list)
            if col["colliding"]:
                continue
            chosen_q = ik["q"]
        chosen_flange = [float(f_pos[0]), float(f_pos[1]), float(f_pos[2]), *f_quat]
        break

    if chosen_flange is None:
        res = summary(cur, label=f"observer_{obs_arm}_no_ik", save_verify=False)
        res.update({"ok": False, "reason": "no_collision_free_observer_pose"})
        return res

    # P0 fast_joint move for empty observer arm (~8-10 steps!)
    if chosen_q is not None:
        ok, cur, _, _ = _stream_joint_path(obs_arm, chosen_q, opening=1.0, max_joint_step_rad=0.24, settle_steps=2, check_drop=False)
    else:
        ok, cur = reach(obs_arm, chosen_flange, opening=1.0, max_steps=14, min_steps=3, pos_tol=0.022, ori_tol=0.985)
    u_chk, v_chk = pixel_of_cam(target_xyz, cam=f"{obs_arm}_wrist", st=cur)
    w_shape = camera_info(f"{obs_arm}_wrist", cur).get("shape", [480, 640, 3])
    in_view = (35.0 <= u_chk <= float(w_shape[1]) - 35.0) and (35.0 <= v_chk <= float(w_shape[0]) - 35.0)
    res = summary(cur, label=f"observer_{obs_arm}_ready", verify_arm=obs_arm, save_verify=True)
    res.update({
        "ok": bool(ok and in_view),
        "observer_arm": obs_arm,
        "target_uv_in_wrist": [round(u_chk, 1), round(v_chk, 1)],
        "in_view": bool(in_view),
    })
    return res


def detect_tube_rack_holes(
    cam: str = "head",
    *,
    st: dict | None = None,
    rack_top_z: float | None = None,
    save_overlay: str | None = None,
) -> dict:
    """Fast pure-OpenCV sub-pixel detector for all large open holes in the blue perforated test-tube rack.

    Works under arbitrary layout/yaw with zero GroundingDINO calls (~3 ms).
    If `rack_top_z` is omitted, defaults to TABLE_Z + 0.068 (typical rack top plate height; triangulate
    one corner with an observer wrist view for millimeter-exact Z).
    """
    cur = st or state()
    bgr = _read_bgr(_frame_for_cam(cam, cur))
    h_img, w_img = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Light-blue perforated rack plate in HSV (OpenCV H in [0..180])
    blue = cv2.inRange(hsv, np.array([88, 55, 100]), np.array([124, 255, 255]))
    k3 = np.ones((3, 3), np.uint8)
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, k3, iterations=1)

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(blue)
    if num_l <= 1:
        return {"ok": False, "count": 0, "holes": [], "reason": "no_blue_rack_detected"}
    best_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    plate_area = int(stats[best_idx, cv2.CC_STAT_AREA])
    if plate_area < 250:
        return {"ok": False, "count": 0, "holes": [], "reason": "blue_region_too_small"}

    plate_mask = (labels == best_idx).astype(np.uint8) * 255
    contours, _ = cv2.findContours(plate_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    hull_mask = np.zeros_like(plate_mask)
    cv2.drawContours(hull_mask, [hull], -1, 255, thickness=-1)

    # Interior holes = pixels inside rack convex hull that are NOT blue plate
    # Erode hull slightly so outer border notches do not merge with holes
    hull_inner = cv2.erode(hull_mask, k3, iterations=2)
    holes_mask = cv2.bitwise_and(hull_inner, cv2.bitwise_not(plate_mask))
    holes_mask = cv2.morphologyEx(holes_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)

    nh, hlabels, hstats, hcent = cv2.connectedComponentsWithStats(holes_mask)
    raw_holes: list[dict] = []
    for i in range(1, nh):
        area = int(hstats[i, cv2.CC_STAT_AREA])
        bw = int(hstats[i, cv2.CC_STAT_WIDTH])
        bh = int(hstats[i, cv2.CC_STAT_HEIGHT])
        if area < 20 or bw < 4 or bh < 4:
            continue
        aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
        if aspect > 2.4:
            continue
        cu, cv_y = float(hcent[i][0]), float(hcent[i][1])
        # Check strictly ABOVE the hole (an upright inserted tube sticks 15-40 px above the blue plate!)
        y1 = max(0, int(round(cv_y)) - max(36, bh * 3))
        y2 = max(0, int(round(cv_y)) - max(8, int(bh * 0.9)))
        x1 = max(0, int(round(cu)) - max(5, int(bw * 0.45)))
        x2 = min(w_img, int(round(cu)) + max(5, int(bw * 0.45)))
        patch_hsv = hsv[y1:y2, x1:x2]
        white_above = int(np.sum((patch_hsv[:, :, 1] < 48) & (patch_hsv[:, :, 2] > 180))) if patch_hsv.size else 0
        orange_above = int(np.sum((patch_hsv[:, :, 0] >= 13) & (patch_hsv[:, :, 0] <= 30) & (patch_hsv[:, :, 1] > 65) & (patch_hsv[:, :, 2] > 180))) if patch_hsv.size else 0
        occupied = (white_above > 32) or (orange_above > 10)
        raw_holes.append({
            "uv": [round(cu, 2), round(cv_y, 2)],
            "area_px": area,
            "size_px": [bw, bh],
            "occupied": bool(occupied),
        })

    if not raw_holes:
        return {"ok": False, "count": 0, "holes": [], "reason": "no_holes_found"}

    max_area = max(h["area_px"] for h in raw_holes)
    # Keep large holes (standard 15/50mL tube slots, area >= 48% of max hole area)
    z_plane = float(rack_top_z) if rack_top_z is not None else float(TABLE_Z) + 0.052
    large_holes: list[dict] = []
    for h_obj in raw_holes:
        if h_obj["area_px"] < 0.48 * max_area:
            continue
        try:
            wx, wy, wz = project_cam(h_obj["uv"][0], h_obj["uv"][1], z_plane, cam=cam, st=cur)
        except ValueError:
            continue
        h_obj["xyz"] = [round(wx, 4), round(wy, 4), round(wz, 4)]
        large_holes.append(h_obj)

    large_holes.sort(key=lambda o: (o["xyz"][0], -o["xyz"][1]))
    for idx, h_obj in enumerate(large_holes, 1):
        h_obj["id"] = idx

    bx, by, bw, bh = [int(v) for v in stats[best_idx, :4]]
    out_path = None
    if save_overlay:
        vis = bgr.copy()
        cv2.drawContours(vis, [hull], -1, (255, 220, 0), 1)
        for h_obj in large_holes:
            u, v = int(round(h_obj["uv"][0])), int(round(h_obj["uv"][1]))
            col = (0, 0, 255) if h_obj["occupied"] else (0, 255, 0)
            cv2.circle(vis, (u, v), 5, col, 1)
            cv2.putText(vis, str(h_obj["id"]), (u + 4, v - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
        dst = RUN_DIR / save_overlay
        _write_img(dst, vis, quality=85)
        out_path = str(dst.name)

    return {
        "ok": len(large_holes) > 0,
        "cam": cam,
        "rack_top_z": round(z_plane, 4),
        "plate_bbox_xyxy": [bx, by, bx + bw, by + bh],
        "count": len(large_holes),
        "free_count": sum(1 for h_obj in large_holes if not h_obj["occupied"]),
        "holes": large_holes,
        "overlay_path": out_path,
    }


def detect_tubes_on_table(
    cam: str = "head",
    *,
    st: dict | None = None,
    tube_radius_m: float = 0.015,
    save_overlay: str | None = None,
) -> dict:
    """P1-2 zero-depth-drift tabletop ray-backprojection detector for lying test tubes (0 GroundingDINO calls).

    Separates bright-white plastic shafts and orange screw caps on the tabletop, projects endpoints directly
    onto z = TABLE_Z + tube_radius_m via exact camera rays, and outputs grasp_xy, top_dir_xy (bottom->cap),
    and recommended side ("left"|"right") for every lying tube across arbitrary random layouts.
    """
    cur = st or state()
    bgr = _read_bgr(_frame_for_cam(cam, cur))
    h_img, w_img = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Exclude blue rack region + bottom robot base plate + far top wall
    blue = cv2.inRange(hsv, np.array([88, 55, 100]), np.array([124, 255, 255]))
    rack_excl = cv2.dilate(blue, np.ones((15, 15), np.uint8), iterations=2)
    # Also exclude white rack base directly below blue plate
    ys_b, xs_b = np.nonzero(blue)
    if len(xs_b) > 200:
        rx1, rx2 = max(0, int(xs_b.min()) - 8), min(w_img, int(xs_b.max()) + 8)
        ry1, ry2 = max(0, int(ys_b.min()) - 6), min(h_img, int(ys_b.max()) + 32)
        rack_excl[ry1:ry2, rx1:rx2] = 255

    # Segment bright-white tube shafts first (cleanly isolated from dark reddish-brown wood H=7..10, V=130..167!)
    white = cv2.inRange(hsv, np.array([0, 0, 175]), np.array([180, 50, 255]))
    # Bright yellow-orange screw caps (strictly brighter & yellower than tabletop wood)
    orange = cv2.inRange(hsv, np.array([13, 60, 180]), np.array([30, 255, 255]))
    # Mask out robot arms in bottom corners / very top gray wall
    valid_roi = np.zeros((h_img, w_img), dtype=np.uint8)
    valid_roi[int(0.16 * h_img):int(0.84 * h_img), int(0.08 * w_img):int(0.92 * w_img)] = 255
    valid_roi = cv2.bitwise_and(valid_roi, cv2.bitwise_not(rack_excl))

    white_roi = cv2.morphologyEx(cv2.bitwise_and(white, valid_roi), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    orange_roi = cv2.bitwise_and(orange, valid_roi)

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(white_roi)
    z_mid = float(TABLE_Z) + float(tube_radius_m)
    tubes: list[dict] = []
    for i in range(1, num_l):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 120 or area > 3500:
            continue
        wys, wxs = np.nonzero(labels == i)
        pts = np.column_stack([wxs.astype(float), wys.astype(float)])
        mean_uv = np.mean(pts, axis=0)
        centered = pts - mean_uv
        cov = np.cov(centered.T)
        evals, evecs = np.linalg.eigh(cov)
        if evals[0] <= 1e-6 or math.sqrt(evals[1] / max(evals[0], 1e-6)) < 1.6:
            continue  # reject round/non-elongated white patches (e.g. robot wrist camera bezel)
        axis = evecs[:, 1]
        proj = centered @ axis
        e1_sel = proj >= float(np.percentile(proj, 90))
        e2_sel = proj <= float(np.percentile(proj, 10))
        end1 = np.array([float(np.mean(wxs[e1_sel])), float(np.mean(wys[e1_sel]))])
        end2 = np.array([float(np.mean(wxs[e2_sel])), float(np.mean(wys[e2_sel]))])

        # Count bright orange-cap pixels in a 16-px halo around each endpoint
        def _cap_score(pt_uv):
            u0, v0 = int(round(pt_uv[0])), int(round(pt_uv[1]))
            patch = orange_roi[max(0, v0 - 16):min(h_img, v0 + 17), max(0, u0 - 16):min(w_img, u0 + 17)]
            ys_p, xs_p = np.nonzero(patch)
            if len(xs_p) == 0:
                return 0, pt_uv
            cu = float(np.mean(xs_p)) + max(0, u0 - 16)
            cv_y = float(np.mean(ys_p)) + max(0, v0 - 16)
            return int(len(xs_p)), np.array([cu, cv_y])

        s1, c1 = _cap_score(end1)
        s2, c2 = _cap_score(end2)
        if max(s1, s2) < 10:
            continue
        if s1 >= s2:
            cap_u, cap_v = float(c1[0]), float(c1[1])
            tip_u, tip_v = float(end2[0]), float(end2[1])
        else:
            cap_u, cap_v = float(c2[0]), float(c2[1])
            tip_u, tip_v = float(end1[0]), float(end1[1])

        # Grasp at 58% from tapered tip toward orange cap (bare shaft cleanly below cap)
        grasp_u = 0.42 * tip_u + 0.58 * cap_u
        grasp_v = 0.42 * tip_v + 0.58 * cap_v
        try:
            cap_xyz = project_cam(cap_u, cap_v, z_mid, cam=cam, st=cur)
            tip_xyz = project_cam(tip_u, tip_v, z_mid, cam=cam, st=cur)
            grasp_xyz = project_cam(grasp_u, grasp_v, z_mid, cam=cam, st=cur)
        except ValueError:
            continue
        dx = cap_xyz[0] - tip_xyz[0]
        dy = cap_xyz[1] - tip_xyz[1]
        length_m = math.hypot(dx, dy)
        if length_m < 0.055 or length_m > 0.22:
            continue
        top_dir = [round(dx / length_m, 4), round(dy / length_m, 4)]
        tubes.append({
            "grasp_xy": [round(grasp_xyz[0], 4), round(grasp_xyz[1], 4)],
            "jaw_z": round(z_mid, 4),
            "cap_xy": [round(cap_xyz[0], 4), round(cap_xyz[1], 4)],
            "tip_xy": [round(tip_xyz[0], 4), round(tip_xyz[1], 4)],
            "top_dir_xy": top_dir,
            "length_m": round(length_m, 4),
            "side": "left" if grasp_xyz[0] < 0.0 else "right",
            "cap_uv": [round(cap_u, 1), round(cap_v, 1)],
            "tip_uv": [round(tip_u, 1), round(tip_v, 1)],
            "grasp_uv": [round(grasp_u, 1), round(grasp_v, 1)],
        })

    tubes.sort(key=lambda t: t["grasp_xy"][0])
    for idx, t in enumerate(tubes, 1):
        t["id"] = idx

    out_path = None
    if save_overlay:
        vis = bgr.copy()
        for t in tubes:
            cu, cv_y = int(round(t["cap_uv"][0])), int(round(t["cap_uv"][1]))
            tu, tv_y = int(round(t["tip_uv"][0])), int(round(t["tip_uv"][1]))
            gu, gv_y = int(round(t["grasp_uv"][0])), int(round(t["grasp_uv"][1]))
            cv2.arrowedLine(vis, (tu, tv_y), (cu, cv_y), (0, 255, 0), 2, tipLength=0.25)
            cv2.circle(vis, (gu, gv_y), 4, (0, 128, 255), -1)
            cv2.putText(vis, f"T{t['id']}({t['side'][0]})", (gu + 5, gv_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
        dst = RUN_DIR / save_overlay
        _write_img(dst, vis, quality=85)
        out_path = str(dst.name)

    return {"ok": len(tubes) > 0, "count": len(tubes), "tubes": tubes, "overlay_path": out_path}


@_composite
def calibrate_tube_rack(
    obs_arm: str = "left",
    *,
    save_overlay: str | None = "holes_calibrated.jpg",
) -> dict:
    """P1-2 + P2 one-call multi-view rack calibration: position observer arm -> gated triangulation of rack_top_z -> exact 3D holes.

    Eliminates guessed rack height (~2 cm Z error -> ~3.5 cm Y projection drift!). Automatically pairs
    blue rack holes across head + observer_wrist using `triangulate_gated(max_reproj_px=8.0)` to measure
    true `rack_top_z` to <= 2 mm accuracy, then projects all 10 large holes onto that exact height.
    """
    st_before = state()
    h_rough = detect_tube_rack_holes("head", st=st_before)
    if not h_rough.get("ok") or not h_rough.get("holes"):
        return {"ok": False, "reason": "no_rack_in_head_view"}
    xs = [h["xyz"][0] for h in h_rough["holes"]]
    ys = [h["xyz"][1] for h in h_rough["holes"]]
    rough_center = [float(np.mean(xs)), float(np.mean(ys)), float(h_rough["rack_top_z"])]

    obs_res = position_observer_arm(obs_arm, rough_center, mode="insert")
    cur = state()
    measured_z = float(h_rough["rack_top_z"])
    tri_samples: list[float] = []
    if obs_res.get("ok"):
        obs_cam = f"{obs_arm}_wrist"
        h_obs = detect_tube_rack_holes(obs_cam, st=cur, rack_top_z=measured_z)
        if h_obs.get("ok") and h_obs.get("holes"):
            cam_h = camera_info("head", st_before)
            cam_o = camera_info(obs_cam, cur)
            # Pair each head hole with its nearest epipolar match in observer_wrist via gated triangulation
            for hh in h_rough["holes"]:
                best_tri = None
                for ho in h_obs["holes"]:
                    tri = triangulate_gated(hh["uv"], cam_h, ho["uv"], cam_o, max_reproj_px=6.5)
                    if not tri.get("gated_ok"):
                        continue
                    z_c = tri["xyz"][2]
                    if not (TABLE_Z + 0.025 <= z_c <= TABLE_Z + 0.14):
                        continue
                    if best_tri is None or tri["max_reproj_err_px"] < best_tri["max_reproj_err_px"]:
                        best_tri = tri
                if best_tri is not None:
                    tri_samples.append(float(best_tri["xyz"][2]))
    if len(tri_samples) >= 2:
        measured_z = float(np.median(tri_samples))

    # Re-project using unobstructed st_before head frame so observer arm never occludes rack holes!
    h_exact = detect_tube_rack_holes("head", st=st_before, rack_top_z=measured_z, save_overlay=save_overlay)
    h_exact["observer_ok"] = bool(obs_res.get("ok"))
    h_exact["observer_arm"] = obs_arm
    h_exact["triangulated_hole_count"] = len(tri_samples)
    h_exact["measured_rack_top_z"] = round(measured_z, 4)
    return h_exact


def _extract_servo_keypoints(
    bgr: np.ndarray,
    cam_name: str,
    st: dict,
    target_xyz: Sequence[float],
    jaw_xyz: Sequence[float],
    *,
    task_kind: str = "insert_tubes",
    bottom_below_jaw_m: float = 0.072,
) -> dict:
    """Fast (<4 ms) ROI sub-pixel keypoint extractor for P2 relative PBVS (zero GroundingDINO calls)."""
    h_img, w_img = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    tu0, tv0 = pixel_of_cam(target_xyz, cam=cam_name, st=st)
    tip_prior = [float(jaw_xyz[0]), float(jaw_xyz[1]), float(jaw_xyz[2]) - float(bottom_below_jaw_m)]
    pu0, pv0 = pixel_of_cam(tip_prior, cam=cam_name, st=st)
    ju0, jv0 = pixel_of_cam(jaw_xyz, cam=cam_name, st=st)

    target_uv: list[float] | None = None
    tip_uv: list[float] | None = None

    if task_kind == "insert_tubes":
        # 1) Sub-pixel hole center nearest projected target_xyz inside blue rack ROI
        if 15 <= tu0 <= w_img - 15 and 15 <= tv0 <= h_img - 15:
            pad = 55
            x1, y1 = max(0, int(tu0) - pad), max(0, int(tv0) - pad)
            x2, y2 = min(w_img, int(tu0) + pad), min(h_img, int(tv0) + pad)
            roi_hsv = hsv[y1:y2, x1:x2]
            blue = cv2.inRange(roi_hsv, np.array([88, 55, 100]), np.array([124, 255, 255]))
            k3 = np.ones((3, 3), np.uint8)
            blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, k3, iterations=1)
            cnts, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                hull = cv2.convexHull(np.vstack(cnts))
                hmask = np.zeros_like(blue)
                cv2.drawContours(hmask, [hull], -1, 255, thickness=-1)
                hmask = cv2.erode(hmask, k3, iterations=2)
                holes = cv2.bitwise_and(hmask, cv2.bitwise_not(blue))
                nh, _, hstats, hcent = cv2.connectedComponentsWithStats(holes)
                best_d = 32.0
                for i in range(1, nh):
                    area = int(hstats[i, cv2.CC_STAT_AREA])
                    if area < 20:
                        continue
                    hu, hv = float(hcent[i][0]) + x1, float(hcent[i][1]) + y1
                    d = math.hypot(hu - tu0, hv - tv0)
                    if d < best_d:
                        best_d = d
                        target_uv = [round(hu, 2), round(hv, 2)]

        # 2) Sub-pixel held tube bottom cone tip strictly BELOW jaw_xyz and ABOVE rack plate
        #    (prevents latching onto an already-seated neighboring white tube inside the rack!)
        if 15 <= pu0 <= w_img - 15 and 15 <= pv0 <= h_img - 15:
            x1 = max(0, int(min(pu0, ju0)) - 38)
            x2 = min(w_img, int(max(pu0, ju0)) + 38)
            y1_min = int(jv0) + 6 if (cam_name == "head" and pv0 > jv0 + 6) else int(min(jv0, pv0)) - 12
            y1 = max(0, y1_min)
            # Clip bottom of ROI slightly above the rack hole mouth so seated tubes in adjacent holes are excluded
            y2_cap = int(tv0) + 4 if (tv0 > pv0 - 15) else int(max(jv0, pv0)) + 36
            y2 = min(h_img, max(y1 + 12, min(int(max(jv0, pv0)) + 36, y2_cap)))
            roi_hsv = hsv[y1:y2, x1:x2]
            # Match bright white shaft + shadowed grey-white tapered cone tip (while strictly excluding wood & blue rack)
            white = cv2.inRange(roi_hsv, np.array([0, 0, 122]), np.array([180, 68, 255]))
            blue = cv2.inRange(roi_hsv, np.array([86, 72, 95]), np.array([126, 255, 255]))
            white = cv2.bitwise_and(white, cv2.bitwise_not(cv2.dilate(blue, np.ones((3, 3), np.uint8))))
            nw, wlabels, wstats, wcent = cv2.connectedComponentsWithStats(white)
            best_comp = None
            best_score = 1e9
            for i in range(1, nw):
                area = int(wstats[i, cv2.CC_STAT_AREA])
                if area < 40:
                    continue
                ys_c, xs_c = np.nonzero(wlabels == i)
                # Prefer the white shaft whose upper end connects near jaw_xyz (ju0, jv0)
                top_u = float(np.mean(xs_c[ys_c <= float(np.percentile(ys_c, 15))])) + x1
                v_cut = float(np.percentile(ys_c, 88))
                bot = ys_c >= v_cut
                bu = float(np.mean(xs_c[bot])) + x1
                bv = float(np.percentile(ys_c, 98)) + y1
                # Anisotropic gate: vertical tip offset varies with grasp-point along shaft (~±35px in close wrist view)
                dist_prior = math.hypot(bu - pu0, 0.6 * (bv - pv0)) + 0.25 * abs(top_u - ju0)
                if dist_prior < 58.0 and dist_prior < best_score:
                    best_score = dist_prior
                    best_comp = [round(bu, 2), round(bv, 2)]
            tip_uv = best_comp

    elif task_kind == "make_toast":
        # Dark toaster slot centerline vs tan bread bottom edge
        if 15 <= tu0 <= w_img - 15 and 15 <= tv0 <= h_img - 15:
            pad = 45
            x1, y1 = max(0, int(tu0) - pad), max(0, int(tv0) - pad)
            x2, y2 = min(w_img, int(tu0) + pad), min(h_img, int(tv0) + pad)
            dark = (hsv[y1:y2, x1:x2, 2] < 60).astype(np.uint8) * 255
            ys_d, xs_d = np.nonzero(dark)
            if len(xs_d) > 25:
                target_uv = [round(float(np.median(xs_d)) + x1, 2), round(float(np.median(ys_d)) + y1, 2)]
        if 15 <= pu0 <= w_img - 15 and 15 <= pv0 <= h_img - 15:
            pad = 45
            x1, y1 = max(0, int(pu0) - pad), max(0, int(pv0) - pad)
            x2, y2 = min(w_img, int(pu0) + pad), min(h_img, int(pv0) + pad)
            bread = cv2.inRange(hsv[y1:y2, x1:x2], np.array([10, 40, 105]), np.array([32, 220, 255]))
            ys_b, xs_b = np.nonzero(bread)
            if len(xs_b) > 40:
                bot = ys_b >= float(np.percentile(ys_b, 88))
                tip_uv = [round(float(np.mean(xs_b[bot])) + x1, 2), round(float(np.percentile(ys_b, 97)) + y1, 2)]

    return {
        "cam": cam_name,
        "target_prior_uv": [round(tu0, 1), round(tv0, 1)],
        "tip_prior_uv": [round(pu0, 1), round(pv0, 1)],
        "target_uv": target_uv,
        "tip_uv": tip_uv,
    }


@_composite
def relative_pbvs_align(
    arm: str,
    target_xyz: Sequence[float],
    *,
    observer_arm: str | None = None,
    task_kind: str = "insert_tubes",
    bottom_below_jaw_m: float = 0.072,
    alpha: float = 0.80,
    tol_xy_m: float = 0.0025,
    max_iters: int = 3,
    max_reproj_px: float = 8.0,
    max_step_shift_m: float = 0.032,
) -> dict:
    """P2 discrete damped relative PBVS (Look-Measure-Jump): 0 LLM roundtrips, 0 GroundingDINO calls.

    Measures relative 3D offset (target_3d - held_tip_3d) using head + observer_wrist cameras (with P1-2
    reprojection error gate <= 8 px), canceling grasp eccentricity and gravity sag, then jumps by
    alpha * delta_xy in 2-4 smooth steps per iteration until <= 2.5 mm or max_iters reached.
    """
    tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
    obs_cam = f"{observer_arm}_wrist" if observer_arm else None
    history: list[dict] = []
    converged = False
    overlay_name = None

    cur = state()
    cur_pose = cur["robot"][f"{arm}_ee_pose"]
    q_hold = _quat_norm(cur_pose[3:])
    init_grip = float(cur["robot"][f"{arm}_ee_joint_state"][0])
    holding = init_grip >= 0.014

    for it in range(max(1, int(max_iters))):
        cur = state()
        cur_pose = cur["robot"][f"{arm}_ee_pose"]
        jaw_now = jaw_center(cur_pose)
        q_hold = _quat_norm(cur_pose[3:])

        head_bgr = _read_bgr(_frame_for_cam("head", cur))
        kp_head = _extract_servo_keypoints(
            head_bgr, "head", cur, [tx, ty, tz], jaw_now,
            task_kind=task_kind, bottom_below_jaw_m=bottom_below_jaw_m,
        )
        kp_obs = None
        obs_bgr = None
        if obs_cam and obs_cam.replace("_wrist", "") in cur.get("wrist_frames", {}):
            try:
                obs_bgr = _read_bgr(_frame_for_cam(obs_cam, cur))
                kp_obs = _extract_servo_keypoints(
                    obs_bgr, obs_cam, cur, [tx, ty, tz], jaw_now,
                    task_kind=task_kind, bottom_below_jaw_m=bottom_below_jaw_m,
                )
            except Exception:
                kp_obs = None

        delta_xy = None
        mode_used = "none"
        reproj_tip = None
        reproj_tgt = None

        # Prefer two-view gated triangulation (head + observer_wrist)
        if kp_obs is not None and kp_head["tip_uv"] and kp_obs["tip_uv"]:
            cam_h = camera_info("head", cur)
            cam_o = camera_info(obs_cam, cur)
            tri_tip = triangulate_gated(kp_head["tip_uv"], cam_h, kp_obs["tip_uv"], cam_o, max_reproj_px=max_reproj_px)
            reproj_tip = tri_tip.get("max_reproj_err_px")
            if tri_tip.get("gated_ok"):
                tip_3d = tri_tip["xyz"]
                # Also triangulate target if detected in both views, else trust calibrated target_xyz
                tgt_3d = [tx, ty, tz]
                if kp_head["target_uv"] and kp_obs["target_uv"]:
                    tri_tgt = triangulate_gated(kp_head["target_uv"], cam_h, kp_obs["target_uv"], cam_o, max_reproj_px=max_reproj_px)
                    reproj_tgt = tri_tgt.get("max_reproj_err_px")
                    if tri_tgt.get("gated_ok") and math.hypot(tri_tgt["xyz"][0] - tx, tri_tgt["xyz"][1] - ty) < 0.035:
                        tgt_3d = tri_tgt["xyz"]
                delta_xy = [tgt_3d[0] - tip_3d[0], tgt_3d[1] - tip_3d[1]]
                mode_used = "two_view_pbvs"

        # If two-view triangulation failed the reprojection gate (typically because HEAD is occluded by working gripper),
        # ALWAYS prefer the unobstructed close-up observer_wrist camera over the occluded head camera!
        if delta_xy is None and kp_obs is not None and kp_obs["tip_uv"]:
            try:
                z_tip_est = jaw_now[2] - float(bottom_below_jaw_m)
                tip_xy = project_cam(kp_obs["tip_uv"][0], kp_obs["tip_uv"][1], z_tip_est, cam=obs_cam, st=cur)
                if kp_obs["target_uv"]:
                    tgt_xy = project_cam(kp_obs["target_uv"][0], kp_obs["target_uv"][1], tz, cam=obs_cam, st=cur)
                    if math.hypot(tgt_xy[0] - tx, tgt_xy[1] - ty) > 0.035:
                        tgt_xy = [tx, ty, tz]
                else:
                    tgt_xy = [tx, ty, tz]
                delta_xy = [tgt_xy[0] - tip_xy[0], tgt_xy[1] - tip_xy[1]]
                mode_used = "obs_plane_pbvs"
            except ValueError:
                delta_xy = None

        # Last-resort single-view head plane fallback if no observer camera is active
        if delta_xy is None and kp_head["tip_uv"]:
            try:
                z_tip_est = jaw_now[2] - float(bottom_below_jaw_m)
                tip_xy = project_cam(kp_head["tip_uv"][0], kp_head["tip_uv"][1], z_tip_est, cam="head", st=cur)
                if kp_head["target_uv"]:
                    tgt_xy = project_cam(kp_head["target_uv"][0], kp_head["target_uv"][1], tz, cam="head", st=cur)
                    if math.hypot(tgt_xy[0] - tx, tgt_xy[1] - ty) > 0.035:
                        tgt_xy = [tx, ty, tz]
                else:
                    tgt_xy = [tx, ty, tz]
                delta_xy = [tgt_xy[0] - tip_xy[0], tgt_xy[1] - tip_xy[1]]
                mode_used = "head_plane_pbvs"
            except ValueError:
                delta_xy = None

        # Save compact debug overlay on last/first iteration
        if it == 0 or delta_xy is None or math.hypot(delta_xy[0], delta_xy[1]) <= tol_xy_m:
            panels = []
            for img_p, kp_p, lbl in ((head_bgr, kp_head, "HEAD"), (obs_bgr, kp_obs, (obs_cam or "").upper())):
                if img_p is None or kp_p is None:
                    continue
                vis = img_p.copy()
                if kp_p["target_uv"]:
                    cv2.circle(vis, (int(kp_p["target_uv"][0]), int(kp_p["target_uv"][1])), 6, (0, 0, 255), 2)
                if kp_p["tip_uv"]:
                    cv2.circle(vis, (int(kp_p["tip_uv"][0]), int(kp_p["tip_uv"][1])), 5, (0, 255, 0), 2)
                _draw_label(vis, f"{lbl} it={it}", 4, 4)
                panels.append(cv2.resize(vis, (320, 240), interpolation=cv2.INTER_AREA))
            if panels:
                overlay_name = f"pbvs_{arm}_{cur['step']:04d}.jpg"
                _write_img(RUN_DIR / overlay_name, np.hstack(panels), quality=82)

        if delta_xy is None:
            history.append({"iter": it, "mode": "no_detection"})
            break

        err_xy = math.hypot(delta_xy[0], delta_xy[1])
        history.append({
            "iter": it,
            "mode": mode_used,
            "err_mm": round(err_xy * 1000.0, 2),
            "delta_xy": [round(delta_xy[0], 4), round(delta_xy[1], 4)],
            "reproj_tip_px": reproj_tip,
            "reproj_tgt_px": reproj_tgt,
        })
        if err_xy <= float(tol_xy_m):
            converged = True
            break

        # Guard against outlier jump (> 4.5 cm means wrong visual match)
        if err_xy > 0.048:
            break

        step_x = float(alpha) * delta_xy[0]
        step_y = float(alpha) * delta_xy[1]
        sn = math.hypot(step_x, step_y)
        if sn > float(max_step_shift_m):
            scale = float(max_step_shift_m) / sn
            step_x *= scale
            step_y *= scale

        new_jaw = [jaw_now[0] + step_x, jaw_now[1] + step_y, jaw_now[2]]
        ok_m, cur, dropped, _ = _stream_pose_path(
            arm, new_jaw, q_hold, opening=None, max_step_m=0.010, settle_steps=4, pos_tol=0.008, check_drop=holding
        )
        if dropped:
            res = summary(cur, label=f"pbvs_{arm}_dropped", verify_arm=arm, save_verify=True)
            res.update({"ok": False, "dropped": True, "reason": "grasp_lost", "history": history})
            return res
        if not ok_m:
            break

    final_jaw = jaw_center(state()["robot"][f"{arm}_ee_pose"])
    res = summary(state(), label=f"pbvs_{arm}_done", verify_arm=arm, save_verify=False)
    res.update({
        "ok": True,
        "converged": bool(converged),
        "aligned_jaw_xyz": [round(v, 4) for v in final_jaw],
        "overlay_path": overlay_name,
        "history": history,
    })
    return res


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

    # Offline P1-1 grasp-family IK: auto-upgrades to 14..32 deg forward tilt for far rear-center rims,
    # and fails fast with suggest_pull_closer=True (0 sim steps!) if beyond tilted reach.
    q_pick = None
    tilt_used = 0.0
    if KIN is not None:
        ik_plan = solve_best_grasp_ik(
            arm,
            [rx, ry, jaw_z],
            symmetry="rim",
            base_yaw_deg=raw_yaw,
            tilt_range_deg=(0.0, 14.0, 24.0, 32.0),
        )
        if not ik_plan.get("ok"):
            res = summary(state(), label=f"pick_rim_{arm}_unreachable", verify_arm=arm, save_verify=False)
            res.update({
                "ok": False,
                "failed_phase": "ik_preflight",
                "reason": ik_plan.get("reason", "unreachable"),
                "suggest_pull_closer": bool(ik_plan.get("suggest_pull_closer", True)),
                "rim_pick": {"center_xy": [round(cx, 4), round(cy, 4)], "rim_xy": [round(rx, 4), round(ry, 4)]},
            })
            return res
        q_pick = ik_plan["quat"]
        yaw_deg = float(ik_plan["yaw_deg"])
        tilt_used = float(ik_plan.get("tilt_deg", 0.0))

    res = pick_world(
        arm,
        rx,
        ry,
        jaw_z,
        yaw_deg,
        quat=q_pick,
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
        "tilt_deg": round(tilt_used, 1),
        "quat": q_pick,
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


# ---------------------------------------------------------------------------
# P3/P4: Deterministic Candidate Ranking & Macro-Phase Executors
# ---------------------------------------------------------------------------

def rank_candidates(
    items: Sequence[dict],
    *,
    target_xy: Sequence[float] | None = None,
    prefer_arm: str | None = None,
    symmetry: str = "cylindrical",
) -> list[dict]:
    """Deterministic layout-invariant candidate ranker (0 sim steps): easiest, same-side, unobstructed first.

    Accepts any list of item dicts containing `grasp_xy`, `xy`, `center_xyz`, or `base_xyz`.
    Scores each item by: reachability (flat > tilted > pull_closer) > no cross-midline handoff >
    clear neighbor spacing > small required rotation (`delta_yaw_deg`).
    """
    parsed: list[tuple[dict, float, float, float]] = []
    for item in items:
        if "grasp_xy" in item:
            x, y = float(item["grasp_xy"][0]), float(item["grasp_xy"][1])
            z = float(item.get("jaw_z", TABLE_Z + 0.025))
        elif "xy" in item:
            x, y = float(item["xy"][0]), float(item["xy"][1])
            z = float(item.get("jaw_z", TABLE_Z + 0.025))
        elif "center_xyz" in item:
            x, y = float(item["center_xyz"][0]), float(item["center_xyz"][1])
            z = float(item.get("recommended_jaw_z", item["center_xyz"][2]))
        elif "base_xyz" in item:
            x, y = float(item["base_xyz"][0]), float(item["base_xyz"][1])
            z = float(item.get("jaw_z", TABLE_Z + 0.03))
        elif "xyz" in item:
            x, y = float(item["xyz"][0]), float(item["xyz"][1])
            z = float(item.get("jaw_z", item["xyz"][2]))
        elif "top_xyz" in item:
            x, y = float(item["top_xyz"][0]), float(item["top_xyz"][1])
            z = float(item.get("recommended_jaw_z", item["top_xyz"][2]))
        else:
            continue
        parsed.append((dict(item), x, y, z))

    ranked: list[dict] = []
    for idx, (entry, x, y, z) in enumerate(parsed):
        arm = prefer_arm or entry.get("side") or ("left" if x < 0.0 else "right")
        sx = float(HOME_ROBOT[f"{arm}_ee_pose"][0])
        sy = float(HOME_ROBOT[f"{arm}_ee_pose"][1]) - 0.10
        dist_sh = math.hypot(x - sx, y - sy)

        # Neighbor clearance (cluttered items ranked slightly later than isolated easy ones)
        min_nbr = min(
            (math.hypot(x - ox, y - oy) for j, (_, ox, oy, _) in enumerate(parsed) if j != idx),
            default=0.40,
        )
        # Same-side match to target_xy
        needs_handoff = False
        if target_xy is not None:
            tx = float(target_xy[0])
            needs_handoff = (arm == "left" and tx > 0.12) or (arm == "right" and tx < -0.12)

        reachable = True
        tilt_deg = 0.0
        suggest_pull = False
        if KIN is not None:
            ik = solve_best_grasp_ik(
                arm,
                [x, y, z],
                symmetry=symmetry,
                base_yaw_deg=float(entry.get("grasp_yaw_deg", 0.0)),
                tilt_range_deg=(0.0, 16.0, 30.0),
                yaw_samples=4,
            )
            reachable = bool(ik.get("ok"))
            tilt_deg = float(ik.get("tilt_deg", 0.0)) if reachable else 45.0
            suggest_pull = bool(ik.get("suggest_pull_closer", not reachable))

        delta_yaw = abs(float(entry.get("delta_yaw_deg", 0.0)))
        # Lower score = pick earlier!
        score = (
            (0.0 if reachable else 50.0)
            + (12.0 if needs_handoff else 0.0)
            + 0.15 * tilt_deg
            + 0.06 * delta_yaw
            + 4.0 * max(0.0, dist_sh - 0.35)
            + 15.0 * max(0.0, 0.10 - min_nbr)
        )
        entry.update({
            "recommended_arm": arm,
            "needs_handoff": bool(needs_handoff),
            "reachable": bool(reachable),
            "suggest_pull_closer": bool(suggest_pull),
            "tilt_deg": round(tilt_deg, 1),
            "min_neighbor_m": round(min_nbr, 3),
            "rank_score": round(score, 2),
        })
        ranked.append(entry)

    ranked.sort(key=lambda o: o["rank_score"])
    for r_idx, obj in enumerate(ranked, 1):
        obj["priority_rank"] = r_idx
    return ranked


@_composite
def execute_pick_place_macro(
    arm: str,
    pick_xyz: Sequence[float],
    place_xyz: Sequence[float],
    *,
    pick_yaw_deg: float = 0.0,
    place_yaw_deg: float | None = None,
    symmetry: str = "cylindrical",
    grip_range: tuple[float, float] = (0.014, 0.96),
    container: dict | None = None,
    min_reserve_steps: int = 55,
    auto_pull_closer: bool = True,
) -> dict:
    """P3/P4 single-call macro: budget check -> offline grasp-family IK -> pick (+1.4cm slip check) -> place -> verify.

    Eliminates multi-turn LLM roundtrips per object. Returns compact status + verification crop only at
    macro completion or immediately on GraspLostException / budget guard.
    """
    cur = state()
    if cur["remaining_steps"] < int(min_reserve_steps) + 25:
        res = summary(cur, label=f"macro_{arm}_low_budget", save_verify=False)
        res.update({"ok": False, "failed_phase": "budget_guard", "reason": "reserve_for_home"})
        return res

    px, py, pz = float(pick_xyz[0]), float(pick_xyz[1]), float(pick_xyz[2])
    tx, ty, tz = float(place_xyz[0]), float(place_xyz[1]), float(place_xyz[2])
    q_pick = None
    if KIN is not None:
        ik = solve_best_grasp_ik(arm, [px, py, pz], symmetry=symmetry, base_yaw_deg=float(pick_yaw_deg))
        if not ik.get("ok"):
            if auto_pull_closer and ik.get("suggest_pull_closer"):
                pull_res = pull_closer(arm, [px, py], pull_dist=0.12, obj_z=pz)
                pull_res["pulled_closer"] = True
                pull_res["ok"] = False
                pull_res["failed_phase"] = "pulled_closer_redetect"
                return pull_res
            res = summary(cur, label=f"macro_{arm}_unreachable", save_verify=False)
            res.update({"ok": False, "failed_phase": "ik_preflight", "suggest_pull_closer": True})
            return res
        q_pick = ik["quat"]
        pick_yaw_deg = float(ik["yaw_deg"])

    before_head = cur["frame"]
    pick_res = pick_world(
        arm, px, py, jaw_z=pz, yaw_deg=pick_yaw_deg, quat=q_pick,
        grip_range=grip_range, verify_lift=True, retry_on_slip=1,
    )
    if not pick_res.get("ok") or not pick_res.get("grasped_hint"):
        pick_res["macro_stage"] = "pick"
        return pick_res

    pyaw = float(pick_yaw_deg) if place_yaw_deg is None else float(place_yaw_deg)
    if container is not None:
        place_res = place_in_container(arm, tx, ty, floor_z=tz, yaw_deg=pyaw, container=container)
    else:
        place_res = place_world(arm, tx, ty, jaw_z=tz, yaw_deg=pyaw)

    if perception_available():
        try:
            u, v = pixel_of([tx, ty, tz])
            roi = [max(0.0, u - 70), max(0.0, v - 70), u + 70, v + 70]
            place_res["visual_diff"] = visual_diff(
                before_head, place_res["frame"], roi_xyxy=roi, save_overlay=f"macro_diff_{place_res['step']:04d}.jpg"
            )
        except Exception:
            pass
    place_res["macro_stage"] = "place"
    return place_res


@_composite
def execute_tube_macro(
    arm: str,
    tube: dict,
    hole_xyz: Sequence[float],
    rack_top_z: float,
    *,
    observer_arm: str | None = None,
    park_other_arm: bool = False,
    bottom_below_jaw_m: float = 0.088,
    min_reserve_steps: int = 40,
) -> dict:
    """P0 + P3/P4 single-call macro for insert_tubes: budget guard -> concurrent park/approach -> pick_and_stand_upright -> PBVS + compliant insert."""
    cur = state()
    if cur["remaining_steps"] < int(min_reserve_steps) + 40:
        res = summary(cur, label=f"tube_macro_{arm}_low_budget", save_verify=False)
        res.update({"ok": False, "failed_phase": "budget_guard", "reason": "reserve_for_home"})
        return res

    gx, gy = float(tube["grasp_xy"][0]), float(tube["grasp_xy"][1])
    gz = float(tube.get("jaw_z", TABLE_Z + 0.015))
    top_dir = tube["top_dir_xy"]
    hx, hy = float(hole_xyz[0]), float(hole_xyz[1])

    # P0 True 14-DoF Concurrency: if switching arms (`park_other_arm=True`), fold the other arm home
    # AT THE EXACT SAME TIME `arm` moves in fast_joint to hover above the next tube (0 extra steps!)
    other = "right" if arm == "left" else "left"
    if park_other_arm and float(cur["robot"][f"{other}_ee_joint_state"][0]) >= 0.8 and not _at_home(cur["robot"], other):
        yaw_pick = grasp_yaw_for_top_dir(top_dir)
        hover_tgt = {"jaw": [gx, gy, min(0.91, gz + 0.07)], "quat": down_quat(yaw_pick), "opening": 1.0}
        if arm == "left":
            bimanual_move_to(left_target=hover_tgt, right_target="home", left_mode="fast_joint", right_mode="fast_joint")
        else:
            bimanual_move_to(left_target="home", right_target=hover_tgt, left_mode="fast_joint", right_mode="fast_joint")

    pick = pick_and_stand_upright(
        arm, gx, gy, gz, top_dir, target_xy=(hx, hy), min_grip=0.04,
    )
    if not pick.get("ok") or not pick.get("grasped_hint"):
        pick["macro_stage"] = "pick_and_stand_upright"
        return pick

    ins = insert_vertical(
        arm,
        hx,
        hy,
        entry_z=float(rack_top_z) + float(bottom_below_jaw_m) + 0.010,
        seat_z=float(rack_top_z) + 0.032,
        auto_radial_side=True,
        use_pbvs=True,
        observer_arm=observer_arm,
        target_rack_z=float(rack_top_z),
        bottom_below_jaw_m=float(bottom_below_jaw_m),
        compliant_search=True,
    )
    ins["macro_stage"] = "insert"
    return ins
