"""Core ARX X5 motion primitives, unified SceneModel obstacle queries, and optics/kinematics helpers.

All motion executes deterministically through the host CPU MotionExecutor gateway (/command.sock).
Obstacle collision checks read the single authoritative SceneModel from perception_gateway (no local
.obstacles.json split-brain). High-level carries and releases batch into continuous trajectories.
"""

from __future__ import annotations

from contextlib import closing, contextmanager
from contextvars import ContextVar
from functools import wraps
import json
import math
import sqlite3
from pathlib import Path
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

try:
    from robot_rpc import RobotClient
except ImportError:
    RobotClient = None

RUN_DIR = Path(__file__).resolve().parent
_ENV_FILE = RUN_DIR / ".robot_env.json"
_ENV = json.loads(_ENV_FILE.read_text()) if _ENV_FILE.is_file() else {"robotctl": "/opt/robot/robotctl", "socket": "/command.sock"}
CTL = _ENV["robotctl"]
SOCK = _ENV["socket"]

_CLIENT = RobotClient(SOCK) if RobotClient is not None else None
_GUARDS: ContextVar[dict] = ContextVar("motion_guards", default={})

_INITIAL = json.loads((RUN_DIR / "initial-state.json").read_text())
K = np.asarray(_INITIAL["camera"]["intrinsic_matrix"], dtype=float)
T = np.asarray(_INITIAL["camera"]["extrinsic_matrix"], dtype=float)
TABLE_Z = float(_INITIAL["camera"].get("table_surface_z", 0.765))
HOME_ROBOT = _INITIAL["initial_robot"]
JAW_OFFSET_M = 0.1501
KIN = _ARX5Kinematics(HOME_ROBOT, table_z=TABLE_Z) if _ARX5Kinematics is not None else None

_LAST_STATE: dict | None = None
# In-memory fallback obstacle store used ONLY when perception_gateway is disabled (e.g. unit tests).
_LOCAL_OBSTACLES: dict[str, dict] = {}
_SCENE_CACHE: tuple[int, list[dict]] | None = None
_SCENE_FILE_STAMP = None

MOTION_MODES = ("fast_joint", "carry_smooth", "precision_cart")


def _attempt_deadline(attempt_id: str, proposed: int | None) -> int:
    """Pin the first absolute deadline in this episode, including across Python calls."""
    if not isinstance(attempt_id, str) or not attempt_id.strip():
        raise ValueError("attempt_id must be a nonempty string")
    with closing(sqlite3.connect(RUN_DIR / ".candidate_attempts.sqlite")) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS tube_deadlines (attempt_id TEXT PRIMARY KEY, deadline INTEGER NOT NULL)")
        if proposed is not None:
            db.execute("INSERT INTO tube_deadlines VALUES (?, ?) ON CONFLICT(attempt_id) DO NOTHING",
                       (attempt_id, int(proposed)))
        row = db.execute("SELECT deadline FROM tube_deadlines WHERE attempt_id=?", (attempt_id,)).fetchone()
    if row is None:
        raise ValueError("Pass deadline_step when starting a named tube attempt")
    return row[0] if proposed is None else min(row[0], int(proposed))


@contextmanager
def motion_guards(*, attempt_id: str | None = None, **guards):
    """Set phase-specific guards for helper calls made inside this block."""
    parent = _GUARDS.get()
    if "deadline_step" in parent:
        guards["deadline_step"] = min(parent["deadline_step"], guards.get("deadline_step", parent["deadline_step"]))
    if "min_reserve_steps" in parent:
        guards["min_reserve_steps"] = max(parent["min_reserve_steps"], guards.get("min_reserve_steps", 0))
    if attempt_id is not None:
        guards["deadline_step"] = _attempt_deadline(attempt_id, guards.get("deadline_step"))
    token = _GUARDS.set({**parent, **guards})
    try:
        yield
    finally:
        _GUARDS.reset(token)


def _operation_budget(func):
    """Give previews and all nested actions the same absolute upper bound."""
    @wraps(func)
    def guarded(*args, **kw):
        deadline = kw.get("deadline_step")
        cap = kw.get("max_tube_steps")
        if cap is not None:
            relative_end = state()["step"] + int(cap)
            deadline = relative_end if deadline is None else min(int(deadline), relative_end)
        limits = {"deadline_step": int(deadline)} if deadline is not None else {}
        with motion_guards(attempt_id=kw.get("attempt_id"),
                           min_reserve_steps=int(kw.get("min_reserve_steps", 40)), **limits):
            return func(*args, **{**kw, "deadline_step": _GUARDS.get().get("deadline_step")})
    return guarded


# ---------------------------------------------------------------------------
# Unified SceneModel obstacle interface (zero .obstacles.json split-brain)
# ---------------------------------------------------------------------------

def _perception_ready() -> bool:
    return _pt is not None and _pt.available()


def _invalidate_scene_cache() -> None:
    global _SCENE_CACHE
    _SCENE_CACHE = None


def active_obstacles(*, refresh: bool = False) -> list[dict]:
    """Return authoritative SceneModel obstacle primitives (box / rod / capsule)."""
    global _SCENE_CACHE, _SCENE_FILE_STAMP
    if _perception_ready():
        # A second workspace process can change fixtures at the same control step.
        latest = Path("/frames/latest.json")
        try:
            stamp = latest.stat().st_mtime_ns
            if stamp != _SCENE_FILE_STAMP:
                if _SCENE_CACHE is not None:
                    version = json.loads(latest.read_bytes()).get("scene_version")
                    refresh |= version is not None and version != _SCENE_CACHE[0]
                _SCENE_FILE_STAMP = stamp
        except FileNotFoundError:
            pass
        if refresh or _SCENE_CACHE is None:
            snap = _pt.scene()
            _SCENE_CACHE = (int(snap.get("scene_version", 0)), list(snap.get("obstacles", [])))
        return list(_SCENE_CACHE[1])
    return list(_LOCAL_OBSTACLES.values())


def _obs_xy_rect(obs: dict, pad: float = 0.0) -> tuple[float, float, float, float, float]:
    """Return (x_min, y_min, x_max, y_max, top_z) envelope for any SceneModel primitive."""
    if obs.get("kind") in ("rod", "capsule") or ("p0" in obs and "p1" in obs):
        p0, p1, r = obs["p0"], obs["p1"], float(obs["radius_m"]) + pad
        return (
            min(p0[0], p1[0]) - r, min(p0[1], p1[1]) - r,
            max(p0[0], p1[0]) + r, max(p0[1], p1[1]) + r,
            max(p0[2], p1[2]) + r,
        )
    if "center_xyz" in obs and "size_xyz" in obs:
        cx, cy, cz = obs["center_xyz"]
        sx, sy, sz = obs["size_xyz"]
        ang = math.radians(float(obs.get("yaw_deg", 0.0)))
        ca, sa = abs(math.cos(ang)), abs(math.sin(ang))
        hx = 0.5 * (sx * ca + sy * sa) + pad
        hy = 0.5 * (sx * sa + sy * ca) + pad
        return cx - hx, cy - hy, cx + hx, cy + hy, cz + 0.5 * sz
    return (
        float(obs["x_min"]) - pad, float(obs["y_min"]) - pad,
        float(obs["x_max"]) + pad, float(obs["y_max"]) + pad,
        float(obs["top_z"]),
    )


def clear_obstacles() -> None:
    """Clear manually registered obstacles from the authoritative SceneModel."""
    if _perception_ready():
        scene = _pt.scene()
        ids = list(scene.get("manual_ids", []))
        if ids:
            _pt.remove_manual(ids)
    _LOCAL_OBSTACLES.clear()
    _invalidate_scene_cache()


def add_obstacle(
    name: str,
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    top_z: float,
    *,
    margin: float = 0.012,
    sync_scene: bool = True,
) -> dict:
    """Register a compact 3D box obstacle in the authoritative SceneModel (gateway already checks arm radii)."""
    pad = min(max(float(margin), 0.0), 0.025)
    lo = [float(min(x_min, x_max)) - pad, float(min(y_min, y_max)) - pad, TABLE_Z]
    hi = [float(max(x_min, x_max)) + pad, float(max(y_min, y_max)) + pad, max(TABLE_Z + 0.005, float(top_z))]
    center = [(a + b) * 0.5 for a, b in zip(lo, hi)]
    size = [max(0.005, b - a) for a, b in zip(lo, hi)]
    prim = {"id": str(name), "kind": "box", "center_xyz": center, "size_xyz": size, "yaw_deg": 0.0}
    if sync_scene and _perception_ready():
        _pt.upsert_box(str(name), center, size)
        _invalidate_scene_cache()
    else:
        _LOCAL_OBSTACLES[str(name)] = prim
    return {
        **prim,
        "name": str(name),
        "x_min": lo[0], "y_min": lo[1], "x_max": hi[0], "y_max": hi[1], "top_z": hi[2],
    }


def register_obstacle_from_detection(
    det: dict,
    *,
    name: str = "box",
    margin: float = 0.015,
    extra_z: float = 0.025,
) -> dict:
    """Register a SceneModel keep-out box directly from a non-privileged segment() detection."""
    cx, cy = float(det["center_xyz"][0]), float(det["center_xyz"][1])
    sx, sy = det.get("size_xy_m", [0.16, 0.24])
    ang = math.radians(float(det.get("long_axis_yaw_deg", 0.0)))
    ca, sa = abs(math.cos(ang)), abs(math.sin(ang))
    hx = 0.5 * (float(sy) * ca + float(sx) * sa)
    hy = 0.5 * (float(sy) * sa + float(sx) * ca)
    top_z = float(det.get("top_xyz", [cx, cy, TABLE_Z + 0.12])[2]) + float(extra_z)
    return add_obstacle(name, cx - hx, cy - hy, cx + hx, cy + hy, top_z, margin=margin)


def _seg_hits_rect(ax: float, ay: float, bx: float, by: float, rect: tuple[float, float, float, float]) -> bool:
    x0, y0, x1, y1 = rect
    dx, dy = bx - ax, by - ay
    u1, u2 = 0.0, 1.0
    for pi, qi in ((-dx, ax - x0), (dx, x1 - ax), (-dy, ay - y0), (dy, y1 - ay)):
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


def _point_in_obs(x: float, y: float, obs: dict, pad: float = 0.03) -> bool:
    x0, y0, x1, y1, _ = _obs_xy_rect(obs, pad=pad)
    return x0 <= x <= x1 and y0 <= y <= y1


def _detour_waypoints(sx: float, sy: float, ex: float, ey: float, transit_z: float) -> list[tuple[float, float]]:
    obs_list = active_obstacles()
    if not obs_list:
        return []
    blocking = []
    for o in obs_list:
        x0, y0, x1, y1, tz = _obs_xy_rect(o, pad=0.045)
        if tz > transit_z - 0.015 and _seg_hits_rect(sx, sy, ex, ey, (x0, y0, x1, y1)):
            if not (x0 <= sx <= x1 and y0 <= sy <= y1) and not (x0 <= ex <= x1 and y0 <= ey <= y1):
                blocking.append((x0, y0, x1, y1))
    if not blocking:
        return []
    x0, y0, x1, y1 = blocking[0]
    pad = 0.02
    candidates = [
        [(sx, y0 - pad), (ex, y0 - pad)],
        [(x0 - pad, sy), (x0 - pad, ey)],
        [(x1 + pad, sy), (x1 + pad, ey)],
        [(sx, y1 + pad), (ex, y1 + pad)],
    ]
    best_path, best_cost = None, float("inf")
    for idx, path in enumerate(candidates):
        pts = [(sx, sy), *path, (ex, ey)]
        if any(_seg_hits_rect(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], (x0, y0, x1, y1)) for i in range(len(pts) - 1)):
            continue
        if any(abs(px) > 0.55 or py < -0.36 or py > 0.28 for px, py in path):
            continue
        length = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))
        cost = length + (0.25 if idx == 3 else 0.0)
        if cost < best_cost:
            best_cost, best_path = cost, path
    return best_path or []


# ---------------------------------------------------------------------------
# Held-object collision envelopes (attached in jaw/flange local frame)
# ---------------------------------------------------------------------------

_HELD_ENVELOPES: dict[str, list[dict]] = {"left": [], "right": []}


def held_envelopes() -> dict[str, list[dict]]:
    """Return active per-arm held-object local capsules (copy)."""
    state()
    return {arm: [dict(c) for c in caps] for arm, caps in _HELD_ENVELOPES.items() if caps}


def _set_attachment(arm, caps):
    cur = state()
    raw = _CLIENT.call("set_attachment", observation_id=cur["step"], attachment_version=cur["attachment_version"],
                       arm=arm, capsules=caps)
    _remember(raw)


def detach_held_object(arm: str | None = None) -> dict[str, list[dict]]:
    """Clear a registered envelope after observed release or loss."""
    active = held_envelopes()
    if arm is not None and arm not in ("left", "right"):
        raise ValueError(f"Unknown arm: {arm!r}")
    for side in active if arm is None else [arm]:
        if side in active:
            _set_attachment(side, [])
    return held_envelopes()


def attach_held_object(
    arm: str,
    *,
    kind: str | None = None,
    capsules: Sequence[dict] | None = None,
    length_m: float = 0.11,
    bottom_below_jaw_m: float = 0.062,
    radius_m: float = 0.014,
    mug_radius_m: float = 0.042,
    height_m: float = 0.095,
    grasp_depth_m: float = 0.018,
    world_dir_to_center_xy: Sequence[float] | None = None,
    size_xyz: Sequence[float] | None = None,
    name: str | None = None,
) -> dict:
    """Register jaw-frame held-object collision capsules for 0-step gateway/IK sweep prechecks.

    Supports explicit `capsules=[{"name", "p0_local", "p1_local", "radius_m"}, ...]` or presets:
      - `kind="tube"`: capsule along link6 Z (bottom at `-bottom_below_jaw_m`, top at `length_m - bottom_below_jaw_m`).
      - `kind="mug"`: cylinder capsule along current grasp vertical offset toward mug center.
      - `kind="box"`: vertical equivalent capsule from `size_xyz` centered below/around jaw.
    """
    if arm not in ("left", "right"):
        raise ValueError(f"Unknown arm: {arm!r}")
    out: list[dict] = []
    if capsules is not None:
        for idx, c in enumerate(capsules):
            out.append({
                "name": str(c.get("name") or f"obj{idx}"),
                "p0_local": [round(float(v), 4) for v in c["p0_local"]],
                "p1_local": [round(float(v), 4) for v in c["p1_local"]],
                "radius_m": round(float(c["radius_m"]), 4),
            })
    elif kind == "tube":
        b = max(0.015, float(bottom_below_jaw_m))
        top_ext = max(0.015, float(length_m) - b)
        out.append({
            "name": name or "tube",
            "p0_local": [0.0, 0.0, round(-b, 4)],
            "p1_local": [0.0, 0.0, round(top_ext, 4)],
            "radius_m": round(max(0.008, float(radius_m)), 4),
        })
    elif kind == "mug":
        r = max(0.025, float(mug_radius_m))
        h = max(0.06, float(height_m))
        gd = max(0.005, min(h - 0.01, float(grasp_depth_m)))
        # Convert world-frame center offset & vertical axis into current jaw/flange local frame
        cur = state()
        q_cur = _quat_norm(cur["robot"][f"{arm}_ee_pose"][3:])
        q_inv = [q_cur[0], -q_cur[1], -q_cur[2], -q_cur[3]]
        if world_dir_to_center_xy is not None:
            dx, dy = float(world_dir_to_center_xy[0]), float(world_dir_to_center_xy[1])
            dn = math.hypot(dx, dy)
            c_world = np.array([r * dx / dn, r * dy / dn, 0.0], dtype=float) if dn > 1e-4 else np.zeros(3)
        else:
            c_world = np.zeros(3)
        p0_w = c_world + np.array([0.0, 0.0, -(h - gd)], dtype=float)
        p1_w = c_world + np.array([0.0, 0.0, gd], dtype=float)
        p0_loc = rotate_vec(q_inv, p0_w.tolist())
        p1_loc = rotate_vec(q_inv, p1_w.tolist())
        out.append({
            "name": name or "mug_body",
            "p0_local": [round(float(v), 4) for v in p0_loc],
            "p1_local": [round(float(v), 4) for v in p1_loc],
            "radius_m": round(r, 4),
        })
    elif kind == "box" and size_xyz is not None:
        sx, sy, sz = [max(0.01, float(v)) for v in size_xyz[:3]]
        rad = min(0.18, 0.5 * max(sx, sy))
        half_z = max(0.01, 0.5 * sz)
        cur = state()
        q_cur = _quat_norm(cur["robot"][f"{arm}_ee_pose"][3:])
        q_inv = [q_cur[0], -q_cur[1], -q_cur[2], -q_cur[3]]
        p0_loc = rotate_vec(q_inv, [0.0, 0.0, -half_z])
        p1_loc = rotate_vec(q_inv, [0.0, 0.0, half_z])
        out.append({
            "name": name or "object",
            "p0_local": [round(float(v), 4) for v in p0_loc],
            "p1_local": [round(float(v), 4) for v in p1_loc],
            "radius_m": round(rad, 4),
        })
    else:
        raise ValueError("Specify either `capsules=[...]` or `kind` in ('tube', 'mug', 'box')")
    if len(out) > 8:
        raise ValueError(f"attach_held_object supports at most 8 capsules per arm, got {len(out)} (merge sub-parts into <=8 capsules)")
    _set_attachment(arm, out)
    return {"ok": True, "arm": arm, "capsules": [dict(c) for c in out]}


def _effective_guards(guards: dict | None) -> dict:
    merged = {**_GUARDS.get(), **(guards or {})}
    parent = _GUARDS.get()
    if "deadline_step" in parent:
        merged["deadline_step"] = min(merged["deadline_step"], parent["deadline_step"])
    if "min_reserve_steps" in parent:
        merged["min_reserve_steps"] = max(merged["min_reserve_steps"], parent["min_reserve_steps"])
    merged.pop("ignore_held", None)  # The gateway owns physical attachments.
    return merged


# ---------------------------------------------------------------------------
# Kinematics & unified collision queries (0 sim steps)
# ---------------------------------------------------------------------------

def fk_links(arm: str, q: Sequence[float] | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Offline URDF forward kinematics returning world [(p_i, R_i)] for base_link and link1..link6."""
    if KIN is None:
        raise RuntimeError("arx5_kinematics module is not available")
    if q is None:
        q = state()["robot"][f"{arm}_arm_joint_state"]
    return KIN.fk_links(arm, q)


def arm_capsules(arm: str, q: Sequence[float] | None = None, *, include_held: bool = True) -> list[tuple[str, np.ndarray, np.ndarray, float]]:
    """Return world-frame whole-arm capsules (including shoulder, wrist camera, and attached held object)."""
    if KIN is None:
        raise RuntimeError("arx5_kinematics module is not available")
    if q is None:
        q = state()["robot"][f"{arm}_arm_joint_state"]
    return KIN.arm_capsules(arm, q, include_shoulder=True, held_capsules=state()["held_capsules"].get(arm) if include_held else None)


def check_arm_collision(
    arm: str,
    q: Sequence[float] | None = None,
    *,
    obstacles: Sequence[dict] | None = None,
    ignore_obstacles: Sequence[str] = (),
    ignore_links: Sequence[str] = (),
    contact_obstacles: Sequence[str] = (),
    include_held: bool = True,
    check_other_arm: bool = True,
    handover: bool = False,
) -> dict:
    """Whole-arm (+ held-object envelope) capsule collision check against SceneModel, tabletop, and other arm."""
    if KIN is None:
        return {"colliding": False, "min_clearance_m": 9.99, "worst_link": "", "worst_obstacle": "", "per_link": {}}
    cur = state()
    if q is None:
        q = cur["robot"][f"{arm}_arm_joint_state"]
    obs = active_obstacles() if obstacles is None else list(obstacles)
    other = "right" if arm == "left" else "left"
    other_q = cur["robot"][f"{other}_arm_joint_state"] if check_other_arm else None
    return KIN.check_arm_collision(
        arm, q, obs,
        ignore_obstacles=ignore_obstacles,
        ignore_links=ignore_links,
        contact_obstacles=contact_obstacles,
        held_capsules=_HELD_ENVELOPES.get(arm) if include_held else None,
        other_held_capsules=_HELD_ENVELOPES.get(other) if include_held else None,
        include_shoulder=True,
        other_arm_q=other_q,
        handover=handover,
    )


def check_pose_collision(
    arm: str,
    jaw_xyz: Sequence[float],
    quat_wxyz: Sequence[float],
    *,
    q_init: Sequence[float] | None = None,
    obstacles: Sequence[dict] | None = None,
    ignore_obstacles: Sequence[str] = (),
    ignore_links: Sequence[str] = ("gripper",),
    contact_obstacles: Sequence[str] = (),
    include_held: bool = True,
    check_other_arm: bool = True,
    handover: bool = False,
) -> dict:
    """Solve offline IK for a target jaw pose and run unified whole-arm + held-object + SceneModel + dual-arm collision check."""
    if KIN is None:
        return {"ik_ok": True, "colliding": False, "min_clearance_m": 9.99, "ok": True}
    cur = state()
    if q_init is None:
        q_init = cur["robot"][f"{arm}_arm_joint_state"]
    ik = KIN.solve_ik_jaw(arm, jaw_xyz, quat_wxyz, q_init=q_init, multi_start=True)
    if not ik["ok"]:
        return {"ik_ok": False, "colliding": True, "ok": False, "reason": "ik_unreachable", **ik}
    col = check_arm_collision(
        arm, ik["q"],
        obstacles=obstacles,
        ignore_obstacles=ignore_obstacles,
        ignore_links=ignore_links,
        contact_obstacles=contact_obstacles,
        include_held=include_held,
        check_other_arm=check_other_arm,
        handover=handover,
    )
    safe = bool(not col["colliding"])
    return {"ik_ok": True, "safe": safe, **ik, **col, "ok": safe}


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
    """Offline grasp-family batch IK optimizer (0 sim steps): evaluates 0..32 deg forward tilt + yaw + 180-deg flip."""
    if KIN is None:
        return {"ok": True, "arm": arm, "quat": down_quat(base_yaw_deg), "yaw_deg": float(base_yaw_deg), "tilt_deg": 0.0, "colliding": False}
    cur = state()
    q_cur = cur["robot"][f"{arm}_arm_joint_state"]
    obs = active_obstacles() if obstacles is None else list(obstacles)
    return KIN.solve_best_grasp_ik(
        arm, target_jaw_xyz,
        symmetry=symmetry,
        base_yaw_deg=base_yaw_deg,
        tilt_range_deg=tilt_range_deg,
        yaw_samples=yaw_samples,
        q_current=q_cur,
        obstacles=obs,
        ignore_obstacles=ignore_obstacles,
        allow_180_flip=allow_180_flip,
    )


# ---------------------------------------------------------------------------
# Gateway RPC client & state cache
# ---------------------------------------------------------------------------

def _sanitize(raw: dict) -> dict:
    """Return public proprioception, camera calibration, step budget, and frame paths."""
    return {
        "task": raw["task"],
        "attachment_version": raw.get("attachment_version", 0),
        "held_capsules": raw.get("held_capsules", {}),
        "scene_version": raw.get("scene_version", 0),
        "step": raw["step"],
        "observation_id": raw.get("observation_id", raw["step"]),
        "max_actions": raw.get("max_actions", raw.get("step_lim")),
        "home_reserve_steps": raw.get("home_reserve_steps"),
        "grip_commands": raw.get("grip_commands", {}),
        "gripper_readings": raw.get("gripper_readings", {}),
        "remaining_steps": max(0, raw["max_actions"] - raw["step"]),
        "episode_end": bool(raw.get("episode_end", False)),
        "frame": raw["frame"],
        "wrist_frames": raw.get("wrist_frames", {}),
        "camera": raw.get("camera", _INITIAL.get("camera", {})),
        "robot": raw["robot"],
    }


def _remember(observation: dict) -> dict:
    global _LAST_STATE
    _LAST_STATE = _sanitize(observation)
    _HELD_ENVELOPES.clear()
    _HELD_ENVELOPES.update(_LAST_STATE["held_capsules"])
    if _SCENE_CACHE is not None and _SCENE_CACHE[0] != _LAST_STATE["scene_version"]:
        _invalidate_scene_cache()
    return _LAST_STATE


def observe() -> dict:
    """Read current robot state and latest camera frame names without advancing the simulator."""
    if _CLIENT is None:
        raise RuntimeError("RobotClient is unavailable")
    return _remember(_CLIENT.observe())


def cached_observation(observation_id: int | None = None) -> dict:
    """Load the three cached camera paths and their calibration from /frames without an RPC."""
    folder = Path("/frames")
    filename = "latest.json" if observation_id is None else f"snapshot_{int(observation_id):05d}.json"
    return _sanitize(json.loads((folder / filename).read_text()))


def action_status(action_id: int) -> dict:
    if _CLIENT is None:
        raise RuntimeError("RobotClient is unavailable")
    return _CLIENT.action_status(action_id)


def preview(plan: list[dict], *, guards: dict | None = None) -> dict:
    """Check the plan against the current observation without advancing the simulator (0 steps).

    Returns `preview_step_cost=0` (actual steps consumed by preview) alongside the gateway's
    `est_step_cost` (execution estimate), `est_return_steps`, `spare_steps`, and `stopped`.
    """
    if _CLIENT is None:
        raise RuntimeError("Preview requires the episode motion gateway")
    observe()
    res = _CLIENT.preview(plan, guards=_effective_guards(guards))
    if isinstance(res, dict):
        res.setdefault("preview_step_cost", 0)
        if "est_step_cost" not in res and "step_cost" in res:
            res["est_step_cost"] = res["step_cost"]
    return res


def run(
    steps: list[dict],
    *,
    guards: dict | None = None,
    show: str | list[str] = "",
    show_on_stop: str | list[str] = "top active_wrist",
    plan_digest: str | None = None,
    observation_id: int | None = None,
    stop_after: int | None = None,
) -> dict:
    """Run a guarded motion batch through the CPU gateway and refresh local state."""
    if _CLIENT is None:
        raise RuntimeError("Batched motion requires the episode motion gateway")
    controls = {} if stop_after is None else {"stop_after": stop_after}
    result = _CLIENT.run(
        steps,
        guards=_effective_guards(guards),
        show=show,
        show_on_stop=show_on_stop,
        plan_digest=plan_digest,
        observation_id=observation_id,
        **controls,
    )
    _remember(result["observation"])
    return result


def execute_trajectory(spec: dict, **kwargs) -> dict:
    """Execute one dense, time-parameterized trajectory with the same guards as run()."""
    return run([{**spec, "kind": "trajectory"}], **kwargs)


def state() -> dict:
    """Return the cached latest sanitized state (calling observe() on first access)."""
    return _LAST_STATE if _LAST_STATE is not None else observe()


def step_action(action: dict) -> dict:
    """Send one raw single-tick RoboDojo action dict through the gateway."""
    cur = state()
    if cur["episode_end"] or cur["remaining_steps"] <= 0:
        raise MotionStopped("act", cur)
    if _CLIENT is None:
        raise RuntimeError("step_action requires the episode motion gateway")
    return _remember(_CLIENT.act(action, guards=_GUARDS.get()))


def _stop_reason(result: dict) -> str:
    return (result.get("stopped") or {}).get("reason", "")


def _gateway_move(
    arm: str,
    pose: Sequence[float],
    opening: float,
    *,
    pos_tol: float,
    ori_tol: float,
    ticks: int,
    settle: int,
    guards: dict | None = None,
    space: str = "cartesian",
    reference: str = "flange",
) -> tuple[dict, dict]:
    step = {
        "kind": "move_ee",
        "space": space,
        "reference": reference,
        arm: {"pose": [float(v) for v in pose], "opening": float(opening)},
        "ticks": max(1, int(ticks)),
        "settle_ticks": max(0, int(settle)),
    }
    settings = {
        "pos_tol_mm": float(pos_tol) * 1000.0,
        "rot_tol_deg": math.degrees(2.0 * math.acos(min(1.0, max(-1.0, float(ori_tol))))),
        **(guards or {}),
    }
    result = run([step], guards=settings)
    return result, state()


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
    """Horizontal side-approach quaternion (link6 +X points along +Y at approach_yaw_deg=0)."""
    q = _axis_angle_quat((0.0, 0.0, 1.0), 90.0 + approach_yaw_deg)
    if roll_deg:
        q = quat_mul(q, _axis_angle_quat((1.0, 0.0, 0.0), roll_deg))
    return _quat_norm(q)


def radial_approach_yaw(arm: str, target_xy: Sequence[float]) -> float:
    """Shoulder-radial approach_yaw_deg for side_quat so link6 +X points from shoulder to target_xy."""
    sx = float(HOME_ROBOT[f"{arm}_ee_pose"][0])
    sy = float(HOME_ROBOT[f"{arm}_ee_pose"][1]) - 0.10
    vx, vy = float(target_xy[0]) - sx, float(target_xy[1]) - sy
    if math.hypot(vx, vy) < 1e-4:
        return 0.0
    return round(max(-75.0, min(75.0, math.degrees(math.atan2(-vx, vy)))), 1)


def grasp_yaw_for_top_dir(top_dir_xy: Sequence[float]) -> float:
    """Downward grasp yaw_deg aligning link6 +Z with desired object top direction (dx, dy)."""
    dx, dy = float(top_dir_xy[0]), float(top_dir_xy[1])
    if math.hypot(dx, dy) < 1e-6:
        return 0.0
    return round(math.degrees(math.atan2(-dx, dy)), 1)


def slerp_quat(q0: Sequence[float], q1: Sequence[float], t: float) -> list[float]:
    a, b = _quat_norm(q0), _quat_norm(q1)
    dot = sum(x * y for x, y in zip(a, b))
    if dot < 0.0:
        b, dot = [-y for y in b], -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        return _quat_norm([x + t * (y - x) for x, y in zip(a, b)])
    theta = math.acos(dot)
    sin_t = math.sin(theta)
    w0, w1 = math.sin((1.0 - t) * theta) / sin_t, math.sin(t * theta) / sin_t
    return _quat_norm([w0 * x + w1 * y for x, y in zip(a, b)])


def quat_angle_deg(q0: Sequence[float], q1: Sequence[float]) -> float:
    a, b = _quat_norm(q0), _quat_norm(q1)
    return math.degrees(2.0 * math.acos(min(1.0, abs(sum(x * y for x, y in zip(a, b))))))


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


def _cam_ray(u: float, v: float, cam: str = "head", st: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    info = camera_info(cam, st)
    Kc = np.asarray(info["intrinsic_matrix"], dtype=float)
    Tc = np.asarray(info["extrinsic_matrix"], dtype=float)
    fx, fy, cx, cy = Kc[0, 0], Kc[1, 1], Kc[0, 2], Kc[1, 2]
    ray = np.array([(float(u) - cx) / fx, (cy - float(v)) / fy, -1.0], dtype=float)
    return Tc[:3, 3], Tc[:3, :3] @ ray


def project_cam(u: float, v: float, plane_z: float = TABLE_Z, cam: str = "head", st: dict | None = None) -> list[float]:
    """Intersect calibrated pixel (u, v) ray from head or wrist camera with horizontal plane z=plane_z."""
    o, d = _cam_ray(u, v, cam=cam, st=st)
    if abs(d[2]) < 1e-8:
        raise ValueError("Ray is parallel to target plane")
    dist = (plane_z - o[2]) / d[2]
    if dist <= 0:
        raise ValueError("Plane intersection is behind camera")
    pt = o + dist * d
    return [float(pt[0]), float(pt[1]), float(pt[2])]


def pixel_of_cam(xyz: Iterable[float], cam: str = "head", st: dict | None = None) -> tuple[float, float]:
    """Project a 3D world point into pixel coordinates (u, v) of head or wrist camera."""
    info = camera_info(cam, st)
    Kc = np.asarray(info["intrinsic_matrix"], dtype=float)
    Tc = np.asarray(info["extrinsic_matrix"], dtype=float)
    p = np.asarray(list(xyz), dtype=float)
    pc = Tc[:3, :3].T @ (p - Tc[:3, 3])
    fx, fy, cx, cy = Kc[0, 0], Kc[1, 1], Kc[0, 2], Kc[1, 2]
    return (float(fx * pc[0] / (-pc[2]) + cx), float(cy - fy * pc[1] / (-pc[2])))


def project(u: float, v: float, plane_z: float = TABLE_Z) -> list[float]:
    return project_cam(u, v, plane_z=plane_z, cam="head")


def pixel_of(xyz: Iterable[float]) -> tuple[float, float]:
    return pixel_of_cam(xyz, cam="head")


def vertical_line_z(u: float, v: float, x_world: float, y_world: float, *, cam: str = "head", st: dict | None = None) -> float:
    """Estimate exact world Z of pixel (u, v) known to lie on vertical line (x_world, y_world)."""
    o, d = _cam_ray(u, v, cam=cam, st=st)
    horiz_sq = float(d[0] * d[0] + d[1] * d[1])
    if horiz_sq < 1e-8:
        raise ValueError("Camera ray is nearly vertical; cannot intersect vertical line reliably")
    t = ((float(x_world) - float(o[0])) * float(d[0]) + (float(y_world) - float(o[1])) * float(d[1])) / horiz_sq
    if t <= 0.0:
        raise ValueError("Vertical line intersection is behind camera")
    return float(o[2] + t * d[2])


# ---------------------------------------------------------------------------
# Compact JPEG verification & visual helpers (OpenCV-backed)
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
    """Build and print a concise non-privileged status summary."""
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
    u: float, v: float, radius: int = 60, *,
    frame: str | None = None, cam: str = "head", out: str = "crop.jpg", scale: int = 2, grid_step: int = 10,
) -> str:
    frame_name = frame or _frame_for_cam(cam)
    dst = RUN_DIR / out
    img = _read_bgr(frame_name)
    h, w = img.shape[:2]
    x0, y0 = max(0, int(round(u)) - radius), max(0, int(round(v)) - radius)
    x1, y1 = min(w, int(round(u)) + radius), min(h, int(round(v)) + radius)
    zoom = cv2.resize(img[y0:y1, x0:x1], ((x1 - x0) * scale, (y1 - y0) * scale), interpolation=cv2.INTER_NEAREST)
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
    points: Sequence[tuple[float, float]], *,
    radius: int = 55, frame: str | None = None, cam: str = "head", out: str = "collage.jpg", scale: int = 2, cols: int = 4,
) -> str:
    frame_name = frame or _frame_for_cam(cam)
    tiles = []
    for idx, (u, v) in enumerate(points):
        tmp = f"_tile_{idx}.jpg"
        p = Path(crop(u, v, radius=radius, frame=frame_name, out=tmp, scale=scale))
        tiles.append(_read_bgr(str(p)))
        p.unlink(missing_ok=True)
    if not tiles:
        raise ValueError("Need at least one point for collage")
    th, tw = max(t.shape[0] for t in tiles), max(t.shape[1] for t in tiles)
    rows, c_cols = math.ceil(len(tiles) / cols), min(cols, len(tiles))
    canvas = np.full((th * rows, tw * c_cols, 3), 20, dtype=np.uint8)
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, cols)
        canvas[r * th:r * th + tile.shape[0], c * tw:c * tw + tile.shape[1]] = tile
    dst = RUN_DIR / out
    _write_img(dst, canvas, quality=80)
    print(f"COLLAGE: {dst} ({len(tiles)} crops)", flush=True)
    return str(dst)


# ---------------------------------------------------------------------------
# Guarded motion primitives & grasp-gap watchdogs
# ---------------------------------------------------------------------------

class MotionStopped(RuntimeError):
    def __init__(self, phase: str, snapshot: dict, reason: str | None = None):
        self.phase = phase
        self.snapshot = snapshot
        if reason is None:
            reason = (
                "episode_end" if snapshot["episode_end"] else
                "budget_exhausted" if snapshot["remaining_steps"] == 0 else "motion_failed"
            )
        self.reason = reason
        super().__init__(f"{phase}: {reason}")


class GraspLostException(MotionStopped):
    def __init__(self, phase: str, arm: str, snapshot: dict, measured_grip: float):
        self.arm = arm
        self.measured_grip = float(measured_grip)
        super().__init__(phase, snapshot, reason="grasp_lost")


def _grasp_alarm(snapshot):
    """A gap guard can detect a grasp change but cannot locate the object."""
    return {"grasp_alarm": True, "dropped": None, "physical_state": "unknown",
            "next_allowed": "inspect_current_views", "observation_id": snapshot["step"],
            "frame": snapshot["frame"], "wrist_frames": snapshot["wrist_frames"],
            "gripper_readings": snapshot.get("gripper_readings", {})}


def _composite(func):
    @wraps(func)
    def checked(*args, **kwargs):
        raise_on_drop = bool(kwargs.get("raise_on_drop", False))
        try:
            current = state()
            if current["episode_end"] or current["remaining_steps"] == 0:
                raise MotionStopped("start", current)
            result = func(*args, **kwargs)
            if isinstance(result, dict) and "ok" in result:
                snap = state()
                spare = snap["remaining_steps"] - int(snap.get("home_reserve_steps") or 0)
                if result.get("dropped") or result.get("reason") == "grasp_lost":
                    result.update(_grasp_alarm(snap))
                result.setdefault("motion_ok", result["ok"])
                result.setdefault("physical_state", "home_verified" if result.get("home_verified") else "unknown")
                hint = "inspect_current_views" if result.get("reason") == "need_view" else "replan"
                result.setdefault("next_allowed", "observe_or_plan" if result["ok"] else hint)
                result.setdefault("remaining_after_home", spare)
                result.setdefault("spare_steps", result["remaining_after_home"])
            return result
        except GraspLostException as exc:
            if raise_on_drop:
                raise
            result = summary(exc.snapshot, label=f"{func.__name__}_grasp_lost", verify_arm=exc.arm, save_verify=True)
            spare = exc.snapshot["remaining_steps"] - int(exc.snapshot.get("home_reserve_steps") or 0)
            return {
                **result, "ok": False, "motion_ok": False, "physical_state": "unknown", "next_allowed": "replan",
                "spare_steps": spare, "remaining_after_home": spare, **_grasp_alarm(exc.snapshot), "grasped_hint": None,
                "failed_phase": exc.phase, "reason": "grasp_lost",
            }
        except MotionStopped as exc:
            result = summary(exc.snapshot, label=func.__name__, save_verify=True)
            if exc.snapshot.get("stopped"):
                result["stopped"] = exc.snapshot["stopped"]
            spare = exc.snapshot["remaining_steps"] - int(exc.snapshot.get("home_reserve_steps") or 0)
            return {**result, "ok": False, "motion_ok": False, "physical_state": "unknown",
                    "next_allowed": "stop" if exc.snapshot["episode_end"] else "replan", "spare_steps": spare,
                    "remaining_after_home": spare, "failed_phase": exc.phase, "reason": exc.reason}
    return checked


def _phase(name: str, outcome: tuple[bool, dict], *, released_arm: str | None = None) -> dict:
    ok, snapshot = outcome
    if released_arm and snapshot["robot"][f"{released_arm}_ee_joint_state"][0] < 0.8:
        ok = False
    if not ok or snapshot["episode_end"] or snapshot["remaining_steps"] <= 0:
        raise MotionStopped(name, snapshot, reason=(snapshot.get("stopped") or {}).get("reason"))
    return snapshot


def _opening(snapshot: dict, arm: str) -> float:
    return float(snapshot.get("grip_commands", {}).get(arm, snapshot["robot"][f"{arm}_ee_joint_state"][0]))


def _measured_gap_mm(snapshot: dict, arm: str) -> float:
    """Measured finger aperture in mm (falls back to joint-derived estimate when gripper_readings absent)."""
    reading = snapshot.get("gripper_readings", {}).get(arm, {}).get("gap_mm")
    if reading is not None:
        return float(reading)
    return max(0.0, (float(snapshot["robot"][f"{arm}_ee_joint_state"][0]) * 0.054 - 0.010) * 2000.0)


def _measured_grasp_gap(snapshot: dict, arm: str, *, min_gap_mm: float = 1.0) -> float | None:
    """Measured finger aperture (mm) while closed onto an object, or 0 if empty, or None if unavailable."""
    reading = snapshot.get("gripper_readings", {}).get(arm, {}).get("gap_mm")
    if reading is None:
        return None
    command = _opening(snapshot, arm)
    nominal = max(0.0, (command * 0.054 - 0.010) * 2000.0)
    return float(reading) if command < 0.8 and reading >= float(min_gap_mm) and reading > nominal + 0.5 else 0.0


def _carry_guards(
    snapshot: dict,
    arm: str,
    opening: float,
    *,
    watch: bool = False,
    drop_thresh: float = 0.008,
    min_gap_mm: float = 1.0,
    allow_widen: bool = False,
    max_tcp_step_mm: float = 12.0,
) -> dict:
    """Build carry-phase gap & speed guards. Set allow_widen=True during contact (peg slide / insertion)."""
    if opening >= 0.8:
        return {}
    gap = _measured_grasp_gap(snapshot, arm, min_gap_mm=min_gap_mm)
    if gap is None:
        grip = float(snapshot["robot"][f"{arm}_ee_joint_state"][0])
        return {"keep_opening": {arm: [drop_thresh, 1.0]}} if watch and grip >= max(0.014, drop_thresh + 0.004) else {}
    if not gap:
        return {}
    lo = max(float(min_gap_mm) * 0.8, (0.4 * gap - 0.5) if gap < 8.0 else 0.5 * gap)
    hi = 88.0 if allow_widen else min(88.0, gap + max(7.0, 0.5 * gap))
    return {"keep_gap_mm": {arm: [round(lo, 2), round(hi, 2)]}, "max_tcp_step_mm": float(max_tcp_step_mm)}


def _settled(measured: Sequence[float], target: Sequence[float], pos_tol: float, ori_tol: float) -> bool:
    align = abs(sum(a * b for a, b in zip(measured[3:], target[3:])))
    return math.dist(measured[:3], target[:3]) <= pos_tol and align >= ori_tol


def reach(
    arm: str,
    target_pose: Sequence[float],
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
    allow_widen: bool = False,
) -> tuple[bool, dict]:
    """Drive one arm to an absolute link6 pose through the CPU gateway while holding the other arm fixed."""
    cur = state()
    if cur["episode_end"] or cur["remaining_steps"] <= 0:
        return False, cur
    robot = cur["robot"]
    grip_val = _opening(cur, arm) if opening is None else float(opening)
    guards = _carry_guards(cur, arm, grip_val, watch=watch_drop, drop_thresh=drop_thresh, allow_widen=allow_widen)
    if abort_on_stall:
        guards.update(max_track_err_mm=35, tracking_ticks=2, abort_on_stall=True)
    close_enough = _settled(robot[f"{arm}_ee_pose"], target_pose, 0.003, 0.9999)
    if close_enough and (wait_gripper or abs(grip_val - _opening(cur, arm)) > 0.005):
        result = run([{"kind": "gripper", arm: {"opening": grip_val}, "ticks": max(1, max_steps)}], guards=guards)
    elif close_enough:
        result = run([{"kind": "hold", "ticks": max(1, min(min_steps, max_steps))}], guards=guards)
    else:
        settle = min(4, max(0, max_steps - 2))
        space = (
            "joint"
            if abs(robot[f"{arm}_ee_pose"][2] - target_pose[2]) < 0.06
            and math.dist(robot[f"{arm}_ee_pose"][:3], target_pose[:3]) > 0.11
            else "cartesian"
        )
        result, _ = _gateway_move(
            arm, target_pose, grip_val,
            pos_tol=pos_tol, ori_tol=ori_tol, ticks=max(1, min_steps - settle), settle=settle,
            guards=guards, space=space,
        )
        if result["ok"] and wait_gripper:
            result = run([{"kind": "gripper", arm: {"opening": grip_val}, "ticks": max(2, min(max_steps, 6))}], guards=guards)
    cur = state()
    if result.get("stopped"):
        stop = result["stopped"]
        cur = {
            **cur,
            "stopped": stop,
            "stopped_reason": stop.get("reason"),
            "est_step_cost": result.get("est_step_cost"),
            "est_return_steps": result.get("est_return_steps"),
            "spare_steps": result.get("spare_steps"),
        }
        print(
            f"REACH({arm}) stopped: reason={stop.get('reason')} detail={stop} "
            f"(remaining={cur.get('remaining_steps')})",
            flush=True,
        )
    if _stop_reason(result) == "grasp_lost" and raise_on_drop:
        raise GraspLostException("reach", arm, cur, float(cur["robot"][f"{arm}_ee_joint_state"][0]))
    return result["ok"], cur


def _stream_pose_path(
    arm: str,
    goal_jaw: Sequence[float],
    goal_q: Sequence[float],
    opening: float | None = None,
    *,
    max_step_m: float = 0.011,
    max_step_deg: float = 8.0,
    settle_steps: int = 6,
    pos_tol: float = 0.015,
    ori_tol: float = 0.994,
    abort_on_stall: bool = False,
    check_drop: bool = True,
    drop_thresh: float = 0.008,
    raise_on_drop: bool = False,
    allow_widen: bool = False,
) -> tuple[bool, dict, bool, str]:
    """Execute one smooth continuous jaw-centered pose move with automatic lifted-corridor fallback."""
    cur = state()
    cur_pose = cur["robot"][f"{arm}_ee_pose"]
    start_jaw = jaw_center(cur_pose)
    start_q = _quat_norm(cur_pose[3:])
    end_jaw = [float(v) for v in goal_jaw]
    end_q = _quat_norm(goal_q)
    grip_val = _opening(cur, arm) if opening is None else float(opening)

    dist = math.dist(start_jaw, end_jaw)
    ang = quat_angle_deg(start_q, end_q)
    n_steps = min(48, max(1, int(math.ceil(1.35 * max(dist / max(max_step_m, 0.004), ang / max(max_step_deg, 3.0))))))

    guards = (
        _carry_guards(cur, arm, grip_val, watch=check_drop, drop_thresh=drop_thresh, allow_widen=allow_widen,
                      max_tcp_step_mm=max(8.0, float(max_step_m) * 1000.0 + 1.0))
        if check_drop else {}
    )
    if abort_on_stall:
        guards.update(max_track_err_mm=30, tracking_ticks=2, abort_on_stall=True)

    result, cur = _gateway_move(
        arm, [*flange_for_jaw(end_jaw, end_q), *end_q], grip_val,
        pos_tol=pos_tol, ori_tol=ori_tol, ticks=n_steps, settle=settle_steps,
        guards=guards, reference="jaw",
    )
    if _stop_reason(result) in ("collision", "ik_unreachable") and result["step_cost"] == 0:
        if math.dist(start_jaw[:2], end_jaw[:2]) >= 0.075 and abs(start_jaw[2] - end_jaw[2]) < 0.07:
            height = min(0.98, max(start_jaw[2], end_jaw[2]) + 0.045)
            if height > max(start_jaw[2], end_jaw[2]) + 0.015:
                points = [([*start_jaw[:2], height], start_q), ([*end_jaw[:2], height], end_q), (end_jaw, end_q)]
                plan = [
                    {
                        "kind": "move_ee", "reference": "jaw",
                        arm: {"pose": [*flange_for_jaw(p, quat), *quat], "opening": grip_val},
                        "settle_ticks": 1 if idx < len(points) - 1 else max(2, settle_steps),
                    }
                    for idx, (p, quat) in enumerate(points)
                ]
                pv = preview(plan, guards=guards)
                if pv["ok"]:
                    result = run(plan, guards=guards, plan_digest=pv["plan_digest"], observation_id=pv["observation_id"])
                    cur = state()
    reason = _stop_reason(result)
    dropped = reason == "grasp_lost"
    if dropped and raise_on_drop:
        raise GraspLostException("stream_carry", arm, cur, float(cur["robot"][f"{arm}_ee_joint_state"][0]))
    return result["ok"], cur, dropped, reason


def _quintic(u: float) -> float:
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
    """Generate a C2 quintic joint-space trajectory (fast_joint mode)."""
    cur = state()
    q0 = np.asarray(cur["robot"][f"{arm}_arm_joint_state"] if q_start is None else q_start, dtype=float)
    q1 = np.asarray(list(goal_q)[:6], dtype=float)
    g = float(_opening(cur, arm) if opening is None else opening)
    max_dq = float(np.max(np.abs(q1 - q0)))
    if max_dq < 0.015:
        return [{"q": q1.tolist(), "grip": g}]
    n_steps = max(int(min_steps), min(int(max_steps), int(math.ceil(1.45 * max_dq / max(0.05, float(max_joint_step_rad))))))
    return [{"q": (q0 + (q1 - q0) * _quintic(i / n_steps)).tolist(), "grip": g} for i in range(1, n_steps + 1)]


def _require_quat4(val: Sequence[float] | None, *, fn_name: str) -> list[float]:
    if val is None:
        raise ValueError(f"{fn_name} requires a 4-element orientation quaternion [qw, qx, qy, qz]")
    arr = [float(x) for x in val]
    if len(arr) != 4:
        hint = (
            " (got 6 elements — did you pass joint angles 'q' instead of orientation quaternion 'quat_wxyz'? "
            "For joint targets use rt.run([{'kind': 'move_ee', arm: {'q': q6, 'opening': g}}]).)"
            if len(arr) == 6
            else ""
        )
        raise ValueError(f"{fn_name} expects a 4-element quaternion [qw, qx, qy, qz], got len={len(arr)}{hint}")
    return _quat_norm(arr)


def plan_pose_trajectory(
    arm: str,
    goal_jaw: Sequence[float],
    goal_q: Sequence[float] | None = None,
    *,
    quat_wxyz: Sequence[float] | None = None,
    motion_mode: str = "carry_smooth",
    opening: float | None = None,
    max_step_m: float | None = None,
    max_step_deg: float | None = None,
    q_start: Sequence[float] | None = None,
    start_jaw: Sequence[float] | None = None,
    start_q: Sequence[float] | None = None,
) -> list[dict]:
    """Plan a trajectory in one of 3 speed modes: fast_joint | carry_smooth | precision_cart.

    Pass target orientation via `quat_wxyz=[qw, qx, qy, qz]` (or legacy positional `goal_q`).
    """
    if motion_mode not in MOTION_MODES:
        raise ValueError(f"Unknown motion_mode={motion_mode!r}; expected one of {MOTION_MODES}")
    q1_ori = _require_quat4(quat_wxyz if quat_wxyz is not None else goal_q, fn_name="plan_pose_trajectory")
    cur = state()
    cur_pose = cur["robot"][f"{arm}_ee_pose"]
    j0 = list(jaw_center(cur_pose) if start_jaw is None else start_jaw)
    q0_ori = _quat_norm(cur_pose[3:] if start_q is None else start_q)
    j1 = [float(v) for v in goal_jaw]
    g = float(_opening(cur, arm) if opening is None else opening)

    if motion_mode == "fast_joint" and KIN is not None:
        q_cur = np.asarray(cur["robot"][f"{arm}_arm_joint_state"] if q_start is None else q_start, dtype=float)
        ik = KIN.solve_ik_jaw(arm, j1, q1_ori, q_init=q_cur, pos_tol=0.004, ori_tol_deg=1.8, max_iters=35, multi_start=True)
        if ik["ok"]:
            obs_list = active_obstacles()
            held_arm = _HELD_ENVELOPES.get(arm)
            col = KIN.check_trajectory_collision(arm, [q_cur, ik["q"]], obs_list, substeps=5, held_capsules=held_arm) if (obs_list or held_arm) else {"colliding": False}
            if not col["colliding"]:
                return plan_joint_trajectory(arm, ik["q"], q_start=q_cur, max_joint_step_rad=0.22, min_steps=5, max_steps=16, opening=g)

    step_m = float(max_step_m) if max_step_m is not None else (0.005 if motion_mode == "precision_cart" else 0.011)
    step_deg = float(max_step_deg) if max_step_deg is not None else (4.0 if motion_mode == "precision_cart" else 8.0)
    dist, ang = math.dist(j0, j1), quat_angle_deg(q0_ori, q1_ori)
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
    check_drop: bool = False,
    drop_thresh: float = 0.008,
) -> tuple[bool, dict, bool, str]:
    cur = state()
    g = float(_opening(cur, arm) if opening is None else opening)
    guards = {"max_joint_step_rad": min(0.23, float(max_joint_step_rad))}
    if check_drop:
        guards.update(_carry_guards(cur, arm, g, watch=True, drop_thresh=drop_thresh))
    result = run([{"kind": "move_ee", arm: {"q": list(goal_q)[:6], "opening": g}, "settle_ticks": max(0, settle_steps)}], guards=guards)
    reason = _stop_reason(result)
    return result["ok"], state(), reason == "grasp_lost", reason


def move_arm_mode(
    arm: str,
    goal_jaw: Sequence[float],
    goal_q: Sequence[float] | None = None,
    *,
    quat_wxyz: Sequence[float] | None = None,
    motion_mode: str = "fast_joint",
    opening: float | None = None,
    settle_steps: int = 4,
    pos_tol: float = 0.015,
    check_drop: bool = True,
    abort_on_stall: bool = False,
    preview_only: bool = False,
) -> tuple[bool, dict, bool, str] | dict:
    """Unified single-arm motion executor for fast_joint | carry_smooth | precision_cart.

    Pass target orientation via `quat_wxyz=[qw, qx, qy, qz]` (or legacy positional `goal_q`).
    Pass `preview_only=True` for a 0-step gateway budget/collision/IK preflight dict.
    """
    q_ori = _require_quat4(quat_wxyz if quat_wxyz is not None else goal_q, fn_name="move_arm_mode")
    cur = state()
    cur_pose = cur["robot"][f"{arm}_ee_pose"]
    cur_jaw = jaw_center(cur_pose)
    cur_q_ori = _quat_norm(cur_pose[3:])
    g = float(_opening(cur, arm) if opening is None else opening)
    holding_obj = g < 0.8
    low_lift_big_turn = holding_obj and quat_angle_deg(cur_q_ori, q_ori) > 45.0 and float(cur_jaw[2]) < TABLE_Z + 0.115
    if motion_mode not in MOTION_MODES:
        raise ValueError(f"Unknown motion mode {motion_mode!r}")
    space = "joint" if motion_mode == "fast_joint" and not low_lift_big_turn else "cartesian"
    dest = {"pose": [*flange_for_jaw(goal_jaw, q_ori), *q_ori], "opening": g}
    guards = _carry_guards(cur, arm, g, watch=check_drop) if check_drop else {}
    guards.update(pos_tol_mm=1000 * pos_tol, abort_on_stall=abort_on_stall, max_joint_step_rad=.22)
    if motion_mode == "precision_cart":
        guards["max_tcp_step_mm"] = min(5., guards.get("max_tcp_step_mm", 5.))
    def candidate(space):
        plan = [{"kind": "move_ee", arm: dest, "space": space, "reference": "jaw",
                 "settle_ticks": max(2, settle_steps)}]
        return plan, preview(plan, guards=guards)
    plan, pv = candidate(space)
    dip = False
    if space == "joint":
        pts = (pv.get("waypoints_3d") or {}).get(arm, [])
        dip = bool(holding_obj and pts and min(pt[2] for pt in pts) <
                   min(float(cur_jaw[2]) - .015, float(goal_jaw[2]) - .015, TABLE_Z + .125))
        if dip or (not pv["ok"] and (pv.get("stopped") or {}).get("reason") not in ("budget", "episode_end")):
            space = "cartesian"
            plan, pv = candidate(space)
    if preview_only:
        return {**pv, "space": space, "low_lift_fast_joint_guarded": low_lift_big_turn or dip}
    result = run(plan, guards=guards, plan_digest=pv["plan_digest"], observation_id=pv["observation_id"]) if pv["ok"] else pv
    reason = _stop_reason(result)
    return result["ok"], state(), reason == "grasp_lost", reason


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
    """Shared-clock 14-DoF bimanual trajectory executor via gateway execute_trajectory()."""
    cur = state()
    l_list = list(left_traj) if left_traj else []
    r_list = list(right_traj) if right_traj else []
    n_frames = max(len(l_list), len(r_list))
    if n_frames == 0:
        return {**summary(cur, label="bimanual_noop", save_verify=False), "ok": True}

    use_joint_space = all("q" in f for f in l_list) and all("q" in f for f in r_list)
    l_hold_pose, r_hold_pose = list(cur["robot"]["left_ee_pose"]), list(cur["robot"]["right_ee_pose"])
    l_hold_g, r_hold_g = _opening(cur, "left"), _opening(cur, "right")

    def _frame_to_pose(arm: str, frame: dict) -> list[float]:
        if "pose" in frame:
            return [float(v) for v in frame["pose"]]
        if "jaw" in frame and "quat" in frame:
            q_ori = _quat_norm(frame["quat"])
            return [*flange_for_jaw(frame["jaw"], q_ori), *q_ori]
        if "q" in frame and KIN is not None:
            return KIN.fk_flange_pose(arm, frame["q"])
        return l_hold_pose if arm == "left" else r_hold_pose

    frames = []
    for i in range(n_frames):
        frame = {}
        for arm, traj, grip in (("left", l_list, l_hold_g), ("right", r_list, r_hold_g)):
            if not traj:
                continue
            dest = traj[min(i, len(traj) - 1)]
            target = {"q": list(dest["q"])} if "q" in dest else {"pose": _frame_to_pose(arm, dest)}
            frame[arm] = {**target, "opening": float(dest.get("grip", grip))}
        frames.append(frame)

    guards: dict = {"pos_tol_mm": 25, "rot_tol_deg": 16}
    for arm, watch, hold in (("left", watch_drop_left, l_hold_g), ("right", watch_drop_right, r_hold_g)):
        if all(frame.get(arm, {}).get("opening", hold) < 0.8 for frame in frames):
            for key, value in _carry_guards(cur, arm, hold, watch=watch, drop_thresh=drop_thresh).items():
                if isinstance(value, dict):
                    guards.setdefault(key, {}).update(value)
                else:
                    guards[key] = value
    result = execute_trajectory({"frames": frames, "settle_ticks": max(0, settle_steps)}, guards=guards)
    if _stop_reason(result) in ("joint_rate", "tcp_rate") and len(frames) > 1:
        result = execute_trajectory({"frames": frames, "settle_ticks": max(0, settle_steps), "retime": True}, guards=guards)
    cur = state()
    stop = result.get("stopped") or {}
    if stop.get("reason") == "grasp_lost" and raise_on_drop:
        raise GraspLostException("bimanual_stream", stop["arm"], cur, stop["opening"])
    res = summary(cur, label="bimanual_stream_done", save_verify=False)
    res.update(
        ok=result["ok"], left_reached=result["ok"], right_reached=result["ok"],
        steps_used=result["step_cost"], space="joint_14dof" if use_joint_space else "pose_14dof",
    )
    if stop:
        res.update(reason=stop["reason"], stopped=stop, images=result.get("images", {}))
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
    """High-level 14-DoF concurrent move for both arms."""
    def _build(arm: str, tgt: dict | str | None, mode: str) -> list[dict] | None:
        if tgt is None:
            return None
        if tgt == "home":
            return plan_joint_trajectory(arm, HOME_ROBOT[f"{arm}_arm_joint_state"], max_joint_step_rad=0.22, opening=1.0)
        if "q" in tgt:
            return plan_joint_trajectory(arm, tgt["q"], max_joint_step_rad=0.22, opening=tgt.get("opening"))
        return plan_pose_trajectory(arm, tgt["jaw"], tgt["quat"], motion_mode=mode, opening=tgt.get("opening"))

    return execute_bimanual_streams(
        _build("left", left_target, left_mode),
        _build("right", right_target, right_mode),
        settle_steps=settle_steps,
        watch_drop_left=(left_mode != "fast_joint"),
        watch_drop_right=(right_mode != "fast_joint"),
    )


def reach_both(
    left_pose: Sequence[float],
    left_opening: float,
    right_pose: Sequence[float],
    right_opening: float,
    *,
    max_steps: int = 18,
    min_steps: int = 4,
    pos_tol: float = 0.015,
    ori_tol: float = 0.996,
) -> tuple[bool, dict]:
    """Drive both arms simultaneously to absolute link6 poses."""
    settle = min(4, max(0, max_steps - 2))
    result = run(
        [{
            "kind": "move_ee",
            "left": {"pose": list(left_pose), "opening": float(left_opening)},
            "right": {"pose": list(right_pose), "opening": float(right_opening)},
            "ticks": max(1, min_steps - settle),
            "settle_ticks": settle,
        }],
        guards={
            "pos_tol_mm": pos_tol * 1000.0,
            "rot_tol_deg": math.degrees(2.0 * math.acos(min(1.0, max(-1.0, ori_tol)))),
        },
    )
    return result["ok"], state()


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
    preview_only: bool = False,
) -> tuple[bool, dict] | dict:
    """Move one arm's jaw center to jaw_xyz via velocity-limited gateway trajectory.

    Note: `max_steps` bounds settle/gripper ticks, NOT total velocity-retimed travel ticks.
    Pass `preview_only=True` for a 0-step preflight returning exact `est_step_cost`,
    `est_return_steps`, `spare_steps`, and `stopped`.
    """
    q = _quat_norm(quat) if quat is not None else orient_quat(yaw_deg, pitch_deg, roll_deg)
    target_pose = [*flange_for_jaw(jaw_xyz, q), *q]
    if preview_only:
        cur = state()
        grip_val = _opening(cur, arm) if opening is None else float(opening)
        settle = min(4, max(0, max_steps - 2))
        robot = cur["robot"]
        space = (
            "joint"
            if abs(robot[f"{arm}_ee_pose"][2] - target_pose[2]) < 0.06
            and math.dist(robot[f"{arm}_ee_pose"][:3], target_pose[:3]) > 0.11
            else "cartesian"
        )
        return preview(
            [{"kind": "move_ee", "space": space, arm: {"pose": target_pose, "opening": grip_val}, "settle_ticks": settle}],
            guards={"pos_tol_mm": pos_tol * 1000.0},
        )
    return reach(arm, target_pose, opening=opening, max_steps=max_steps, pos_tol=pos_tol)


def dual_move_jaws(
    left_xyz: Iterable[float],
    left_yaw: float,
    left_opening: float,
    right_xyz: Iterable[float],
    right_yaw: float,
    right_opening: float,
    *,
    left_pitch: float = 0.0,
    right_pitch: float = 0.0,
    left_quat: list[float] | None = None,
    right_quat: list[float] | None = None,
    max_steps: int = 18,
    pos_tol: float = 0.016,
) -> dict:
    lq = _quat_norm(left_quat) if left_quat is not None else orient_quat(left_yaw, left_pitch, 0.0)
    rq = _quat_norm(right_quat) if right_quat is not None else orient_quat(right_yaw, right_pitch, 0.0)
    lpose = [*flange_for_jaw(left_xyz, lq), *lq]
    rpose = [*flange_for_jaw(right_xyz, rq), *rq]
    ok, cur = reach_both(lpose, left_opening, rpose, right_opening, max_steps=max_steps, pos_tol=pos_tol)
    res = summary(cur, label="dual_move_jaws_done", save_verify=True)
    res["ok"] = bool(ok)
    return res


def set_gripper(arm: str, opening: float, *, max_steps: int = 10) -> tuple[bool, dict]:
    result = run([{"kind": "gripper", arm: {"opening": float(opening)}, "ticks": max(2, int(max_steps))}])
    return result["ok"], state()


def lift_clear(arm: str, jaw_z: float = 0.90, opening: float | None = None) -> tuple[bool, dict]:
    cur = state()
    pose = cur["robot"][f"{arm}_ee_pose"]
    jaw = jaw_center(pose)
    if jaw[2] >= jaw_z - 0.008:
        return True, cur
    return reach(arm, [*flange_for_jaw([jaw[0], jaw[1], jaw_z], pose[3:]), *pose[3:]], opening=opening, max_steps=16, pos_tol=0.018)


def _at_home(robot: dict, arm: str) -> bool:
    pose = robot[f"{arm}_ee_pose"]
    goal = HOME_ROBOT[f"{arm}_ee_pose"]
    joint_error = np.max(np.abs(np.subtract(robot[f"{arm}_arm_joint_state"], HOME_ROBOT[f"{arm}_arm_joint_state"])))
    return math.dist(pose[:3], goal[:3]) <= .015 and quat_angle_deg(pose[3:], goal[3:]) <= 2.5 and joint_error <= .04


def _home_status(cur: dict, arms: tuple[str, ...], *, release: bool) -> dict:
    pos_err_mm: dict[str, float] = {}
    q_err_rad: dict[str, float] = {}
    gap_mm: dict[str, float] = {}
    all_ok = True
    for arm in arms:
        pe = math.dist(cur["robot"][f"{arm}_ee_pose"][:3], HOME_ROBOT[f"{arm}_ee_pose"][:3]) * 1000.0
        qe = float(np.max(np.abs(
            np.asarray(cur["robot"][f"{arm}_arm_joint_state"], dtype=float)
            - np.asarray(HOME_ROBOT[f"{arm}_arm_joint_state"], dtype=float)
        )))
        gm = _measured_gap_mm(cur, arm)
        pos_err_mm[arm] = round(pe, 2)
        q_err_rad[arm] = round(qe, 4)
        gap_mm[arm] = round(gm, 2)
        re = quat_angle_deg(cur["robot"][f"{arm}_ee_pose"][3:], HOME_ROBOT[f"{arm}_ee_pose"][3:])
        if pe > 15 or qe > .04 or re > 2.5:
            all_ok = False
        if release and gm < 84.5:
            all_ok = False
    return {"home_verified": all_ok, "pos_err_mm": pos_err_mm, "max_q_err_rad": q_err_rad, "gap_mm": gap_mm}


def _fold(arms: tuple[str, ...], *, release: bool, max_steps: int) -> dict:
    result = run([{"kind": "home", **{arm: {} for arm in arms}, "release": release, "settle_ticks": min(8, max_steps)}])
    cur = state()
    if cur.get("episode_end"):
        diag = _home_status(cur, arms, release=release)
        return {**summary(cur, label="episode_end", save_verify=False), **diag, "ok": True, "next_allowed": "stop"}
    if not result["ok"]:
        raise MotionStopped("fold", cur, reason=_stop_reason(result))
    diag = _home_status(cur, arms, release=release)
    if not diag["home_verified"] and int(cur.get("remaining_steps", 0)) >= 3:
        # One brief polish batch sending exact initial joint angles + full open to close residual sag/aperture lag
        polish_step: dict = {
            "kind": "move_ee", "space": "joint",
            "ticks": min(6, max(2, int(cur["remaining_steps"]) - 1)),
            "settle_ticks": 1,
        }
        for arm in arms:
            polish_step[arm] = {
                "q": [float(v) for v in HOME_ROBOT[f"{arm}_arm_joint_state"]],
                **({"opening": 1.0} if release else {}),
            }
        run([polish_step], guards={"allow_final": True, "pos_tol_mm": 35, "rot_tol_deg": 7})
        cur = state()
        if cur.get("episode_end"):
            diag = _home_status(cur, arms, release=release)
            return {**summary(cur, label="episode_end", save_verify=False), **diag, "ok": True, "next_allowed": "stop"}
        diag = _home_status(cur, arms, release=release)
    label = "home_reached" if diag["home_verified"] else "home_incomplete"
    res = {**summary(cur, label=label, save_verify=False), **diag, "ok": bool(diag["home_verified"])}
    if not diag["home_verified"]:
        res["reason"] = "home_not_converged"
    return res


@_composite
def park(arm: str) -> dict:
    """Fold one arm home through the gateway, preserving both gripper commands."""
    return _fold((arm,), release=False, max_steps=18)


@_composite
def return_home() -> dict:
    """Open both grippers and fold both arms to their initial home poses (adaptive early-stop)."""
    return _fold(("left", "right"), release=True, max_steps=24)


# ---------------------------------------------------------------------------
# Whole-arm obstacle-aware transit, pick, batched place, release, reorient, handoff
# ---------------------------------------------------------------------------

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
    """Zero-step previewed transit to hover_z: tries fast joint direct, else lifted detour corridor."""
    cur = state()
    cur_jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])
    grip_val = _opening(cur, arm) if opening is None else float(opening)
    horiz_dist = math.hypot(tx - cur_jaw[0], ty - cur_jaw[1])
    obs_list = active_obstacles()
    min_obs_clear = max((_obs_xy_rect(o)[4] + 0.02 for o in obs_list), default=0.0)
    desired_z = float(transit_z) if transit_z is not None else min(
        0.955,
        max(cur_jaw[2], hover_z, TABLE_Z + 0.145 if horiz_dist > 0.05 else hover_z, min(0.945, min_obs_clear)),
    )
    guards = _carry_guards(cur, arm, grip_val, watch=(grip_val < 0.8))

    # 1. Fast empty-handed direct joint-space transit (0-step previewed against full gateway collision!)
    is_empty = grip_val >= 0.8
    if is_empty and via_xy is None and horiz_dist > 0.04:
        direct_step = {
            "kind": "move_ee", "space": "joint",
            arm: {"pose": [*flange_for_jaw([tx, ty, hover_z], q), *q], "opening": grip_val},
            "settle_ticks": 3,
        }
        pv = preview([direct_step], guards={"pos_tol_mm": 18, "rot_tol_deg": 10})
        if pv["ok"]:
            min_z = min(pt[2] for pt in pv["waypoints_3d"][arm])
            if min_z >= TABLE_Z + 0.050:
                res = run([direct_step], guards={"pos_tol_mm": 18, "rot_tol_deg": 10},
                          plan_digest=pv["plan_digest"], observation_id=pv["observation_id"])
                if res["ok"]:
                    return state()

    # 2. Build batched lift -> XY waypoints -> descend-to-hover candidates and preview at 0 sim cost
    waypoints_xy: list[tuple[float, float]] = []
    if via_xy is not None:
        if len(via_xy) == 2 and isinstance(via_xy[0], (int, float)):
            waypoints_xy.append((float(via_xy[0]), float(via_xy[1])))
        else:
            waypoints_xy.extend((float(p[0]), float(p[1])) for p in via_xy)
        waypoints_xy.append((tx, ty))
    else:
        waypoints_xy.extend(_detour_waypoints(cur_jaw[0], cur_jaw[1], tx, ty, desired_z))
        waypoints_xy.append((tx, ty))

    cand_plans: list[list[dict]] = []
    for z_try in (desired_z, min(0.905, desired_z), 0.950, 0.875):
        if z_try < hover_z - 0.005:
            continue
        steps: list[dict] = []
        if horiz_dist > 0.035 or cur_jaw[2] < z_try - 0.01:
            steps.append({
                "kind": "move_ee", "reference": "jaw",
                arm: {"pose": [*flange_for_jaw([cur_jaw[0], cur_jaw[1], z_try], q), *q], "opening": grip_val},
                "settle_ticks": 1,
            })
        for idx, (wx, wy) in enumerate(waypoints_xy):
            steps.append({
                "kind": "move_ee", "reference": "jaw",
                arm: {"pose": [*flange_for_jaw([wx, wy, z_try], q), *q], "opening": grip_val},
                "settle_ticks": 1 if idx < len(waypoints_xy) - 1 else 2,
            })
        if z_try > hover_z + 0.012:
            steps.append({
                "kind": "move_ee", "reference": "jaw",
                arm: {"pose": [*flange_for_jaw([tx, ty, hover_z], q), *q], "opening": grip_val},
                "settle_ticks": 3,
            })
        if steps:
            cand_plans.append(steps)

    last_stop = None
    move_guards = {"pos_tol_mm": 20, "rot_tol_deg": 10, **guards}
    for plan in cand_plans:
        pv = preview(plan, guards=move_guards)
        if pv["ok"]:
            res = run(plan, guards=move_guards, plan_digest=pv["plan_digest"], observation_id=pv["observation_id"])
            if res["ok"]:
                return state()
            raise MotionStopped("transit", {**state(), "stopped": res.get("stopped")}, reason=_stop_reason(res))
        last_stop = pv.get("stopped")

    raise MotionStopped("transit", {**state(), "stopped": last_stop}, reason=(last_stop or {}).get("reason", "transit_blocked"))


def final_release_step(arm: str, *, ticks: int = 4) -> dict:
    """Stationary full opening with a CPU finger-sweep check; include in preview/run."""
    if arm not in ("left", "right"):
        raise ValueError("Expected left or right arm")
    return {"kind": "gripper", arm: {"opening": 1.0}, "ticks": ticks, "final_release": True}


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
    full_open_after_retreat: bool = True,
    min_open_gap_mm: float | None = None,
    preview_only: bool = False,
) -> dict:
    """Single-batch safe release & retreat: optional settle_dz -> verified open + hold -> retreat -> full open once clear."""
    cur = state()
    cur_pose = cur["robot"][f"{arm}_ee_pose"]
    cur_jaw = np.asarray(jaw_center(cur_pose), dtype=float)
    q = _quat_norm(cur_pose[3:])

    rel = cur_jaw.copy()
    plan: list[dict] = []
    if abs(float(settle_dz)) > 1e-4:
        rel[2] += float(settle_dz)
        plan.append({
            "kind": "move_ee", "reference": "jaw",
            arm: {"pose": [*flange_for_jaw(rel, q), *q], "opening": _opening(cur, arm)},
            "settle_ticks": 2,
        })

    grip_step: dict = {"kind": "gripper", arm: {"opening": float(opening)}, "ticks": 8}
    if float(opening) < .95 and arm in held_envelopes():
        grip_step["release_gap_mm"] = max(float(min_open_gap_mm or 0), _measured_gap_mm(cur, arm) + 2)
    if min_open_gap_mm is not None:
        grip_step["guards"] = {"expect_gap_mm": {arm: [float(min_open_gap_mm), 95.0]}}
    plan.append(grip_step)
    if int(open_settle_steps) > 0:
        plan.append({"kind": "hold", "ticks": int(open_settle_steps)})

    if retreat_vec is not None:
        rv = np.asarray(list(retreat_vec)[:3], dtype=float)
        rn = float(np.linalg.norm(rv))
        disp = (rv if 0.015 <= rn <= 0.25 else (rv / rn) * float(retreat_dist)) if rn > 1e-5 else np.array([0.0, 0.0, float(retreat_dist)])
    else:
        x_axis = np.asarray(rotate_vec(q, (1.0, 0.0, 0.0)), dtype=float)
        if float(x_axis[2]) < -0.65:
            disp = np.array([0.0, 0.0, max(0.070, float(retreat_dist))], dtype=float)
        else:
            disp = -x_axis * float(retreat_dist)
            disp[2] = min(float(disp[2]), -0.012)

    def _build_retreat_plan(scale: float) -> tuple[list[dict], np.ndarray]:
        p_steps = list(plan)
        ret = rel + disp * float(scale)
        ret[2] = max(TABLE_Z + 0.02, float(ret[2]))
        p_steps.append({
            "kind": "move_ee", "reference": "jaw",
            arm: {"pose": [*flange_for_jaw(ret, q), *q], "opening": float(opening)},
            "settle_ticks": 2,
        })
        if post_lift_z is not None and float(post_lift_z) > float(ret[2]) + 0.012:
            p_steps.append({
                "kind": "move_ee", "reference": "jaw",
                arm: {"pose": [*flange_for_jaw([float(ret[0]), float(ret[1]), float(post_lift_z)], q), *q], "opening": float(opening)},
                "settle_ticks": 2,
            })
        if full_open_after_retreat and float(opening) < 0.85:
            p_steps.append({"kind": "gripper", arm: {"opening": 1.0}, "ticks": 6})
        return p_steps, ret

    ret_guards = {"manipulate": True, "pos_tol_mm": 22, "rot_tol_deg": 12}
    chosen_plan = chosen_pv = None
    chosen_scale = 1.0
    last_stop = None
    for sc in (1.0, 0.70, 0.50, 0.35):
        cand_plan, _ = _build_retreat_plan(sc)
        pv = preview(cand_plan, guards=ret_guards)
        if pv["ok"]:
            chosen_plan, chosen_pv, chosen_scale = cand_plan, pv, sc
            break
        last_stop = pv.get("stopped")

    if preview_only:
        return {
            "ok": chosen_pv is not None,
            "preview_step_cost": 0,
            "est_step_cost": int(chosen_pv.get("est_step_cost") or chosen_pv.get("step_cost") or 0) if chosen_pv else 0,
            "retreat_scale": chosen_scale if chosen_pv else None,
            "stopped": None if chosen_pv else last_stop,
        }

    if chosen_plan is None or chosen_pv is None:
        reason = (last_stop or {}).get("reason", "retreat_blocked")
        raise MotionStopped("release_and_retreat", {**state(), "stopped": last_stop, "stopped_reason": reason}, reason=reason)

    result = run(chosen_plan, guards=ret_guards, plan_digest=chosen_pv["plan_digest"], observation_id=chosen_pv["observation_id"])
    cur = state()
    if not result["ok"]:
        raise MotionStopped("release_and_retreat", {**cur, "stopped": result.get("stopped")}, reason=_stop_reason(result))
    res = summary(cur, label=f"release_retreat_{arm}", verify_arm=arm, save_verify=True)
    res.update(ok=True, retreat_scale=chosen_scale, gap_mm=round(_measured_gap_mm(cur, arm), 2))
    return res


def _grasp_plan(arm, xyz, quat, *, before, opening, progressive, verify, expect_gap_mm):
    pose = [*flange_for_jaw(xyz, quat), *quat]
    plan: list[dict] = [{
        "kind": "move_ee", "reference": "jaw",
        arm: {"pose": pose, "opening": float(opening)},
        "settle_ticks": 3, "guards": {"pos_tol_mm": 19},
    }]
    if progressive:
        for value in (0.45, 0.15):
            if value < opening - 0.05:
                plan.append({"kind": "gripper", arm: {"opening": value}, "ticks": 2})
    lo_gap, hi_gap = float(expect_gap_mm[0]), float(expect_gap_mm[1])
    plan.append({
        "kind": "gripper", arm: {"opening": 0.0}, "ticks": 7,
        "guards": {"expect_gap_mm": {arm: [lo_gap, hi_gap]}} if verify and before.get("gripper_readings") else {},
    })
    if verify:
        lifted = [xyz[0], xyz[1], xyz[2] + 0.03]
        keep_lo = max(0.6, lo_gap * 0.8)
        plan.append({
            "kind": "move_ee", "reference": "jaw",
            arm: {"pose": [*flange_for_jaw(lifted, quat), *quat], "opening": 0.0},
            "settle_ticks": 2,
            "guards": {"pos_tol_mm": 14, "keep_gap_mm": {arm: [keep_lo, hi_gap]}}
            if before.get("gripper_readings") else {"pos_tol_mm": 14},
        })
    return plan


def _grasp_batch(
    arm: str,
    xyz: Sequence[float],
    quat: Sequence[float],
    *,
    before: dict,
    opening: float,
    progressive: bool,
    verify: bool,
    grip_range: tuple[float, float],
    expect_gap_mm: tuple[float, float] = (1.0, 86.0),
) -> tuple[dict, dict, float, bool]:
    plan = _grasp_plan(arm, xyz, quat, before=before, opening=opening, progressive=progressive,
                       verify=verify, expect_gap_mm=expect_gap_mm)
    result = run(plan, guards={"manipulate": True})
    cur = state()
    grip = float(cur["robot"][f"{arm}_ee_joint_state"][0])
    held = float(grip_range[0]) <= grip <= float(grip_range[1])
    return result, cur, grip, held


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
    expect_gap_mm: tuple[float, float] = (1.0, 86.0),
    retry_on_slip: int = 1,
    raise_on_drop: bool = False,
    held_size_xyz: Sequence[float] | None = None,
    held_name: str | None = None,
) -> dict:
    """Safe batched pick: zero-step previewed transit -> descend -> progressive close -> micro-lift guard -> smooth lift."""
    q = _quat_norm(quat) if quat is not None else orient_quat(yaw_deg, pitch_deg, roll_deg)
    hover_z = min(0.920, max(jaw_z + approach_dz, TABLE_Z + 0.095))
    lift_z = min(0.940, max(jaw_z + lift_dz, TABLE_Z + 0.145))

    cur = state()
    if pre_open >= 0.8 and float(cur["robot"][f"{arm}_ee_joint_state"][0]) < 0.7:
        res_open = run([{"kind": "gripper", arm: {"opening": pre_open}, "ticks": 6}])
        if not res_open["ok"]:
            raise MotionStopped("pre_open", {**state(), "stopped": res_open.get("stopped")}, reason=_stop_reason(res_open))

    cur = _safe_transit_to_hover(arm, x, y, hover_z, q, pre_open, transit_z=transit_z, via_xy=via_xy)
    first = cur
    batch, cur, micro_grip, holding = _grasp_batch(
        arm, [x, y, jaw_z], q, before=first, opening=pre_open,
        progressive=progressive_close, verify=verify_lift,
        grip_range=grip_range, expect_gap_mm=expect_gap_mm,
    )
    for retry in range(max(0, int(retry_on_slip)) if verify_lift else 0):
        reason = _stop_reason(batch)
        if ((batch["ok"] and holding) or reason not in ("", "unexpected_gap", "grasp_lost")
                or cur["episode_end"] or cur["remaining_steps"] <= 18):
            break
        retry_z = max(TABLE_Z + 0.012, jaw_z - 0.004 * (retry + 1))
        above = [x, y, max(jaw_z + 0.04, jaw_center(cur["robot"][f"{arm}_ee_pose"])[2])]
        ok_up, _ = reach(arm, [*flange_for_jaw(above, q), *q], opening=pre_open, pos_tol=0.02)
        if not ok_up:
            break
        batch, cur, micro_grip, holding = _grasp_batch(
            arm, [x, y, retry_z], q, before=first, opening=pre_open,
            progressive=progressive_close, verify=verify_lift,
            grip_range=grip_range, expect_gap_mm=expect_gap_mm,
        )

    if not batch["ok"] or (verify_lift and not holding):
        reason = _stop_reason(batch) or "grasp_lost"
        dropped = reason in ("grasp_lost", "unexpected_gap")
        if dropped and raise_on_drop:
            raise GraspLostException("verify_grasp_at_lift", arm, cur, micro_grip)
        res = summary(cur, label=f"pick_{arm}_stopped", verify_arm=arm, save_verify=False)
        res.update(
            ok=False,
            failed_phase="verify_grasp_at_lift" if dropped else "approach_close_lift",
            reason=reason, dropped=dropped,
            grasped_hint=False, stopped=batch.get("stopped"), images=batch.get("images"),
        )
        return res

    evidence = None
    measured_gap = cur.get("gripper_readings", {}).get(arm, {}).get("gap_mm")
    if verify_lift and ((0.015 <= micro_grip <= 0.035) or (measured_gap is not None and 0.7 <= measured_gap <= 3.0)):
        from robot_vision import _match_lifted_feature, dual_verify_grasp
        point = [x, y, jaw_z]
        pixels = _match_lifted_feature(arm, first, cur, point)
        evidence = dual_verify_grasp(
            arm, first, point, held_uv=pixels, expected_below_m=0.0,
            obs=cur, min_gap_mm=float(expect_gap_mm[0]),
        )
        if not evidence["ok"]:
            res = summary(cur, label=f"pick_{arm}_ambiguous", verify_arm=arm, save_verify=True)
            res.update(
                ok=False, failed_phase="verify_grasp_at_lift", reason="needs_grasp_review",
                grasped_hint=None, verification=evidence, before_observation_id=first["step"],
            )
            return res

    drop_thr = min(0.008, float(grip_range[0]) * 0.6)
    ok_lift, cur, dropped, _ = _stream_pose_path(
        arm, [x, y, lift_z], q, opening=0.0, max_step_m=0.010, settle_steps=4,
        pos_tol=0.020, check_drop=holding, drop_thresh=drop_thr, raise_on_drop=raise_on_drop,
    )
    if not dropped and not ok_lift and lift_z > 0.908:
        ok_lift, cur, dropped, _ = _stream_pose_path(
            arm, [x, y, 0.905], q, opening=0.0, max_step_m=0.010, settle_steps=4,
            pos_tol=0.020, check_drop=holding, drop_thresh=drop_thr, raise_on_drop=raise_on_drop,
        )
    if not dropped:
        _phase("lift", (ok_lift, cur))

    grip = float(cur["robot"][f"{arm}_ee_joint_state"][0])
    res = summary(cur, label=f"pick_{arm}_done", verify_arm=arm, save_verify=True)
    res["ok"] = not dropped
    if dropped:
        res["failed_phase"] = "lift"
        res["reason"] = "grasp_lost"
    res["dropped"] = dropped
    res["requested_target_world"] = res["target_world"] = [round(x, 4), round(y, 4), round(jaw_z, 4)]
    res["grasped_hint"] = float(grip_range[0]) <= grip <= float(grip_range[1])
    jp = cur.get("gripper_readings", {}).get(arm, {}).get("joint_positions_m") or []
    if len(jp) >= 2:
        fdiff = abs(float(jp[0]) - float(jp[1])) * 1000.0
        res["finger_diff_mm"] = round(fdiff, 2)
        res["asymmetric_pinch"] = bool(fdiff > 4.0)
    if (not dropped) and res["grasped_hint"] and held_size_xyz is not None and not (cur.get("held_capsules") or {}).get(arm):
        try:
            att = attach_held_object(arm, kind="box", size_xyz=held_size_xyz, name=held_name or "held_obj")
            res["auto_attached"] = att.get("capsules", [])
        except Exception:
            pass
    if evidence is not None:
        res["grasp_verification"] = evidence
    return res


def pick(
    arm: str, u: float, v: float, *,
    jaw_z: float = 0.79, plane_z: float | None = None, yaw_deg: float = 0.0,
    pitch_deg: float = 0.0, roll_deg: float = 0.0, approach_dz: float = 0.08,
    lift_dz: float = 0.15, pre_open: float = 1.0,
) -> dict:
    """Project head pixel (u, v) onto plane_z and perform pick_world."""
    x, y, _ = project(u, v, jaw_z if plane_z is None else plane_z)
    return pick_world(
        arm, x, y, jaw_z, yaw_deg,
        pitch_deg=pitch_deg, roll_deg=roll_deg, approach_dz=approach_dz, lift_dz=lift_dz, pre_open=pre_open,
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
    min_gap_mm: float = 1.0,
    support_obstacle: str | Sequence[str] | None = None,
    preview_only: bool = False,
) -> dict:
    """Single-batch smooth oriented placement (zero stop-and-go loops): raise -> carry -> descend -> release -> retract.

    Pass ``support_obstacle`` (e.g. ``"white_base"``) when stacking onto a registered obstacle:
    only the held object's capsule may contact ``support_obstacle`` during the final descent/release,
    while gripper fingers, wrist, arm links, and all other obstacles remain strictly collision-checked.
    """
    q = _quat_norm(quat) if quat is not None else orient_quat(yaw_deg, pitch_deg, roll_deg)
    cur = state()
    cur_jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])
    grip_cmd = _opening(cur, arm)
    obs_list = active_obstacles()
    min_obs_clear = max((_obs_xy_rect(o)[4] + 0.02 for o in obs_list), default=0.0)
    desired_carry = (
        min(0.945, float(carry_z))
        if carry_z is not None
        else min(0.945, max(cur_jaw[2], jaw_z + 0.11, min_obs_clear))
    )
    carry_guards = _carry_guards(cur, arm, grip_cmd, watch=(grip_cmd < 0.8), min_gap_mm=min_gap_mm)

    support_ids = [support_obstacle] if isinstance(support_obstacle, str) else [str(s) for s in (support_obstacle or ())]
    table_pairs = [f"{arm}.held.{cap['name'].removeprefix('held.')}/tabletop"
                   for cap in cur["held_capsules"].get(arm, [])]
    contact_guards: dict = {"contact_pairs": table_pairs}
    if support_ids:
        contact_guards["support_ids"] = support_ids
        contact_guards["check_fingers"] = True

    def _build_plan(cz: float, *, fast_transit: bool = False) -> list[dict]:
        legs_xy: list[tuple[float, float]] = []
        if via_xy is not None:
            if len(via_xy) == 2 and isinstance(via_xy[0], (int, float)):
                legs_xy.append((float(via_xy[0]), float(via_xy[1])))
            else:
                legs_xy.extend((float(p[0]), float(p[1])) for p in via_xy)
        else:
            legs_xy.extend(_detour_waypoints(cur_jaw[0], cur_jaw[1], x, y, cz))
        legs_xy.append((x, y))

        transit_space = {"space": "joint"} if fast_transit else {}
        steps: list[dict] = []
        if not fast_transit or cur_jaw[2] < cz - 0.015:
            steps.append({
                "kind": "move_ee", "reference": "jaw", **transit_space,
                arm: {"pose": [*flange_for_jaw([cur_jaw[0], cur_jaw[1], cz], q), *q], "opening": grip_cmd},
                "settle_ticks": 0 if fast_transit else 1, "guards": carry_guards,
            })
        for idx, (wx, wy) in enumerate(legs_xy):
            steps.append({
                "kind": "move_ee", "reference": "jaw", **transit_space,
                arm: {"pose": [*flange_for_jaw([wx, wy, cz], q), *q], "opening": grip_cmd},
                "settle_ticks": (0 if idx < len(legs_xy) - 1 else 1) if fast_transit else (1 if idx < len(legs_xy) - 1 else 2),
                "guards": carry_guards,
            })
        if gentle_dz > 0.005 and cz > jaw_z + gentle_dz + 0.01:
            steps.append({
                "kind": "move_ee", "reference": "jaw",
                arm: {"pose": [*flange_for_jaw([x, y, jaw_z + gentle_dz], q), *q], "opening": grip_cmd},
                "settle_ticks": 1, "guards": carry_guards,
            })
        steps.extend([
            {
                "kind": "move_ee", "reference": "jaw",
                arm: {"pose": [*flange_for_jaw([x, y, jaw_z], q), *q], "opening": grip_cmd},
                "settle_ticks": 2, "guards": {**carry_guards, "max_tcp_step_mm": 8.0, **contact_guards},
            },
            {"kind": "gripper", arm: {"opening": 1.0}, "ticks": 7 if fast_transit else 8, "guards": contact_guards},
            {"kind": "hold", "ticks": 1 if fast_transit else 2, **({"guards": {"check_fingers": True}} if support_ids else {})},
            {
                "kind": "move_ee", "reference": "jaw", **transit_space,
                arm: {"pose": [*flange_for_jaw([x, y, min(0.940, jaw_z + release_lift)], q), *q], "opening": 1.0},
                "settle_ticks": 1 if fast_transit else 2, **({"guards": {"check_fingers": True}} if support_ids else {}),
            },
        ])
        return steps

    plan_guards = {"manipulate": True, "pos_tol_mm": 18, "rot_tol_deg": 10}
    cand_zs = [desired_carry]
    for z_alt in (min(0.905, desired_carry), 0.880, 0.855):
        if z_alt >= max(jaw_z + 0.045, min_obs_clear) - 1e-4 and all(abs(z_alt - c) > 0.008 for c in cand_zs):
            cand_zs.append(z_alt)

    chosen_plan = None
    chosen_pv = None
    chosen_cz = None
    last_stop = None
    for cz in cand_zs:
        for fast_mode in (True, False):
            plan = _build_plan(cz, fast_transit=fast_mode)
            pv = preview(plan, guards=plan_guards)
            if pv["ok"]:
                chosen_plan, chosen_pv, chosen_cz = plan, pv, cz
                break
            last_stop = pv.get("stopped")
        if chosen_plan is not None:
            break

    if preview_only:
        if chosen_pv is not None:
            return {**chosen_pv, "ok": True, "chosen_carry_z": round(float(chosen_cz), 4)}
        return {
            "ok": False,
            "preview_step_cost": 0,
            "reason": (last_stop or {}).get("reason", "ik_unreachable"),
            "stopped": last_stop,
            "tried_carry_zs": [round(float(z), 4) for z in cand_zs],
        }

    if chosen_plan is None or chosen_pv is None:
        reason = (last_stop or {}).get("reason", "ik_unreachable")
        print(f"PLACE_WORLD({arm}) preflight failed: reason={reason} detail={last_stop}", flush=True)
        raise MotionStopped(
            f"place_preflight ({reason}: {last_stop})",
            {**state(), "stopped": last_stop, "stopped_reason": reason},
            reason=reason,
        )

    result = run(chosen_plan, guards=plan_guards, plan_digest=chosen_pv["plan_digest"], observation_id=chosen_pv["observation_id"])
    cur = state()
    if not result["ok"]:
        reason = _stop_reason(result)
        res = summary(cur, label=f"place_world_{arm}_stopped", verify_arm=arm, save_verify=True)
        res.update(ok=False, failed_phase="carry" if reason == "grasp_lost" else "place",
                   reason=reason, dropped=(reason == "grasp_lost"), stopped=result.get("stopped"))
        return res

    res = summary(cur, label=f"place_world_{arm}_done", save_verify=True)
    res["ok"] = True
    res["requested_target_world"] = res["target_world"] = [round(x, 4), round(y, 4), round(jaw_z, 4)]
    return res


def place_at_pixel(
    arm: str, u: float, v: float, jaw_z: float, yaw_deg: float = 0.0, *,
    plane_z: float | None = None, pitch_deg: float = 0.0, roll_deg: float = 0.0,
    carry_z: float | None = None, release_lift: float = 0.12,
) -> dict:
    x, y, _ = project(u, v, jaw_z if plane_z is None else plane_z)
    return place_world(arm, x, y, jaw_z, yaw_deg, pitch_deg=pitch_deg, roll_deg=roll_deg, carry_z=carry_z, release_lift=release_lift)


@_composite
def place_in_bin_world(
    arm: str, tx: float, ty: float, rim_z: float = 0.865, *,
    carry_clearance: float = 0.065, drop_clearance: float = 0.015, lean: bool = True,
    preview_only: bool = False,
) -> dict:
    """Batched transport over rear bin at rim_z, gentle low drop, release, and retract clear.

    Uses 0-step previewed fast joint-space transit for high-clearance carry & retract legs
    (falling back automatically to Cartesian if needed), keeping the final drop slow and Cartesian
    so hard small items settle inside the basket without bouncing out.
    """
    cur = state()
    pose = cur["robot"][f"{arm}_ee_pose"]
    grip_cmd = _opening(cur, arm)
    carry_guards = _carry_guards(cur, arm, grip_cmd, watch=(grip_cmd < 0.8))
    q = _quat_norm(pose[3:])
    if lean:
        a = math.radians(45.0) / 2.0
        q = _quat_norm(quat_mul([math.cos(a), math.sin(a), 0.0, 0.0], q))
    cur_jaw = jaw_center(pose)
    cz = max(cur_jaw[2], rim_z + carry_clearance)
    dz = rim_z + drop_clearance

    def _build_bin_plan(fast_transit: bool) -> list[dict]:
        ts = {"space": "joint"} if fast_transit else {}
        steps: list[dict] = []
        if not fast_transit or cur_jaw[2] < cz - 0.015:
            steps.append({
                "kind": "move_ee", "reference": "jaw", **ts,
                arm: {"pose": [*flange_for_jaw([cur_jaw[0], cur_jaw[1], cz], q), *q], "opening": grip_cmd},
                "settle_ticks": 0 if fast_transit else 1, "guards": carry_guards,
            })
        steps.extend([
            {
                "kind": "move_ee", "reference": "jaw", **ts,
                arm: {"pose": [*flange_for_jaw([tx, ty, cz], q), *q], "opening": grip_cmd},
                "settle_ticks": 1 if fast_transit else 2, "guards": carry_guards,
            },
            {
                "kind": "move_ee", "reference": "jaw",
                arm: {"pose": [*flange_for_jaw([tx, ty, dz], q), *q], "opening": grip_cmd},
                "settle_ticks": 1 if fast_transit else 2, "guards": {**carry_guards, "max_tcp_step_mm": 8.0},
            },
            {"kind": "gripper", arm: {"opening": 1.0}, "ticks": 6 if fast_transit else 8},
            {"kind": "hold", "ticks": 1 if fast_transit else 2},
            {
                "kind": "move_ee", "reference": "jaw", **ts,
                arm: {"pose": [*flange_for_jaw([tx, ty, cz + 0.025], q), *q], "opening": 1.0},
                "settle_ticks": 1 if fast_transit else 2,
            },
        ])
        return steps

    plan_guards = {"manipulate": True, "pos_tol_mm": 20, "rot_tol_deg": 12}
    chosen_plan = None
    chosen_pv = None
    for fast_mode in (True, False):
        cand = _build_bin_plan(fast_mode)
        pv = preview(cand, guards=plan_guards)
        if pv["ok"]:
            chosen_plan, chosen_pv = cand, pv
            break
    if preview_only:
        if chosen_pv is not None:
            return {**chosen_pv, "ok": True, "requested_target_world": [round(tx, 4), round(ty, 4), round(rim_z, 4)]}
        return {**pv, "ok": False, "requested_target_world": [round(tx, 4), round(ty, 4), round(rim_z, 4)]}
    if chosen_plan is None:
        raise MotionStopped("place_in_bin", {**cur, "stopped": pv.get("stopped")}, reason=_stop_reason(pv))
    res_run = run(chosen_plan, guards=plan_guards, plan_digest=chosen_pv["plan_digest"], observation_id=chosen_pv["observation_id"])
    cur = state()
    if not res_run["ok"]:
        raise MotionStopped("place_in_bin", {**cur, "stopped": res_run.get("stopped")}, reason=_stop_reason(res_run))
    res = summary(cur, label=f"place_{arm}_done", save_verify=True)
    res["ok"] = True
    res["requested_target_world"] = res["target_world"] = [round(tx, 4), round(ty, 4), round(rim_z, 4)]
    return res


def place_in_bin(
    arm: str, u: float, v: float, rim_z: float = 0.865, *,
    carry_clearance: float = 0.065, drop_clearance: float = 0.035, lean: bool = True,
) -> dict:
    tx, ty, _ = project(u, v, rim_z)
    return place_in_bin_world(arm, tx, ty, rim_z=rim_z, carry_clearance=carry_clearance, drop_clearance=drop_clearance, lean=lean)


def stage_drop(arm: str, x: float = 0.0, y: float = -0.16, jaw_z: float = 0.795, yaw_deg: float = 0.0) -> dict:
    return place_world(arm, x, y, jaw_z, yaw_deg, carry_z=max(0.94, jaw_z + 0.14), release_lift=0.12)


@_composite
def pull_closer(
    arm: str, obj_xy: Sequence[float], pull_dist: float = 0.12, *,
    obj_z: float | None = None, behind_m: float = 0.060, tilt_deg: float = 28.0,
) -> dict:
    """Non-prehensile fallback: hook behind a far object and drag it closer in one smooth stroke."""
    ox, oy = float(obj_xy[0]), float(obj_xy[1])
    sx, sy = float(HOME_ROBOT[f"{arm}_ee_pose"][0]), float(HOME_ROBOT[f"{arm}_ee_pose"][1]) - 0.10
    vx, vy = ox - sx, oy - sy
    vnorm = math.hypot(vx, vy)
    ux, uy = (vx / vnorm, vy / vnorm) if vnorm > 1e-4 else (0.0, 1.0)
    start_x, start_y = ox + float(behind_m) * ux, oy + float(behind_m) * uy
    end_x, end_y = ox - float(pull_dist) * ux, oy - float(pull_dist) * uy

    q_base = down_quat(math.degrees(math.atan2(ux, -uy)))
    q = q_base
    z_drag = float(obj_z) if obj_z is not None else float(TABLE_Z) + 0.030
    for extra_t, b_scale in ((0.0, 1.0), (10.0, 1.0), (16.0, 0.75), (22.0, 0.55)):
        tr = math.radians(float(tilt_deg) + extra_t) * 0.5
        q_try = _quat_norm(quat_mul([math.cos(tr), math.sin(tr) * uy, -math.sin(tr) * ux, 0.0], q_base))
        sx_t, sy_t = ox + float(behind_m) * b_scale * ux, oy + float(behind_m) * b_scale * uy
        if KIN is None or KIN.solve_ik_jaw(arm, [sx_t, sy_t, z_drag], q_try, pos_tol=0.006, ori_tol_deg=3.0, multi_start=True)["ok"]:
            q, start_x, start_y = q_try, sx_t, sy_t
            break

    hover_z = min(0.935, z_drag + 0.10)
    plan = [
        {"kind": "gripper", arm: {"opening": 0.0}, "ticks": 6},
        {"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw([start_x, start_y, hover_z], q), *q], "opening": 0.0}, "settle_ticks": 1},
        {"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw([start_x, start_y, z_drag], q), *q], "opening": 0.0}, "settle_ticks": 1},
        {"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw([end_x, end_y, z_drag], q), *q], "opening": 0.0}, "settle_ticks": 2},
        {"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw([end_x, end_y, hover_z], q), *q], "opening": 1.0}, "settle_ticks": 2},
    ]
    res_run = run(plan, guards={"manipulate": True, "pos_tol_mm": 22, "rot_tol_deg": 12})
    cur = state()
    if not res_run["ok"]:
        raise MotionStopped("pull_closer", {**cur, "stopped": res_run.get("stopped")}, reason=_stop_reason(res_run))
    res = summary(cur, label=f"pull_closer_{arm}", verify_arm=arm, save_verify=True)
    res["ok"] = True
    res["estimated_new_xy"] = [round(end_x, 4), round(end_y, 4)]
    return res


@_composite
def table_regrasp(
    arm: str, obj_z: float, target_yaw_deg: float = 0.0, *,
    stage_xy: Sequence[float] | None = None, new_arm: str | None = None,
    symmetry: str = "fixed", grip_range: tuple[float, float] = (0.014, 0.96),
) -> dict:
    """Tabletop staging re-grasp for >120 deg turns or cross-workspace left<->right handoffs."""
    dst_arm = new_arm or arm
    if stage_xy is not None:
        sx, sy = float(stage_xy[0]), float(stage_xy[1])
    else:
        obs_list = active_obstacles()
        candidates = [(0.0, -0.17), (0.0, -0.22), (-0.08 if dst_arm == "left" else 0.08, -0.17), (0.0, -0.12)]
        sx, sy = next(((cx, cy) for cx, cy in candidates if not any(_point_in_obs(cx, cy, o) for o in obs_list)), candidates[0])

    cur_q = _quat_norm(state()["robot"][f"{arm}_ee_pose"][3:])
    pl = place_world(arm, sx, sy, float(obj_z), quat=cur_q, carry_z=min(0.935, max(float(obj_z) + 0.11, TABLE_Z + 0.13)), release_lift=0.085)
    stage = {"stage_xy": [round(sx, 4), round(sy, 4)], "handed_off": False}
    if not pl.get("ok"):
        return {**pl, **stage}
    if dst_arm != arm:
        parked = park(arm)
        if not parked.get("ok"):
            return {**parked, **stage, "failed_phase": "park_donor"}

    ik_plan = solve_best_grasp_ik(dst_arm, [sx, sy, float(obj_z)], symmetry=symmetry, base_yaw_deg=float(target_yaw_deg), tilt_range_deg=(0.0, 12.0, 22.0))
    q_pick = ik_plan["quat"] if ik_plan.get("ok") else down_quat(float(target_yaw_deg))
    pick_res = pick_world(dst_arm, sx, sy, jaw_z=float(obj_z), quat=q_pick, grip_range=grip_range, verify_lift=True, retry_on_slip=1)
    gap = _measured_grasp_gap(state(), dst_arm)
    received = bool(pick_res.get("ok") and pick_res.get("grasped_hint") and gap and 1.0 <= gap <= 86.0)
    if pick_res.get("ok") and not received:
        pick_res.update(ok=False, failed_phase="verify_receiver", reason="receiver_grasp_unverified",
                        physical_state="unknown", next_allowed="inspect_current_views")
    return {**pick_res, **stage, "receiver_gap_mm": gap, "handed_off": dst_arm != arm and received}


# ---------------------------------------------------------------------------
# In-hand reorientation & mid-air bimanual handoff
# ---------------------------------------------------------------------------

@_composite
def reorient_in_hand(
    arm: str, target_quat: Sequence[float], *,
    target_jaw_xyz: Sequence[float] | None = None,
    step_deg: float = 16.0, step_m: float = 0.020, opening: float | None = None,
) -> dict:
    """Smooth continuous SE(3) wrist reorientation while holding an object."""
    cur = state()
    cur_pose = cur["robot"][f"{arm}_ee_pose"]
    cur_jaw = jaw_center(cur_pose)
    cur_q = _quat_norm(cur_pose[3:])
    goal_q = _quat_norm(target_quat)
    goal_jaw = [float(v) for v in target_jaw_xyz] if target_jaw_xyz is not None else list(cur_jaw)
    gap = _measured_grasp_gap(cur, arm)
    if gap == 0:
        return {**summary(cur, label=f"reorient_{arm}_empty", verify_arm=arm, save_verify=False),
                "ok": False, "failed_phase": "grasp_check", "reason": "grasp_lost", "dropped": True}
    holding = gap > 0 if gap is not None else float(cur["robot"][f"{arm}_ee_joint_state"][0]) >= 0.014

    def _seg(j_end, q_end, phase_name):
        nonlocal cur
        ok, cur, dropped, err = _stream_pose_path(
            arm, j_end, q_end, opening=opening,
            max_step_m=min(step_m, 0.012), max_step_deg=min(step_deg, 8.5),
            settle_steps=5, pos_tol=0.016, ori_tol=0.994, check_drop=holding,
        )
        return (False, phase_name, "grasp_lost") if dropped else (ok, phase_name, err)

    cur_x = rotate_vec(cur_q, [1.0, 0.0, 0.0])
    goal_x = rotate_vec(goal_q, [1.0, 0.0, 0.0])
    goal_z = rotate_vec(goal_q, [0.0, 0.0, 1.0])
    if cur_x[2] < -0.82 and abs(goal_x[2]) < 0.35 and abs(goal_z[2]) > 0.85:
        ay = math.degrees(math.atan2(-goal_x[0], goal_x[1]))
        align_yaw = ay if goal_z[2] > 0 else (((ay + 360.0) % 360.0) - 180.0)
        mid_jaw = [0.5 * (cur_jaw[0] + goal_jaw[0]), 0.5 * (cur_jaw[1] + goal_jaw[1]), min(0.95, max(cur_jaw[2], goal_jaw[2], TABLE_Z + 0.16))]
        for j_t, q_t, ph_name in ((mid_jaw, down_quat(align_yaw), "axial_yaw_align"), (goal_jaw, goal_q, "pitch_up")):
            ok_s, ph, err = _seg(j_t, q_t, ph_name)
            if not ok_s:
                res = summary(cur, label=f"reorient_{arm}_failed", verify_arm=arm, save_verify=True)
                res.update(ok=False, failed_phase=ph, reason=err, dropped=(err == "grasp_lost"))
                return res
    else:
        ok_s, ph, err = _seg(goal_jaw, goal_q, "reorient")
        if not ok_s:
            res = summary(cur, label=f"reorient_{arm}_failed", verify_arm=arm, save_verify=True)
            res.update(ok=False, failed_phase=ph, reason=err, dropped=(err == "grasp_lost"))
            return res

    res = summary(cur, label=f"reorient_{arm}_done", verify_arm=arm, save_verify=True)
    res.update(ok=True, dropped=False, final_quat=[round(v, 4) for v in cur["robot"][f"{arm}_ee_pose"][3:]])
    return res


def _upright_goal(arm, cur_jaw, target_xy, flip_top, height_z):
    ref_xy = [float(target_xy[0]), float(target_xy[1])] if target_xy is not None else [cur_jaw[0], cur_jaw[1]]
    ay = radial_approach_yaw(arm, ref_xy)
    roll = 180.0 if flip_top else 0.0
    sx, sy = float(HOME_ROBOT[f"{arm}_ee_pose"][0]), float(HOME_ROBOT[f"{arm}_ee_pose"][1])
    goal_jaw = [
        max(-0.38, min(0.38, 0.55 * cur_jaw[0] + 0.45 * sx)),
        max(-0.24, min(0.08, 0.65 * cur_jaw[1] + 0.35 * (sy + 0.20))),
        min(0.96, max(TABLE_Z + 0.16, float(height_z))),
    ]
    q_goal = side_quat(ay, roll_deg=roll)
    return goal_jaw, q_goal, ay, roll


@_composite
def stand_upright(arm: str, *, target_xy: Sequence[float] | None = None, flip_top: bool = False, height_z: float = 0.94) -> dict:
    """Stand a horizontally held elongated object strictly upright (+Z) with shoulder-radial side_quat."""
    cur = state()
    cur_pose = cur["robot"][f"{arm}_ee_pose"]
    cur_jaw = jaw_center(cur_pose)
    # Require safe vertical clearance above tabletop before rotating a held elongated object!
    if _opening(cur, arm) < 0.8 and float(cur_jaw[2]) < TABLE_Z + 0.130:
        lift_z = min(0.95, max(TABLE_Z + 0.145, float(cur_jaw[2]) + 0.06))
        ok_l, cur_l, drop_l, err_l = _stream_pose_path(
            arm, [cur_jaw[0], cur_jaw[1], lift_z], _quat_norm(cur_pose[3:]),
            opening=None, max_step_m=0.015, settle_steps=2, pos_tol=0.016, check_drop=True,
        )
        if drop_l or not ok_l:
            res = summary(cur_l, label=f"stand_upright_{arm}_prelift_failed", verify_arm=arm, save_verify=False)
            res.update(ok=False, dropped=bool(drop_l), failed_phase="prelift", reason=err_l or "prelift_failed")
            return res
        cur = cur_l
        cur_jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])

    goal_jaw, q_goal, ay, roll = _upright_goal(arm, cur_jaw, target_xy, flip_top, height_z)
    # Try single fast joint-space uprighting only when previewed jaw stays well clear of tabletop (>= TABLE_Z + 0.125 m)
    pv_fast = move_arm_mode(arm, goal_jaw, quat_wxyz=q_goal, motion_mode="fast_joint", settle_steps=2, preview_only=True)
    pts_fast = (pv_fast.get("waypoints_3d") or {}).get(arm) or []
    fast_clear = (not pts_fast) or min(float(pt[2]) for pt in pts_fast) >= TABLE_Z + 0.125
    if pv_fast.get("ok") and pv_fast.get("space") == "joint" and fast_clear and not pv_fast.get("low_lift_fast_joint_guarded"):
        ok_f, cur_f, drop_f, err_f = move_arm_mode(arm, goal_jaw, quat_wxyz=q_goal, motion_mode="fast_joint", settle_steps=2, check_drop=True)
        if ok_f or drop_f:
            res = summary(cur_f, label=f"stand_upright_{arm}_{'grasp_alarm' if drop_f else 'done'}", verify_arm=arm, save_verify=False)
            res.update(ok=bool(ok_f and not drop_f), dropped=bool(drop_f), reason=err_f, approach_yaw_deg=ay, roll_deg=roll)
            return res
    res = reorient_in_hand(arm, q_goal, target_jaw_xyz=goal_jaw)
    res.update(approach_yaw_deg=ay, roll_deg=roll)
    return res


@_composite
@_operation_budget
def pick_and_stand_upright(
    arm: str, x: float, y: float, jaw_z: float, top_dir_xy: Sequence[float], *,
    target_xy: Sequence[float] | None = None, lift_dz: float = 0.125,
    pre_open: float = 1.0, min_grip: float = 0.04, upright_z: float = 0.94,
    deadline_step: int | None = None, min_reserve_steps: int = 40, attempt_id: str | None = None,
    length_m: float = 0.11, bottom_below_jaw_m: float = 0.062, tube_radius_m: float = 0.014,
) -> dict:
    """Pick a horizontal elongated object aligned with top_dir_xy and stand it upright in one call."""
    pick_yaw = grasp_yaw_for_top_dir(top_dir_xy)
    pick_limits = {}
    if deadline_step is not None:
        # Check the nominal pick, lift and turn together before spending steps on approach.
        # Adaptive transit, slip retries and measured post-grasp motion share the hard guard.
        cur = state()
        q = down_quat(pick_yaw)
        hover = [x, y, min(.920, max(jaw_z + .08, TABLE_Z + .095))]
        lift = [x, y, min(.940, max(jaw_z + lift_dz, TABLE_Z + .145))]
        goal, turn_q, _, _ = _upright_goal(arm, lift, target_xy, False, upright_z)
        def move(xyz, quat, opening, space):
            return {"kind": "move_ee", "space": space, "reference": "jaw", "settle_ticks": 2,
                    arm: {"pose": [*flange_for_jaw(xyz, quat), *quat], "opening": opening}}
        grasp = _grasp_plan(arm, [x, y, jaw_z], q, before=cur, opening=pre_open,
                            progressive=True, verify=True, expect_gap_mm=(1., 86.))
        b = max(.015, bottom_below_jaw_m)
        payload = {arm: [{"name": "tube", "p0_local": [0., 0., -b],
                          "p1_local": [0., 0., max(.015, length_m - b)], "radius_m": tube_radius_m}]}
        carry_guards = {"held_capsules": payload}
        grasp[-1]["guards"].update(carry_guards)
        plan = [move(hover, q, pre_open, "joint"), *grasp,
                {**move(lift, q, 0., "cartesian"), "guards": carry_guards},
                {**move(goal, turn_q, 0., "joint"), "guards": carry_guards}]
        checked = preview(plan, guards={"manipulate": True})
        if not checked["ok"]:
            return {**summary(cur, label=f"pick_upright_{arm}_preflight"),
                    "ok": False, "failed_phase": "pick_upright_preflight", "reason": _stop_reason(checked),
                    "stopped": checked.get("stopped"), "deadline_step": deadline_step, "stood_upright": False}
        pick_limits["deadline_step"] = deadline_step - checked["segment_costs"][-1]
    with motion_guards(**pick_limits):
        p_res = pick_world(arm, x, y, jaw_z, pick_yaw, lift_dz=lift_dz, pre_open=pre_open, grip_range=(min_grip, 0.96))
    if not p_res.get("ok") or not p_res.get("grasped_hint"):
        return {**p_res, "ok": False, "stood_upright": False}
    attach_held_object(arm, kind="tube", length_m=length_m, bottom_below_jaw_m=bottom_below_jaw_m, radius_m=tube_radius_m)
    u_res = stand_upright(arm, target_xy=target_xy, flip_top=False, height_z=upright_z)
    u_res["pick_yaw_deg"] = pick_yaw
    u_res["stood_upright"] = bool(u_res.get("ok"))
    u_res["grasped_hint"] = None if u_res.get("grasp_alarm") else bool(u_res.get("ok"))
    return u_res


def _handoff_move(
    arm: str,
    waypoint: dict,
    *,
    opening: float | None = None,
    guards: dict | None = None,
    default_space: str = "cartesian",
    settle_ticks: int = 1,
) -> dict:
    quat = _quat_norm(waypoint["quat"])
    target: dict = {"pose": [*flange_for_jaw(waypoint["jaw"], quat), *quat]}
    if opening is not None:
        target["opening"] = float(opening)
    return {
        "kind": "move_ee", "reference": "jaw", "space": waypoint.get("space", default_space),
        arm: target, "settle_ticks": int(waypoint.get("settle_ticks", settle_ticks)), "guards": guards or {},
    }


def check_direct_carry(
    target_arm: str,
    pick_jaw_xyz: Sequence[float],
    pick_yaw_deg: float,
    entry_jaw_xyz: Sequence[float],
    seat_jaw_xyz: Sequence[float],
    slot_yaw_deg: float,
    *,
    tilt_candidates_deg: Sequence[float] = (0.0, 14.0, 24.0),
    exclude_ids: Sequence[str] = (),
) -> dict:
    """Screen sampled pick/lift and slot poses at zero steps. Preview the connecting motions separately."""
    if KIN is None:
        return {"direct_ok": False, "arm": target_arm, "reason": "kinematics_unavailable", "path_verified": False}
    cur = state()
    q_cur = np.asarray(cur["robot"][f"{target_arm}_arm_joint_state"], dtype=float)
    obs_all = active_obstacles()
    obs_pick = [o for o in obs_all if (o.get("id") or o.get("name")) not in set(exclude_ids)]
    obs_seat = [o for o in obs_pick if (o.get("id") or o.get("name")) != "toaster"]
    px, py, pz = float(pick_jaw_xyz[0]), float(pick_jaw_xyz[1]), float(pick_jaw_xyz[2])
    ex, ey, ez = float(entry_jaw_xyz[0]), float(entry_jaw_xyz[1]), float(entry_jaw_xyz[2])
    sx, sy, sz = float(seat_jaw_xyz[0]), float(seat_jaw_xyz[1]), float(seat_jaw_xyz[2])

    # 1) Pick pose (try both yaw and yaw+180 deg, plus small radial tilt if needed)
    sx0 = float(HOME_ROBOT[f"{target_arm}_ee_pose"][0])
    sy0 = float(HOME_ROBOT[f"{target_arm}_ee_pose"][1]) - 0.10
    vx, vy = px - sx0, py - sy0
    vnorm = math.hypot(vx, vy)
    ux, uy = (vx / vnorm, vy / vnorm) if vnorm > 1e-4 else (0.0, 1.0)
    pick_best = None
    for tilt in tilt_candidates_deg:
        for yaw in (float(pick_yaw_deg), float(pick_yaw_deg) + 180.0):
            if abs(float(tilt)) > 1e-3:
                q_p = _quat_norm(quat_mul(_axis_angle_quat((uy, -ux, 0.0), float(tilt)), down_quat(yaw)))
            else:
                q_p = down_quat(yaw)
            ik = KIN.solve_ik_jaw(target_arm, [px, py, pz], q_p, q_init=q_cur, pos_tol=0.005, ori_tol_deg=2.5, multi_start=True)
            if not ik["ok"]:
                continue
            col = KIN.check_arm_collision(target_arm, ik["q"], obs_pick, ignore_links=("gripper",))
            if col["colliding"]:
                continue
            ik_lift = KIN.solve_ik_jaw(target_arm, [px, py, max(pz + 0.08, min(0.98, ez - 0.02))], q_p, q_init=ik["q"], pos_tol=0.006, ori_tol_deg=3.0, multi_start=True)
            if not ik_lift["ok"]:
                continue
            if KIN.check_arm_collision(target_arm, ik_lift["q"], obs_pick, ignore_links=("gripper",))["colliding"]:
                continue
            score = float(ik["j6_margin_deg"]) - 0.5 * abs(float(tilt)) + 50.0 * float(col["min_clearance_m"])
            if pick_best is None or score > pick_best["score"]:
                pick_best = {"q": ik["q"], "quat": q_p, "yaw_deg": yaw, "tilt_deg": float(tilt), "score": score}
        if pick_best is not None and abs(float(tilt)) < 1e-3:
            break
    if pick_best is None:
        return {"direct_ok": False, "arm": target_arm, "reason": "no_sampled_pick_pose",
                "path_verified": False}

    # 2) Entry & seat poses (try both slot_yaw and slot_yaw+180 deg to keep wrist_camera clear of toaster!)
    slot_best = None
    for syaw in (float(slot_yaw_deg), float(slot_yaw_deg) + 180.0):
        q_s = down_quat(syaw)
        ik_e = KIN.solve_ik_jaw(target_arm, [ex, ey, ez], q_s, q_init=pick_best["q"], pos_tol=0.005, ori_tol_deg=2.5, multi_start=True)
        if not ik_e["ok"]:
            continue
        col_e = KIN.check_arm_collision(target_arm, ik_e["q"], obs_pick, ignore_links=("gripper",))
        if col_e["colliding"]:
            continue
        ik_s = KIN.solve_ik_jaw(target_arm, [sx, sy, sz], q_s, q_init=ik_e["q"], pos_tol=0.005, ori_tol_deg=2.5, multi_start=True)
        if not ik_s["ok"]:
            continue
        col_s = KIN.check_arm_collision(target_arm, ik_s["q"], obs_seat, ignore_links=("gripper",))
        if col_s["colliding"]:
            continue
        # Also verify wrist_camera stays clear of toaster body at seat!
        col_cam = KIN.check_arm_collision(target_arm, ik_s["q"], obs_pick, ignore_links=("gripper",))
        score = float(ik_s["j6_margin_deg"]) + 100.0 * float(col_cam["min_clearance_m"]) - (50.0 if col_cam["colliding"] else 0.0)
        if slot_best is None or score > slot_best["score"]:
            slot_best = {
                "quat": q_s, "yaw_deg": syaw, "entry_q": ik_e["q"], "seat_q": ik_s["q"],
                "cam_clear_m": round(float(col_cam["min_clearance_m"]), 4), "score": score,
            }
    if slot_best is None:
        return {"direct_ok": False, "arm": target_arm, "reason": "no_sampled_slot_pose",
                "path_verified": False}

    return {
        "direct_ok": True,
        "path_verified": False,
        "arm": target_arm,
        "pick_quat": pick_best["quat"],
        "pick_yaw_deg": pick_best["yaw_deg"],
        "pick_tilt_deg": pick_best["tilt_deg"],
        "slot_quat": slot_best["quat"],
        "slot_yaw_deg": slot_best["yaw_deg"],
        "slot_cam_clearance_m": slot_best["cam_clear_m"],
        "reason": "ok",
    }


def generate_handoff_candidates(
    donor: str,
    entry_jaw_xyz: Sequence[float],
    slot_yaw_deg: float,
    *,
    donor_jaw_xyz: Sequence[float] | None = None,
    donor_quat: Sequence[float] | None = None,
    receiver_dz: float = -0.055,
    max_candidates: int = 18,
) -> list[dict]:
    """Zero-step IK-prefiltered mid-air handoff candidate generator for plan_handoff(donor, candidates)."""
    receiver = "right" if donor == "left" else "left"
    cur = state()
    d_pose = cur["robot"][f"{donor}_ee_pose"]
    d_jaw0 = jaw_center(d_pose) if donor_jaw_xyz is None else [float(v) for v in donor_jaw_xyz]
    d_q_init = np.asarray(cur["robot"][f"{donor}_arm_joint_state"], dtype=float)
    r_q_init = np.asarray(cur["robot"][f"{receiver}_arm_joint_state"], dtype=float)
    obs_list = active_obstacles()
    ex, ey, ez = float(entry_jaw_xyz[0]), float(entry_jaw_xyz[1]), float(entry_jaw_xyz[2])

    # Choose best receiver entry orientation (slot_yaw or slot_yaw+180)
    entry_quats = [down_quat(float(slot_yaw_deg)), down_quat(float(slot_yaw_deg) + 180.0)]
    if KIN is not None:
        scored_eq = []
        for eq in entry_quats:
            ik_e = KIN.solve_ik_jaw(receiver, [ex, ey, ez], eq, q_init=r_q_init, pos_tol=0.006, ori_tol_deg=3.0, multi_start=True)
            if ik_e["ok"]:
                col_e = KIN.check_arm_collision(receiver, ik_e["q"], obs_list, ignore_links=("gripper",))
                if not col_e["colliding"]:
                    scored_eq.append((float(col_e["min_clearance_m"]) + 0.001 * float(ik_e["j6_margin_deg"]), eq))
        if scored_eq:
            scored_eq.sort(key=lambda item: item[0], reverse=True)
            entry_quats = [eq for _, eq in scored_eq]
    entry_q = entry_quats[0]

    # Candidate transfer zones in shared center workspace (favoring donor side slightly for reach)
    sign = -1.0 if donor == "left" else 1.0
    xs = [sign * 0.06, 0.0, sign * 0.11]
    ys = [-0.15, -0.20]
    zs = [1.005, 0.975]
    yaws = [float(slot_yaw_deg), 15.0 * -sign] if donor_quat is None else [0.0]

    cands: list[tuple[float, dict]] = []
    for hx in xs:
        for hy in ys:
            for hz in zs:
                for yaw in yaws:
                    if len(cands) >= max(8, int(max_candidates) * 2):
                        break
                    dq = _quat_norm(donor_quat) if donor_quat is not None else down_quat(yaw)
                    # Receiver approaches horizontally from receiver shoulder radial direction with jaws aligned to slice thickness
                    r_yaw = radial_approach_yaw(receiver, (hx, hy))
                    for roll in (0.0, 180.0):
                        rq = side_quat(r_yaw, roll_deg=roll)
                        rx, ry, rz = hx, hy, hz + float(receiver_dz)
                        if KIN is not None:
                            ik_d = KIN.solve_ik_jaw(donor, [hx, hy, hz], dq, q_init=d_q_init, pos_tol=0.006, ori_tol_deg=3.0, max_iters=25, multi_start=True)
                            if not ik_d["ok"]:
                                continue
                            ik_r = KIN.solve_ik_jaw(receiver, [rx, ry, rz], rq, q_init=r_q_init, pos_tol=0.006, ori_tol_deg=3.0, max_iters=25, multi_start=True)
                            if not ik_r["ok"]:
                                continue
                            if KIN.check_arm_collision(donor, ik_d["q"], obs_list, ignore_links=("gripper",))["colliding"]:
                                continue
                            if KIN.check_arm_collision(receiver, ik_r["q"], obs_list, ignore_links=("gripper",))["colliding"]:
                                continue
                            score = (
                                min(float(ik_d["j6_margin_deg"]), float(ik_r["j6_margin_deg"]))
                                - 25.0 * math.hypot(hx - d_jaw0[0], hy - d_jaw0[1])
                            )
                        else:
                            score = -math.hypot(hx - d_jaw0[0], hy - d_jaw0[1])
                        cands.append((score, {
                            "donor": {"jaw": [round(hx, 4), round(hy, 4), round(hz, 4)], "quat": dq},
                            "receiver": {"jaw": [round(rx, 4), round(ry, 4), round(rz, 4)], "quat": rq},
                            "entry": {"jaw": [round(ex, 4), round(ey, 4), round(ez, 4)], "quat": entry_q},
                        }))
                        break
    cands.sort(key=lambda item: item[0], reverse=True)
    return [c for _, c in cands[:max(1, int(max_candidates))]]


def plan_handoff(
    donor: str,
    candidates: Sequence[dict],
    *,
    pre_open: float = 0.40,
    expected_gap_mm: tuple[float, float] = (6.0, 23.0),
    approach_m: float = 0.055,
    lift_m: float = 0.045,
    annotate: bool = False,
) -> dict:
    """Zero-step preview of full mid-air handoff (donor carry + receiver approach/close + release + lift + entry)."""
    if donor not in ("left", "right"):
        raise ValueError("Choose 'left' or 'right' as donor")
    if not 0.02 <= approach_m <= 0.15 or not 0.02 <= lift_m <= 0.20:
        raise ValueError("Invalid handoff approach or lift distance")
    receiver = "right" if donor == "left" else "left"
    cur = observe()
    donor_gap = _measured_grasp_gap(cur, donor)
    if not donor_gap:
        return {"ok": False, "reason": "donor_grasp_unverified", "step_cost": 0}
    donor_open = _opening(cur, donor)
    donor_band = _carry_guards(cur, donor, donor_open, min_gap_mm=1.0)["keep_gap_mm"][donor]
    receiver_band = [float(expected_gap_mm[0]), float(expected_gap_mm[1])]
    both_hold = {donor: donor_band, receiver: receiver_band}
    global_guards = {
        **_GUARDS.get(), "manipulate": True, "pos_tol_mm": 14, "rot_tol_deg": 9,
        "abort_on_stall": True, "max_track_err_mm": 45,
    }
    donor_hold = {"keep_gap_mm": {donor: donor_band}}
    donor_carry = {**donor_hold, "max_tcp_step_mm": 15.0}
    receiver_carry = {"keep_gap_mm": {receiver: receiver_band}, "max_tcp_step_mm": 15.0}

    failures = []
    for index, candidate in enumerate(candidates):
        staging, grasp, entry = candidate["donor"], candidate["receiver"], candidate["entry"]
        donor_quat = _quat_norm(staging["quat"])
        recv_quat = _quat_norm(grasp["quat"])
        forward = np.asarray(rotate_vec(recv_quat, (1.0, 0.0, 0.0)))
        grasp_xyz = np.asarray(grasp["jaw"], dtype=float)
        pre = candidate.get("receiver_pre", {"jaw": (grasp_xyz - approach_m * forward).tolist(), "quat": recv_quat, "space": "joint"})
        donor_exit = (np.asarray(staging["jaw"], dtype=float) - 0.075 * np.asarray(rotate_vec(donor_quat, (1.0, 0.0, 0.0)))).tolist()
        recv_lift = {"jaw": (grasp_xyz + [0.0, 0.0, lift_m]).tolist(), "quat": recv_quat}
        prefix = [
            *(_handoff_move(receiver, wp, opening=pre_open, guards=donor_hold, default_space="joint", settle_ticks=1) for wp in candidate.get("receiver_staging", ())),
            *(_handoff_move(donor, wp, opening=donor_open, guards=donor_carry, settle_ticks=1) for wp in candidate.get("donor_via", ())),
            _handoff_move(donor, staging, opening=donor_open, guards=donor_carry, settle_ticks=2),
            *(_handoff_move(receiver, wp, opening=pre_open, guards=donor_hold, default_space="joint", settle_ticks=1) for wp in candidate.get("receiver_via", ())),
            _handoff_move(receiver, pre, opening=pre_open, guards={**donor_hold, "handover": True}, default_space="joint", settle_ticks=1),
            _handoff_move(receiver, grasp, opening=pre_open, guards={**donor_hold, "handover": True}, settle_ticks=2),
            {"kind": "gripper", receiver: {"opening": 0.0}, "ticks": 6,
             "guards": {**donor_hold, "handover": True, "expect_gap_mm": {receiver: receiver_band}}},
        ]
        suffix = [
            {"kind": "gripper", donor: {"opening": 1.0}, "ticks": 6,
             "guards": {"handover": True, "keep_gap_mm": {receiver: receiver_band}}},
            _handoff_move(donor, {"jaw": donor_exit, "quat": donor_quat}, opening=1.0, guards={**receiver_carry, "handover": True}, default_space="joint", settle_ticks=1),
            _handoff_move(receiver, recv_lift, opening=0.0, guards={**receiver_carry, "handover": True}, settle_ticks=1),
            *(_handoff_move(receiver, wp, opening=0.0, guards=receiver_carry, settle_ticks=1) for wp in candidate.get("entry_via", ())),
            _handoff_move(receiver, entry, opening=0.0, guards={**candidate.get("entry_guards", {}), **receiver_carry}, settle_ticks=2),
        ]
        plan = [*prefix, *suffix]
        checked = preview(plan, guards=global_guards)
        if checked.get("observation_id", cur["observation_id"]) != cur["observation_id"]:
            return {"ok": False, "reason": "handoff_observation_changed", "step_cost": 0}
        if checked["ok"]:
            out = {
                **checked, "steps": plan, "guards": global_guards, "stop_after": len(prefix),
                "candidate": index, "donor": donor, "receiver": receiver, "grasp_bands_mm": both_hold,
            }
            if annotate and _perception_ready():
                out["overlay_images"] = _pt.annotate_3d_on_cameras(
                    cur, checked.get("waypoints_3d"), _pt.scene(),
                    targets={"handoff": grasp["jaw"], "entry": entry["jaw"]}, out_prefix="handoff_preview",
                )
            return out
        failure = checked.get("stopped") or {}
        at = failure.get("at_step")
        phases = (
            ["receiver_staging"] * len(candidate.get("receiver_staging", ()))
            + ["donor_carry"] * (1 + len(candidate.get("donor_via", ())))
            + ["receiver_approach"] * (1 + len(candidate.get("receiver_via", ())))
            + ["receiver_contact", "receiver_close", "donor_release", "donor_retreat", "receiver_lift"]
            + ["receiver_entry"] * (1 + len(candidate.get("entry_via", ())))
        )
        phase = phases[at] if at is not None and 0 <= at < len(phases) else "preflight"
        failures.append({"candidate": index, "phase": phase, **failure})
    return {"ok": False, "reason": "no_safe_handoff", "step_cost": 0, "candidates": failures}


def execute_handoff(plan: dict) -> dict:
    """Execute the checked handoff prefix, pausing with both grippers closed for visual confirmation."""
    if not plan.get("ok"):
        return plan
    result = run(
        plan["steps"], guards=plan["guards"], plan_digest=plan["plan_digest"],
        observation_id=plan["observation_id"], stop_after=plan["stop_after"],
        show=["top", "left_wrist", "right_wrist"],
    )
    result["donor_released"] = False
    if result["ok"]:
        result["handoff_plan"] = plan
    return result


def finish_handoff(engagement: dict, *, entry: dict | None = None) -> dict:
    """Re-verify both grips from live state, re-preview suffix, and complete release, lift, and slot entry."""
    if not engagement.get("ok") or "handoff_plan" not in engagement:
        return {"ok": False, "reason": "handoff_not_engaged", "step_cost": 0}
    plan = engagement["handoff_plan"]
    cur = observe()
    if cur["observation_id"] != engagement["observation_id"]:
        return {"ok": False, "reason": "handoff_observation_changed", "step_cost": 0}
    for arm, (lo, hi) in plan["grasp_bands_mm"].items():
        gap = _measured_grasp_gap(cur, arm)
        if gap is None or not lo <= gap <= hi:
            return {"ok": False, "reason": "grasp_lost", "arm": arm, "gap_mm": gap, "step_cost": 0}
    steps = list(plan["steps"][plan["stop_after"]:])
    if entry is not None:
        steps[-1] = _handoff_move(plan["receiver"], entry, opening=0.0, guards=steps[-1]["guards"])
    checked = preview(steps, guards=plan["guards"])
    if checked["observation_id"] != cur["observation_id"]:
        return {"ok": False, "reason": "handoff_observation_changed", "step_cost": 0}
    if not checked["ok"]:
        return {**checked, "donor_released": False}
    result = run(steps, guards=plan["guards"], plan_digest=checked["plan_digest"],
                 observation_id=checked["observation_id"], show=["top", "active_wrist"])
    stop = result.get("stopped") or {}
    released = result["ok"] or stop.get("at_step", 0) > 0
    return {**result, "donor_released": released, "donor_release_started": released or stop.get("at_tick", 0) > 0}


@_composite
def bimanual_handoff(
    from_arm: str,
    to_arm: str,
    *,
    handoff_xyz: Sequence[float] = (0.0, -0.16, 0.93),
    to_z_offset: float = 0.0,
    align_yaw_deg: float | None = None,
    to_quat: Sequence[float] | None = None,
    grip_range: tuple[float, float] = (0.014, 0.96),
) -> dict:
    """Mid-air dual-arm handoff in the shared center corridor using guarded batched moves."""
    if from_arm == to_arm:
        raise ValueError("bimanual_handoff requires distinct from_arm and to_arm")
    hx, hy, hz = float(handoff_xyz[0]), float(handoff_xyz[1]), float(handoff_xyz[2])
    recv_z = max(TABLE_Z + 0.06, hz + float(to_z_offset))

    cur = state()
    from_q = down_quat(float(align_yaw_deg)) if align_yaw_deg is not None else _quat_norm(cur["robot"][f"{from_arm}_ee_pose"][3:])
    ok_c, cur, dropped, _ = _stream_pose_path(from_arm, [hx, hy, hz], from_q, opening=None, settle_steps=5, pos_tol=0.016, check_drop=True)
    if dropped:
        res = summary(cur, label=f"handoff_{from_arm}_grasp_alarm", verify_arm=from_arm, save_verify=True)
        return {**res, "ok": False, "failed_phase": "carry_to_handoff", "dropped": True, "reason": "grasp_lost"}
    _phase("carry_to_handoff", (ok_c, cur))

    if to_quat is not None:
        q_to = _quat_norm(to_quat)
    elif align_yaw_deg is not None:
        q_to = side_quat(float(align_yaw_deg), roll_deg=0.0)
    else:
        q_to = side_quat(radial_approach_yaw(to_arm, (hx, hy)), roll_deg=0.0)
    fwd_to = np.asarray(rotate_vec(q_to, (1.0, 0.0, 0.0)), dtype=float)
    pre_to = [hx - 0.075 * float(fwd_to[0]), hy - 0.075 * float(fwd_to[1]), recv_z]

    with motion_guards(handover=True, manipulate=True):
        engage_plan = [
            {"kind": "move_ee", "space": "joint", to_arm: {"pose": [*flange_for_jaw(pre_to, q_to), *q_to], "opening": 0.80}, "settle_ticks": 3},
            {"kind": "move_ee", "reference": "jaw", to_arm: {"pose": [*flange_for_jaw([hx, hy, recv_z], q_to), *q_to], "opening": 0.80}, "settle_ticks": 3},
            {"kind": "gripper", to_arm: {"opening": 0.45}, "ticks": 2},
            {"kind": "gripper", to_arm: {"opening": 0.15}, "ticks": 2},
            {"kind": "gripper", to_arm: {"opening": 0.0}, "ticks": 7},
        ]
        res_eng = run(engage_plan, guards={"pos_tol_mm": 20, "rot_tol_deg": 12})
        cur = state()
        to_grip = float(cur["robot"][f"{to_arm}_ee_joint_state"][0])
        if not res_eng["ok"] or not (float(grip_range[0]) <= to_grip <= float(grip_range[1])):
            reach(to_arm, [*flange_for_jaw(pre_to, q_to), *q_to], opening=1.0, max_steps=12, pos_tol=0.022)
            res = summary(state(), label=f"handoff_{to_arm}_missed", verify_arm=to_arm, save_verify=True)
            return {**res, "ok": False, "failed_phase": "to_close", "to_grip": round(to_grip, 4), "grasped_hint": False}

        fwd_from = np.asarray(rotate_vec(from_q, (1.0, 0.0, 0.0)), dtype=float)
        ret_vec = (-fwd_from * 0.075).tolist() if abs(float(fwd_from[2])) < 0.65 else [0.0, 0.0, 0.075]
        rel_res = release_and_retreat(from_arm, retreat_vec=ret_vec, open_settle_steps=2)
        cur = state()
        final_to_grip = float(cur["robot"][f"{to_arm}_ee_joint_state"][0])
        ok_hold = float(grip_range[0]) <= final_to_grip <= float(grip_range[1])
        res = summary(cur, label=f"handoff_{from_arm}_to_{to_arm}", verify_arm=to_arm, save_verify=True)
        res.update(ok=bool(rel_res.get("ok") and ok_hold), dropped=not ok_hold, grasped_hint=ok_hold, to_grip=round(final_to_grip, 4))
        return res


def plan_pick_place_transfer(
    pick_xyz: Sequence[float],
    place_xyz: Sequence[float],
    *,
    object_size_xyz: Sequence[float] = (0.06, 0.06, 0.08),
    neighbors: Sequence[dict] | None = None,
    symmetry: str = "cylindrical",
    base_yaw_deg: float = 0.0,
    arms: Sequence[str] = ("left", "right"),
    lift_dz: float = 0.085,
    carry_zs: Sequence[float] | None = None,
    staging_xy_candidates: Sequence[Sequence[float]] | None = None,
) -> dict:
    """0-step full-chain pick-place & staging planner with swept carried-object clearance.

    Evaluates direct single-arm carry (including tilted grasps via solve_best_grasp_ik) and
    front-center tabletop staging transfers across the full chain:
      hover -> pick -> lift -> swept carry (checking jaw + held object vs neighbors) -> place -> retreat.
    Returns ranked feasible plans with estimated step costs and failure reasons (0 sim steps).
    """
    if KIN is None:
        return {"ok": False, "reason": "kinematics_unavailable", "candidates": []}

    px, py, pz = [float(v) for v in pick_xyz[:3]]
    tx, ty, tz = [float(v) for v in place_xyz[:3]]
    sx, sy, sz = [float(v) for v in object_size_xyz[:3]]
    obj_r = 0.5 * max(sx, sy)
    obj_below_jaw = max(0.015, pz - TABLE_Z)
    obs_list = active_obstacles()
    cur = state()

    # Normalize neighbor cylinders/boxes (placed objects to avoid sweeping into)
    nbrs: list[tuple[float, float, float, float]] = []  # (nx, ny, radius, top_z)
    for nb in neighbors or ():
        c = nb.get("center_xyz") or nb.get("base_xyz")
        if not c:
            continue
        nr = float(nb.get("radius_m") or (0.5 * max(nb.get("size_xy_m", [0.06, 0.06]))))
        nh = float(nb.get("height_m") or nb.get("object_height_m") or 0.09)
        top_z = float(nb["top_xyz"][2]) if nb.get("top_xyz") else (TABLE_Z + nh)
        nbrs.append((float(c[0]), float(c[1]), nr, top_z))

    def _swept_clearance_m(a_xyz: list[float], b_xyz: list[float]) -> float:
        """Min clearance (m) between swept held object along a->b and all neighbor cylinders."""
        if not nbrs:
            return 0.999
        min_clr = 0.999
        for k in range(9):
            u = k / 8.0
            jx = a_xyz[0] + (b_xyz[0] - a_xyz[0]) * u
            jy = a_xyz[1] + (b_xyz[1] - a_xyz[1]) * u
            jz = a_xyz[2] + (b_xyz[2] - a_xyz[2]) * u
            held_bot = jz - obj_below_jaw
            for nx, ny, nr, ntop in nbrs:
                if held_bot >= ntop + 0.014:
                    continue
                clr = math.hypot(jx - nx, jy - ny) - (obj_r + nr)
                if clr < min_clr:
                    min_clr = clr
        return min_clr

    max_nbr_top = max((ntop for _, _, _, ntop in nbrs), default=TABLE_Z)
    if carry_zs is None:
        z_clear = min(0.955, max(pz + lift_dz, tz + lift_dz, max_nbr_top + obj_below_jaw + 0.025))
        cand_zs = []
        for zc in (z_clear, min(0.945, max(pz, tz) + 0.11), min(0.915, max(pz, tz) + 0.085), min(0.885, max(pz, tz) + 0.065)):
            if zc >= max(pz, tz) + 0.045 and all(abs(zc - prev) > 0.008 for prev in cand_zs):
                cand_zs.append(round(zc, 4))
    else:
        cand_zs = [round(float(z), 4) for z in carry_zs]

    def _check_single_leg(arm: str, src: list[float], dst: list[float]) -> dict:
        q_home = cur["robot"][f"{arm}_arm_joint_state"]
        best_g = solve_best_grasp_ik(arm, src, symmetry=symmetry, base_yaw_deg=base_yaw_deg)
        if not best_g.get("ok"):
            return {"ok": False, "arm": arm, "failed_phase": "pick_ik", "reason": "pick_unreachable"}
        q_ori = _quat_norm(best_g["quat"])
        q_pick = best_g["q"]
        # Try candidate carry heights + full chain IK (hover_pick -> pick -> lift -> carry -> place -> retreat)
        best_fail = {"ok": False, "arm": arm, "failed_phase": "carry_ik", "reason": "no_carry_z"}
        for cz in cand_zs:
            hover_p = [src[0], src[1], min(0.955, max(src[2] + lift_dz, cz))]
            ik_hp = KIN.solve_ik_jaw(arm, hover_p, q_ori, q_init=q_pick, pos_tol=0.005, ori_tol_deg=2.5, max_iters=30)
            if not ik_hp["ok"]:
                best_fail = {"ok": False, "arm": arm, "failed_phase": "hover_pick_ik", "carry_z": cz, "reason": "hover_pick_unreachable"}
                continue
            lift_p = [src[0], src[1], cz]
            ik_lp = KIN.solve_ik_jaw(arm, lift_p, q_ori, q_init=q_pick, pos_tol=0.005, ori_tol_deg=2.5, max_iters=30)
            if not ik_lp["ok"]:
                best_fail = {"ok": False, "arm": arm, "failed_phase": "lift_ik", "carry_z": cz, "reason": "lift_unreachable"}
                continue
            over_d = [dst[0], dst[1], cz]
            ik_od = KIN.solve_ik_jaw(arm, over_d, q_ori, q_init=ik_lp["q"], pos_tol=0.005, ori_tol_deg=2.5, max_iters=35, multi_start=True)
            if not ik_od["ok"]:
                best_fail = {"ok": False, "arm": arm, "failed_phase": "over_place_ik", "carry_z": cz, "reason": "over_place_unreachable"}
                continue
            ik_pl = KIN.solve_ik_jaw(arm, dst, q_ori, q_init=ik_od["q"], pos_tol=0.005, ori_tol_deg=2.5, max_iters=35)
            if not ik_pl["ok"]:
                best_fail = {"ok": False, "arm": arm, "failed_phase": "place_ik", "carry_z": cz, "reason": "place_unreachable"}
                continue
            ret_d = [dst[0], dst[1], min(0.955, dst[2] + lift_dz)]
            ik_rt = KIN.solve_ik_jaw(arm, ret_d, q_ori, q_init=ik_pl["q"], pos_tol=0.005, ori_tol_deg=2.5, max_iters=30)
            if not ik_rt["ok"]:
                best_fail = {"ok": False, "arm": arm, "failed_phase": "retreat_ik", "carry_z": cz, "reason": "retreat_unreachable"}
                continue
            if obs_list:
                col = KIN.check_trajectory_collision(arm, [ik_lp["q"], ik_od["q"], ik_pl["q"]], obs_list, substeps=5)
                if col["colliding"]:
                    best_fail = {"ok": False, "arm": arm, "failed_phase": "obstacle_collision", "carry_z": cz, "reason": col.get("reason", "collision")}
                    continue
            swept_clr = _swept_clearance_m(lift_p, over_d)
            if swept_clr < 0.012:
                best_fail = {
                    "ok": False, "arm": arm, "failed_phase": "swept_neighbor_collision",
                    "carry_z": cz, "swept_min_clearance_mm": round(swept_clr * 1000.0, 1),
                    "reason": "held_object_hits_neighbor",
                }
                continue
            # Estimate total control steps for this full leg (approach + close + lift + carry + place + release + retreat)
            def _jsteps(qa, qb, rate=0.18):
                dq = float(np.max(np.abs(np.asarray(qb) - np.asarray(qa))))
                return max(4, int(math.ceil(1.35 * dq / rate)) + 2)

            est_steps = (
                _jsteps(q_home, ik_hp["q"], 0.21)
                + _jsteps(ik_hp["q"], q_pick, 0.14)
                + 10  # progressive close + lift check
                + _jsteps(q_pick, ik_lp["q"], 0.16)
                + _jsteps(ik_lp["q"], ik_od["q"], 0.16)
                + _jsteps(ik_od["q"], ik_pl["q"], 0.13)
                + 8  # open + settle
                + _jsteps(ik_pl["q"], ik_rt["q"], 0.20)
            )
            return {
                "ok": True,
                "arm": arm,
                "quat_wxyz": [round(float(v), 5) for v in q_ori],
                "yaw_deg": best_g.get("yaw_deg", 0.0),
                "tilt_deg": best_g.get("tilt_deg", 0.0),
                "carry_z": cz,
                "swept_min_clearance_mm": round(swept_clr * 1000.0, 1),
                "est_steps": int(est_steps),
                "q_pick": [round(float(v), 4) for v in q_pick],
                "q_place": [round(float(v), 4) for v in ik_pl["q"]],
            }
        return best_fail

    candidates: list[dict] = []
    # 1) Direct single-arm options
    for arm in arms:
        leg = _check_single_leg(arm, [px, py, pz], [tx, ty, tz])
        cand = {"strategy": "direct", "est_total_steps": leg.get("est_steps", 999), **leg}
        candidates.append(cand)

    # 2) Front-center staging options (always evaluate when direct fails or arms differ by side)
    direct_ok = [c for c in candidates if c["ok"]]
    if staging_xy_candidates is None:
        stage_grid = [
            (sx_c, sy_c)
            for sy_c in (-0.275, -0.245, -0.215)
            for sx_c in (0.0, -0.04, 0.04)
        ]
    else:
        stage_grid = [(float(p[0]), float(p[1])) for p in staging_xy_candidates]

    best_stage = None
    if len(arms) >= 2 and (not direct_ok or (px * tx < -0.005)):
        src_arm = "left" if px <= 0.0 else "right"
        dst_arm = "right" if src_arm == "left" else "left"
        for st_x, st_y in stage_grid:
            # Skip staging spots that collide with any neighbor or target slot
            if any(math.hypot(st_x - nx, st_y - ny) < (obj_r + nr + 0.035) for nx, ny, nr, _ in nbrs):
                continue
            if math.hypot(st_x - tx, st_y - ty) < (2.0 * obj_r + 0.035):
                continue
            st_xyz = [round(st_x, 4), round(st_y, 4), round(pz, 4)]
            leg1 = _check_single_leg(src_arm, [px, py, pz], st_xyz)
            if not leg1["ok"]:
                continue
            leg2 = _check_single_leg(dst_arm, st_xyz, [tx, ty, tz])
            if not leg2["ok"]:
                continue
            total = int(leg1["est_steps"] + leg2["est_steps"] + 16)  # +16 for src park + re-locate
            cand = {
                "ok": True,
                "strategy": "stage",
                "src_arm": src_arm,
                "dst_arm": dst_arm,
                "stage_xyz": st_xyz,
                "leg1": leg1,
                "leg2": leg2,
                "est_total_steps": total,
            }
            if best_stage is None or total < best_stage["est_total_steps"]:
                best_stage = cand
        if best_stage is not None:
            candidates.append(best_stage)

    feasible = sorted((c for c in candidates if c["ok"]), key=lambda c: c["est_total_steps"])
    return {
        "ok": bool(feasible),
        "best": feasible[0] if feasible else None,
        "feasible_count": len(feasible),
        "remaining_steps": cur.get("remaining_steps"),
        "candidates": candidates,
    }
