"""Task-scoped manipulation macros and geometric detectors for the 11 RoboDojo tasks.

All motion paths batch cleanly into continuous gateway trajectories (zero stop-and-go loops):
- Tubes: `detect_tube_rack_holes` (with 2x5 world-plane grid completion), `detect_tubes_on_table`,
  `calibrate_tube_rack`, `insert_vertical`, `execute_tube_macro`
- Mugs: `plan_hook_hang`, `slide_and_release`
- Toast: `calibrate_toaster_slots`, `pick_bread_slice`, `press_down`
- Box/Bowls/Dolls: `place_in_container`, `pick_rim`, `place_concentric`, `rank_candidates`, `execute_pick_place_macro`
- Tools/Sweep/Push/Strike: `bimanual_sweep`, `bimanual_push`, `push_stroke`, `strike_points`
"""

from __future__ import annotations

import math
import sqlite3
from contextlib import closing
from functools import wraps
from typing import Iterable, Sequence

import cv2
import numpy as np

from view_geometry import parallel_slot_pose, triangulate_n_views
from robot_motion import (
    HOME_ROBOT,
    KIN,
    RUN_DIR,
    TABLE_Z,
    _at_home,
    _cam_ray,
    _carry_guards,
    _composite,
    _frame_for_cam,
    _grasp_batch,
    _invalidate_scene_cache,
    _measured_gap_mm,
    _measured_grasp_gap,
    _opening,
    _seg_hits_rect,
    active_obstacles,
    held_envelopes,
    _operation_budget,
    _pt,
    _quat_norm,
    _read_bgr,
    _safe_transit_to_hover,
    _save_verify_jpg,
    _stop_reason,
    _stream_pose_path,
    _write_img,
    attach_held_object,
    bimanual_move_to,
    camera_info,
    check_pose_collision,
    detach_held_object,
    down_quat,
    final_release_step,
    flange_for_jaw,
    grasp_yaw_for_top_dir,
    jaw_center,
    motion_guards,
    orient_quat,
    park,
    pick_and_stand_upright,
    pick_world,
    pixel_of,
    pixel_of_cam,
    place_world,
    preview,
    project_cam,
    pull_closer,
    quat_angle_deg,
    quat_mul,
    radial_approach_yaw,
    reach,
    release_and_retreat,
    reorient_in_hand,
    rotate_vec,
    run,
    side_quat,
    solve_best_grasp_ik,
    state,
    summary,
    tool_contact_offset,
)
from robot_vision import (
    _extract_servo_keypoints,
    aim_idle_arm_camera,
    perception_available,
    preview_and_annotate,
    remeasure_in_hand_sag,
    triangulate_gated,
    visual_diff,
    visual_servo_align,
)


# ---------------------------------------------------------------------------
# Tube rack 2x5 grid detector, lying-tube detector & vertical insertion
# ---------------------------------------------------------------------------

def _hole_occupied(hsv: np.ndarray, cu: float, cv_y: float, bw: int, bh: int) -> bool:
    h_img, w_img = hsv.shape[:2]
    y1 = max(0, int(round(cv_y)) - max(36, bh * 3))
    y2 = max(0, int(round(cv_y)) - max(8, int(bh * 0.9)))
    x1 = max(0, int(round(cu)) - max(5, int(bw * 0.45)))
    x2 = min(w_img, int(round(cu)) + max(5, int(bw * 0.45)))
    patch = hsv[y1:y2, x1:x2]
    if patch.size == 0:
        return False
    white_above = int(np.sum((patch[:, :, 1] < 48) & (patch[:, :, 2] > 180)))
    orange_above = int(np.sum((patch[:, :, 0] >= 13) & (patch[:, :, 0] <= 30) & (patch[:, :, 1] > 65) & (patch[:, :, 2] > 180)))
    return (white_above > 32) or (orange_above > 10)


def _complete_tube_rack_grid(
    plate_mask: np.ndarray,
    detected: list[dict],
    z_plane: float,
    cam: str,
    cur: dict,
    hsv: np.ndarray,
) -> list[dict]:
    """Fit an oriented 2x5 hole grid on the world-projected blue rack plate to recover oblique/missed holes."""
    cnts, _ = cv2.findContours(plate_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return detected
    cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2)
    if len(cnt) < 8:
        return detected
    step = max(1, len(cnt) // 80)
    pts_w = []
    for u, v in cnt[::step]:
        try:
            wx, wy, _ = project_cam(float(u), float(v), z_plane, cam=cam, st=cur)
            pts_w.append([wx, wy])
        except ValueError:
            continue
    if len(pts_w) < 6:
        return detected
    arr = np.asarray(pts_w, dtype=np.float32)
    (cx, cy), (w_rect, h_rect), angle_deg = cv2.minAreaRect(arr)
    long_len, short_len = (w_rect, h_rect) if w_rect >= h_rect else (h_rect, w_rect)
    if not (0.12 <= long_len <= 0.34 and 0.045 <= short_len <= 0.16):
        return detected
    ang = math.radians(angle_deg if w_rect >= h_rect else angle_deg + 90.0)
    u_axis = np.array([math.cos(ang), math.sin(ang)], dtype=float)
    v_axis = np.array([-u_axis[1], u_axis[0]], dtype=float)
    if u_axis[0] < 0:
        u_axis, v_axis = -u_axis, -v_axis

    # Build nominal 2x5 large-hole grid in plate frame, then snap/align with detected holes.
    center = np.array([cx, cy], dtype=float)
    col_fracs = np.linspace(-0.38, 0.38, 5)
    row_fracs = np.array([-0.22, 0.22], dtype=float)
    grid_pts = [center + (cf * long_len) * u_axis + (rf * short_len) * v_axis for rf in row_fracs for cf in col_fracs]

    if detected:
        offsets = []
        for h_obj in detected:
            p = np.asarray(h_obj["xyz"][:2], dtype=float)
            nearest = min(grid_pts, key=lambda gp: float(np.linalg.norm(p - gp)))
            diff = p - nearest
            if float(np.linalg.norm(diff)) < 0.022:
                offsets.append(diff)
        if offsets:
            shift = np.median(np.asarray(offsets), axis=0)
            grid_pts = [gp + shift for gp in grid_pts]

    merged: list[dict] = []
    used_det = set()
    for gp in grid_pts:
        best_i, best_d = None, 0.020
        for i, h_obj in enumerate(detected):
            if i in used_det:
                continue
            d = math.hypot(h_obj["xyz"][0] - gp[0], h_obj["xyz"][1] - gp[1])
            if d < best_d:
                best_d, best_i = d, i
        if best_i is not None:
            used_det.add(best_i)
            item = dict(detected[best_i])
            item["grid_inferred"] = False
            merged.append(item)
        else:
            xyz = [round(float(gp[0]), 4), round(float(gp[1]), 4), round(float(z_plane), 4)]
            try:
                u, v = pixel_of_cam(xyz, cam=cam, st=cur)
            except ValueError:
                continue
            if not (5 <= u < hsv.shape[1] - 5 and 5 <= v < hsv.shape[0] - 5):
                continue
            merged.append({
                "uv": [round(float(u), 2), round(float(v), 2)],
                "area_px": 0,
                "size_px": [10, 10],
                "occupied": _hole_occupied(hsv, u, v, 10, 10),
                "xyz": xyz,
                "grid_inferred": True,
            })
    return merged if len(merged) >= len(detected) else detected


_SEATED_TUBE_PREFIX = "seated-tube@"
_HOLE_MATCH_M = .014  # Inside one large opening, below half the spacing between openings.


def _seated_rods():
    return [p for p in active_obstacles() if p.get("kind") == "rod"
            and p["id"].startswith(_SEATED_TUBE_PREFIX)]


def detect_tube_rack_holes(
    cam: str = "head",
    *,
    st: dict | None = None,
    rack_top_z: float | None = None,
    save_overlay: str | None = None,
    complete_grid: bool = True,
) -> dict:
    """Sub-pixel detector for the 2x5 large holes in the blue test-tube rack with world-plane grid completion."""
    cur = st or state()
    bgr = _read_bgr(_frame_for_cam(cam, cur))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, np.array([88, 55, 100]), np.array([124, 255, 255]))
    k3 = np.ones((3, 3), np.uint8)
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, k3, iterations=1)

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(blue)
    if num_l <= 1:
        return {"ok": False, "count": 0, "holes": [], "reason": "no_blue_rack_detected"}
    best_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if int(stats[best_idx, cv2.CC_STAT_AREA]) < 250:
        return {"ok": False, "count": 0, "holes": [], "reason": "blue_region_too_small"}

    plate_mask = (labels == best_idx).astype(np.uint8) * 255
    contours, _ = cv2.findContours(plate_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    hull_mask = np.zeros_like(plate_mask)
    cv2.drawContours(hull_mask, [hull], -1, 255, thickness=-1)
    holes_mask = cv2.bitwise_and(cv2.erode(hull_mask, k3, iterations=2), cv2.bitwise_not(plate_mask))
    holes_mask = cv2.morphologyEx(holes_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)

    nh, _, hstats, hcent = cv2.connectedComponentsWithStats(holes_mask)
    raw_holes: list[dict] = []
    for i in range(1, nh):
        area = int(hstats[i, cv2.CC_STAT_AREA])
        bw, bh = int(hstats[i, cv2.CC_STAT_WIDTH]), int(hstats[i, cv2.CC_STAT_HEIGHT])
        if area < 18 or bw < 4 or bh < 4 or max(bw, bh) / max(1.0, float(min(bw, bh))) > 2.6:
            continue
        cu, cv_y = float(hcent[i][0]), float(hcent[i][1])
        raw_holes.append({
            "uv": [round(cu, 2), round(cv_y, 2)],
            "area_px": area,
            "size_px": [bw, bh],
            "occupied": _hole_occupied(hsv, cu, cv_y, bw, bh),
        })

    z_plane = float(rack_top_z) if rack_top_z is not None else float(TABLE_Z) + 0.052
    large_holes: list[dict] = []
    if raw_holes:
        max_area = max(h["area_px"] for h in raw_holes)
        for h_obj in raw_holes:
            if h_obj["area_px"] < 0.45 * max_area:
                continue
            try:
                wx, wy, wz = project_cam(h_obj["uv"][0], h_obj["uv"][1], z_plane, cam=cam, st=cur)
            except ValueError:
                continue
            h_obj["xyz"] = [round(wx, 4), round(wy, 4), round(wz, 4)]
            h_obj["grid_inferred"] = False
            large_holes.append(h_obj)

    if complete_grid and len(large_holes) < 10:
        large_holes = _complete_tube_rack_grid(plate_mask, large_holes, z_plane, cam, cur, hsv)

    if complete_grid:
        for rod in _seated_rods():
            nearest = min(large_holes, key=lambda h: math.dist(h["xyz"], rod["p0"]), default=None)
            if nearest and math.dist(nearest["xyz"], rod["p0"]) < _HOLE_MATCH_M:
                nearest.update(occupied=True, obstacle_id=rod["id"])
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
            col = (0, 0, 255) if h_obj["occupied"] else ((255, 220, 0) if h_obj.get("grid_inferred") else (0, 255, 0))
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


def _tube_cap_pixels(cur, cam):
    bgr = _read_bgr(_frame_for_cam(cam, cur))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, (12, 60, 165), (30, 255, 255))
    count, _, stats, centers = cv2.connectedComponentsWithStats(orange)
    return [centers[i] for i in range(1, count)
            if stats[i, cv2.CC_STAT_AREA] >= 10
            and min(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) >= 3]


def refresh_seated_tube(hole_xyz, *, st=None) -> dict:
    """Update occupied holes and collision rods from the post-retreat RGB, at zero control steps."""
    cur = st if st is not None else state()
    hole = [float(v) for v in hole_xyz]
    if len(hole) != 3 or not np.isfinite(hole).all():
        raise ValueError("hole_xyz requires the three measured world coordinates at the rack rim")
    result = {"observation_id": cur["step"], "step_cost": 0, "occupied": None,
              "obstacle_id": None, "scene_synced": False}
    if not perception_available():
        return {**result, "reason": "scene_unavailable"}
    try:
        rods = {r["id"]: r for r in _seated_rods()}
        existing = min(rods, key=lambda k: math.dist(rods[k]["p0"], hole), default=None)
        target = (existing if existing and math.dist(rods[existing]["p0"], hole) < _HOLE_MATCH_M
                  else _SEATED_TUBE_PREFIX + ",".join(str(round(c * 1000)) for c in hole))
        bases = {k: r["p0"] for k, r in rods.items()}
        bases.setdefault(target, hole)
        caps = {}
        cameras = {}
        for cam in ("head", "left_wrist", "right_wrist"):
            try:
                cameras[cam] = camera_info(cam, cur)
                caps[cam] = _tube_cap_pixels(cur, cam)
            except (KeyError, ValueError, OSError, cv2.error):
                continue
        # Associate each independently triangulated orange cap with the closest rack opening.
        # Caps belonging to tubes lying on the table fail the height test.
        matches = {}
        for i, (cam, pixels) in enumerate(caps.items()):
            for other, other_pixels in list(caps.items())[i + 1:]:
                for uv in pixels:
                    for other_uv in other_pixels:
                        m = triangulate_gated(uv, cameras[cam], other_uv, cameras[other], max_reproj_px=3.)
                        if not m["gated_ok"]:
                            continue
                        cap = m["xyz"]
                        key = min(bases, key=lambda k: math.dist(bases[k][:2], cap[:2]))
                        base = bases[key]
                        offset = math.dist(base[:2], cap[:2])
                        if offset < _HOLE_MATCH_M and .015 < cap[2] - base[2] < .14:
                            if key not in matches or offset < matches[key][0]:
                                matches[key] = (offset, cap)
        for key, (_, cap) in matches.items():
            if key not in rods or math.dist(rods[key]["p1"], cap) > .003:
                _pt.upsert_rod(key, bases[key], cap, .014)
                _invalidate_scene_cache()
        if target in matches:
            result.update(occupied=True, obstacle_id=target, cap_xyz=matches[target][1])
        result.update(scene_synced=True, reason="observed" if target in matches else "need_view")
        return result
    except (OSError, EOFError, RuntimeError, cv2.error) as exc:
        return {**result, "reason": "scene_update_failed", "detail": str(exc)}


def detect_tubes_on_table(
    cam: str = "head", *, st: dict | None = None, tube_radius_m: float = 0.015, save_overlay: str | None = None,
) -> dict:
    """Tabletop ray-backprojection detector for lying test tubes (white shaft + orange cap)."""
    cur = st or state()
    bgr = _read_bgr(_frame_for_cam(cam, cur))
    h_img, w_img = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    blue = cv2.inRange(hsv, np.array([88, 55, 100]), np.array([124, 255, 255]))
    rack_excl = cv2.dilate(blue, np.ones((15, 15), np.uint8), iterations=2)
    ys_b, xs_b = np.nonzero(blue)
    if len(xs_b) > 200:
        rack_excl[max(0, int(ys_b.min()) - 6):min(h_img, int(ys_b.max()) + 32),
                  max(0, int(xs_b.min()) - 8):min(w_img, int(xs_b.max()) + 8)] = 255

    white = cv2.inRange(hsv, np.array([0, 0, 175]), np.array([180, 50, 255]))
    orange = cv2.inRange(hsv, np.array([13, 60, 180]), np.array([30, 255, 255]))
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
        if not 120 <= area <= 3500:
            continue
        wys, wxs = np.nonzero(labels == i)
        pts = np.column_stack([wxs.astype(float), wys.astype(float)])
        centered = pts - np.mean(pts, axis=0)
        evals, evecs = np.linalg.eigh(np.cov(centered.T))
        if evals[0] <= 1e-6 or math.sqrt(evals[1] / max(evals[0], 1e-6)) < 1.6:
            continue
        proj = centered @ evecs[:, 1]
        end1 = np.array([float(np.mean(wxs[proj >= np.percentile(proj, 90)])), float(np.mean(wys[proj >= np.percentile(proj, 90)]))])
        end2 = np.array([float(np.mean(wxs[proj <= np.percentile(proj, 10)])), float(np.mean(wys[proj <= np.percentile(proj, 10)]))])

        def _cap_score(pt_uv):
            u0, v0 = int(round(pt_uv[0])), int(round(pt_uv[1]))
            patch = orange_roi[max(0, v0 - 16):min(h_img, v0 + 17), max(0, u0 - 16):min(w_img, u0 + 17)]
            ys_p, xs_p = np.nonzero(patch)
            if len(xs_p) == 0:
                return 0, pt_uv
            return int(len(xs_p)), np.array([float(np.mean(xs_p)) + max(0, u0 - 16), float(np.mean(ys_p)) + max(0, v0 - 16)])

        s1, c1 = _cap_score(end1)
        s2, c2 = _cap_score(end2)
        if max(s1, s2) < 10:
            continue
        (cap_u, cap_v), (tip_u, tip_v) = ((float(c1[0]), float(c1[1])), (float(end2[0]), float(end2[1]))) if s1 >= s2 else ((float(c2[0]), float(c2[1])), (float(end1[0]), float(end1[1])))
        grasp_u, grasp_v = 0.42 * tip_u + 0.58 * cap_u, 0.42 * tip_v + 0.58 * cap_v
        try:
            cap_xyz = project_cam(cap_u, cap_v, z_mid, cam=cam, st=cur)
            tip_xyz = project_cam(tip_u, tip_v, z_mid, cam=cam, st=cur)
            grasp_xyz = project_cam(grasp_u, grasp_v, z_mid, cam=cam, st=cur)
        except ValueError:
            continue
        dx, dy = cap_xyz[0] - tip_xyz[0], cap_xyz[1] - tip_xyz[1]
        length_m = math.hypot(dx, dy)
        if not 0.055 <= length_m <= 0.22:
            continue
        tubes.append({
            "grasp_xy": [round(grasp_xyz[0], 4), round(grasp_xyz[1], 4)],
            "jaw_z": round(z_mid, 4),
            "cap_xy": [round(cap_xyz[0], 4), round(cap_xyz[1], 4)],
            "tip_xy": [round(tip_xyz[0], 4), round(tip_xyz[1], 4)],
            "top_dir_xy": [round(dx / length_m, 4), round(dy / length_m, 4)],
            "length_m": round(length_m, 4),
            "bottom_below_jaw_m": round(math.hypot(grasp_xyz[0] - tip_xyz[0], grasp_xyz[1] - tip_xyz[1]), 4),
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
            cv2.arrowedLine(vis, tuple(int(round(x)) for x in t["tip_uv"]), tuple(int(round(x)) for x in t["cap_uv"]), (0, 255, 0), 2, tipLength=0.25)
            gu, gv = int(round(t["grasp_uv"][0])), int(round(t["grasp_uv"][1]))
            cv2.circle(vis, (gu, gv), 4, (0, 128, 255), -1)
            cv2.putText(vis, f"T{t['id']}({t['side'][0]})", (gu + 5, gv - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
        dst = RUN_DIR / save_overlay
        _write_img(dst, vis, quality=85)
        out_path = str(dst.name)
    return {"ok": len(tubes) > 0, "count": len(tubes), "tubes": tubes, "overlay_path": out_path}


@_composite
def calibrate_tube_rack(obs_arm: str = "left", *, save_overlay: str | None = "holes_calibrated.jpg",
                        work_step: dict | None = None, move_observer: bool = True) -> dict:
    """Measure the rack plane; move_observer=False uses only the current synchronized frames."""
    if not move_observer and work_step is not None:
        raise ValueError("work_step requires move_observer=True")
    st_before = state()
    h_rough = detect_tube_rack_holes("head", st=st_before)
    if not h_rough.get("ok") or not h_rough.get("holes"):
        return {"ok": False, "reason": "no_rack_in_head_view"}
    rough_center = [
        float(np.mean([h["xyz"][0] for h in h_rough["holes"]])),
        float(np.mean([h["xyz"][1] for h in h_rough["holes"]])),
        float(h_rough["rack_top_z"]),
    ]
    cur = st_before
    obs_cam = f"{obs_arm}_wrist"
    observer_ok = obs_arm in cur.get("wrist_frames", {}) and obs_arm in (cur.get("camera", {}).get("wrist_cameras") or {})
    if move_observer:
        observer_ok = aim_idle_arm_camera(obs_arm, rough_center, mode="insert", work_step=work_step).get("ok", False)
        cur = state()
    measured_z = float(h_rough["rack_top_z"])
    tri_samples: list[float] = []
    if observer_ok:
        h_obs = detect_tube_rack_holes(obs_cam, st=cur, rack_top_z=measured_z, complete_grid=False)
        if h_obs.get("ok") and h_obs.get("holes"):
            cam_h, cam_o = camera_info("head", st_before), camera_info(obs_cam, cur)
            matched = []
            for hh in h_rough["holes"]:
                if hh.get("grid_inferred"):
                    continue
                for ho in h_obs["holes"]:
                    tri = triangulate_gated(hh["uv"], cam_h, ho["uv"], cam_o, max_reproj_px=6.5)
                    if tri.get("gated_ok") and TABLE_Z + 0.025 <= tri["xyz"][2] <= TABLE_Z + 0.14:
                        matched.append((tri["max_reproj_err_px"], hh["id"], ho["id"], tri["xyz"][2]))
            used_head, used_wrist = set(), set()
            for _, head_id, wrist_id, z in sorted(matched):
                if head_id not in used_head and wrist_id not in used_wrist:
                    tri_samples.append(z)
                    used_head.add(head_id)
                    used_wrist.add(wrist_id)
    if not move_observer:
        if tri_samples:
            median = float(np.median(tri_samples))
            tri_samples = [z for z in tri_samples if abs(z - median) <= .005]
        if len(tri_samples) < 2:
            return {"ok": False, "reason": "need_view", "observer_arm": obs_arm,
                    "triangulated_hole_count": len(tri_samples)}
    if len(tri_samples) >= 2:
        measured_z = float(np.median(tri_samples))
    h_exact = detect_tube_rack_holes("head", st=st_before, rack_top_z=measured_z, save_overlay=save_overlay, complete_grid=True)
    h_exact.update(observer_ok=bool(observer_ok), observer_arm=obs_arm,
                   triangulated_hole_count=len(tri_samples), measured_rack_top_z=round(measured_z, 4))
    return h_exact


def _tube_tail(arm, x, y, entry, seat, quat, retreat, post_lift, opening, carry, min_gap, rack_id):
    pairs = [f"{arm}.held.tube/{rack_id}"] if rack_id else []
    guards = {**carry, "max_tcp_step_mm": 7.5, "abort_on_stall": True, "max_track_err_mm": 26,
              "tracking_ticks": 2, "pos_tol_mm": 14, "rot_tol_deg": 10, "contact_pairs": pairs}
    def move(xyz, grip, settle, guard):
        return {"kind": "move_ee", "reference": "jaw", "settle_ticks": settle, "guards": guard,
                arm: {"pose": [*flange_for_jaw(xyz, quat), *quat], "opening": grip}}
    end = [x + retreat[0], y + retreat[1], max(TABLE_Z + .02, seat + retreat[2])]
    tail = [move([x, y, entry], opening, 1, guards), move([x, y, seat], opening, 2, guards),
            {"kind": "gripper", arm: {"opening": 1.}, "ticks": 8,
             "guards": {"expect_gap_mm": {arm: [min_gap, 95.]}, "contact_pairs": pairs}},
            {"kind": "hold", "ticks": 2}, move(end, 1., 2, {})]
    if post_lift is not None and post_lift > end[2] + .012:
        tail.append(move([*end[:2], post_lift], 1., 2, {}))
    return tail


def record_candidate_attempt(object_id, result, *, start_step, scene_version=None):
    """Record a completed attempt using an episode-stable identity supplied by the caller."""
    snap = state()
    spent = max(0, snap["step"] - int(start_step))
    version = snap["scene_version"] if scene_version is None else int(scene_version)
    with closing(sqlite3.connect(RUN_DIR / ".candidate_attempts.sqlite")) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS attempts (object_id TEXT, version INTEGER, start INTEGER, "
                   "end INTEGER, stage TEXT, reason TEXT, ok INTEGER, PRIMARY KEY(object_id,version,start,stage))")
        db.execute("INSERT OR REPLACE INTO attempts VALUES (?,?,?,?,?,?,?)",
                   (str(object_id), version, start_step, snap["step"], result.get("failed_phase") or result.get("macro_stage", ""),
                    result.get("reason", ""), int(bool(result.get("ok")))))
    return spent


def _record_attempt(func):
    @wraps(func)
    def recorded(*args, object_id=None, **kwargs):
        tube = args[1] if len(args) > 1 and isinstance(args[1], dict) else kwargs.get("tube", {})
        identity = object_id if object_id is not None else tube.get("object_id", tube.get("track_id"))
        snap = state()
        result = func(*args, **kwargs)
        if identity is not None and not kwargs.get("preview_only") and not result.get("paused_at_start"):
            record_candidate_attempt(identity, result, start_step=snap["step"], scene_version=snap["scene_version"])
        return result
    return recorded


def _attempt_costs():
    path = RUN_DIR / ".candidate_attempts.sqlite"
    if not path.is_file():
        return {}
    with closing(sqlite3.connect(path)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='attempts'").fetchone():
            return {}
        return dict(db.execute("SELECT object_id,SUM(end-start) FROM attempts WHERE version=? AND ok=0 "
                               "GROUP BY object_id", (state()["scene_version"],)))


@_composite
@_operation_budget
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
    clearance: float = 0.055,
    use_pbvs: bool = False,
    require_pbvs_ok: bool = True,
    observer_arm: str | None = None,
    target_rack_z: float | None = None,
    bottom_below_jaw_m: float = 0.062,
    task_kind: str = "insert_tubes",
    compliant_search: bool = True,
    annotate_preview: bool = False,
    deadline_step: int | None = None, attempt_id: str | None = None,
    min_reserve_steps: int = 40,
    min_open_gap_mm: float = 44.0,
    rack_id: str | None = None,
) -> dict:
    """Smooth continuous vertical insertion with PBVS, atomic insert+verified-open+retreat preflight, and hard deadline."""
    cur = state()
    s0 = int(cur["step"])
    cur_pose = cur["robot"][f"{arm}_ee_pose"]
    cur_jaw = jaw_center(cur_pose)
    cur_q = _quat_norm(cur_pose[3:])
    holding = float(cur["robot"][f"{arm}_ee_joint_state"][0]) >= 0.014

    def _avail_steps(snap: dict) -> int:
        rem = int(snap.get("remaining_steps", 9999)) - int(min_reserve_steps)
        if deadline_step is not None:
            rem = min(rem, int(deadline_step) - int(snap["step"]))
        return rem

    def _cap_reply(snap: dict, phase: str, *, extra: dict | None = None) -> dict:
        out = {
            **summary(snap, label=f"insert_{arm}_{phase}_stopped", verify_arm=arm, save_verify=False),
            "ok": False, "failed_phase": phase, "reason": "max_tube_steps_exceeded",
            "deadline_step": deadline_step, "available_steps": _avail_steps(snap),
            "alignment_ok": None, "jaw_depth_reached": False, "open_and_retreat_ok": False, "seated_ok": None, "release_stable_ok": None,
        }
        if extra:
            out.update(extra)
        return out

    if quat is not None:
        q = _quat_norm(quat)
    elif auto_radial_side:
        q = side_quat(radial_approach_yaw(arm, (x, y)), roll_deg=roll_deg)
    else:
        q = orient_quat(yaw_deg, pitch_deg, roll_deg)

    top_z = min(1.12, max(cur_jaw[2], entry_z + clearance))
    if quat_angle_deg(cur_q, q) > 12.0:
        if _avail_steps(cur) < 16:
            return _cap_reply(cur, "reorient")
        ro = reorient_in_hand(arm, q, target_jaw_xyz=[cur_jaw[0], cur_jaw[1], top_z])
        if not ro.get("ok"):
            return ro
        cur = state()
        cur_jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])
    s_reorient = int(cur["step"])

    # Batched raise + fast joint-space carry to pre-insertion hover (falls back to cartesian if needed)
    grip_cmd = _opening(cur, arm)
    carry_g = _carry_guards(cur, arm, grip_cmd, watch=holding, min_gap_mm=1.0, allow_widen=True)
    carry_plan_joint: list[dict] = []
    if cur_jaw[2] < top_z - 0.025:
        carry_plan_joint.append({"kind": "move_ee", "space": "joint", "reference": "jaw", arm: {"pose": [*flange_for_jaw([cur_jaw[0], cur_jaw[1], top_z], q), *q], "opening": grip_cmd}, "settle_ticks": 1, "guards": carry_g})
    carry_plan_joint.append({"kind": "move_ee", "space": "joint", "reference": "jaw", arm: {"pose": [*flange_for_jaw([x, y, top_z], q), *q], "opening": grip_cmd}, "settle_ticks": 2, "guards": carry_g})
    carry_plan_cart: list[dict] = []
    if abs(cur_jaw[2] - top_z) > 0.015:
        carry_plan_cart.append({"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw([cur_jaw[0], cur_jaw[1], top_z], q), *q], "opening": grip_cmd}, "settle_ticks": 1, "guards": carry_g})
    carry_plan_cart.append({"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw([x, y, top_z], q), *q], "opening": grip_cmd}, "settle_ticks": 3, "guards": carry_g})

    at_entry = (use_pbvs and quat_angle_deg(cur_q, q) <= 2.5 and
                math.dist(cur_jaw, [x, y, entry_z + .025]) < .009)
    if at_entry:
        top_z = entry_z + .025
    if (not at_entry and math.dist(cur_jaw, [x, y, top_z]) >= .004) or quat_angle_deg(cur_q, q) > 2.5:
        carry_plan = carry_plan_joint
        pv_carry = preview_and_annotate(carry_plan_joint, guards={"pos_tol_mm": 16, "rot_tol_deg": 10}, targets={"entry": [x, y, entry_z]}, out_prefix="insert_carry") if annotate_preview else preview(carry_plan_joint, guards={"pos_tol_mm": 16, "rot_tol_deg": 10})
        if not pv_carry["ok"]:
            carry_plan = carry_plan_cart
            pv_carry = preview_and_annotate(carry_plan_cart, guards={"pos_tol_mm": 16, "rot_tol_deg": 10}, targets={"entry": [x, y, entry_z]}, out_prefix="insert_carry") if annotate_preview else preview(carry_plan_cart, guards={"pos_tol_mm": 16, "rot_tol_deg": 10})
        if not pv_carry["ok"]:
            return {**summary(state(), label=f"insert_{arm}_align_failed", verify_arm=arm, save_verify=True),
                    "ok": False, "failed_phase": "align", "reason": (pv_carry.get("stopped") or {}).get("reason", "ik_unreachable"),
                    "stopped": pv_carry.get("stopped"), "overlay_images": pv_carry.get("overlay_images")}
        est_carry = int(pv_carry.get("est_step_cost") or pv_carry.get("step_cost") or 0)
        if deadline_step is not None and int(cur["step"]) + est_carry + 20 > int(deadline_step):
            return _cap_reply(cur, "carry", extra={"est_carry_steps": est_carry})
        res_c = run(carry_plan, guards={"pos_tol_mm": 16, "rot_tol_deg": 10}, plan_digest=pv_carry["plan_digest"], observation_id=pv_carry["observation_id"])
        cur = state()
        if not res_c["ok"]:
            reason = _stop_reason(res_c)
            return {**summary(cur, label=f"insert_{arm}_align_failed", verify_arm=arm, save_verify=True),
                    "ok": False, "failed_phase": "align", "stopped": res_c.get("stopped"), "reason": reason}
    s_carry = int(cur["step"])

    active_x, active_y = float(x), float(y)
    pbvs_report = None
    alignment_ok: bool | None = None
    if use_pbvs:
        avail_before_pbvs = _avail_steps(cur)
        if avail_before_pbvs < 24:
            return _cap_reply(cur, "pbvs", extra={"step_breakdown": {"reorient": s_reorient - s0, "carry": s_carry - s_reorient, "total": s_carry - s0}})
        pre_z = min(top_z, entry_z + 0.025)
        if abs(jaw_center(cur["robot"][f"{arm}_ee_pose"])[2] - pre_z) > 0.010:
            ok_pre, cur, drop_p, pre_reason = _stream_pose_path(arm, [active_x, active_y, pre_z], q, opening=None, max_step_m=0.010, settle_steps=2, pos_tol=0.012, check_drop=holding)
            if not ok_pre or drop_p:
                return {**summary(cur, label=f"insert_{arm}_pbvs_pre_stopped", verify_arm=arm, save_verify=True),
                        "ok": False, "failed_phase": "pbvs_pre", "reason": pre_reason or ("grasp_lost" if drop_p else "motion_failed")}
        obs_use = ("right" if arm == "left" else "left") if observer_arm == "auto" else observer_arm
        tgt_z = float(target_rack_z) if target_rack_z is not None else max(TABLE_Z + 0.04, entry_z - float(bottom_below_jaw_m))
        pbvs_iters = 1 if _avail_steps(cur) < 42 else 2
        pbvs_report = visual_servo_align(arm, [active_x, active_y, tgt_z], observer_arm=obs_use, task_kind=task_kind, bottom_below_jaw_m=bottom_below_jaw_m, max_iters=pbvs_iters)
        if pbvs_report.get("grasp_alarm") or pbvs_report.get("reason") == "grasp_lost":
            return pbvs_report
        alignment_ok = bool(pbvs_report.get("ok") and pbvs_report.get("converged") and pbvs_report.get("reason") != "no_detection")
        if pbvs_report.get("reason") == "need_view" or (require_pbvs_ok and not alignment_ok):
            if pbvs_report.get("reason") != "need_view":
                reach(arm, [*flange_for_jaw([active_x, active_y, top_z], q), *q], opening=None, max_steps=10, pos_tol=0.02)
            return {**summary(state(), label=f"insert_{arm}_pbvs_gate_failed", verify_arm=arm, save_verify=True),
                    "ok": False, "failed_phase": "pbvs_gate", "reason": pbvs_report.get("reason") or "pbvs_not_converged",
                    "alignment_ok": False, "jaw_depth_reached": False, "open_and_retreat_ok": False, "seated_ok": None, "release_stable_ok": None, "pbvs": pbvs_report}
        cur = state()
        aj = jaw_center(cur["robot"][f"{arm}_ee_pose"])
        active_x, active_y = float(aj[0]), float(aj[1])
        if auto_radial_side and quat is None:
            q = side_quat(radial_approach_yaw(arm, (active_x, active_y)), roll_deg=roll_deg)
    s_pbvs = int(cur["step"])

    # Atomic tail preflight: NEVER descend unless full [descend -> open -> hold -> horizontal retreat -> lift] fits budget!
    fwd_vec = rotate_vec(q, [1.0, 0.0, 0.0])
    if abs(fwd_vec[2]) < 0.35:
        ret_vec = [-0.055 * fwd_vec[0], -0.055 * fwd_vec[1], 0.0]
        post_lift = top_z
    else:
        ret_vec = [0.0, 0.0, max(0.055, top_z - seat_z)]
        post_lift = None
    def _descend_once(dx: float, dy: float):
        snap = state()
        plan = _tube_tail(arm, dx, dy, entry_z, seat_z, q, ret_vec, post_lift, _opening(snap, arm),
                          _carry_guards(snap, arm, _opening(snap, arm), watch=holding, allow_widen=True),
                          min_open_gap_mm, rack_id)
        guards = {"manipulate": True, "pos_tol_mm": 22, "rot_tol_deg": 12, "cruise": True}
        pv = preview(plan, guards=guards)
        if not pv.get("ok"):
            return False, snap, (pv.get("stopped") or {}).get("reason", "preview_failed"), pv
        if _avail_steps(snap) < pv["est_step_cost"]:
            return False, snap, "budget", pv
        r = run(plan, guards=guards, plan_digest=pv["plan_digest"], observation_id=pv["observation_id"], stop_after=2)
        return r["ok"], state(), _stop_reason(r), None

    ok_d, cur, err_d, failed_preview = _descend_once(active_x, active_y)
    if failed_preview is not None:
        budget = err_d in ("budget", "budget_exhausted")
        return _cap_reply(cur, "atomic_tail_budget_guard" if budget else "atomic_tail_preflight",
                          extra={"reason": "insufficient_budget_for_insert_and_retreat" if budget else err_d,
                                 "stopped": failed_preview.get("stopped"), "pbvs": pbvs_report})
    if err_d == "grasp_lost":
        return {**summary(cur, label=f"insert_{arm}_grasp_alarm_descend", verify_arm=arm, save_verify=True),
                "ok": False, "failed_phase": "descend", "reason": "grasp_lost",
                "alignment_ok": alignment_ok, "jaw_depth_reached": False, "open_and_retreat_ok": False, "seated_ok": None, "release_stable_ok": None, "pbvs": pbvs_report}

    search_used = False
    if not ok_d and compliant_search and _avail_steps(cur) >= 24:
        search_used = True
        z_back = min(top_z, max(entry_z + 0.010, jaw_center(cur["robot"][f"{arm}_ee_pose"])[2] + 0.010))
        reach(arm, [*flange_for_jaw([active_x, active_y, z_back], q), *q], opening=None, max_steps=6, pos_tol=0.015, allow_widen=True)
        for dpx, dpy in ((0.0045, 0.0), (-0.0045, 0.0), (0.0, 0.0045), (0.0, -0.0045)):
            if _avail_steps(state()) < 22:
                break
            px, py = active_x + dpx, active_y + dpy
            reach(arm, [*flange_for_jaw([px, py, z_back], q), *q], opening=None, max_steps=5, pos_tol=0.012, allow_widen=True)
            ok_p, cur, retry_reason, failed_preview = _descend_once(px, py)
            if failed_preview is not None or retry_reason == "grasp_lost":
                return {**summary(cur, save_verify=False), "ok": False, "failed_phase": "retry",
                        "reason": retry_reason, "stopped": (failed_preview or {}).get("stopped")}
            if ok_p:
                active_x, active_y, ok_d = px, py, True
                break
            reach(arm, [*flange_for_jaw([px, py, z_back], q), *q], opening=None, max_steps=5, pos_tol=0.015, allow_widen=True)
    s_desc = int(cur["step"])

    seated_jaw_z = float(jaw_center(cur["robot"][f"{arm}_ee_pose"])[2])
    jaw_depth_reached = ok_d and abs(seated_jaw_z - float(seat_z)) <= 0.014
    if not jaw_depth_reached:
        reach(arm, [*flange_for_jaw([active_x, active_y, top_z], q), *q], opening=None, max_steps=10, pos_tol=0.02, allow_widen=True)
        cur_ret = state()
        return {**summary(cur_ret, label=f"insert_{arm}_blocked_retracted", verify_arm=arm, save_verify=True),
                "ok": False, "failed_phase": "descend", "blocked": True, "reason": err_d or "seat_depth_not_reached",
                "alignment_ok": alignment_ok, "jaw_depth_reached": False, "open_and_retreat_ok": False, "seated_ok": None, "release_stable_ok": None, "pbvs": pbvs_report,
                "step_breakdown": {"reorient": s_reorient - s0, "carry": s_carry - s_reorient, "pbvs": s_pbvs - s_carry, "descend_probe": int(cur_ret["step"]) - s_pbvs, "total": int(cur_ret["step"]) - s0}}

    with motion_guards(cruise=True, contact_pairs=[f"{arm}.held.tube/{rack_id}"] if rack_id else []):
        rel_res = release_and_retreat(
            arm, retreat_vec=ret_vec, open_settle_steps=2, post_lift_z=post_lift,
            min_open_gap_mm=float(min_open_gap_mm),
        )
    cur = state()
    s_rel = int(cur["step"])
    measured_gap = _measured_gap_mm(cur, arm)
    open_and_retreat_ok = bool(rel_res.get("ok")) and measured_gap >= float(min_open_gap_mm) and float(cur["robot"][f"{arm}_ee_joint_state"][0]) >= 0.85
    bd = {
        "reorient": s_reorient - s0,
        "carry": s_carry - s_reorient,
        "pbvs": s_pbvs - s_carry,
        "descend_probe": s_desc - s_pbvs,
        "release_retreat": s_rel - s_desc,
        "total": s_rel - s0,
    }
    if not open_and_retreat_ok:
        return {**rel_res, "ok": False, "alignment_ok": alignment_ok, "jaw_depth_reached": jaw_depth_reached,
                "open_and_retreat_ok": False, "seated_ok": None, "release_stable_ok": None, "gap_mm": round(measured_gap, 2), "pbvs": pbvs_report, "step_breakdown": bd}

    res = summary(cur, label=f"insert_{arm}_done", verify_arm=arm, save_verify=True)
    res.update(
        ok=bool(jaw_depth_reached and open_and_retreat_ok and (alignment_ok is not False)),
        alignment_ok=alignment_ok, jaw_depth_reached=jaw_depth_reached, open_and_retreat_ok=open_and_retreat_ok,
        seated_ok=None, release_stable_ok=None,
        next_allowed="inspect_current_views", observation_id=cur["step"], before_release_observation_id=s_desc,
        gap_mm=round(measured_gap, 2), pbvs=pbvs_report, compliant_search_triggered=search_used,
        step_breakdown=bd,
        requested_target_world=[round(active_x, 4), round(active_y, 4), round(seat_z, 4)],
        target_world=[round(active_x, 4), round(active_y, 4), round(seat_z, 4)],
    )
    if task_kind == "insert_tubes" and cur.get("task") == "insert_tubes" and target_rack_z is not None:
        res["rack_update"] = refresh_seated_tube([x, y, target_rack_z], st=cur)
    return res


def measure_held_tube_bottom_offset(arm: str, fallback_m: float, *, observer_arm: str | None = None, st: dict | None = None) -> float:
    cur = state() if st is None else st
    jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])
    cams = ([f"{observer_arm}_wrist"] if observer_arm in ("left", "right") and observer_arm != arm else []) + ["head", f"{arm}_wrist"]
    features, projected = {}, []
    for cam_name in cams:
        try:
            kp = _extract_servo_keypoints(
                _read_bgr(_frame_for_cam(cam_name, cur)), cam_name, cur,
                [jaw[0], jaw[1], max(TABLE_Z + 0.02, jaw[2] - float(fallback_m) - 0.02)],
                jaw, task_kind="insert_tubes", bottom_below_jaw_m=float(fallback_m),
            )
            tip_uv = kp.get("tip_uv")
            if tip_uv is None:
                continue
            features[cam_name] = tip_uv
            origin, ray = _cam_ray(float(tip_uv[0]), float(tip_uv[1]), cam=cam_name, st=cur)
            denom = float(ray[0] * ray[0] + ray[1] * ray[1])
            if denom < 1e-6:
                continue
            t = ((jaw[0] - float(origin[0])) * float(ray[0]) + (jaw[1] - float(origin[1])) * float(ray[1])) / denom
            if t > 0.02:
                m_val = float(jaw[2]) - (float(origin[2]) + t * float(ray[2]))
                if 0.045 <= m_val <= 0.095:
                    projected.append(m_val)
        except (OSError, ValueError, cv2.error):
            continue
    measured = remeasure_in_hand_sag(arm, features, expected_below_m=fallback_m, obs=cur)
    if measured["ok"] and 0.045 <= measured["below_jaw_m"] <= 0.095:
        return round(measured["below_jaw_m"], 4)
    return round(projected[0] if projected else max(0.045, min(0.095, float(fallback_m))), 4)


def _tube_pick_steps(tubes, bottom_offsets, park=None):
    """Shared motion clock for one or two horizontal tube grasps."""
    bands = {arm: [1., 86.] for arm in tubes}
    hold = {"keep_gap_mm": bands, "max_tcp_step_mm": 12., "track_grasp_band": True}
    approach = {"kind": "move_ee", "reference": "jaw", "space": "joint", "settle_ticks": 2,
                "guards": {"max_tcp_step_mm": 26.}}
    descend = {"kind": "move_ee", "reference": "jaw", "space": "cartesian", "settle_ticks": 2}
    partial = [{"kind": "gripper", "ticks": 2} for _ in range(2)]
    close = {"kind": "gripper", "ticks": 7, "guards": {"expect_gap_mm": bands}, "attach_on_close": {}}
    lift = {"kind": "move_ee", "reference": "jaw", "space": "cartesian", "settle_ticks": 1, "guards": hold}
    clear = {**lift, "space": "joint"}
    for arm, tube in tubes.items():
        x, y = tube["grasp_xy"]
        z = tube.get("jaw_z", TABLE_Z + .015)
        q = down_quat(grasp_yaw_for_top_dir(tube["top_dir_xy"]))
        bottom = bottom_offsets[arm]
        for step, height, opening in ((approach, z + .075, 1.), (descend, z, 1.),
                                      (lift, z + .030, 0.), (clear, max(TABLE_Z + bottom + .024, z + .06), 0.)):
            step[arm] = {"pose": [*flange_for_jaw([x, y, height], q), *q], "opening": opening}
        for step, opening in zip(partial, (.45, .15)):
            step[arm] = {"opening": opening}
        close[arm] = {"opening": 0.}
        close["attach_on_close"][arm] = [{"name": "tube", "p0_local": [0., 0., -bottom],
                                         "p1_local": [0., 0., max(.015, tube.get("length_m", .11) - bottom)],
                                         "radius_m": .014}]
    if park:
        approach[park] = {"q": HOME_ROBOT[f"{park}_arm_joint_state"], "opening": 1.}
    return [approach, descend, *partial, close, lift, clear]


@_composite
def pick_tube_pair(left_tube: dict, right_tube: dict, *, preview_only: bool = False) -> dict:
    """Pick and lift two distinct detected tubes together; leave both held for separate insertions."""
    cur = state()
    tubes = {"left": left_tube, "right": right_tube}
    if (math.dist(left_tube["grasp_xy"], right_tube["grasp_xy"]) < 1e-5 or
            (left_tube.get("id") is not None and left_tube["id"] == right_tube.get("id"))):
        raise ValueError("Assign distinct detected tubes to the two arms")
    if any((cur.get("held_capsules") or {}).values()) or any(_measured_grasp_gap(cur, a) for a in tubes):
        return {"ok": False, "reason": "arm_already_holding", "step_cost": 0}
    offsets = {a: t.get("bottom_below_jaw_m", .58 * t.get("length_m", .11)) for a, t in tubes.items()}
    plan = _tube_pick_steps(tubes, offsets)
    guards = {"manipulate": True, "cruise": True, "pos_tol_mm": 16, "rot_tol_deg": 10}
    checked = preview(plan, guards=guards)
    if preview_only or not checked["ok"]:
        return checked
    return run(plan, guards=guards, plan_digest=checked["plan_digest"], observation_id=checked["observation_id"])


@_record_attempt
@_composite
@_operation_budget
def execute_tube_macro(
    arm: str, tube: dict, hole_xyz: Sequence[float], rack_top_z: float, *,
    observer_arm: str | None = None, park_other_arm: bool = False, already_held: bool = False,
    bottom_below_jaw_m: float | None = None, require_pbvs_ok: bool = True,
    rack_id: str | None = None, min_reserve_steps: int = 40, max_tube_steps: int | None = None,
    deadline_step: int | None = None, attempt_id: str | None = None, preview_only: bool = False,
) -> dict:
    """Single-call tube insertion macro with 0-step preview, per-tube step budget cap, and phase breakdown."""
    cur = state()
    step0 = int(cur["step"])
    gx, gy = float(tube["grasp_xy"][0]), float(tube["grasp_xy"][1])
    gz = float(tube.get("jaw_z", TABLE_Z + 0.015))
    top_dir = tube["top_dir_xy"]
    hx, hy = float(hole_xyz[0]), float(hole_xyz[1])
    init_bottom = float(
        bottom_below_jaw_m if bottom_below_jaw_m is not None
        else tube.get("bottom_below_jaw_m", 0.58 * float(tube["length_m"]) if "length_m" in tube else 0.062)
    )
    deadline_step = min(int(deadline_step), cur["max_actions"]) if deadline_step is not None else cur["max_actions"]
    other = "right" if arm == "left" else "left"
    radial = radial_approach_yaw(arm, (hx, hy))
    tube_len = float(tube.get("length_m", .11))
    carrying = (cur.get("held_capsules") or {}).get(arm, [])
    if carrying and not already_held:
        return {"ok": False, "reason": "arm_already_holding", "step_cost": 0}
    if already_held and (not any("tube" in str(c.get("name", "")).lower() for c in carrying)
                         or _opening(cur, arm) >= .8 or _measured_gap_mm(cur, arm) < 1.):
        return {"ok": False, "reason": "held_tube_unconfirmed", "step_cost": 0}
    entry = float(rack_top_z) + init_bottom + .012
    seat = float(rack_top_z) + max(.018, init_bottom - .036)
    over = entry + .025

    def move(xyz, ori, grip, space, settle, guards=None):
        return {"kind": "move_ee", "reference": "jaw", "space": space, "settle_ticks": settle,
                arm: {"pose": [*flange_for_jaw(xyz, ori), *ori], "opening": grip}, "guards": guards or {}}

    park = other if (park_other_arm and not (cur.get("held_capsules") or {}).get(other)
                     and _opening(cur, other) >= .8 and not _at_home(cur["robot"], other)) else None
    prefix = [] if already_held else _tube_pick_steps({arm: tube}, {arm: init_bottom}, park=park)
    grip = _opening(cur, arm) if already_held else 0.
    if already_held:
        gx, gy, _ = jaw_center(cur["robot"][f"{arm}_ee_pose"])
    hold = {"keep_gap_mm": {arm: [1., 86.]}, "max_tcp_step_mm": 12., "track_grasp_band": True}
    carry = {**hold, "max_payload_step_mm": 12., "max_payload_angular_accel_rad": .065}
    # Reserve two short PBVS corrections. Their actual paths depend on post-grasp RGB.
    allowance = 12
    budget = min(deadline_step - step0, cur["remaining_steps"] - int(min_reserve_steps))
    guards = {"manipulate": True, "pos_tol_mm": 16, "rot_tol_deg": 10, "cruise": True}
    checks = {}
    fit = False
    best_nominal = None
    # Try radial first. Oblique approaches change both wrist clearance and the retreat direction.
    candidates = [(route, offset) for offset in (0., -25., 25.) for route in ("combined", "rotate_first")]
    for route, offset in candidates:
        key = route if offset == 0 else f"{route}_{offset:+g}"
        q = side_quat(radial + offset)
        transit = move([hx, hy, over], q, grip, "cartesian", 2, carry)
        axis = rotate_vec(q, [1., 0., 0.])
        tail = _tube_tail(arm, hx, hy, entry, seat, q, [-.055 * axis[0], -.055 * axis[1], 0.],
                          over, grip, hold, 44., rack_id)
        middle = [] if route == "combined" else [move([gx, gy, over], q, grip, "joint", 1, carry)]
        plan = [*prefix, *middle, transit, *tail]
        pv = preview(plan, guards=guards)
        checks[key] = pv.get("stopped") or {"ok": True}
        if pv.get("ok"):
            costs = pv["segment_costs"]
            total = sum(costs) + allowance
            if best_nominal is None or total < best_nominal[0]:
                best_nominal = (total, route, key, pv, q, offset)
            home = pv["est_return_steps"]
            available = min(budget, cur["remaining_steps"] - home - (4 if home else 0))
            if total <= available:
                fit = True
                break
            checks[key] = {"reason": "budget", "est_step_cost": total, "available_steps": available}
            continue
        stop = pv.get("stopped") or {}
        # Both routes share the grasp. A common-prefix failure rules out both.
        if 0 <= stop.get("at_step", -1) < len(prefix):
            break
    if not fit and best_nominal is not None:
        _, route, key, pv, q, offset = best_nominal
    costs = pv.get("segment_costs", [])
    total = sum(costs) + allowance if costs else None
    spare = cur["remaining_steps"] - total - pv["est_return_steps"] if total is not None else None
    details = {"ok": fit, "next_allowed": "execute_macro" if fit else "replan", "preview_step_cost": 0, "est_tube_steps": total,
               "est_step_breakdown": {"pick_lift": sum(costs[:len(prefix)]) if costs else None,
                                      "carry_preentry": sum(costs[len(prefix):-len(tail)]) if costs else None,
                                      "insert_release": sum(costs[-len(tail):]) if costs else None,
                                      "pbvs_allowance": allowance, "total": total},
               "spare_steps": spare, "remaining_after_home": spare,
               "checks": checks, "route": route, "side_yaw_deg": radial + offset, "side_quat": q, "available_steps": budget, "deadline_step": deadline_step,
               "remaining_steps": cur["remaining_steps"], "min_reserve_steps": int(min_reserve_steps)}
    if not fit:
        if total is None:
            details["checked_prefix_steps"] = checks[key].get("est_step_cost")
        details.update(reason=checks[key].get("reason", "preview_failed"), failed_phase="preflight")
    if preview_only or not fit:
        return details
    # Execute the very same checked prefix. Re-anchor the contact tail to the measured tube end.
    result = run(plan, guards=guards, plan_digest=pv["plan_digest"], observation_id=pv["observation_id"],
                 stop_after=len(plan) - len(tail))
    step_pk = int(state()["step"])
    if not result["ok"]:
        return {**details, "ok": False, "next_allowed": "replan", "macro_stage": "pick_carry", "reason": _stop_reason(result),
                "stopped": result["stopped"], "step_cost": step_pk - step0}
    eff_bottom = measure_held_tube_bottom_offset(arm, init_bottom, observer_arm=observer_arm)
    attach_held_object(arm, kind="tube", length_m=tube_len, bottom_below_jaw_m=eff_bottom)
    ins = insert_vertical(
        arm, hx, hy,
        entry_z=float(rack_top_z) + eff_bottom + 0.012,
        seat_z=float(rack_top_z) + max(0.018, eff_bottom - 0.036),
        quat=q, use_pbvs=True, require_pbvs_ok=require_pbvs_ok,
        observer_arm=observer_arm, target_rack_z=float(rack_top_z),
        bottom_below_jaw_m=eff_bottom, compliant_search=True,
        deadline_step=deadline_step, min_reserve_steps=min_reserve_steps, rack_id=rack_id,
    )
    step_end = int(state()["step"])
    ins_bd = ins.get("step_breakdown") if isinstance(ins.get("step_breakdown"), dict) else {}
    ins.update(
        macro_stage="insert", route=route, side_yaw_deg=radial + offset, side_quat=q, est_tube_steps=total,
        bottom_below_jaw_m=eff_bottom,
        deadline_step=deadline_step,
        step_breakdown={
            "switch": 0,  # Concurrent with approach.
            "pick_upright": step_pk - step0,  # Legacy aggregate, includes concurrent carry.
            "insert": step_end - step_pk,
            **{f"insert_{k}": v for k, v in ins_bd.items() if k != "total"},
            "total": step_end - step0,
        },
    )
    return ins


# ---------------------------------------------------------------------------
# Mug hanging planner & slide_and_release
# ---------------------------------------------------------------------------

def plan_hook_hang(
    arm: str, mug_xy: Sequence[float], handle_xy: Sequence[float], mug_radius: float,
    peg_base_xyz: Sequence[float], peg_tip_xyz: Sequence[float], *,
    rim_z: float | None = None, grasp_depth_m: float = 0.018, handle_below_rim_m: float = 0.048,
    lead_m: float = 0.030, depth_m: float = 0.055,
    roll_candidates_deg: Sequence[float] = (0.0, 20.0, -20.0, 35.0, -35.0, 50.0, -50.0),
    check_ik: bool = True,
) -> dict:
    """0-step 90-degree handle-hole mug hanging planner with automatic branch-axis roll IK search."""
    mxy, hxy = np.asarray(list(mug_xy)[:2], dtype=float), np.asarray(list(handle_xy)[:2], dtype=float)
    r = max(0.020, float(mug_radius))
    h_vec = hxy - mxy
    h_norm = float(np.linalg.norm(h_vec))
    if h_norm < 1e-4:
        raise ValueError("handle_xy must differ from mug_xy")
    h_init = h_vec / h_norm
    handle_center_r = max(r + 0.010, min(r + 0.032, h_norm))

    p_base, p_tip = np.asarray(list(peg_base_xyz)[:3], dtype=float), np.asarray(list(peg_tip_xyz)[:3], dtype=float)
    b_vec = p_tip - p_base
    b_len = float(np.linalg.norm(b_vec))
    if b_len < 1e-4 or float(np.linalg.norm(b_vec[:2])) < 1e-4:
        raise ValueError("peg_tip_xyz must extend horizontally from peg_base_xyz")
    b_hat = b_vec / b_len
    b_xy = b_vec[:2] / float(np.linalg.norm(b_vec[:2]))

    v_arm = np.array([p_tip[0] - float(HOME_ROBOT[f"{arm}_ee_pose"][0]), p_tip[1] - (float(HOME_ROBOT[f"{arm}_ee_pose"][1]) - 0.10)])
    c1, c2 = np.array([-b_xy[1], b_xy[0]]), np.array([b_xy[1], -b_xy[0]])
    h_target = c1 if float(np.dot(c1, v_arm)) >= float(np.dot(c2, v_arm)) else c2

    theta_init = math.degrees(math.atan2(float(h_init[1]), float(h_init[0])))
    theta_target = math.degrees(math.atan2(float(h_target[1]), float(h_target[0])))
    raw_delta = ((theta_target - theta_init + 180.0) % 360.0) - 180.0
    cand_picks = [((theta_init + 180.0) % 360.0) - 180.0, ((theta_init + 360.0) % 360.0) - 180.0]
    cand_deltas = [raw_delta, raw_delta - 360.0 if raw_delta > 0 else raw_delta + 360.0]
    _, pick_yaw_deg, hang_yaw_deg, delta_yaw_deg = min(
        ((max(abs(py), abs(py + dy)) + 0.15 * abs(dy), py, py + dy, dy) for py in cand_picks for dy in cand_deltas),
        key=lambda x: x[0],
    )
    grasp_xy = mxy - r * h_init
    rz = float(rim_z) if rim_z is not None else float(TABLE_Z) + 0.085
    grasp_z = max(float(TABLE_Z) + 0.025, rz - float(grasp_depth_m))
    jaw_to_handle_base = np.array([(r + handle_center_r) * float(h_target[0]), (r + handle_center_r) * float(h_target[1]), -(float(handle_below_rim_m) - float(grasp_depth_m))])
    eff_depth = min(float(depth_m), max(0.025, b_len - 0.028))

    # Search roll around branch axis b_hat so tilted insertion poses are found in 0 sim steps
    q_hang_base = down_quat(float(hang_yaw_deg))
    chosen_roll = 0.0
    chosen_quat = q_hang_base
    chosen_start = p_tip + float(lead_m) * b_hat - jaw_to_handle_base
    chosen_end = p_tip - eff_depth * b_hat - jaw_to_handle_base
    chosen_j2h = jaw_to_handle_base
    slide_ok = True

    if check_ik and KIN is not None:
        slide_ok = False
        for roll_deg in roll_candidates_deg:
            rad = math.radians(float(roll_deg))
            ax = b_hat
            q_rot = [math.cos(0.5 * rad), *(math.sin(0.5 * rad) * ax).tolist()]
            q_cand = _quat_norm(quat_mul(q_rot, q_hang_base))
            j2h_cand = np.asarray(rotate_vec(q_rot, jaw_to_handle_base.tolist()), dtype=float)
            s_cand = p_tip + float(lead_m) * b_hat - j2h_cand
            e_cand = p_tip - eff_depth * b_hat - j2h_cand
            cs = check_pose_collision(arm, s_cand.tolist(), q_cand)
            if not cs.get("ok"):
                continue
            ce = check_pose_collision(arm, e_cand.tolist(), q_cand, q_init=cs.get("q"))
            if not ce.get("ok"):
                continue
            chosen_roll = float(roll_deg)
            chosen_quat = q_cand
            chosen_start = s_cand
            chosen_end = e_cand
            chosen_j2h = j2h_cand
            slide_ok = True
            break

    return {
        "arm": arm,
        "ok": bool(slide_ok),
        "slide_ok": bool(slide_ok),
        "grasp_xy": [round(float(grasp_xy[0]), 4), round(float(grasp_xy[1]), 4)],
        "grasp_z": round(float(grasp_z), 4),
        "pick_yaw_deg": round(float(pick_yaw_deg), 1),
        "hang_yaw_deg": round(float(hang_yaw_deg), 1),
        "branch_roll_deg": round(float(chosen_roll), 1),
        "quat_wxyz": [round(float(v), 5) for v in chosen_quat],
        "mid_yaw_deg": round(float(pick_yaw_deg + 0.5 * delta_yaw_deg), 1) if abs(delta_yaw_deg) > 130.0 else None,
        "delta_yaw_deg": round(float(delta_yaw_deg), 1),
        "needs_two_step_turn": bool(abs(delta_yaw_deg) > 130.0),
        "h_init": [round(float(h_init[0]), 3), round(float(h_init[1]), 3)],
        "h_target": [round(float(h_target[0]), 3), round(float(h_target[1]), 3)],
        "jaw_to_handle_xyz": [round(float(v), 4) for v in chosen_j2h],
        "start_xyz": [round(float(v), 4) for v in chosen_start],
        "end_xyz": [round(float(v), 4) for v in chosen_end],
    }


@_record_attempt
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
    pause_before_slide: bool = False,
    release_after_slide: bool = True,
    observer_target_xyz: Sequence[float] | None = None,
    keep_observer: bool = False,
    annotate_preview: bool = False,
    peg_id: str | None = None,
    max_slide_gap_widen_mm: float = 2.5,
    allow_unverified_release: bool = False,
) -> dict:
    """Hook/peg threading with optional shared-clock observer aim, preview overlay, and allow_widen contact slide."""
    q = _quat_norm(quat) if quat is not None else orient_quat(yaw_deg, pitch_deg, roll_deg)
    s, e = np.asarray(list(start_xyz), dtype=float), np.asarray(list(end_xyz), dtype=float)
    cur = state()
    idle_arm = "right" if arm == "left" else "left"
    idle_jaw = np.asarray(jaw_center(cur["robot"][f"{idle_arm}_ee_pose"]), dtype=float)
    idle_home_jaw = np.asarray(jaw_center(HOME_ROBOT[f"{idle_arm}_ee_pose"]), dtype=float)
    if (not keep_observer and observer_target_xyz is None and float(cur["robot"][f"{idle_arm}_ee_joint_state"][0]) >= 0.85
            and (float(np.linalg.norm(idle_jaw - idle_home_jaw)) > 0.12
                 or float(np.linalg.norm(idle_jaw[:2] - s[:2])) < 0.28
                 or float(np.linalg.norm(idle_jaw[:2] - e[:2])) < 0.28)):
        park(idle_arm)
        cur = state()

    cur_pose = cur["robot"][f"{arm}_ee_pose"]
    cur_jaw = jaw_center(cur_pose)
    cur_q = _quat_norm(cur_pose[3:])
    holding = float(cur["robot"][f"{arm}_ee_joint_state"][0]) >= 0.014
    if quat_angle_deg(cur_q, q) > 12.0:
        ro = reorient_in_hand(arm, q, target_jaw_xyz=[cur_jaw[0], cur_jaw[1], max(cur_jaw[2], float(s[2]))])
        if not ro.get("ok"):
            return ro
        cur = state()

    concurrent = None
    if observer_target_xyz is not None:
        work = {
            "kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw(s, q), *q]},
            "settle_ticks": 4, "guards": _carry_guards(cur, arm, _opening(cur, arm), watch=True) if holding else {},
        }
        with motion_guards(pos_tol_mm=17):
            concurrent = aim_idle_arm_camera(idle_arm, observer_target_xyz, mode="hang", slide_axis_xy=(e - s)[:2], work_step=work)
    if concurrent and concurrent.get("motion_ok"):
        ok_s, cur, drop_s, err_s = True, state(), False, ""
    elif concurrent and concurrent.get("step_cost", 0):
        cur = state()
        err_s = (concurrent.get("stopped") or {}).get("reason", "observer_approach_stopped")
        ok_s, drop_s = False, (err_s == "grasp_lost")
    else:
        ok_s, cur, drop_s, err_s = _stream_pose_path(arm, s.tolist(), q, opening=None, max_step_m=0.011, max_step_deg=8.0, settle_steps=5, pos_tol=0.014, check_drop=holding)
    if drop_s or not ok_s:
        return {**summary(cur, label=f"slide_{arm}_start_failed", verify_arm=arm, save_verify=True),
                "ok": False, "failed_phase": "start", "dropped": drop_s, "reason": err_s}

    if pause_before_slide:
        res = summary(cur, label=f"slide_{arm}_ready_at_start", verify_arm=arm, save_verify=True)
        res.update(ok=True, paused_at_start=True, observer_ready=bool(concurrent and concurrent.get("ok")))
        if annotate_preview:
            slide_plan = [{"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw(e, q), *q], "opening": _opening(cur, arm)}, "settle_ticks": 3}]
            pv = preview_and_annotate(slide_plan, targets={"slide_end": e.tolist()}, out_prefix="hang_slide")
            res["overlay_images"] = pv.get("overlay_images")
        return res

    # Allow finger gap widening during peg engagement contact so watchdog never false-aborts,
    # then inspect post-slide gap delta so abnormal prying/slipping blocks blind release!
    # Only an explicitly modeled handle may contact the intended peg.
    pre_slide_gap_mm = _measured_gap_mm(cur, arm) if holding else None
    with motion_guards(contact_pairs=[f"{arm}.held.handle/{peg_id}"] if peg_id else []):
        ok_sl, cur, drop_sl, err_sl = _stream_pose_path(
            arm, e.tolist(), q, opening=None, max_step_m=0.008, max_step_deg=6.0,
            settle_steps=4, pos_tol=0.015, abort_on_stall=True, check_drop=holding, allow_widen=True,
        )
    post_slide_gap_mm = _measured_gap_mm(cur, arm) if holding else None
    gap_delta_mm = (
        round(float(post_slide_gap_mm) - float(pre_slide_gap_mm), 2)
        if pre_slide_gap_mm is not None and post_slide_gap_mm is not None else None
    )
    slide_pos_err_mm = round(math.dist(jaw_center(cur["robot"][f"{arm}_ee_pose"]), e.tolist()) * 1000.0, 2)
    gap_anomaly = (gap_delta_mm is not None and gap_delta_mm > float(max_slide_gap_widen_mm))

    if drop_sl or not ok_sl:
        return {**summary(cur, label=f"slide_{arm}_blocked", verify_arm=arm, save_verify=True),
                "ok": False, "failed_phase": "slide", "dropped": drop_sl, "blocked": not drop_sl, "reason": err_sl,
                "release_safe": False, "pre_slide_gap_mm": round(pre_slide_gap_mm, 2) if pre_slide_gap_mm is not None else None,
                "post_slide_gap_mm": round(post_slide_gap_mm, 2) if post_slide_gap_mm is not None else None,
                "gap_delta_mm": gap_delta_mm, "slide_pos_err_mm": slide_pos_err_mm}

    telemetry = {
        "pre_slide_gap_mm": round(pre_slide_gap_mm, 2) if pre_slide_gap_mm is not None else None,
        "post_slide_gap_mm": round(post_slide_gap_mm, 2) if post_slide_gap_mm is not None else None,
        "gap_delta_mm": gap_delta_mm,
        "slide_pos_err_mm": slide_pos_err_mm,
        "release_safe": not gap_anomaly,
    }
    if not release_after_slide:
        res_hold = {
            **summary(cur, label=f"slide_{arm}_engaged_hold", verify_arm=arm, save_verify=True),
            "ok": not gap_anomaly, "paused_before_release": True,
            "slid_to": [round(float(v), 4) for v in e], **telemetry,
        }
        if gap_anomaly:
            res_hold["reason"] = "gripper_gap_widened_during_slide"
        return res_hold

    if gap_anomaly and not allow_unverified_release:
        return {
            **summary(cur, label=f"slide_{arm}_release_blocked_gap_widen", verify_arm=arm, save_verify=True),
            "ok": False, "failed_phase": "pre_release_guard", "paused_before_release": True,
            "reason": "gripper_gap_widened_during_slide", **telemetry,
        }

    rel = e + np.array([0.0, 0.0, float(settle_dz)], dtype=float)
    if retreat_vec is not None:
        rvec = list(retreat_vec)
    elif retreat_xyz is not None:
        rvec = (np.asarray(list(retreat_xyz), dtype=float) - rel).tolist()
    elif float(rotate_vec(q, (1.0, 0.0, 0.0))[2]) < -0.65:
        rvec = [0.0, 0.0, 0.075]
    else:
        sv = e - s
        sn = float(np.linalg.norm(sv))
        back = (-sv / sn) * 0.055 if sn > 1e-4 else np.array([0.0, -0.055, 0.0])
        rvec = [float(back[0]), float(back[1]), float(min(0.0, back[2]) - 0.015)]

    rel_res = release_and_retreat(arm, retreat_vec=rvec, settle_dz=float(settle_dz), open_settle_steps=int(open_settle_steps))
    if not rel_res.get("ok"):
        return {**rel_res, **telemetry}
    return {**summary(state(), label=f"slide_{arm}_done", verify_arm=arm, save_verify=True), "ok": True, **telemetry}


# ---------------------------------------------------------------------------
# Container packing, bowl rim stacking & candidate ranking
# ---------------------------------------------------------------------------

def _entry_wall_geometry(container):
    # Manual RGB corrections to a wall or flap supersede its original measurement.
    walls = {w["id"]: w for w in (container or {}).get("entry_walls", [])}
    for obj in active_obstacles():
        name = str(obj.get("id", "")).lower()
        if "size_xyz" in obj and (name.startswith("container/") or "flap" in name):
            walls[obj["id"]] = obj
    return walls


def _wall_axes(wall):
    a = math.radians(float(wall.get("yaw_deg", 0)))
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def _front_entry_points(start, target, walls, container, radius):
    near = walls.get("container/near")
    if near is None and not (container or {}).get("outer_xy_bounds"):
        return []
    axes = _wall_axes(near or {})
    if axes[1, 1] < 0:
        axes *= -1
    if near is not None:
        # Project all rotated wall/flap corners to the box frame.
        corners = []
        for wall in walls.values():
            half = np.asarray(wall["size_xyz"][:2]) / 2
            offsets = np.array([[-1,-1], [-1,1], [1,-1], [1,1]]) * half
            corners.extend(np.asarray(wall["center_xyz"][:2]) + offsets @ _wall_axes(wall).T)
        local = np.asarray(corners) @ axes
        low, high = local.min(axis=0), local.max(axis=0)
    else:
        x0,y0,x1,y1 = container["outer_xy_bounds"]
        low, high = np.array([x0,y0]), np.array([x1,y1])
    start_uv, target_uv = np.asarray(start) @ axes, np.asarray(target) @ axes
    front_v = low[1] - radius - .025
    points = []
    if start_uv[1] > front_v and not (low[0] < start_uv[0] < high[0] and low[1] < start_uv[1] < high[1]):
        side_u = low[0]-radius-.025 if start_uv[0] < (low[0]+high[0])/2 else high[0]+radius+.025
        if start_uv[1] > high[1]:
            points.append([side_u, max(start_uv[1], high[1]+radius+.025)])
        if start_uv[0] < low[0] or start_uv[0] > high[0] or start_uv[1] > high[1]:
            points.append([side_u, front_v])
    points.append([target_uv[0], front_v])
    return [(axes @ pt).tolist() for pt in points]


def _crossing_height(points, walls, pad):
    top = None
    for wall in walls.values():
        center = np.asarray(wall["center_xyz"])
        half = np.asarray(wall["size_xyz"]) / 2
        local = (np.asarray(points) - center[:2]) @ _wall_axes(wall)
        rect = (-half[0]-pad, -half[1]-pad, half[0]+pad, half[1]+pad)
        if any(_seg_hits_rect(*a, *b, rect) for a,b in zip(local, local[1:])):
            z = center[2] + half[2]
            top = z if top is None else max(top, z)
    return top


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
    held_size_xy: Sequence[float] | None = None,
    held_half_z: float = 0.030,
    auto_tilt_far: bool = True,
    annotate_preview: bool = False,
    final_release: bool = False,
    preview_only: bool = False,
) -> dict:
    """Single-batch container placement checked directly against SceneModel hollow container/* walls."""
    before_head = state()["frame"]
    tx, ty = float(x), float(y)
    fz = float(floor_z) if floor_z is not None else (float(container["floor_z"]) if container else TABLE_Z + 0.018)
    rim_z = float(container["rim_z"]) if container and "rim_z" in container else TABLE_Z + 0.13

    held_hx = held_hy = 0.0
    if held_size_xy is not None and len(held_size_xy) >= 2:
        hsx, hsy = float(held_size_xy[0]), float(held_size_xy[1])
        ca, sa = abs(math.cos(math.radians(float(yaw_deg)))), abs(math.sin(math.radians(float(yaw_deg))))
        held_hx, held_hy = 0.5 * (hsx * ca + hsy * sa), 0.5 * (hsx * sa + hsy * ca)

    clamped = False
    if container and clamp_to_safe and "safe_drop_bounds" in container:
        sx0, sy0, sx1, sy1 = [float(v) for v in container["safe_drop_bounds"]]
        ix0 = min(0.5 * (sx0 + sx1), sx0 + min(held_hx, 0.40 * max(0.0, sx1 - sx0)))
        ix1 = max(0.5 * (sx0 + sx1), sx1 - min(held_hx, 0.40 * max(0.0, sx1 - sx0)))
        iy0 = min(0.5 * (sy0 + sy1), sy0 + min(held_hy, 0.40 * max(0.0, sy1 - sy0)))
        iy1 = max(0.5 * (sy0 + sy1), sy1 - min(held_hy, 0.40 * max(0.0, sy1 - sy0)))
        nx, ny = max(ix0, min(ix1, tx)), max(iy0, min(iy1, ty))
        if abs(nx - tx) > 1e-4 or abs(ny - ty) > 1e-4:
            tx, ty, clamped = nx, ny, True

    cur = state()
    cur_jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])
    grip_cmd = _opening(cur, arm)
    carry_g = _carry_guards(cur, arm, grip_cmd, watch=(grip_cmd < 0.8))
    drop_z = max(fz + float(drop_clearance), TABLE_Z + 0.045)
    walls = _entry_wall_geometry(container)
    caps = held_envelopes().get(arm, [])
    radius = .5 * math.hypot(*held_size_xy[:2]) if held_size_xy is not None else .025
    for cap in caps:
        radius = max(radius, *(np.linalg.norm(cap[k]) + cap["radius_m"] for k in ("p0_local", "p1_local")))
    target = [tx, ty]
    initial = [list(via_xy[:2])] if via_xy is not None else []
    origin = list(cur_jaw[:2])
    front = _front_entry_points(initial[-1] if initial else origin, target, walls, container, radius)
    paths = [("direct", initial)]
    if front:
        paths.append(("front", initial + front))
    pitches = (0., 12., 20., 28.) if auto_tilt_far and not pitch_deg and not roll_deg else (pitch_deg,)
    plan_guards = {"manipulate": True, "pos_tol_mm": 18, "rot_tol_deg": 10}
    desc_guards = _carry_guards(cur, arm, grip_cmd, watch=grip_cmd < .8, allow_widen=True, max_tcp_step_mm=8.5)
    desc_guards.update(abort_on_stall=True, max_track_err_mm=24, tracking_ticks=2, pos_tol_mm=16)
    plan_guards["check_fingers"] = True
    rejected = []
    chosen_pv = None
    for entry_route, waypoints in paths:
        crossed_top = _crossing_height([origin, *waypoints, target], walls, radius)
        edge_z = rim_z if crossed_top is None else crossed_top
        for pitch in pitches:
            chosen_q = orient_quat(yaw_deg, pitch, roll_deg)
            if held_size_xy is not None and not caps:
                # Use the supplied item dimensions when no measured attachment is available.
                # Orient the measured footprint in the requested placing frame, centered at the grasp.
                major = int(held_size_xy[1] > held_size_xy[0])
                half_length = float(held_size_xy[major]) / 2
                half_width = float(held_size_xy[1-major]) / 2
                theta = math.radians(yaw_deg + 90 * major)
                direction = [math.cos(theta)*half_length, math.sin(theta)*half_length, 0.]
                inv_q = [chosen_q[0], *(-np.array(chosen_q[1:]))]
                tip = np.asarray(rotate_vec(inv_q, direction))
                model = {"name":"payload", "p0_local":(-tip).tolist(), "p1_local":tip.tolist(),
                         "radius_m":max(.002, math.hypot(half_width, held_half_z))}
                plan_guards["held_capsules"] = {arm:[model]}
            below = float(held_half_z)
            for cap in (caps or plan_guards.get("held_capsules", {}).get(arm, [])):
                below = max(below, *(cap["radius_m"] - rotate_vec(chosen_q, cap[k])[2] for k in ("p0_local","p1_local")))
            high_z = max(cur_jaw[2], float(carry_z or 0), edge_z + below + .025)
            # Lift at the source, cross at a fixed jaw height, descend only over the target.
            def move(xyz, guards, settle):
                return {"kind":"move_ee", "reference":"jaw",
                        arm:{"pose":[*flange_for_jaw(xyz, chosen_q), *chosen_q], "opening":grip_cmd},
                        "settle_ticks":settle, "guards":guards}
            steps = [move([*origin, high_z], carry_g, 1)]
            for xy in [*waypoints, target]:
                steps.append(move([*xy, high_z], carry_g, 1))
            steps.append(move([tx, ty, drop_z], desc_guards, 2))
            pv = preview(steps, guards=plan_guards)
            if pv["ok"]:
                chosen_pv = pv
                break
            stop = pv.get("stopped") or {}
            rejected.append({"route":entry_route, "pitch_deg":pitch, "height_m":round(high_z,4), "stopped":stop})
        if chosen_pv:
            break
    if chosen_pv is None:
        stop = rejected[-1]["stopped"]
        return {"ok":False, "blocked":True, "failed_phase":"entry_preflight", "step_cost":0,
                "reason":stop.get("reason","entry_blocked"), "stopped":stop, "entry_attempts":rejected}
    route = {"entry_route":entry_route, "crossing_z":round(high_z,4), "edge_top_z":round(edge_z,4),
             "release_z":round(drop_z,4), "entry_attempts":rejected}
    print("CONTAINER_ENTRY", route, flush=True)
    if preview_only:
        return {**chosen_pv, **route, "steps":steps, "guards":plan_guards, "preview_step_cost":0}
    overlay_images = None
    if annotate_preview:
        overlay_images = preview_and_annotate(steps, guards=plan_guards, targets={"drop":[tx,ty,drop_z]},
                                              out_prefix="container_place").get("overlay_images")
    result = run(steps, guards=plan_guards, plan_digest=chosen_pv["plan_digest"], observation_id=chosen_pv["observation_id"])
    if not result["ok"]:
        stop = result.get("stopped") or {}
        descend = stop.get("at_step") == len(steps)-1
        if descend and not state()["episode_end"]:
            reach(arm, [*flange_for_jaw([tx, ty, high_z], chosen_q), *chosen_q], opening=grip_cmd,
                  max_steps=12, pos_tol=.022, allow_widen=True)
        return {**route, **summary(state(), label="container_entry_stopped", verify_arm=arm, save_verify=True),
                "ok":False, "blocked":True, "failed_phase":"descend" if descend else "carry",
                "reason":_stop_reason(result), "stopped":stop}

    rel_plan = [
        final_release_step(arm, ticks=8) if final_release else {"kind": "gripper", arm: {"opening": 1.0}, "ticks": 8},
        {"kind": "hold", "ticks": 2},
        {"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw([tx, ty, high_z], chosen_q), *chosen_q], "opening": 1.0}, "settle_ticks": 2},
    ]
    res_rel = run(rel_plan, guards={"manipulate": True, "pos_tol_mm": 22, "rot_tol_deg": 12})
    cur = state()
    if not res_rel["ok"]:
        return {**route, **summary(cur, label=f"place_in_container_{arm}_release_failed", verify_arm=arm, save_verify=True),
                "ok": False, "failed_phase": "release", "reason": _stop_reason(res_rel)}

    res = summary(cur, label=f"place_in_container_{arm}_done", save_verify=True)
    res.update(**route, ok=True, clamped=clamped, requested_target_world=[round(tx, 4), round(ty, 4), round(drop_z, 4)], overlay_images=overlay_images)
    if perception_available():
        try:
            u, v = pixel_of([tx, ty, fz])
            res["visual_diff"] = visual_diff(before_head, res["frame"], roi_xyxy=[max(0.0, u - 70), max(0.0, v - 70), u + 70, v + 70], save_overlay=f"box_diff_{res['step']:04d}.jpg")
        except Exception:
            pass
    return res


def _best_symmetric_yaw(arm: str, yaw_deg: float) -> float:
    cur_q = state()["robot"][f"{arm}_ee_pose"][3:]
    base = ((float(yaw_deg) + 180.0) % 360.0) - 180.0
    alt = ((base + 360.0) % 360.0) - 180.0
    if abs(alt - base) < 1e-3:
        alt = base - 180.0 if base > 0 else base + 180.0
    return base if abs(sum(a * b for a, b in zip(cur_q, down_quat(base)))) >= abs(sum(a * b for a, b in zip(cur_q, down_quat(alt)))) else alt


def choose_inward_phi(arm: str, target_center_xy: Sequence[float]) -> float:
    dx = float(HOME_ROBOT[f"{arm}_ee_pose"][0]) - float(target_center_xy[0])
    dy = float(HOME_ROBOT[f"{arm}_ee_pose"][1]) - float(target_center_xy[1])
    return -90.0 if math.hypot(dx, dy) < 1e-4 else round(math.degrees(math.atan2(dy, dx)), 1)


@_composite
def pick_rim(
    arm: str, center_xy: Sequence[float], radius_m: float, rim_z: float, *,
    phi_deg: float | None = None, target_center_xy: Sequence[float] | None = None,
    pinch_depth: float = 0.022, pre_open: float = 0.85, approach_dz: float = 0.075, lift_dz: float = 0.125,
) -> dict:
    """Pinch a circular thin rim radially (expect_gap_mm tuned for thin ceramic/plastic walls) and lift upright."""
    before_head = state()["frame"]
    cx, cy, rad = float(center_xy[0]), float(center_xy[1]), float(radius_m)
    base_phi = choose_inward_phi(arm, target_center_xy if target_center_xy is not None else (cx, cy)) if phi_deg is None else float(phi_deg)
    cand_phis = (
        [base_phi + d for d in (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 120.0, -120.0, 150.0, -150.0, 180.0)]
        if phi_deg is None else [base_phi]
    )
    jaw_z = max(TABLE_Z + 0.012, float(rim_z) - float(pinch_depth))

    chosen_phi = base_phi
    a = math.radians(chosen_phi)
    rx, ry = cx + rad * math.cos(a), cy + rad * math.sin(a)
    raw_yaw = ((chosen_phi + 90.0) % 180.0) - 90.0
    yaw_deg = _best_symmetric_yaw(arm, raw_yaw)
    q_pick, tilt_used = None, 0.0

    if KIN is not None:
        best_cand = None
        fallback_cand = None
        last_ik_plan: dict = {}
        for cand_phi in cand_phis:
            ca = math.radians(cand_phi)
            crx, cry = cx + rad * math.cos(ca), cy + rad * math.sin(ca)
            craw_yaw = ((cand_phi + 90.0) % 180.0) - 90.0
            ik_plan = solve_best_grasp_ik(arm, [crx, cry, jaw_z], symmetry="rim", base_yaw_deg=craw_yaw, tilt_range_deg=(0.0, 14.0, 24.0, 32.0))
            last_ik_plan = ik_plan
            if not ik_plan.get("ok"):
                continue
            cand = (cand_phi, crx, cry, ik_plan)
            if fallback_cand is None:
                fallback_cand = cand
            c_hover = check_pose_collision(arm, [crx, cry, jaw_z + float(approach_dz)], ik_plan["quat"])
            c_grasp = check_pose_collision(arm, [crx, cry, jaw_z], ik_plan["quat"], q_init=c_hover.get("q"))
            if not c_hover.get("colliding", False) and not c_grasp.get("colliding", False):
                best_cand = cand
                break
        picked = best_cand or fallback_cand
        if picked is None:
            return {**summary(state(), label=f"pick_rim_{arm}_unreachable", verify_arm=arm, save_verify=False),
                    "ok": False, "failed_phase": "ik_preflight", "reason": last_ik_plan.get("reason", "unreachable"),
                    "suggest_pull_closer": bool(last_ik_plan.get("suggest_pull_closer", True)),
                    "rim_pick": {"center_xy": [round(cx, 4), round(cy, 4)], "rim_xy": [round(rx, 4), round(ry, 4)]}}
        chosen_phi, rx, ry, ik_plan = picked
        q_pick, yaw_deg, tilt_used = ik_plan["quat"], float(ik_plan["yaw_deg"]), float(ik_plan.get("tilt_deg", 0.0))

    res = pick_world(
        arm, rx, ry, jaw_z, yaw_deg, quat=q_pick,
        approach_dz=approach_dz, lift_dz=lift_dz, pre_open=pre_open,
        grip_range=(0.010, 0.96), expect_gap_mm=(0.7, 86.0),
    )
    res["rim_pick"] = {
        "center_xy": [round(cx, 4), round(cy, 4)], "rim_xy": [round(rx, 4), round(ry, 4)],
        "rim_offset_xy": [round(rx - cx, 4), round(ry - cy, 4)], "phi_deg": round(chosen_phi, 1),
        "yaw_deg": round(yaw_deg, 1), "tilt_deg": round(tilt_used, 1), "quat": q_pick, "jaw_z": round(jaw_z, 4),
    }
    if perception_available():
        try:
            u, v = pixel_of([cx, cy, rim_z])
            res["visual_diff"] = visual_diff(before_head, res["frame"], roi_xyxy=[max(0.0, u - 70), max(0.0, v - 70), u + 70, v + 70], save_overlay=f"rim_pick_diff_{res['step']:04d}.jpg")
        except Exception:
            pass
    return res


@_composite
def place_concentric(
    arm: str, target_center_xy: Sequence[float], target_rim_z: float, rim_offset_xy: Sequence[float], yaw_deg: float, *,
    layer_dz: float = 0.026, carry_z: float | None = 0.915, release_lift: float = 0.11, via_xy: Sequence[float] | None = None,
) -> dict:
    """Nest a rim-grasped bowl/cup concentrically using single-batch place_world."""
    before_head = state()["frame"]
    tcx, tcy = float(target_center_xy[0]), float(target_center_xy[1])
    jx, jy = tcx + float(rim_offset_xy[0]), tcy + float(rim_offset_xy[1])
    drop_jaw_z = max(TABLE_Z + 0.025, float(target_rim_z) + float(layer_dz))
    res = place_world(arm, jx, jy, drop_jaw_z, yaw_deg, carry_z=carry_z, release_lift=release_lift, gentle_dz=0.04, via_xy=via_xy, min_gap_mm=0.7)
    res.update(target_center_xy=[round(tcx, 4), round(tcy, 4)], compensated_jaw_xy=[round(jx, 4), round(jy, 4)])
    if perception_available():
        try:
            u, v = pixel_of([tcx, tcy, target_rim_z])
            res["visual_diff"] = visual_diff(before_head, res["frame"], roi_xyxy=[max(0.0, u - 75), max(0.0, v - 75), u + 75, v + 75], save_overlay=f"nest_diff_{res['step']:04d}.jpg")
        except Exception:
            pass
    return res


# ---------------------------------------------------------------------------
# Toast slot calibration & single-slice pickup
# ---------------------------------------------------------------------------

def calibrate_toaster_slots(observations: dict, *, obs: dict | None = None, max_reproj_px: float = 6.0, save_overlay: bool = True) -> dict:
    """Triangulate labeled toaster slot centers (and optional endpoints) across >=2 calibrated views."""
    obs = obs or state()
    result = {}
    for field in ("centers", "endpoints"):
        usable = {name: data[field] for name, data in observations.items() if field in data}
        if not usable and field == "endpoints":
            continue
        if len(usable) < 2:
            return {"ok": False, "reason": "need_two_views", "failed_feature": field}
        result[field] = []
        for index in range(2):
            views = [{"uv": values[index], "camera": camera_info(name, obs)} for name, values in usable.items()]
            m = triangulate_n_views(views, max_reproj_px=max_reproj_px)
            if not m["gated_ok"]:
                return {"ok": False, "reason": "triangulation", "failed_feature": field, "measurement": m}
            result[field].append(m)
    slots = parallel_slot_pose([item["xyz"] for item in result["centers"]],
                               endpoints=[item["xyz"] for item in result.get("endpoints", [])] or None)
    if slots["ok"] and save_overlay and _pt is not None:
        targets = {f"slot_{i + 1}": point for i, point in enumerate(slots["slot_centers_xyz"])}
        if "endpoints" in result:
            targets.update({f"edge_{i + 1}": point["xyz"] for i, point in enumerate(result["endpoints"])})
        slots["images"] = _pt.annotate_3d_on_cameras(obs, targets=targets, out_prefix="toast_slots")
    return {**slots, "measurements": result}


@_composite
def pick_bread_slice(
    arm: str, rough_xyz: Sequence[float], yaw_deg: float = 0.0, *,
    slice_top_z: float | None = None, pre_open: float = 0.40, grasp_depth_below_top: float = 0.026,
    lift_dz: float = 0.13, grip_range: tuple[float, float] = (0.015, 0.42), wrist_refine: bool = True,
) -> dict:
    """Single-call upright bread-slice pick with narrow pre_open, wrist outer-edge HSV align & batched grasp."""
    rx, ry = float(rough_xyz[0]), float(rough_xyz[1])
    top_z = max(float(slice_top_z) if slice_top_z is not None else 0.0, float(rough_xyz[2]), TABLE_Z + 0.105)
    hover_z = min(0.955, max(top_z + 0.065, TABLE_Z + 0.170))
    aligned_yaw = float(yaw_deg)
    q = down_quat(aligned_yaw)

    cur = _safe_transit_to_hover(arm, rx, ry, hover_z, q, pre_open)
    ax, ay = rx, ry
    if wrist_refine:
        try:
            cam_w = f"{arm}_wrist"
            bgr = _read_bgr(_frame_for_cam(cam_w, cur))
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            pu0, _ = pixel_of_cam([rx, ry, top_z], cam=cam_w, st=cur)
            bread = cv2.morphologyEx(cv2.inRange(hsv, np.array([15, 65, 160]), np.array([34, 255, 255])), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
            ys_all, xs_all = np.nonzero(bread)
            if len(xs_all) >= 120:
                jaw_now = jaw_center(cur["robot"][f"{arm}_ee_pose"])
                _, jv = pixel_of_cam([jaw_now[0], jaw_now[1], top_z], cam=cam_w, st=cur)
                row_sel = np.abs(ys_all - jv) <= 28.0
                if int(np.sum(row_sel)) < 40:
                    row_sel = (ys_all >= max(0.0, jv - 80.0)) & (ys_all <= jv + 80.0)
                if int(np.sum(row_sel)) < 40:
                    row_sel = ys_all <= float(np.percentile(ys_all, 50))
                xs_row, ys_row = xs_all[row_sel], ys_all[row_sel]
                u_l, u_r = float(np.percentile(xs_row, 2)), float(np.percentile(xs_row, 98))
                if abs(pu0 - u_l) <= abs(pu0 - u_r):
                    u_edge, v_edge, inward_sign = u_l, float(np.median(ys_row[xs_row <= u_l + 18])), 1.0
                else:
                    u_edge, v_edge, inward_sign = u_r, float(np.median(ys_row[xs_row >= u_r - 18])), -1.0
                p_edge = project_cam(u_edge, v_edge, top_z, cam=cam_w, st=cur)
                p_in = project_cam(u_edge + inward_sign * 10.0, v_edge, top_z, cam=cam_w, st=cur)
                ivx, ivy = float(p_in[0] - p_edge[0]), float(p_in[1] - p_edge[1])
                inorm = math.hypot(ivx, ivy)
                tx_c = float(p_edge[0]) + (0.010 * ivx / inorm if inorm > 1e-4 else 0.0)
                ty_c = float(p_edge[1]) + (0.010 * ivy / inorm if inorm > 1e-4 else 0.0)
                if math.hypot(tx_c - rx, ty_c - ry) <= 0.065:
                    ax, ay = tx_c, ty_c
        except Exception:
            pass

    if math.hypot(ax - rx, ay - ry) > 0.003:
        _stream_pose_path(arm, [ax, ay, hover_z], q, opening=pre_open, max_step_m=0.010, settle_steps=3, pos_tol=0.012, check_drop=False)

    grasp_z = max(TABLE_Z + 0.078, top_z - float(grasp_depth_below_top))
    first = state()
    batch, cur, _, holding = _grasp_batch(
        arm, [ax, ay, grasp_z], q, before=first, opening=pre_open,
        progressive=True, verify=True, grip_range=grip_range, expect_gap_mm=(4.0, 28.0),
    )
    if not batch["ok"] or not holding:
        return {**summary(cur, label=f"pick_bread_{arm}_stopped", verify_arm=arm, save_verify=True),
                "ok": False, "failed_phase": "verify_grasp_at_lift", "reason": _stop_reason(batch) or "grasp_lost",
                "dropped": True, "grasped_hint": False, "aligned_xy": [round(ax, 4), round(ay, 4)], "aligned_yaw_deg": aligned_yaw}

    meas_jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])
    lift_z = min(1.000, max(top_z + float(lift_dz), grasp_z + 0.155))
    ok_l, cur, dropped, err_l = _stream_pose_path(arm, [float(meas_jaw[0]), float(meas_jaw[1]), lift_z], q, opening=0.0, max_step_m=0.009, settle_steps=4, pos_tol=0.018, check_drop=True)
    grip = float(cur["robot"][f"{arm}_ee_joint_state"][0])
    grasped = (not dropped) and (float(grip_range[0]) <= grip <= float(grip_range[1]))
    res = summary(cur, label=f"pick_bread_{arm}_done", verify_arm=arm, save_verify=True)
    res.update(ok=bool(ok_l and grasped), dropped=bool(dropped), grasped_hint=bool(grasped),
               aligned_xy=[round(ax, 4), round(ay, 4)], aligned_yaw_deg=aligned_yaw, grasp_z=round(grasp_z, 4))
    if not res["ok"]:
        res.update(failed_phase="lift", reason="grasp_lost" if dropped else (err_l or "empty_grip"))
    return res


# ---------------------------------------------------------------------------
# Batched continuous tool primitives: push, press, strike, bimanual_sweep, bimanual_push
# ---------------------------------------------------------------------------

@_composite
def push_stroke(
    arm: str, start_xyz: Iterable[float], end_xyz: Iterable[float], yaw_deg: float = 0.0, *,
    pitch_deg: float = 0.0, roll_deg: float = 0.0, quat: list[float] | None = None,
    opening: float = 0.0, hover_dz: float = 0.08, lift_after: bool = True,
) -> dict:
    """Single-batch smooth linear push/sweep stroke at fixed orientation and height."""
    q = _quat_norm(quat) if quat is not None else orient_quat(yaw_deg, pitch_deg, roll_deg)
    s, e = np.asarray(list(start_xyz), dtype=float), np.asarray(list(end_xyz), dtype=float)
    dz = np.array([0.0, 0.0, float(hover_dz)], dtype=float)
    plan = [
        {"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw(s + dz, q), *q], "opening": float(opening)}, "settle_ticks": 1},
        {"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw(s, q), *q], "opening": float(opening)}, "settle_ticks": 1},
        {"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw(e, q), *q], "opening": float(opening)}, "settle_ticks": 2},
    ]
    if lift_after:
        plan.append({"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw(e + dz, q), *q], "opening": float(opening)}, "settle_ticks": 2})
    res_run = run(plan, guards={"manipulate": True, "pos_tol_mm": 20, "rot_tol_deg": 12})
    cur = state()
    if not res_run["ok"]:
        return {**summary(cur, label=f"push_{arm}_stopped", verify_arm=arm, save_verify=True),
                "ok": False, "failed_phase": "push", "reason": _stop_reason(res_run)}
    return {**summary(cur, label=f"push_{arm}_done", save_verify=True), "ok": True}


@_composite
def press_down(
    arm: str, x: float, y: float, top_z: float, bottom_z: float, yaw_deg: float = 0.0, *,
    pitch_deg: float = 0.0, opening: float = 0.0, hold_steps: int = 6,
    overdrive_m: float = 0.008,
    contact_obstacle: str | Sequence[str] | None = None,
    preview_only: bool = False,
) -> dict:
    """Single-batch vertical lever/button press from top_z to bottom_z - overdrive_m with hold, retract & RGB diff.

    Pass ``contact_obstacle`` (e.g. ``"toaster"``) to allow fingertip contact with the lever/housing
    ONLY during the press-down/hold legs while keeping approach/retract fully collision-checked.
    """
    before_head = state()["frame"]
    q = orient_quat(yaw_deg, pitch_deg, 0.0)
    press_z = max(TABLE_Z + 0.012, float(bottom_z) - max(0.0, float(overdrive_m)))
    c_ids = [contact_obstacle] if isinstance(contact_obstacle, str) else [str(c) for c in (contact_obstacle or ())]
    press_g = {"contact_ids": c_ids, "check_fingers": True} if c_ids else {}
    plan = [
        {"kind": "move_ee", "reference": "jaw", "space": "joint", arm: {"pose": [*flange_for_jaw([x, y, top_z + 0.05], q), *q], "opening": float(opening)}, "settle_ticks": 1},
        {"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw([x, y, top_z], q), *q], "opening": float(opening)}, "settle_ticks": 1, "guards": press_g},
        {"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw([x, y, press_z], q), *q], "opening": float(opening)}, "settle_ticks": max(3, int(hold_steps)), "guards": {**press_g, "max_tcp_step_mm": 8.0}},
        {"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw([x, y, top_z + 0.08], q), *q], "opening": float(opening)}, "settle_ticks": 2},
    ]
    guards = {"manipulate": True, "pos_tol_mm": 20, "rot_tol_deg": 12}
    pv = preview(plan, guards=guards)
    if not pv["ok"]:
        # Fallback to Cartesian approach if joint approach clipped an obstacle
        plan[0].pop("space", None)
        pv = preview(plan, guards=guards)
    if preview_only:
        return {**pv, "press_z": round(press_z, 4)}
    if not pv["ok"]:
        return {**summary(state(), label=f"press_{arm}_rejected", verify_arm=arm, save_verify=False),
                "ok": False, "failed_phase": "preview", "reason": _stop_reason(pv), "stopped": pv.get("stopped")}
    res_run = run(plan, guards=guards, plan_digest=pv["plan_digest"], observation_id=pv["observation_id"])
    cur = state()
    if not res_run["ok"]:
        return {**summary(cur, label=f"press_{arm}_stopped", verify_arm=arm, save_verify=True),
                "ok": False, "failed_phase": "press", "reason": _stop_reason(res_run), "stopped": res_run.get("stopped")}
    out = {**summary(cur, label=f"press_{arm}_done", verify_arm=arm, save_verify=True), "ok": True, "press_z": round(press_z, 4)}
    if perception_available():
        try:
            u, v = pixel_of([x, y, 0.5 * (float(top_z) + float(bottom_z))])
            out["visual_diff"] = visual_diff(
                before_head, out["frame"],
                roi_xyxy=[max(0.0, u - 45), max(0.0, v - 45), u + 45, v + 45],
                save_overlay=f"press_diff_{out['step']:04d}.jpg",
            )
        except Exception:
            pass
    return out


def _detect_red_ball_uv(bgr: np.ndarray, seed_uv: Sequence[float], radius_px: int = 42) -> list[float] | None:
    """Detect a bright red/magenta mallet ball centroid inside a tight ROI around seed_uv (pure RGB, non-privileged)."""
    h, w = bgr.shape[:2]
    su, sv = int(round(float(seed_uv[0]))), int(round(float(seed_uv[1])))
    x0, x1 = max(0, su - radius_px), min(w, su + radius_px + 1)
    y0, y1 = max(0, sv - radius_px), min(h, sv + radius_px + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    roi = bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 110, 90], np.uint8), np.array([12, 255, 255], np.uint8))
    m2 = cv2.inRange(hsv, np.array([158, 110, 90], np.uint8), np.array([180, 255, 255], np.uint8))
    mask = cv2.bitwise_or(m1, m2)
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best_uv = None
    best_score = float("inf")
    for cid in range(1, num):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 12 or area > 1200:
            continue
        bw, bh = int(stats[cid, cv2.CC_STAT_WIDTH]), int(stats[cid, cv2.CC_STAT_HEIGHT])
        if max(bw, bh) > 3.0 * max(1, min(bw, bh)):
            continue
        cu, cv_p = float(centroids[cid][0]) + x0, float(centroids[cid][1]) + y0
        dist = math.hypot(cu - float(seed_uv[0]), cv_p - float(seed_uv[1]))
        if dist < best_score:
            best_score = dist
            best_uv = [round(cu, 2), round(cv_p, 2)]
    return best_uv


@_composite
def strike_points(
    arm: str,
    points_xyz: Sequence[Iterable[float]],
    yaw_deg: float = 0.0,
    *,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    quat: list[float] | None = None,
    tool_local_offset_m: Sequence[float] | None = None,
    auto_yaw: bool = False,
    yaw_candidates_deg: Sequence[float] | None = None,
    lift_dz: float = 0.055,
    contact_steps: int = 2,
    soft_dz: float = 0.0,
    strike_overdrive_m: float = 0.005,
    batch_all: bool = True,
    capture_contact_frame: bool = False,
    observer_arm: str | None = None,
    ball_radius_m: float = 0.009,
    preview_only: bool = False,
) -> dict:
    """Continuous auto-chunked (<=18 entries/RPC) strike sequence with tool-tip targets, 0-step yaw search, and non-privileged contact feedback."""
    pts_target = [[float(v) for v in pt][:3] for pt in points_xyz]
    if not pts_target:
        return {**summary(state(), label=f"strike_{arm}_empty", save_verify=False), "ok": False, "reason": "empty_points"}
    cur = state()
    grip_cmd = _opening(cur, arm)
    carry_g = _carry_guards(cur, arm, grip_cmd, watch=(grip_cmd < 0.8), allow_widen=True)
    off_local = [float(v) for v in tool_local_offset_m][:3] if tool_local_offset_m is not None else None

    def _jaw_pts_for_q(q_cand: list[float]) -> list[list[float]]:
        if off_local is None:
            return [list(p) for p in pts_target]
        off_w = rotate_vec(q_cand, off_local)
        return [[p[0] - off_w[0], p[1] - off_w[1], p[2] - off_w[2]] for p in pts_target]

    chosen_yaw = float(yaw_deg)
    q = _quat_norm(quat) if quat is not None else orient_quat(chosen_yaw, pitch_deg, roll_deg)
    per_key_ok = [True] * len(pts_target)
    if (auto_yaw or yaw_candidates_deg is not None) and quat is None and KIN is not None:
        cands = list(yaw_candidates_deg) if yaw_candidates_deg is not None else [
            float(yaw_deg), *[float(a) for a in range(-165, 181, 15) if abs(a - float(yaw_deg)) > 1.0]
        ]
        obs_list = active_obstacles()
        q_seed0 = np.asarray(cur["robot"][f"{arm}_arm_joint_state"], dtype=float)
        best_choice = None
        for y_try in cands:
            q_try = orient_quat(y_try, pitch_deg, roll_deg)
            j_pts = _jaw_pts_for_q(q_try)
            q_prev = q_seed0
            flags = []
            min_margin = 999.0
            for jx, jy, jz in j_pts:
                ik_h = KIN.solve_ik_jaw(arm, [jx, jy, jz + float(lift_dz)], q_try, q_init=q_prev, pos_tol=0.005, ori_tol_deg=2.5, multi_start=True)
                if not ik_h["ok"]:
                    flags.append(False)
                    continue
                if obs_list and KIN.check_arm_collision(arm, ik_h["q"], obs_list, ignore_links=("gripper",))["colliding"]:
                    flags.append(False)
                    continue
                ik_c = KIN.solve_ik_jaw(arm, [jx, jy, jz], q_try, q_init=ik_h["q"], pos_tol=0.005, ori_tol_deg=2.5, multi_start=True)
                if not ik_c["ok"]:
                    flags.append(False)
                    continue
                flags.append(True)
                q_prev = np.asarray(ik_c["q"], dtype=float)
                min_margin = min(min_margin, float(ik_h.get("j6_margin_deg", 30.0)), float(ik_c.get("j6_margin_deg", 30.0)))
            n_ok = sum(flags)
            score = (n_ok, min_margin if n_ok else -999.0, -abs(((y_try - float(yaw_deg) + 180.0) % 360.0) - 180.0))
            if best_choice is None or score > best_choice[0]:
                best_choice = (score, y_try, q_try, flags)
            if n_ok == len(pts_target) and min_margin >= 25.0 and abs(y_try - float(yaw_deg)) < 1.0:
                break
        if best_choice is not None:
            _, chosen_yaw, q, per_key_ok = best_choice

    jaw_pts = _jaw_pts_for_q(q)
    strike_guards = {**carry_g, "manipulate": True, "pos_tol_mm": 18, "rot_tol_deg": 12, "ignore_held": True}
    use_soft = float(soft_dz) > 0.003
    entries_per_key = 4 if use_soft else 3
    max_keys_per_chunk = max(1, 18 // entries_per_key)  # strictly <= 18 entries/RPC (gateway cap is 20!)

    overdrive = max(0.0, min(0.015, float(strike_overdrive_m)))

    def _steps_for_key(pt_jaw: list[float]) -> list[dict]:
        x, y, z = pt_jaw
        z_contact = z - overdrive
        out_s = [
            {"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw([x, y, z + float(lift_dz)], q), *q], "opening": grip_cmd}, "settle_ticks": 0},
        ]
        if use_soft:
            out_s.append({"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw([x, y, z + float(soft_dz)], q), *q], "opening": grip_cmd}, "settle_ticks": 0})
        out_s.extend([
            {"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw([x, y, z_contact], q), *q], "opening": grip_cmd}, "settle_ticks": max(1, int(contact_steps) - 1)},
            {"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw([x, y, z + float(lift_dz)], q), *q], "opening": grip_cmd}, "settle_ticks": 0},
        ])
        return out_s

    if preview_only:
        # Preview first chunk (<=18 entries) through gateway, plus offline IK/collision check on any remaining chunks!
        first_chunk = [st for jp in jaw_pts[:max_keys_per_chunk] for st in _steps_for_key(jp)]
        pv = preview(first_chunk, guards=strike_guards)
        chunk_cost = int(pv.get("est_step_cost") or pv.get("step_cost") or 0)
        extra_keys = max(0, len(jaw_pts) - max_keys_per_chunk)
        extra_ok = True
        extra_stopped = None
        if extra_keys > 0 and KIN is not None:
            obs_list = active_obstacles()
            for k_idx in range(max_keys_per_chunk, len(jaw_pts)):
                jx, jy, jz = jaw_pts[k_idx]
                for z_chk in (jz + float(lift_dz), jz - overdrive):
                    cc = check_pose_collision(arm, [jx, jy, z_chk], q, obstacles=obs_list, ignore_links=(), include_held=False)
                    if not cc.get("ok"):
                        extra_ok = False
                        extra_stopped = {"reason": "collision" if cc.get("colliding") else "ik_unreachable", "key_index": k_idx, "worst_link": cc.get("worst_link"), "worst_obstacle": cc.get("worst_obstacle")}
                        per_key_ok[k_idx] = False
                        break
                if not extra_ok:
                    break
        per_key_est = max(12, int(round(chunk_cost / max(1, min(len(jaw_pts), max_keys_per_chunk)))))
        total_est = chunk_cost + extra_keys * per_key_est
        return {
            "ok": bool(pv.get("ok")) and all(per_key_ok) and extra_ok,
            "preview_step_cost": 0,
            "est_step_cost": total_est,
            "chunks_needed": int(math.ceil(len(jaw_pts) / float(max_keys_per_chunk))),
            "all_reachable": bool(all(per_key_ok) and extra_ok),
            "per_key_ok": per_key_ok,
            "yaw_deg": round(chosen_yaw, 1),
            "quat_wxyz": [round(float(v), 5) for v in q],
            "jaw_points_xyz": [[round(v, 4) for v in jp] for jp in jaw_pts],
            "stopped": pv.get("stopped") or extra_stopped,
        }

    # Auto-chunked continuous batch across ALL keys (<=18 entries per gateway RPC -> zero 20-step RPCError!)
    if batch_all and not capture_contact_frame:
        completed = 0
        chunks_run = 0
        for start_i in range(0, len(jaw_pts), max_keys_per_chunk):
            sub_pts = jaw_pts[start_i:start_i + max_keys_per_chunk]
            chunk_steps = [st for jp in sub_pts for st in _steps_for_key(jp)]
            pv = preview(chunk_steps, guards=strike_guards)
            if not pv.get("ok"):
                return {
                    **summary(state(), label="strike_chunk_preflight_failed", verify_arm=arm, save_verify=True),
                    "ok": False, "failed_phase": "strike_batch_preview",
                    "reason": (pv.get("stopped") or {}).get("reason", "preflight_failed"),
                    "stopped": pv.get("stopped"), "yaw_deg": round(chosen_yaw, 1),
                    "completed_strikes": completed, "stopped_at_index": start_i,
                }
            r = run(chunk_steps, guards=strike_guards, plan_digest=pv["plan_digest"], observation_id=pv["observation_id"])
            if not r["ok"]:
                return {
                    **summary(state(), label="strike_stopped", verify_arm=arm, save_verify=True),
                    "ok": False, "failed_phase": "strike_batch", "reason": _stop_reason(r),
                    "yaw_deg": round(chosen_yaw, 1), "completed_strikes": completed, "stopped_at_index": start_i,
                }
            completed += len(sub_pts)
            chunks_run += 1
        return {
            **summary(state(), label=f"strike_{arm}_{completed}of{len(jaw_pts)}pts_batch", verify_arm=arm, save_verify=True),
            "ok": True, "batched": True, "chunks_run": chunks_run, "yaw_deg": round(chosen_yaw, 1),
            "completed_strikes": completed,
        }

    completed = 0
    contact_records: list[dict] = []
    obs_cam = f"{observer_arm}_wrist" if observer_arm in ("left", "right") and observer_arm != arm else None
    for idx, jp in enumerate(jaw_pts):
        x, y, z = jp
        tgt = pts_target[idx]
        if capture_contact_frame:
            down_steps = [
                {"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw([x, y, z + float(lift_dz)], q), *q], "opening": grip_cmd}, "settle_ticks": 0},
            ]
            if use_soft:
                down_steps.append({"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw([x, y, z + float(soft_dz)], q), *q], "opening": grip_cmd}, "settle_ticks": 0})
            down_steps.append({"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw([x, y, z - overdrive], q), *q], "opening": grip_cmd}, "settle_ticks": max(1, int(contact_steps) - 1)})
            r_dn = run(down_steps, guards=strike_guards)
            cur_c = state()
            if not r_dn["ok"]:
                return {**summary(cur_c, label="strike_stopped", verify_arm=arm, save_verify=True),
                        "ok": False, "failed_phase": "strike_down", "reason": _stop_reason(r_dn),
                        "completed_strikes": completed, "stopped_at_index": idx, "contact_records": contact_records}
            c_pose = cur_c["robot"][f"{arm}_ee_pose"]
            c_jaw = jaw_center(c_pose)
            c_tool = tool_contact_offset(c_pose, off_local) if off_local is not None else c_jaw

            # Non-privileged RGB contact feedback: detect red mallet ball in head (+ optional observer wrist)
            head_bgr = _read_bgr(cur_c["frame"])
            pred_uv_h = pixel_of_cam(c_tool, cam="head", st=cur_c)
            tgt_uv_h = pixel_of_cam(tgt, cam="head", st=cur_c)
            det_uv_h = _detect_red_ball_uv(head_bgr, pred_uv_h)
            v_err_px = round(float(det_uv_h[1] - pred_uv_h[1]), 2) if det_uv_h is not None else None
            u_err_px = round(float(det_uv_h[0] - pred_uv_h[0]), 2) if det_uv_h is not None else None

            tri_ball_xyz = None
            ball_clearance_mm = None
            if obs_cam is not None and det_uv_h is not None:
                try:
                    obs_bgr = _read_bgr(_frame_for_cam(obs_cam, cur_c))
                    pred_uv_o = pixel_of_cam(c_tool, cam=obs_cam, st=cur_c)
                    det_uv_o = _detect_red_ball_uv(obs_bgr, pred_uv_o)
                    if det_uv_o is not None:
                        tri = triangulate_gated(det_uv_h, camera_info("head", cur_c), det_uv_o, camera_info(obs_cam, cur_c), max_reproj_px=6.5)
                        if tri.get("gated_ok"):
                            tri_ball_xyz = [round(float(v), 4) for v in tri["xyz"]]
                            ball_clearance_mm = round((float(tri["xyz"][2]) - float(ball_radius_m) - float(tgt[2])) * 1000.0, 2)
                except Exception:
                    pass

            # Save annotated contact snapshot (scale head coords into left half of verify_contact image!)
            c_img = _save_verify_jpg(cur_c, arm, f"verify_contact_step_{cur_c['step']:04d}.jpg")
            try:
                vis_c = cv2.imread(str(RUN_DIR / c_img))
                if vis_c is not None:
                    hh, hw = head_bgr.shape[:2]
                    vh, vw = vis_c.shape[:2]
                    panel_w = (vw / 2.0) if vw > vh * 1.6 else float(vw)
                    sx, sy = panel_w / float(hw), float(vh) / float(hh)
                    tu, tv = int(round(tgt_uv_h[0] * sx)), int(round(tgt_uv_h[1] * sy))
                    cv2.drawMarker(vis_c, (tu, tv), (0, 255, 0), cv2.MARKER_CROSS, 12, 2)
                    pu, pv_i = int(round(pred_uv_h[0] * sx)), int(round(pred_uv_h[1] * sy))
                    cv2.circle(vis_c, (pu, pv_i), 6, (0, 255, 255), 1)
                    if det_uv_h is not None:
                        du, dv = int(round(det_uv_h[0] * sx)), int(round(det_uv_h[1] * sy))
                        cv2.circle(vis_c, (du, dv), 7, (255, 255, 0), 2)
                    _write_img(RUN_DIR / c_img, vis_c, quality=85)
            except Exception:
                pass

            r_up = run([{"kind": "move_ee", "reference": "jaw", arm: {"pose": [*flange_for_jaw([x, y, z + float(lift_dz)], q), *q], "opening": grip_cmd}, "settle_ticks": 1}], guards=strike_guards)
            cur_u = state()
            if not r_up["ok"]:
                return {**summary(cur_u, label="strike_lift_stopped", verify_arm=arm, save_verify=True),
                        "ok": False, "failed_phase": "strike_lift", "reason": _stop_reason(r_up),
                        "completed_strikes": completed, "stopped_at_index": idx, "contact_records": contact_records}
            u_jaw = jaw_center(cur_u["robot"][f"{arm}_ee_pose"])

            # Pure visual contact feedback (no proprioceptive lag heuristic)
            if ball_clearance_mm is not None:
                contact_hint = "likely_hit" if ball_clearance_mm <= 4.0 else "likely_hovering"
            elif v_err_px is not None and v_err_px < -3.5:
                contact_hint = "likely_hovering"
            else:
                contact_hint = "check_contact_image"

            contact_records.append({
                "index": idx,
                "contact_step": int(cur_c["step"]),
                "contact_verify_image": c_img,
                "contact_head_frame": cur_c["frame"],
                "contact_jaw_xyz": [round(float(v), 4) for v in c_jaw],
                "contact_tool_xyz": [round(float(v), 4) for v in c_tool],
                "actual_lift_dz_m": round(float(u_jaw[2] - c_jaw[2]), 4),
                "pred_ball_uv_head": [round(float(pred_uv_h[0]), 1), round(float(pred_uv_h[1]), 1)],
                "detected_ball_uv_head": det_uv_h,
                "ball_uv_err_px": [u_err_px, v_err_px] if det_uv_h is not None else None,
                "triangulated_ball_xyz": tri_ball_xyz,
                "ball_bottom_clearance_mm": ball_clearance_mm,
                "contact_hint": contact_hint,
            })
        else:
            r = run(_steps_for_key(jp), guards=strike_guards)
            if not r["ok"]:
                return {**summary(state(), label="strike_stopped", verify_arm=arm, save_verify=True),
                        "ok": False, "failed_phase": "strike", "reason": _stop_reason(r),
                        "completed_strikes": completed, "stopped_at_index": idx}
        completed = idx + 1
    out = {
        **summary(state(), label=f"strike_{arm}_{completed}of{len(jaw_pts)}pts", verify_arm=arm, save_verify=True),
        "ok": True, "batched": False, "yaw_deg": round(chosen_yaw, 1), "completed_strikes": completed,
    }
    if contact_records:
        out["contact_records"] = contact_records
        out["contact_verify_image"] = contact_records[-1]["contact_verify_image"]
        out["contact_hint"] = contact_records[-1]["contact_hint"]
    return out


@_composite
def bimanual_sweep(
    pan_arm: str, pan_xyz: Iterable[float], pan_yaw: float,
    broom_arm: str, sweep_start_xyz: Iterable[float], sweep_end_xyz: Iterable[float], broom_yaw: float, *,
    pan_pitch: float = 0.0, pan_roll: float = 0.0, broom_pitch: float = 0.0, broom_roll: float = 0.0, hover_dz: float = 0.06,
    pan_obstacle_id: str | Sequence[str] | None = None,
    auto_broom_yaw: bool = True,
    preview_only: bool = False,
) -> dict:
    """Sweep with a seated, grasped pan; 0-step preview searches broom_yaw and allows brush-lip contact via support_ids."""
    if pan_arm == broom_arm or pan_arm not in ("left", "right") or broom_arm not in ("left", "right"):
        raise ValueError("pan_arm and broom_arm must be distinct ('left' and 'right')")
    pq = orient_quat(pan_yaw, pan_pitch, pan_roll)
    pan_pose = [*flange_for_jaw(pan_xyz, pq), *pq]
    s, e = np.asarray(list(sweep_start_xyz), dtype=float), np.asarray(list(sweep_end_xyz), dtype=float)
    dz = np.array([0.0, 0.0, float(hover_dz)], dtype=float)
    cur = state()
    pan_g, broom_g = _opening(cur, pan_arm), _opening(cur, broom_arm)
    pan_band = _carry_guards(cur, pan_arm, pan_g).get("keep_gap_mm")
    if not pan_band:
        return {"ok": False, "failed_phase": "before_sweep", "reason": "pan_grasp_unconfirmed",
                "next_allowed": "secure_pan_handle_and_verify_in_rgb", "pan_arm": pan_arm}

    sup_ids = [pan_obstacle_id] if isinstance(pan_obstacle_id, str) else [str(x) for x in (pan_obstacle_id or ())]
    sweep_g = {"support_ids": sup_ids, "check_fingers": True} if sup_ids else {}
    guards = {"manipulate": True, "pos_tol_mm": 20, "rot_tol_deg": 12, "keep_gap_mm": pan_band}
    cand_yaws = [float(broom_yaw) + d for d in (0.0, 15.0, -15.0, 30.0, -30.0)] if auto_broom_yaw else [float(broom_yaw)]

    chosen_plan = chosen_pv = None
    chosen_yaw = float(broom_yaw)
    last_pv = None
    for byaw in cand_yaws:
        bq = orient_quat(byaw, broom_pitch, broom_roll)
        def _step(broom_pt, settle: int = 1, extra_g: dict | None = None) -> dict:
            st = {
                "kind": "move_ee", "reference": "jaw", "settle_ticks": settle,
                pan_arm: {"pose": pan_pose, "opening": pan_g},
                broom_arm: {"pose": [*flange_for_jaw(broom_pt, bq), *bq], "opening": broom_g},
            }
            if extra_g:
                st["guards"] = extra_g
            return st
        cand_plan = [_step(s + dz, 1), _step(s, 1, sweep_g), _step(e, 2, sweep_g), _step(e + dz, 2)]
        pv = preview(cand_plan, guards=guards)
        last_pv = pv
        if pv["ok"]:
            chosen_plan, chosen_pv, chosen_yaw = cand_plan, pv, byaw
            break

    if preview_only:
        res_pv = chosen_pv or last_pv or {"ok": False, "reason": "preview_failed"}
        return {**res_pv, "broom_yaw_deg": round(chosen_yaw, 1)}
    if chosen_plan is None:
        return {**summary(cur, label="bimanual_sweep_rejected", save_verify=False),
                "ok": False, "failed_phase": "preview", "reason": _stop_reason(last_pv or {}),
                "stopped": (last_pv or {}).get("stopped"), "tried_broom_yaws": cand_yaws}

    res_run = run(chosen_plan, guards=guards, plan_digest=chosen_pv["plan_digest"], observation_id=chosen_pv["observation_id"])
    cur = state()
    if not res_run["ok"]:
        return {**summary(cur, label="bimanual_sweep_stopped", save_verify=True),
                "ok": False, "failed_phase": "sweep", "reason": _stop_reason(res_run), "stopped": res_run.get("stopped")}
    return {**summary(cur, label="bimanual_sweep_done", save_verify=True), "ok": True, "broom_yaw_deg": round(chosen_yaw, 1)}


@_composite
def bimanual_push(
    left_start_xyz: Iterable[float], left_end_xyz: Iterable[float],
    right_start_xyz: Iterable[float], right_end_xyz: Iterable[float],
    left_yaw: float = 90.0, right_yaw: float = 90.0, *,
    opening: float = 0.0, hover_dz: float = 0.07, lift_after: bool = True,
) -> dict:
    """Single-batch shared-clock continuous bimanual push (zero stop-and-go waypoint settling)."""
    lq, rq = orient_quat(left_yaw, 0.0, 0.0), orient_quat(right_yaw, 0.0, 0.0)
    ls, le = np.asarray(list(left_start_xyz), dtype=float), np.asarray(list(left_end_xyz), dtype=float)
    rs, re = np.asarray(list(right_start_xyz), dtype=float), np.asarray(list(right_end_xyz), dtype=float)
    dz = np.array([0.0, 0.0, float(hover_dz)], dtype=float)

    def _step(lp, rp, settle: int = 1, max_tcp: float | None = None) -> dict:
        g = {"max_tcp_step_mm": max_tcp} if max_tcp is not None else {}
        return {
            "kind": "move_ee", "reference": "jaw", "settle_ticks": settle, "guards": g,
            "left": {"pose": [*flange_for_jaw(lp, lq), *lq], "opening": float(opening)},
            "right": {"pose": [*flange_for_jaw(rp, rq), *rq], "opening": float(opening)},
        }

    plan = [_step(ls + dz, rs + dz, 1), _step(ls, rs, 1), _step(le, re, 2, max_tcp=8.0)]
    if lift_after:
        plan.append(_step(le + dz, re + dz, 2))
    res_run = run(plan, guards={"manipulate": True, "pos_tol_mm": 18, "rot_tol_deg": 12})
    cur = state()
    if not res_run["ok"]:
        return {**summary(cur, label="bimanual_push_stopped", save_verify=True),
                "ok": False, "failed_phase": "push", "reason": _stop_reason(res_run)}
    return {**summary(cur, label="bimanual_push_done", save_verify=True), "ok": True}


# ---------------------------------------------------------------------------
# Candidate ranking & single-call pick-place macro
# ---------------------------------------------------------------------------

def rank_candidates(
    items: Sequence[dict], *,
    target_xy: Sequence[float] | None = None, prefer_arm: str | None = None, symmetry: str = "cylindrical",
) -> list[dict]:
    """Deterministic layout-invariant candidate ranker (0 sim steps): easiest, same-side, unobstructed first."""
    parsed = []
    for item in items:
        if "grasp_xy" in item:
            x, y, z = float(item["grasp_xy"][0]), float(item["grasp_xy"][1]), float(item.get("jaw_z", TABLE_Z + 0.025))
        elif "xy" in item:
            x, y, z = float(item["xy"][0]), float(item["xy"][1]), float(item.get("jaw_z", TABLE_Z + 0.025))
        elif "center_xyz" in item:
            x, y, z = float(item["center_xyz"][0]), float(item["center_xyz"][1]), float(item.get("recommended_jaw_z", item["center_xyz"][2]))
        elif "base_xyz" in item:
            x, y, z = float(item["base_xyz"][0]), float(item["base_xyz"][1]), float(item.get("jaw_z", TABLE_Z + 0.03))
        elif "xyz" in item:
            x, y, z = float(item["xyz"][0]), float(item["xyz"][1]), float(item.get("jaw_z", item["xyz"][2]))
        elif "top_xyz" in item:
            x, y, z = float(item["top_xyz"][0]), float(item["top_xyz"][1]), float(item.get("recommended_jaw_z", item["top_xyz"][2]))
        else:
            continue
        parsed.append((dict(item), x, y, z))

    failed_costs = _attempt_costs()
    ranked = []
    for idx, (entry, x, y, z) in enumerate(parsed):
        arm = prefer_arm or entry.get("side") or ("left" if x < 0.0 else "right")
        sx, sy = float(HOME_ROBOT[f"{arm}_ee_pose"][0]), float(HOME_ROBOT[f"{arm}_ee_pose"][1]) - 0.10
        dist_sh = math.hypot(x - sx, y - sy)
        min_nbr = min((math.hypot(x - ox, y - oy) for j, (_, ox, oy, _) in enumerate(parsed) if j != idx), default=0.40)
        needs_handoff = bool(target_xy is not None and ((arm == "left" and float(target_xy[0]) > 0.12) or (arm == "right" and float(target_xy[0]) < -0.12)))
        reachable, tilt_deg, suggest_pull = True, 0.0, False
        if KIN is not None:
            ik = solve_best_grasp_ik(arm, [x, y, z], symmetry=symmetry, base_yaw_deg=float(entry.get("grasp_yaw_deg", 0.0)), tilt_range_deg=(0.0, 16.0, 30.0), yaw_samples=4)
            reachable = bool(ik.get("ok"))
            tilt_deg = float(ik.get("tilt_deg", 0.0)) if reachable else 45.0
            suggest_pull = bool(ik.get("suggest_pull_closer", not reachable))
        score = (
            (0.0 if reachable else 50.0) + (12.0 if needs_handoff else 0.0)
            + 0.15 * tilt_deg + 0.06 * abs(float(entry.get("delta_yaw_deg", 0.0)))
            + 4.0 * max(0.0, dist_sh - 0.35) + 15.0 * max(0.0, 0.10 - min_nbr)
        )
        candidate_id = entry.get("object_id", entry.get("track_id"))
        failed_steps = failed_costs.get(str(candidate_id), 0) if candidate_id is not None else 0
        score += min(25., .18 * failed_steps)
        entry.update(failed_attempt_steps=failed_steps, recommended_arm=arm, needs_handoff=needs_handoff, reachable=reachable,
                     suggest_pull_closer=suggest_pull, tilt_deg=round(tilt_deg, 1),
                     min_neighbor_m=round(min_nbr, 3), rank_score=round(score, 2))
        ranked.append(entry)

    ranked.sort(key=lambda o: o["rank_score"])
    for r_idx, obj in enumerate(ranked, 1):
        obj["priority_rank"] = r_idx
    return ranked


@_record_attempt
@_composite
def execute_pick_place_macro(
    arm: str, pick_xyz: Sequence[float], place_xyz: Sequence[float], *,
    pick_yaw_deg: float = 0.0, place_yaw_deg: float | None = None, symmetry: str = "cylindrical",
    grip_range: tuple[float, float] = (0.014, 0.96), pre_open: float = 1.0, lift_dz: float = 0.15,
    carry_z: float | None = None, container: dict | None = None, held_size_xy: Sequence[float] | None = None,
    held_half_z: float = 0.030, min_reserve_steps: int = 55, auto_pull_closer: bool = True,
    final_release: bool = False,
) -> dict:
    """Single-call macro: budget check -> offline grasp-family IK -> pick -> batched place -> visual_diff."""
    cur = state()
    if cur["remaining_steps"] < int(min_reserve_steps) + 25:
        return {**summary(cur, label=f"macro_{arm}_low_budget", save_verify=False),
                "ok": False, "failed_phase": "budget_guard", "reason": "reserve_for_home"}
    px, py, pz = float(pick_xyz[0]), float(pick_xyz[1]), float(pick_xyz[2])
    tx, ty, tz = float(place_xyz[0]), float(place_xyz[1]), float(place_xyz[2])
    q_pick = None
    if KIN is not None:
        ik = solve_best_grasp_ik(arm, [px, py, pz], symmetry=symmetry, base_yaw_deg=float(pick_yaw_deg))
        if not ik.get("ok"):
            if auto_pull_closer and ik.get("suggest_pull_closer"):
                pull_res = pull_closer(arm, [px, py], pull_dist=0.12, obj_z=pz)
                return {**pull_res, "pulled_closer": True, "ok": False, "failed_phase": "pulled_closer_redetect"}
            return {**summary(cur, label=f"macro_{arm}_unreachable", save_verify=False),
                    "ok": False, "failed_phase": "ik_preflight", "suggest_pull_closer": True}
        q_pick, pick_yaw_deg = ik["quat"], float(ik["yaw_deg"])

    before_head = cur["frame"]
    pick_res = pick_world(arm, px, py, jaw_z=pz, yaw_deg=pick_yaw_deg, quat=q_pick, pre_open=pre_open, lift_dz=lift_dz, grip_range=grip_range, verify_lift=True, retry_on_slip=1)
    if not pick_res.get("ok") or not pick_res.get("grasped_hint"):
        return {**pick_res, "macro_stage": "pick"}

    pyaw = float(pick_yaw_deg) if place_yaw_deg is None else float(place_yaw_deg)
    if container is not None:
        place_res = place_in_container(arm, tx, ty, floor_z=tz, yaw_deg=pyaw, container=container, carry_z=carry_z, held_size_xy=held_size_xy, held_half_z=held_half_z, final_release=final_release)
    else:
        place_res = place_world(arm, tx, ty, jaw_z=tz, yaw_deg=pyaw, carry_z=carry_z)

    if perception_available():
        try:
            u, v = pixel_of([tx, ty, tz])
            place_res["visual_diff"] = visual_diff(before_head, place_res["frame"], roi_xyxy=[max(0.0, u - 70), max(0.0, v - 70), u + 70, v + 70], save_overlay=f"macro_diff_{place_res['step']:04d}.jpg")
        except Exception:
            pass
    place_res["macro_stage"] = "place"
    return place_res
