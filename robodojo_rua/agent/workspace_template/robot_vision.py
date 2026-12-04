"""Perception wrappers, AMP1 preview-overlay verification, active observer arm, and visual servoing.

Upgrades over legacy grayscale template matching:
- `preview_and_annotate`: single-call 0-step gateway preview + 3D-to-2D crosshair overlays on head & wrists.
- SAM2 point-prompt tracking (depth_hint=False, ~20 ms) with Lab/HSV multi-channel fallback for
  `visual_servo_align` and `dual_verify_grasp`, gated by N-view epipolar reprojection error.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import cv2
import numpy as np

from view_geometry import triangulate_n_views
import robot_motion as rm
from robot_motion import (
    HOME_ROBOT,
    KIN,
    RUN_DIR,
    TABLE_Z,
    _INITIAL,
    _carry_guards,
    _composite,
    _draw_label,
    _frame_for_cam,
    _invalidate_scene_cache,
    _opening,
    _phase,
    _pt,
    _quat_norm,
    _read_bgr,
    _safe_transit_to_hover,
    _stop_reason,
    _write_img,
    active_obstacles,
    camera_info,
    execute_trajectory,
    flange_for_jaw,
    jaw_center,
    orient_quat,
    pick_world,
    pixel_of,
    pixel_of_cam,
    place_world,
    preview,
    project_cam,
    reach,
    rotate_vec,
    run,
    state,
    summary,
)


def perception_available() -> bool:
    """Return True if the host Grounded-SAM2 + Depth Anything gateway is connected."""
    return _pt is not None and _pt.available()


def _aux_views_for(cam: str, st: dict, explicit_frame: str | None = None) -> list[dict] | None:
    """Collect synchronized calibrated auxiliary views (head + wrists) for multi-view depth/epipolar queries."""
    if explicit_frame is not None:
        return None
    primary = "head" if cam == "head" else cam.replace("_wrist", "")
    aux: list[dict] = []
    if primary != "head" and st.get("frame"):
        try:
            aux.append({"name": "head", "frame": st["frame"], "camera": camera_info("head", st)})
        except Exception:
            pass
    wf = st.get("wrist_frames") or {}
    for side in ("left", "right"):
        if primary == side or side not in wf:
            continue
        try:
            aux.append({"name": f"{side}_wrist", "frame": wf[side], "camera": camera_info(f"{side}_wrist", st)})
        except Exception:
            pass
    return aux or None


def segment(
    queries: str | Sequence[str],
    *,
    cam: str = "head",
    frame: str | None = None,
    box_threshold: float = 0.22,
    text_threshold: float = 0.20,
    save_overlay: str | None = None,
    depth_hint: bool = True,
    as_obstacles: bool = False,
) -> dict:
    """Run open-vocabulary Grounded-SAM2 + 3-view posed DA3 (or DAv2) depth on a public frame."""
    if not perception_available():
        raise RuntimeError("Perception gateway is not available in this session")
    st = state()
    frame_name = frame or _frame_for_cam(cam, st)
    cam_meta = camera_info(cam, st)
    aux_views = _aux_views_for(cam, st, frame) if depth_hint else None
    res = _pt.segment(
        frame_name, queries,
        camera=cam_meta,
        aux_views=aux_views,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        save_overlay=save_overlay,
        depth_hint=depth_hint,
        observation_id=st["step"] if frame is None else None,
        as_obstacles=as_obstacles,
    )
    if as_obstacles:
        _invalidate_scene_cache()
    print(f"SEGMENT({cam}): count={res['count']} overlay={res['overlay_path']}", flush=True)
    return res


def segment_points(
    points_uv: Sequence[Sequence[float]],
    *,
    cam: str = "head",
    frame: str | None = None,
    save_overlay: str | bool | None = None,
    depth_hint: bool = True,
) -> dict:
    """Segment specific pixel prompts with SAM 2.1 (pass depth_hint=False for fast 2D mask tracking)."""
    if not perception_available():
        raise RuntimeError("Perception gateway is not available in this session")
    st = state()
    frame_name = frame or _frame_for_cam(cam, st)
    cam_meta = camera_info(cam, st) if depth_hint else None
    aux_views = _aux_views_for(cam, st, frame) if depth_hint else None
    res = _pt.segment_points(
        frame_name, points_uv,
        camera=cam_meta,
        aux_views=aux_views,
        save_overlay=save_overlay,
        depth_hint=depth_hint,
    )
    if save_overlay is not False:
        print(f"SEGMENT_POINTS({cam}): count={res['count']} overlay={res['overlay_path']}", flush=True)
    return res


def depth_3d(points_uv: Sequence[Sequence[float]], *, cam: str = "head", frame: str | None = None) -> dict:
    if not perception_available():
        raise RuntimeError("Perception gateway is not available in this session")
    st = state()
    return _pt.depth_3d(
        frame or _frame_for_cam(cam, st),
        points_uv,
        camera=camera_info(cam, st),
        aux_views=_aux_views_for(cam, st, frame),
    )


def query_points(
    points_uv: Sequence[Sequence[float]],
    *,
    cam: str = "head",
    frame: str | None = None,
    save_overlay: str | None = None,
    **kwargs,
) -> dict:
    """SOLVE-style sparse 3D pixel query: 3-view epipolar triangulation with DA3/DAv2 fallback."""
    if not perception_available():
        raise RuntimeError("Perception gateway is not available in this session")
    st = state()
    res = _pt.query_points(
        frame or _frame_for_cam(cam, st),
        points_uv,
        camera=camera_info(cam, st),
        aux_views=_aux_views_for(cam, st, frame),
        save_overlay=save_overlay,
        **kwargs,
    )
    print(
        f"QUERY_POINTS({cam}): count={res['count']} tri={res['triangulated_count']} "
        f"fallback={res['fallback_count']}",
        flush=True,
    )
    return res


def triangulate_gated(
    uv_a: Sequence[float],
    cam_a: dict,
    uv_b: Sequence[float],
    cam_b: dict,
    *,
    max_reproj_px: float = 8.0,
    min_ray_angle_deg: float = 5.0,
) -> dict:
    """Two-view calibrated ray triangulation with reprojection error and baseline angle gating."""
    res = triangulate_n_views(
        [{"uv": list(uv_a), "camera": cam_a}, {"uv": list(uv_b), "camera": cam_b}],
        max_reproj_px=max_reproj_px,
        min_angle_deg=min_ray_angle_deg,
    )
    if res["xyz"] is None:
        return {
            "ok": False, "gated_ok": False, "reason": "degenerate_or_behind",
            "ray_angle_deg": res["ray_angle_deg"], "max_reproj_err_px": 999.0,
        }
    errs = res["reproj_err_px"]
    gated = bool(res["gated_ok"])
    return {
        "ok": gated,
        "has_solution": True,
        "gated_ok": gated,
        "xyz": [round(float(v), 4) for v in res["xyz"]],
        "residual_m": round(sum(res["ray_distance_mm"]) / 1000.0, 4),
        "reproj_err_a_px": round(float(errs[0]), 2) if errs[0] is not None else 999.0,
        "reproj_err_b_px": round(float(errs[1]), 2) if errs[1] is not None else 999.0,
        "max_reproj_err_px": round(float(res["max_reproj_err_px"]), 2) if res["max_reproj_err_px"] is not None else 999.0,
        "ray_angle_deg": round(float(res["ray_angle_deg"]), 1),
        "max_reproj_px_limit": float(max_reproj_px),
    }


def triangulate(
    uv_a: Sequence[float], cam_a: dict, uv_b: Sequence[float], cam_b: dict, *, max_reproj_px: float = 8.0,
) -> dict:
    return triangulate_gated(uv_a, cam_a, uv_b, cam_b, max_reproj_px=max_reproj_px)


def measure_physical_size(
    query: str | Sequence[str] = "object",
    *,
    cam: str = "head",
    frame: str | None = None,
    box_threshold: float = 0.22,
    save_overlay: str | None = None,
) -> dict:
    """Perspective-invariant physical height (mm) & diameter (mm) using 3-view posed DA3 (or DAv2) depth."""
    if not perception_available():
        raise RuntimeError("Perception gateway is not available in this session")
    st = state()
    res = _pt.measure_physical_size(
        frame or _frame_for_cam(cam, st),
        query=query,
        camera=camera_info(cam, st),
        aux_views=_aux_views_for(cam, st, frame),
        box_threshold=box_threshold,
        save_overlay=save_overlay,
    )
    print(f"MEASURE_PHYSICAL_SIZE({cam}): count={res['count']} overlay={res.get('overlay_path')}", flush=True)
    return res


def visual_diff(
    before_frame: str,
    after_frame: str,
    *,
    roi_xyxy: Sequence[float] | None = None,
    pixel_threshold: float = 18.0,
    save_overlay: str | None = None,
) -> dict:
    if not perception_available():
        raise RuntimeError("Perception gateway is not available in this session")
    res = _pt.visual_diff(
        before_frame, after_frame,
        roi_xyxy=roi_xyxy, pixel_threshold=pixel_threshold, save_overlay=save_overlay,
    )
    print(f"VISUAL_DIFF: changed={res['changed_fraction'] * 100:.1f}% sig={res['significant_change']} overlay={res['overlay_path']}", flush=True)
    return res


def overlay_candidates(
    candidates: Sequence[dict],
    *,
    cam: str = "head",
    frame: str | None = None,
    save_overlay: str | None = None,
) -> dict:
    if not perception_available():
        raise RuntimeError("Perception gateway is not available in this session")
    return _pt.overlay_candidates(frame or _frame_for_cam(cam), candidates, save_overlay=save_overlay)


def preview_and_annotate(
    plan: list[dict],
    *,
    guards: dict | None = None,
    targets: dict | None = None,
    show: str | Sequence[str] = "head left_wrist right_wrist",
    out_prefix: str = "preview",
) -> dict:
    """AMP1 0-step preview + 3D-to-2D TCP path/obstacle/target projection overlay in one call."""
    pv = preview(plan, guards=guards)
    obs = state()
    scene = _pt.scene() if perception_available() else {"obstacles": active_obstacles()}
    overlays = {}
    if _pt is not None:
        overlays = _pt.annotate_3d_on_cameras(
            obs,
            waypoints_3d=pv.get("waypoints_3d"),
            scene=scene,
            targets=targets,
            show=show,
            out_prefix=out_prefix,
        )
    return {**pv, "overlay_images": overlays}


def measure_container(
    query: str = "cardboard box",
    *,
    cam: str = "head",
    frame: str | None = None,
    safe_margin_m: float = 0.028,
    register_obstacle: bool = True,
    save_overlay: str | None = None,
) -> dict:
    """Measure open container interior vs outer walls and register 4 hollow walls in SceneModel."""
    if not perception_available():
        raise RuntimeError("measure_container requires the perception gateway")
    st = state()
    res = _pt.measure_container(
        frame or _frame_for_cam(cam, st),
        query=query,
        camera=camera_info(cam, st),
        aux_views=_aux_views_for(cam, st, frame),
        safe_margin_m=safe_margin_m,
        save_overlay=save_overlay,
    )
    if register_obstacle and res.get("entry_walls"):
        for wall in res["entry_walls"]:
            _pt.upsert_box(wall["id"], wall["center_xyz"], wall["size_xyz"], yaw_deg=wall["yaw_deg"])
        _invalidate_scene_cache()
    elif register_obstacle:
        ox0, oy0, ox1, oy1 = res["outer_xy_bounds"]
        sx0, sy0, sx1, sy1 = res["safe_drop_bounds"]
        ix0, iy0 = max(ox0 + 0.004, sx0 - safe_margin_m), max(oy0 + 0.004, sy0 - safe_margin_m)
        ix1, iy1 = min(ox1 - 0.004, sx1 + safe_margin_m), min(oy1 - 0.004, sy1 + safe_margin_m)
        top = res["rim_z"]
        for wall_id, a, b, c, d in (
            ("left", ox0, oy0, ix0, oy1),
            ("right", ix1, oy0, ox1, oy1),
            ("near", ix0, oy0, ix1, iy0),
            ("far", ix0, iy1, ix1, oy1),
        ):
            if c > a and d > b:
                _pt.upsert_box(
                    f"container/{wall_id}",
                    [(a + c) * 0.5, (b + d) * 0.5, (TABLE_Z + top) * 0.5],
                    [c - a, d - b, max(0.005, top - TABLE_Z)],
                )
        _invalidate_scene_cache()
    print(
        f"CONTAINER({query}): interior_center={res['interior_center_xyz']} safe_bounds={res['safe_drop_bounds']} "
        f"floor_z={res['floor_z']} rim_z={res['rim_z']} overlay={res['overlay_path']}",
        flush=True,
    )
    return res


def measure_rims(
    query: str = "bowl",
    *,
    cam: str = "head",
    frame: str | None = None,
    box_threshold: float = 0.25,
    save_overlay: str | None = None,
) -> dict:
    if not perception_available():
        raise RuntimeError("measure_rims requires the perception gateway")
    st = state()
    res = _pt.measure_rims(
        frame or _frame_for_cam(cam, st),
        query=query,
        camera=camera_info(cam, st),
        box_threshold=box_threshold,
        save_overlay=save_overlay,
    )
    # Deduplicate overlapping rim detections (e.g., nested/duplicate GroundingDINO boxes on the same bowl)
    for key in ("rims", "objects"):
        items = res.get(key)
        if isinstance(items, list) and len(items) > 1:
            kept: list[dict] = []
            for det in sorted(items, key=lambda d: float(d.get("score", 0.0)), reverse=True):
                c = det.get("center_xyz")
                if not isinstance(c, (list, tuple)) or len(c) < 2:
                    kept.append(det)
                    continue
                rad = float(det.get("radius_m", 0.06))
                dup = False
                for prev in kept:
                    pc = prev.get("center_xyz")
                    if isinstance(pc, (list, tuple)) and len(pc) >= 2:
                        prad = float(prev.get("radius_m", 0.06))
                        if math.hypot(float(c[0]) - float(pc[0]), float(c[1]) - float(pc[1])) < max(0.045, 0.55 * min(rad, prad)):
                            dup = True
                            break
                if not dup:
                    kept.append(det)
            if len(kept) != len(items):
                res[key] = kept
                res["count"] = len(kept)
                res["deduplicated_count"] = len(items) - len(kept)
    print(f"RIMS({query}): count={res['count']} overlay={res['overlay_path']}", flush=True)
    return res


# ---------------------------------------------------------------------------
# Active idle-arm side observer camera
# ---------------------------------------------------------------------------

def _wrist_cam_offset_in_link6(arm: str) -> np.ndarray | None:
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
    T_ee0[:3, :3], T_ee0[:3, 3] = R_ee0, np.asarray(p0[:3], dtype=float)
    return np.linalg.inv(T_ee0) @ T_cam0


def _rot_to_quat_wxyz(R: np.ndarray) -> list[float]:
    from arx5_kinematics import rot_to_quat
    return rot_to_quat(R)


@_composite
def position_observer_arm(
    obs_arm: str,
    target_xyz: Sequence[float],
    *,
    mode: str = "insert",
    slide_axis_xy: Sequence[float] | None = None,
    dist_m: float = 0.23,
    elev_deg: float = 48.0,
    work_step: dict | None = None,
    same_budget: bool = True,
    plan_only: bool = False,
) -> dict:
    """Move idle arm's wrist camera to a collision-free side vantage aimed at target_xyz (optionally sharing a work_step)."""
    tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
    T_ee_cam = _wrist_cam_offset_in_link6(obs_arm)
    if T_ee_cam is None:
        return {**summary(state(), label=f"observer_{obs_arm}_no_wrist_cam", save_verify=False),
                "ok": False, "reason": "no_wrist_camera_calibration"}
    T_cam_ee = np.linalg.inv(T_ee_cam)
    side_sign = -1.0 if obs_arm == "left" else 1.0

    cand_offsets: list[tuple[float, float, float]] = []
    if mode == "hang" and slide_axis_xy is not None:
        sa = np.asarray(list(slide_axis_xy)[:2], dtype=float)
        sn = float(np.linalg.norm(sa))
        sa = sa / sn if sn > 1e-4 else np.array([1.0, 0.0])
        ortho = np.array([-sa[1], sa[0]])
        if ortho[1] > 0:
            ortho = -ortho
        for d in (dist_m, dist_m + 0.05, dist_m - 0.03, dist_m + 0.09):
            for dz in (0.01, 0.06, -0.03, 0.11):
                cand_offsets.append((float(ortho[0] * d + side_sign * 0.04), float(ortho[1] * d), dz))
        for el_deg in (20.0, 38.0, 8.0):
            el = math.radians(el_deg)
            for az_deg in (-48.0, -32.0, -64.0, -18.0):
                az = math.radians(az_deg * side_sign)
                for d in (dist_m + 0.02, dist_m + 0.08):
                    r_xy = d * math.cos(el)
                    cand_offsets.append((side_sign * abs(math.sin(az)) * r_xy, -abs(math.cos(az)) * r_xy, d * math.sin(el)))
    else:
        el = math.radians(max(20.0, min(68.0, float(elev_deg))))
        for az_deg in (-52.0, -35.0, -68.0, -22.0):
            az = math.radians(az_deg * side_sign)
            for d in (dist_m, dist_m + 0.05, max(0.18, dist_m - 0.03)):
                r_xy = d * math.cos(el)
                cand_offsets.append((side_sign * abs(math.sin(az)) * r_xy, -abs(math.cos(az)) * r_xy, d * math.sin(el)))

    target_pt = np.array([tx, ty, tz], dtype=float)
    obs_list = active_obstacles()
    cur = state()
    q_cur = cur["robot"][f"{obs_arm}_arm_joint_state"]

    baseline = None
    if work_step is not None:
        if obs_arm in work_step or work_step.get("kind") not in ("move_ee", "move_delta"):
            raise ValueError("The work step must reserve the observer arm")
        baseline = preview([work_step])
        if not baseline["ok"]:
            return baseline

    chosen_plan = chosen_preview = None
    for dx, dy, dz in cand_offsets:
        cam_pos = np.array([tx + dx, ty + dy, max(TABLE_Z + 0.14, min(1.12, tz + dz))], dtype=float)
        fwd = target_pt - cam_pos
        fn = float(np.linalg.norm(fwd))
        if fn < 0.10:
            continue
        z_cam = -fwd / fn
        x_cam = np.cross(np.array([0.0, 0.0, 1.0]), z_cam)
        xn = float(np.linalg.norm(x_cam))
        if xn < 1e-4:
            continue
        x_cam /= xn
        y_cam = np.cross(z_cam, x_cam)
        T_cam = np.eye(4, dtype=float)
        T_cam[:3, 0], T_cam[:3, 1], T_cam[:3, 2], T_cam[:3, 3] = x_cam, y_cam, z_cam, cam_pos
        T_ee = T_cam @ T_cam_ee
        f_pos, f_quat = T_ee[:3, 3], _rot_to_quat_wxyz(T_ee[:3, :3])
        chosen_q = None
        if KIN is not None:
            ik = KIN.solve_ik(obs_arm, f_pos, f_quat, q_init=q_cur, pos_tol=0.005, ori_tol_deg=2.5, max_iters=35, multi_start=True)
            if not ik["ok"] or KIN.check_arm_collision(obs_arm, ik["q"], obs_list)["colliding"]:
                continue
            chosen_q = ik["q"]
        flange = [float(f_pos[0]), float(f_pos[1]), float(f_pos[2]), *f_quat]
        observer = {"q": chosen_q, "opening": 1.0} if chosen_q is not None else {"pose": flange, "opening": 1.0}
        if baseline and work_step["kind"] == "move_delta":
            old = cur["robot"][f"{obs_arm}_ee_pose"]
            observer = {"delta_xyz": [flange[i] - old[i] for i in range(3)], "quat": flange[3:], "opening": 1.0}
        plan = [{**(work_step or {"kind": "move_ee", "settle_ticks": 2}), obs_arm: observer}]
        candidate = preview(plan)
        if not candidate["ok"] or (baseline and same_budget and candidate["est_step_cost"] > baseline["est_step_cost"]):
            continue
        chosen_plan, chosen_preview = plan, candidate
        break

    if chosen_plan is None or chosen_preview is None:
        return {**summary(cur, label=f"observer_{obs_arm}_no_ik", save_verify=False),
                "ok": False, "reason": "no_collision_free_observer_pose"}

    if plan_only:
        return {"ok": True, "observer_arm": obs_arm, "plan": chosen_plan, "preview": chosen_preview}

    result = run(chosen_plan, plan_digest=chosen_preview["plan_digest"], observation_id=chosen_preview["observation_id"])
    cur = state()
    u_chk, v_chk = pixel_of_cam(target_xyz, cam=f"{obs_arm}_wrist", st=cur)
    w_shape = camera_info(f"{obs_arm}_wrist", cur).get("shape", [480, 640, 3])
    in_view = (35.0 <= u_chk <= float(w_shape[1]) - 35.0) and (35.0 <= v_chk <= float(w_shape[0]) - 35.0)
    res = summary(cur, label=f"observer_{obs_arm}_ready", verify_arm=obs_arm, save_verify=True)
    res.update(
        ok=bool(result["ok"] and in_view),
        motion_ok=bool(result["ok"]),
        step_cost=result["step_cost"],
        stopped=result.get("stopped"),
        observer_arm=obs_arm,
        target_uv_in_wrist=[round(u_chk, 1), round(v_chk, 1)],
        in_view=bool(in_view),
    )
    return res


def aim_idle_arm_camera(obs_arm: str, target_xyz: Sequence[float], *, work_step: dict | None = None, **kwargs) -> dict:
    """Aim an open idle arm camera at target_xyz, optionally sharing a work-arm step."""
    if _opening(state(), obs_arm) < 0.75:
        return {"ok": False, "reason": "observer_arm_not_free"}
    return position_observer_arm(obs_arm, target_xyz, work_step=work_step, **kwargs)


# ---------------------------------------------------------------------------
# SAM2 / Lab-color feature tracking, grasp verification & local PBVS
# ---------------------------------------------------------------------------

def _match_patch_lab(prev_bgr: np.ndarray, cur_bgr: np.ndarray, prev_uv: Sequence[float], pred_uv: Sequence[float],
                     *, radius: int = 8, search_radius: int = 28, min_score: float = 0.72) -> list[float] | None:
    """Illumination-robust multi-channel CIELab NCC patch matching (replaces fragile raw grayscale)."""
    h, w = prev_bgr.shape[:2]
    u0, v0 = int(round(prev_uv[0])), int(round(prev_uv[1]))
    if not (radius <= u0 < w - radius and radius <= v0 < h - radius):
        return None
    prev_lab = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2LAB)
    cur_lab = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2LAB)
    tpl = prev_lab[v0 - radius:v0 + radius + 1, u0 - radius:u0 + radius + 1]
    if float(tpl[:, :, 0].std()) < 5.0 and float(tpl[:, :, 1].std()) < 3.0 and float(tpl[:, :, 2].std()) < 3.0:
        return None
    ux, vy = int(round(pred_uv[0])), int(round(pred_uv[1]))
    x0, y0 = max(0, ux - search_radius), max(0, vy - search_radius)
    x1, y1 = min(w, ux + search_radius + 1), min(h, vy + search_radius + 1)
    if min(x1 - x0, y1 - y0) <= 2 * radius:
        return None
    roi = cur_lab[y0:y1, x0:x1]
    score_map = sum(
        cv2.matchTemplate(roi[:, :, ch], tpl[:, :, ch], cv2.TM_CCOEFF_NORMED) * wt
        for ch, wt in ((0, 0.50), (1, 0.25), (2, 0.25))
    )
    _, score, _, loc = cv2.minMaxLoc(score_map)
    if float(score) < min_score:
        return None
    return [float(x0 + loc[0] + radius), float(y0 + loc[1] + radius)]


def _track_feature_sam2_or_lab(
    frame_ref: str,
    seed_uv: Sequence[float],
    *,
    prev_bgr: np.ndarray | None = None,
    prev_uv: Sequence[float] | None = None,
    max_shift_px: float = 28.0,
) -> list[float] | None:
    """Track a feature pixel via fast SAM2 point-prompt (depth_hint=False), falling back to Lab NCC."""
    if perception_available():
        try:
            res = _pt.segment_points(frame_ref, [[float(seed_uv[0]), float(seed_uv[1])]],
                                     camera=None, save_overlay=False, depth_hint=False)
            objs = res.get("objects") or []
            if objs:
                area = int(objs[0].get("area_px", 0))
                cu, cv_y = objs[0]["centroid_uv"]
                if 15 <= area <= 65000 and math.hypot(cu - seed_uv[0], cv_y - seed_uv[1]) <= max_shift_px:
                    return [float(cu), float(cv_y)]
        except Exception:
            pass
    if prev_bgr is not None and prev_uv is not None:
        try:
            cur_bgr = _read_bgr(frame_ref)
            return _match_patch_lab(prev_bgr, cur_bgr, prev_uv, seed_uv, search_radius=int(max_shift_px))
        except (OSError, ValueError, cv2.error):
            return None
    return None


def _short_cartesian_correction(arm: str, delta: Sequence[float], obs: dict, *, holding: bool, allow_widen: bool = False) -> dict:
    pose = obs["robot"][f"{arm}_ee_pose"]
    count = max(3, math.ceil(math.dist(delta, (0, 0, 0)) / 0.006) * 2)
    frames = []
    for index in range(1, count + 1):
        t = index / count
        f = t ** 3 * (10 + t * (-15 + 6 * t))
        frames.append({arm: {"pose": [*(pose[i] + f * delta[i] for i in range(3)), *pose[3:]]}})
    guards = {"pos_tol_mm": 7, "rot_tol_deg": 7, "abort_on_stall": True, "max_track_err_mm": 24, "manipulate": True}
    if holding:
        guards.update(_carry_guards(obs, arm, _opening(obs, arm), watch=True, allow_widen=allow_widen))
    result = execute_trajectory({"frames": frames, "settle_ticks": 2}, guards=guards)
    if _stop_reason(result) in ("joint_rate", "tcp_rate"):
        result = execute_trajectory({"frames": frames, "settle_ticks": 2, "retime": True}, guards=guards)
    return result


def remeasure_in_hand_sag(arm: str, held_uv: dict[str, Sequence[float]], *, expected_below_m: float | None = None, obs: dict | None = None) -> dict:
    """Measure one matched feature on the held object relative to the current jaw center via N-view triangulation."""
    obs = obs or state()
    views = [{"uv": list(uv), "camera": camera_info(cam, obs)} for cam, uv in held_uv.items()]
    if len(views) < 2:
        return {"ok": False, "reason": "need_two_views"}
    estimate = triangulate_n_views(views, max_reproj_px=6.0)
    if not estimate["gated_ok"]:
        return {"ok": False, "reason": "triangulation", **estimate}
    jaw = jaw_center(obs["robot"][f"{arm}_ee_pose"])
    offset = [point - origin for point, origin in zip(estimate["xyz"], jaw)]
    down = -offset[2]
    within_range = math.dist(jaw, estimate["xyz"]) <= 0.24
    return {
        "ok": within_range,
        **estimate,
        "jaw_to_feature_xyz": offset,
        "below_jaw_m": down,
        "dz_sag_m": down - expected_below_m if expected_below_m is not None else None,
        **({} if within_range else {"reason": "feature_outlier"}),
    }


def calibrate_tool_offset(
    arm: str,
    samples: Sequence[dict],
    *,
    max_ray_err_mm: float = 6.0,
) -> dict:
    """Solve 3D held-tool tip offset `local_offset_m` in jaw/flange frame from >=2 head/wrist pixel observations.

    Each sample is `{"obs": obs_dict_or_step_int, "uv": [u, v], "cam": "head"}` (cam defaults to "head").
    Uses linear least squares on point-to-ray constraints `(I - r r^T)(jaw_k + R_k d_local - o_k) = 0`,
    so even head-camera-only observations at two different wrist poses/yaws recover exact 3D `d_local`
    without needing the tool tip inside the wrist camera FOV or assuming an arbitrary plane Z.
    """
    if len(samples) < 2:
        return {"ok": False, "reason": "need_at_least_two_samples"}
    A_rows: list[np.ndarray] = []
    b_rows: list[np.ndarray] = []
    parsed: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for item in samples:
        raw_obs = item.get("obs")
        if isinstance(raw_obs, int):
            obs = rm.cached_observation(raw_obs)
        elif isinstance(raw_obs, dict):
            obs = raw_obs
        else:
            obs = state()
        uv = item["uv"]
        cam = str(item.get("cam") or "head")
        pose = obs["robot"][f"{arm}_ee_pose"]
        jaw = np.asarray(jaw_center(pose), dtype=float)
        q = _quat_norm(pose[3:])
        R = np.column_stack([
            np.asarray(rm.rotate_vec(q, [1.0, 0.0, 0.0]), dtype=float),
            np.asarray(rm.rotate_vec(q, [0.0, 1.0, 0.0]), dtype=float),
            np.asarray(rm.rotate_vec(q, [0.0, 0.0, 1.0]), dtype=float),
        ])
        origin, ray = rm._cam_ray(float(uv[0]), float(uv[1]), cam=cam, st=obs)
        o = np.asarray(origin, dtype=float)
        r = np.asarray(ray, dtype=float)
        rn = float(np.linalg.norm(r))
        if rn < 1e-9:
            return {"ok": False, "reason": "degenerate_ray"}
        r = r / rn
        P = np.eye(3, dtype=float) - np.outer(r, r)
        A_rows.append(P @ R)
        b_rows.append(P @ (o - jaw))
        parsed.append((jaw, R, o, r))

    A = np.vstack(A_rows)
    b = np.concatenate(b_rows)
    svals = np.linalg.svd(A, compute_uv=False)
    if len(svals) < 3 or svals[2] < 0.03:
        return {
            "ok": False, "reason": "poor_geometric_conditioning",
            "min_singular_value": round(float(svals[-1]) if len(svals) else 0.0, 4),
            "hint": "Use two observations with different arm pose/yaw (>=20 deg yaw or >=6 cm translation).",
        }
    d_loc, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    errs_mm: list[float] = []
    world_pts: list[list[float]] = []
    for jaw, R, o, r in parsed:
        pw = jaw + R @ d_loc
        v = pw - o
        perp = v - float(np.dot(v, r)) * r
        errs_mm.append(float(np.linalg.norm(perp)) * 1000.0)
        world_pts.append([round(float(x), 4) for x in pw])
    max_err = max(errs_mm)
    dist_m = float(np.linalg.norm(d_loc))
    ok = (max_err <= float(max_ray_err_mm)) and (dist_m <= 0.45)
    out = {
        "ok": bool(ok),
        "local_offset_m": [round(float(x), 5) for x in d_loc],
        "offset_norm_m": round(dist_m, 4),
        "max_ray_err_mm": round(max_err, 2),
        "per_sample_err_mm": [round(e, 2) for e in errs_mm],
        "world_xyz_last": world_pts[-1],
        "samples_used": len(parsed),
    }
    if not ok:
        out["reason"] = "offset_out_of_range" if dist_m > 0.45 else "high_ray_residual"
    return out


def _match_lifted_feature(arm: str, before: dict, after: dict, point: Sequence[float]) -> dict[str, list[float]]:
    idle = "right_wrist" if arm == "left" else "left_wrist"
    lifted_xyz = jaw_center(after["robot"][f"{arm}_ee_pose"])
    matches: dict[str, list[float]] = {}
    for cam in ("head", idle):
        try:
            u0, v0 = pixel_of_cam(point, cam=cam, st=before)
            u1, v1 = pixel_of_cam(lifted_xyz, cam=cam, st=after)
            pu, pv = pixel_of_cam(point, cam=cam, st=after)
            if math.dist((u1, v1), (pu, pv)) < 4.0:
                continue
            prev_bgr = _read_bgr(_frame_for_cam(cam, before))
            after_ref = _frame_for_cam(cam, after)
        except (ValueError, OSError, cv2.error):
            continue
        chosen = _track_feature_sam2_or_lab(after_ref, (u1, v1), prev_bgr=prev_bgr, prev_uv=(u0, v0), max_shift_px=16.0)
        if chosen is not None and math.dist(chosen, (u1, v1)) <= 14.0 and math.dist(chosen, (pu, pv)) >= 4.0:
            matches[cam] = chosen
    return matches


def dual_verify_grasp(
    arm: str,
    before: dict,
    target_xyz: Sequence[float],
    *,
    held_uv: dict[str, Sequence[float]] | None = None,
    expected_below_m: float | None = None,
    obs: dict | None = None,
    min_gap_mm: float = 0.8,
) -> dict:
    """Combine tool-relative N-view feature tracking with pick-site patch change and physical finger gap."""
    obs = obs or state()
    u, v = (int(round(x)) for x in pixel_of_cam(target_xyz, cam="head", st=before))
    a, b = _read_bgr(before["frame"]), _read_bgr(obs["frame"])
    x1, x2 = max(0, u - 25), min(a.shape[1], u + 26)
    y1, y2 = max(0, v - 25), min(a.shape[0], v + 26)
    fraction = None
    if a.shape == b.shape and x2 > x1 and y2 > y1:
        changed = np.mean(cv2.absdiff(a[y1:y2, x1:x2], b[y1:y2, x1:x2]), axis=2)
        fraction = float(np.mean(changed > 20))
    sag = remeasure_in_hand_sag(arm, held_uv or {}, expected_below_m=expected_below_m, obs=obs)
    gap = obs.get("gripper_readings", {}).get(arm, {}).get("gap_mm")
    agrees = sag["ok"] and (expected_below_m is None or abs(sag["dz_sag_m"]) <= 0.025)
    return {
        "ok": fraction is not None and fraction >= 0.09 and agrees and (gap is None or gap >= float(min_gap_mm)),
        "patch_changed_fraction": fraction,
        "in_hand": sag,
        "gap_mm": gap,
        "images": {"head": obs["frame"], **obs.get("wrist_frames", {})},
    }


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
    """Fast (<4 ms) ROI sub-pixel keypoint extractor for relative PBVS."""
    h_img, w_img = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    tu0, tv0 = pixel_of_cam(target_xyz, cam=cam_name, st=st)
    tip_prior = [float(jaw_xyz[0]), float(jaw_xyz[1]), float(jaw_xyz[2]) - float(bottom_below_jaw_m)]
    pu0, pv0 = pixel_of_cam(tip_prior, cam=cam_name, st=st)
    ju0, jv0 = pixel_of_cam(jaw_xyz, cam=cam_name, st=st)
    target_uv: list[float] | None = None
    tip_uv: list[float] | None = None

    if task_kind == "insert_tubes":
        if 15 <= tu0 <= w_img - 15 and 15 <= tv0 <= h_img - 15:
            pad = 55
            x1, y1 = max(0, int(tu0) - pad), max(0, int(tv0) - pad)
            x2, y2 = min(w_img, int(tu0) + pad), min(h_img, int(tv0) + pad)
            blue = cv2.inRange(hsv[y1:y2, x1:x2], np.array([88, 55, 100]), np.array([124, 255, 255]))
            k3 = np.ones((3, 3), np.uint8)
            blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, k3, iterations=1)
            cnts, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                hull = cv2.convexHull(np.vstack(cnts))
                hmask = np.zeros_like(blue)
                cv2.drawContours(hmask, [hull], -1, 255, thickness=-1)
                holes = cv2.bitwise_and(cv2.erode(hmask, k3, iterations=2), cv2.bitwise_not(blue))
                nh, _, hstats, hcent = cv2.connectedComponentsWithStats(holes)
                best_d = 32.0
                for i in range(1, nh):
                    if int(hstats[i, cv2.CC_STAT_AREA]) < 20:
                        continue
                    hu, hv = float(hcent[i][0]) + x1, float(hcent[i][1]) + y1
                    d = math.hypot(hu - tu0, hv - tv0)
                    if d < best_d:
                        best_d, target_uv = d, [round(hu, 2), round(hv, 2)]

        if 15 <= pu0 <= w_img - 15 and 15 <= pv0 <= h_img - 15:
            x1, x2 = max(0, int(min(pu0, ju0)) - 38), min(w_img, int(max(pu0, ju0)) + 38)
            y1 = max(0, int(jv0) + 6 if (cam_name == "head" and pv0 > jv0 + 6) else int(min(jv0, pv0)) - 12)
            y2_cap = int(tv0) + 4 if (tv0 > pv0 - 15) else int(max(jv0, pv0)) + 36
            y2 = min(h_img, max(y1 + 12, min(int(max(jv0, pv0)) + 36, y2_cap)))
            roi_hsv = hsv[y1:y2, x1:x2]
            white = cv2.inRange(roi_hsv, np.array([0, 0, 122]), np.array([180, 68, 255]))
            blue = cv2.inRange(roi_hsv, np.array([86, 72, 95]), np.array([126, 255, 255]))
            white = cv2.bitwise_and(white, cv2.bitwise_not(cv2.dilate(blue, np.ones((3, 3), np.uint8))))
            nw, wlabels, wstats, _ = cv2.connectedComponentsWithStats(white)
            best_comp, best_score = None, 1e9
            for i in range(1, nw):
                if int(wstats[i, cv2.CC_STAT_AREA]) < 40:
                    continue
                ys_c, xs_c = np.nonzero(wlabels == i)
                top_u = float(np.mean(xs_c[ys_c <= float(np.percentile(ys_c, 15))])) + x1
                bot = ys_c >= float(np.percentile(ys_c, 88))
                bu, bv = float(np.mean(xs_c[bot])) + x1, float(np.percentile(ys_c, 98)) + y1
                dist_prior = math.hypot(bu - pu0, 0.6 * (bv - pv0)) + 0.25 * abs(top_u - ju0)
                if dist_prior < 58.0 and dist_prior < best_score:
                    best_score, best_comp = dist_prior, [round(bu, 2), round(bv, 2)]
            tip_uv = best_comp

    elif task_kind == "make_toast":
        if 15 <= tu0 <= w_img - 15 and 15 <= tv0 <= h_img - 15:
            pad = 45
            x1, y1 = max(0, int(tu0) - pad), max(0, int(tv0) - pad)
            x2, y2 = min(w_img, int(tu0) + pad), min(h_img, int(tv0) + pad)
            ys_d, xs_d = np.nonzero(hsv[y1:y2, x1:x2, 2] < 60)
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


def visual_servo_align(
    arm: str,
    target_xyz: Sequence[float],
    *,
    held_uv: dict[str, Sequence[float]] | None = None,
    slide_axis_xyz: Sequence[float] | None = None,
    max_iters: int = 4,
    tol_m: float = 0.003,
    max_shift_m: float = 0.015,
    max_err_m: float = 0.085,
    **kwargs,
) -> dict:
    """Align a visible held feature via SAM2/Lab multi-view tracking + epipolar gate + short guarded moves."""
    if held_uv is None:
        return relative_pbvs_align(arm, target_xyz, max_iters=max_iters, **kwargs)
    obs = state()
    prev_bgrs: dict[str, np.ndarray] = {}
    positions: dict[str, list[float]] = {}
    for cam, uv in held_uv.items():
        prev_bgrs[cam] = _read_bgr(_frame_for_cam(cam, obs))
        positions[cam] = [float(uv[0]), float(uv[1])]
    target = np.asarray(target_xyz, dtype=float)
    axis = np.asarray(slide_axis_xyz, dtype=float) if slide_axis_xyz is not None else None
    if axis is not None:
        norm = float(np.linalg.norm(axis))
        if norm < 1e-6:
            raise ValueError("Slide axis has no direction")
        axis /= norm

    history = []
    iterations = max(1, min(5, int(max_iters)))
    last_delta_3d = np.zeros(3, dtype=float)
    last_xyz = None
    for index in range(iterations):
        obs = state()
        if index:
            matched: dict[str, list[float]] = {}
            for cam, prev_uv in list(positions.items()):
                frame_ref = _frame_for_cam(cam, obs)
                seed_uv = prev_uv
                if last_xyz is not None:
                    try:
                        seed_uv = list(pixel_of_cam(last_xyz + last_delta_3d, cam=cam, st=obs))
                    except ValueError:
                        seed_uv = prev_uv
                found = _track_feature_sam2_or_lab(frame_ref, seed_uv, prev_bgr=prev_bgrs[cam], prev_uv=prev_uv, max_shift_px=34.0)
                if found is not None:
                    matched[cam] = found
                    prev_bgrs[cam] = _read_bgr(frame_ref)
            positions.update(matched)
        else:
            matched = positions

        measured = remeasure_in_hand_sag(arm, matched, obs=obs)
        if not measured["ok"]:
            return {"ok": False, "converged": False, "reason": measured["reason"], "history": history}
        last_xyz = np.asarray(measured["xyz"], dtype=float)
        delta = target - last_xyz
        if axis is not None:
            delta -= float(delta @ axis) * axis
        err = float(np.linalg.norm(delta))
        history.append({"error_mm": round(err * 1000.0, 2), "delta_xyz": [round(float(v), 4) for v in delta], "measurement": measured})
        if err <= tol_m:
            return {
                "ok": True, "converged": True, "history": history,
                "error_mm": round(err * 1000.0, 2), "delta_xyz": [round(float(v), 4) for v in delta],
                "observation_id": obs["step"], "aligned_jaw_xyz": jaw_center(obs["robot"][f"{arm}_ee_pose"]),
            }
        if err > float(max_err_m):
            return {
                "ok": False, "converged": False, "reason": "target_too_far",
                "error_mm": round(err * 1000.0, 2), "delta_xyz": [round(float(v), 4) for v in delta],
                "history": history,
            }
        if index + 1 >= iterations:
            break
        step_vec = delta * min(0.85, max_shift_m / err)
        last_delta_3d = step_vec
        motion = _short_cartesian_correction(arm, step_vec.tolist(), obs, holding=True, allow_widen=True)
        if not motion["ok"]:
            return {"ok": False, "converged": False, "stopped": motion["stopped"], "history": history}
    last_h = history[-1] if history else {}
    return {
        "ok": False, "converged": False, "reason": "alignment_not_verified",
        "error_mm": last_h.get("error_mm"), "delta_xyz": last_h.get("delta_xyz"),
        "history": history,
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
    """Discrete damped relative PBVS (Look-Measure-Jump): 0 LLM roundtrips, N-view epipolar gated."""
    tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
    obs_cam = f"{observer_arm}_wrist" if observer_arm else None
    history: list[dict] = []
    converged = False
    overlay_name = None
    holding = float(state()["robot"][f"{arm}_ee_joint_state"][0]) >= 0.014

    moves = max(0, int(max_iters))
    reason = "pbvs_not_converged"
    for it in range(moves + 1):
        cur = state()
        jaw_now = jaw_center(cur["robot"][f"{arm}_ee_pose"])
        head_bgr = _read_bgr(_frame_for_cam("head", cur))
        kp_head = _extract_servo_keypoints(head_bgr, "head", cur, [tx, ty, tz], jaw_now, task_kind=task_kind, bottom_below_jaw_m=bottom_below_jaw_m)
        kp_obs = obs_bgr = None
        if obs_cam and obs_cam.replace("_wrist", "") in cur.get("wrist_frames", {}):
            try:
                obs_bgr = _read_bgr(_frame_for_cam(obs_cam, cur))
                kp_obs = _extract_servo_keypoints(obs_bgr, obs_cam, cur, [tx, ty, tz], jaw_now, task_kind=task_kind, bottom_below_jaw_m=bottom_below_jaw_m)
            except Exception:
                kp_obs = None

        delta_xy, mode_used, reproj_tip, reproj_tgt = None, "none", None, None
        keypoints = {"head": kp_head}
        if kp_obs:
            keypoints[obs_cam] = kp_obs
        for side in cur.get("wrist_frames", {}):
            cname = f"{side}_wrist"
            if cname not in keypoints:
                try:
                    keypoints[cname] = _extract_servo_keypoints(
                        _read_bgr(_frame_for_cam(cname, cur)), cname, cur, [tx, ty, tz], jaw_now,
                        task_kind=task_kind, bottom_below_jaw_m=bottom_below_jaw_m,
                    )
                except (ValueError, OSError, cv2.error):
                    continue

        def _tri_feat(feature: str) -> dict:
            ms = [{"uv": kp[feature], "camera": camera_info(cam, cur)} for cam, kp in keypoints.items() if kp.get(feature)]
            if len(ms) < 2:
                return {}
            res = triangulate_n_views(ms, max_reproj_px=max_reproj_px)
            return res

        tip, tgt = _tri_feat("tip_uv"), _tri_feat("target_uv")
        reproj_tip, reproj_tgt = tip.get("max_reproj_err_px"), tgt.get("max_reproj_err_px")
        tip_source, target_source = "missing", "prior"
        tip_valid = bool(tip.get("gated_ok") and math.dist(tip["xyz"], [jaw_now[0], jaw_now[1], jaw_now[2] - bottom_below_jaw_m]) < .07)
        target_valid = bool(tgt.get("gated_ok") and math.dist(tgt["xyz"], [tx, ty, tz]) < .035)
        conflict = bool(tip and not tip_valid or tgt and not target_valid)
        if tip_valid:
            tip_source = "triangulated"
            target_source = "triangulated" if target_valid else "prior"
            point = tgt["xyz"] if target_valid else [tx, ty, tz]
            delta_xy, mode_used = [point[0] - tip["xyz"][0], point[1] - tip["xyz"][1]], "multi_view_pbvs"

        for fallback_cam, kp_f, mname in ((obs_cam, kp_obs, "obs_plane_pbvs"), ("head", kp_head, "head_plane_pbvs")):
            if delta_xy is not None or kp_f is None or not kp_f["tip_uv"]:
                continue
            try:
                tip_xy = project_cam(kp_f["tip_uv"][0], kp_f["tip_uv"][1], jaw_now[2] - float(bottom_below_jaw_m), cam=fallback_cam, st=cur)
                tgt_xy = [tx, ty, tz]
                if kp_f["target_uv"]:
                    cand_tgt = project_cam(kp_f["target_uv"][0], kp_f["target_uv"][1], tz, cam=fallback_cam, st=cur)
                    if math.hypot(cand_tgt[0] - tx, cand_tgt[1] - ty) <= 0.035:
                        tgt_xy = cand_tgt
                        target_source = f"{fallback_cam}_plane"
                tip_source = f"{fallback_cam}_plane"
                delta_xy, mode_used = [tgt_xy[0] - tip_xy[0], tgt_xy[1] - tip_xy[1]], mname
            except ValueError:
                pass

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
            history.append({"iter": it, "observation_id": cur["step"], "tip_source": tip_source, "target_source": target_source, "mode": "no_detection"})
            reason = "need_view"
            break

        err_xy = math.hypot(delta_xy[0], delta_xy[1])
        history.append({
            "iter": it, "observation_id": cur["step"], "tip_source": tip_source, "target_source": target_source, "view_conflict": conflict, "mode": mode_used, "err_mm": round(err_xy * 1000.0, 2),
            "delta_xy": [round(delta_xy[0], 4), round(delta_xy[1], 4)],
            "reproj_tip_px": reproj_tip, "reproj_tgt_px": reproj_tgt,
        })
        if conflict:
            reason = "need_view"
            break
        if err_xy <= float(tol_xy_m):
            converged = bool(tip_valid and target_valid)
            reason = "" if converged else "need_view"
            break
        if it == moves or err_xy > 0.048:
            if target_source == "prior":
                reason = "need_view"
            break

        step_x, step_y = float(alpha) * delta_xy[0], float(alpha) * delta_xy[1]
        sn = math.hypot(step_x, step_y)
        if sn > float(max_step_shift_m):
            scale = float(max_step_shift_m) / sn
            step_x, step_y = step_x * scale, step_y * scale

        motion = _short_cartesian_correction(arm, [step_x, step_y, 0.0], cur, holding=holding, allow_widen=True)
        if _stop_reason(motion) == "grasp_lost":
            return {**summary(state(), label=f"pbvs_{arm}_grasp_alarm", verify_arm=arm, save_verify=True),
                    "ok": False, "reason": "grasp_lost", "stopped": motion.get("stopped"), "history": history}
        if not motion["ok"]:
            reason = _stop_reason(motion) or "correction_stopped"
            break

    final_jaw = jaw_center(state()["robot"][f"{arm}_ee_pose"])
    return {
        **summary(state(), label=f"pbvs_{arm}_done", verify_arm=arm, save_verify=False),
        "ok": bool(converged), "alignment_ok": bool(converged), "converged": bool(converged),
        "reason": reason, "measurement": history[-1], "next_allowed": "inspect_current_views" if reason == "need_view" else ("observe_or_plan" if converged else "replan"),
        "aligned_jaw_xyz": [round(v, 4) for v in final_jaw],
        "overlay_path": overlay_name, "history": history,
    }


# ---------------------------------------------------------------------------
# Eye-in-hand wrist_align / pick_aligned / place_aligned
# ---------------------------------------------------------------------------

@_composite
def wrist_align(
    arm: str,
    query: str | Sequence[str],
    hover_xyz: Iterable[float] | None = None,
    *,
    expected_xyz: Sequence[float] | None = None,
    roi_radius_px: int | None = None,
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
    """Closed-loop eye-in-hand XY/yaw alignment using live wrist camera with predicted-ROI anchoring."""
    if not perception_available():
        raise RuntimeError("wrist_align requires the perception gateway")
    cur = state()
    cur_jaw = jaw_center(cur["robot"][f"{arm}_ee_pose"])
    target_xy = [float(hover_xyz[0]), float(hover_xyz[1])] if hover_xyz is not None else [cur_jaw[0], cur_jaw[1]]
    hover_z = min(0.925, float(hover_xyz[2]) if hover_xyz is not None else max(cur_jaw[2], TABLE_Z + 0.095))
    anchor_xyz = (
        [float(expected_xyz[0]), float(expected_xyz[1]), float(expected_xyz[2])]
        if expected_xyz is not None
        else [target_xy[0], target_xy[1], float(target_plane_z if target_plane_z is not None else TABLE_Z + 0.03)]
    )
    cur_yaw = float(yaw_deg)
    q = orient_quat(cur_yaw, pitch_deg, roll_deg)
    cur = _safe_transit_to_hover(arm, target_xy[0], target_xy[1], hover_z, q, opening)

    best_det = last_overlay = None
    expected_uv = None
    num_candidates = 0
    aligned = False
    cam_name = f"{arm}_wrist"
    for it in range(max(1, int(max_iters))):
        jaw_now = jaw_center(cur["robot"][f"{arm}_ee_pose"])
        try:
            expected_uv = pixel_of_cam(anchor_xyz, cam=cam_name, st=cur)
        except Exception:
            expected_uv = None
        seg = segment(query, cam=cam_name, box_threshold=box_threshold, save_overlay=f"wrist_align_{arm}_{cur['step']:04d}.jpg")
        last_overlay = seg.get("overlay_path")
        objs = seg.get("objects") or []
        num_candidates = len(objs)
        scored = []
        for obj in objs:
            cuv = obj.get("centroid_uv")
            px_dist = (
                math.hypot(float(cuv[0]) - float(expected_uv[0]), float(cuv[1]) - float(expected_uv[1]))
                if (cuv is not None and expected_uv is not None)
                else 0.0
            )
            if roi_radius_px is not None and expected_uv is not None and cuv is not None and px_dist > float(roi_radius_px):
                continue
            if cuv is not None and target_plane_z is not None:
                try:
                    px, py, _ = project_cam(cuv[0], cuv[1], target_plane_z, cam=cam_name, st=cur)
                except ValueError:
                    px, py = obj.get("center_xyz", [jaw_now[0], jaw_now[1], TABLE_Z])[:2]
            elif "center_xyz" in obj:
                px, py = obj["center_xyz"][:2]
            else:
                continue
            dist_anchor = math.hypot(px - anchor_xyz[0], py - anchor_xyz[1])
            dist_jaw = math.hypot(px - jaw_now[0], py - jaw_now[1])
            # Anchor score locks onto the intended target even when multiple similar objects appear in wrist FOV
            rank_score = dist_anchor + 0.00015 * px_dist
            scored.append((rank_score, dist_jaw, px, py, obj))
        if not scored:
            break
        scored.sort(key=lambda item: item[0])
        _, dist, det_x, det_y, best_det = scored[0]
        if dist > max_shift_m:
            break
        if align_yaw and "grasp_yaw_deg" in best_det:
            cur_yaw = float(best_det["grasp_yaw_deg"])
        target_xy = [det_x, det_y]
        anchor_xyz = [det_x, det_y, anchor_xyz[2]]
        if dist <= tol_m:
            aligned = True
            break
        q = orient_quat(cur_yaw, pitch_deg, roll_deg)
        cur = _phase("servo", reach(arm, [*flange_for_jaw([det_x, det_y, hover_z], q), *q], opening=opening, max_steps=10, pos_tol=0.010))
        if it == max_iters - 1:
            jaw_after = jaw_center(cur["robot"][f"{arm}_ee_pose"])
            aligned = math.hypot(det_x - jaw_after[0], det_y - jaw_after[1]) <= max(tol_m * 1.5, 0.012)

    res = summary(cur, label=f"wrist_align_{arm}", verify_arm=arm, save_verify=True)
    res.update(
        ok=True,
        aligned=bool(aligned),
        aligned_xy=[round(target_xy[0], 4), round(target_xy[1], 4)],
        aligned_yaw_deg=round(cur_yaw, 1),
        expected_uv=[round(float(v), 1) for v in expected_uv] if expected_uv is not None else None,
        num_candidates=num_candidates,
        wrist_overlay=last_overlay,
    )
    if best_det is not None:
        res["detection"] = best_det
    return res


@_composite
def pick_aligned(
    arm: str, query: str | Sequence[str], rough_xyz: Sequence[float], *,
    jaw_z: float | None = None, yaw_deg: float | None = None, align_yaw: bool = True,
    hover_dz: float = 0.08, lift_dz: float = 0.14, pre_open: float = 1.0,
    max_align_iters: int = 2, box_threshold: float = 0.20,
    auto_attach: bool = True,
) -> dict:
    """Hover -> wrist_align -> pick_world (auto-registers held_capsules from detected size) -> visual_diff verification."""
    before_head = state()["frame"]
    rx, ry = float(rough_xyz[0]), float(rough_xyz[1])
    rz = float(rough_xyz[2]) if len(rough_xyz) >= 3 else TABLE_Z + 0.025
    hover_z = min(0.905, max(rz + hover_dz, TABLE_Z + 0.095))
    final_x, final_y = rx, ry
    final_yaw = 0.0 if yaw_deg is None else float(yaw_deg)
    final_jaw_z = jaw_z if jaw_z is not None else rz
    align_res = None
    held_size_xyz = None
    held_name = None

    if perception_available():
        align_res = wrist_align(
            arm, query, [rx, ry, hover_z], yaw_deg=final_yaw, opening=pre_open,
            target_plane_z=final_jaw_z, max_iters=max_align_iters,
            align_yaw=align_yaw and (yaw_deg is None), box_threshold=box_threshold,
        )
        if align_res.get("ok") and align_res.get("detection") is not None:
            det = align_res["detection"]
            final_x, final_y = align_res["aligned_xy"]
            if align_yaw and yaw_deg is None:
                final_yaw = align_res["aligned_yaw_deg"]
            if jaw_z is None and "recommended_jaw_z" in det:
                final_jaw_z = float(det["recommended_jaw_z"])
            if auto_attach:
                sxy = det.get("size_xy_m")
                hm = det.get("height_m")
                if isinstance(sxy, (list, tuple)) and len(sxy) >= 2 and hm is not None:
                    held_size_xyz = [max(0.015, float(sxy[0])), max(0.015, float(sxy[1])), max(0.015, float(hm))]
                    held_name = str(det.get("label") or "object").replace(" ", "_")[:24]

    pick_res = pick_world(
        arm, final_x, final_y, final_jaw_z, final_yaw,
        approach_dz=max(0.045, hover_z - final_jaw_z), lift_dz=lift_dz, pre_open=pre_open,
        held_size_xyz=held_size_xyz, held_name=held_name,
    )
    if align_res is not None:
        pick_res["wrist_align"] = {k: align_res.get(k) for k in ("aligned", "aligned_xy", "aligned_yaw_deg", "wrist_overlay")}
    if perception_available():
        try:
            u, v = pixel_of([final_x, final_y, final_jaw_z])
            pick_res["visual_diff"] = visual_diff(
                before_head, pick_res["frame"],
                roi_xyxy=[max(0.0, u - 55), max(0.0, v - 55), u + 55, v + 55],
                save_overlay=f"pick_diff_{pick_res['step']:04d}.jpg",
            )
        except Exception:
            pass
    return pick_res


@_composite
def place_aligned(
    arm: str, target_xyz: Sequence[float], yaw_deg: float = 0.0, *,
    align_query: str | Sequence[str] | None = None, pitch_deg: float = 0.0, roll_deg: float = 0.0,
    carry_z: float | None = None, release_lift: float = 0.09, gentle_dz: float = 0.035,
    via_xy: Sequence[float] | None = None, box_threshold: float = 0.20,
    support_obstacle: str | Sequence[str] | None = None,
) -> dict:
    """High carry -> optional wrist_align -> batched place_world -> visual_diff."""
    before_head = state()["frame"]
    tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
    align_res = None
    if align_query is not None and perception_available():
        cur_jaw = jaw_center(state()["robot"][f"{arm}_ee_pose"])
        high_z = min(0.910, carry_z) if carry_z is not None else min(0.905, max(cur_jaw[2], tz + 0.085))
        q = orient_quat(yaw_deg, pitch_deg, roll_deg)
        _phase("raise", reach(arm, [*flange_for_jaw([cur_jaw[0], cur_jaw[1], high_z], q), *q], opening=None, max_steps=20, pos_tol=0.02))
        align_res = wrist_align(
            arm, align_query, [tx, ty, high_z], yaw_deg=yaw_deg, pitch_deg=pitch_deg, roll_deg=roll_deg,
            opening=None, target_plane_z=tz, max_iters=1, align_yaw=False, box_threshold=box_threshold, max_shift_m=0.055,
        )
        if align_res.get("ok") and align_res.get("detection") is not None:
            tx, ty = align_res["aligned_xy"]

    place_res = place_world(arm, tx, ty, tz, yaw_deg, pitch_deg=pitch_deg, roll_deg=roll_deg,
                            carry_z=carry_z, release_lift=release_lift, gentle_dz=gentle_dz, via_xy=via_xy,
                            support_obstacle=support_obstacle)
    if align_res is not None:
        place_res["wrist_align"] = {k: align_res.get(k) for k in ("aligned", "aligned_xy", "wrist_overlay")}
    if perception_available():
        try:
            u, v = pixel_of([tx, ty, tz])
            place_res["visual_diff"] = visual_diff(
                before_head, place_res["frame"],
                roi_xyxy=[max(0.0, u - 60), max(0.0, v - 60), u + 60, v + 60],
                save_overlay=f"place_diff_{place_res['step']:04d}.jpg",
            )
        except Exception:
            pass
    return place_res
