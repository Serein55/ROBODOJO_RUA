"""SOLVE-style cross-view epipolar matching with plane-induced homography patch warping.

Strictly non-privileged (uses only calibrated RGB frames, K/T camera matrices, and public table_z).
Implements:
  1. Exact USD <-> OpenCV camera pose conversion.
  2. Plane-induced homography H(z) patch warping along the epipolar segment (sampled uniformly in 1/z).
  3. 3-channel RGB ZNCC with SOLVE's three-gate filter (texture, confidence, peak uniqueness).
  4. Multi-view triangulation via view_geometry.triangulate_n_views (2 or 3 views).
  5. Sparse-point mask 3D refinement helper for object measurement benchmarking.
"""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

from robodojo_rua.agent.workspace_template.view_geometry import project_point, triangulate_n_views

_USD_TO_CV = np.diag([1.0, -1.0, -1.0])


def usd_c2w_to_cv_w2c(T_usd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert RoboDojo USD cam-to-world 4x4 (+X right, +Y up, -Z fwd) to OpenCV world-to-cam (R, t)."""
    T = np.asarray(T_usd, dtype=np.float64)
    R_w2c = _USD_TO_CV @ T[:3, :3].T
    t_w2c = -R_w2c @ T[:3, 3]
    return R_w2c, t_w2c


def _usd_ray_single(K: np.ndarray, T: np.ndarray, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """Return camera origin (3,) and ray dir (3,) where world(z_fwd) = origin + z_fwd * dir."""
    rx = (float(u) - float(K[0, 2])) / float(K[0, 0])
    ry = (float(K[1, 2]) - float(v)) / float(K[1, 1])
    cam_ray = np.array([rx, ry, -1.0], dtype=np.float64)
    return T[:3, 3].astype(np.float64), T[:3, :3].astype(np.float64) @ cam_ray


def _compute_depth_range(
    K1: np.ndarray,
    T1: np.ndarray,
    u1: float,
    v1: float,
    cam2: dict,
    table_z: float,
    z_above_max: float = 0.36,
    z_below_margin: float = 0.015,
    min_depth: float = 0.15,
    max_depth: float = 2.20,
) -> tuple[float, float, float] | None:
    """Compute valid [z_near, z_far] depth interval in cam1 along ray (u1, v1) visible in cam2."""
    o1, d1 = _usd_ray_single(K1, T1, u1, v1)
    dz = float(d1[2])
    if dz < -1e-5:
        z_hi = (table_z - z_below_margin - float(o1[2])) / dz
        z_lo = (table_z + z_above_max - float(o1[2])) / dz
        z_near = max(min_depth, min(z_lo, z_hi))
        z_far = min(max_depth, max(z_lo, z_hi))
    else:
        z_near, z_far = min_depth, max_depth

    if not (math.isfinite(z_near) and math.isfinite(z_far)) or z_far <= z_near + 0.01:
        return None

    # Clip to target camera image bounds using 33 coarse samples along 1/z
    inv_z = np.linspace(1.0 / z_far, 1.0 / z_near, 33)
    zs = 1.0 / inv_z
    h2, w2 = cam2["shape"][:2]
    margin = 6.0
    in_bounds_z = []
    in_bounds_uv = []
    for z in zs:
        p_w = o1 + z * d1
        uv2 = project_point(cam2, p_w)
        if uv2 is not None and margin <= uv2[0] < (w2 - margin) and margin <= uv2[1] < (h2 - margin):
            in_bounds_z.append(float(z))
            in_bounds_uv.append(uv2)

    if len(in_bounds_z) < 2:
        return None
    z_a, z_b = min(in_bounds_z), max(in_bounds_z)
    if z_b <= z_a + 0.008:
        return None
    uv_a, uv_b = in_bounds_uv[0], in_bounds_uv[-1]
    epipolar_len_px = math.hypot(uv_b[0] - uv_a[0], uv_b[1] - uv_a[1])
    if epipolar_len_px < 4.0:
        return None
    return z_a, z_b, epipolar_len_px


def match_point_pair_epipolar(
    img1: np.ndarray,
    cam1: dict,
    u1: float,
    v1: float,
    img2: np.ndarray,
    cam2: dict,
    table_z: float,
    *,
    patch_radius: int = 7,
    step_px: float = 1.0,
    min_patch_std: float = 8.0,
    min_zncc: float = 0.68,
    min_margin: float = 0.05,
    min_peak_sep_px: float = 10.0,
    max_reproj_px: float = 3.5,
    min_angle_deg: float = 4.0,
    plane_modes: Sequence[str] = ("fronto", "horizontal"),
) -> dict:
    """Match a single pixel (u1, v1) from view 1 along its epipolar line in view 2.

    Uses plane-induced homography H(z) patch warping to handle large viewpoint and scale
    differences between head and wrist cameras.
    """
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    r = int(patch_radius)
    iu, iv = int(round(u1)), int(round(v1))
    if iu < r + 1 or iu >= w1 - r - 1 or iv < r + 1 or iv >= h1 - r - 1:
        return {"ok": False, "reason": "near_source_border"}

    # Extract source patch (2r+1, 2r+1, 3) float32
    src_patch = img1[iv - r : iv + r + 1, iu - r : iu + r + 1].astype(np.float32)
    src_std = float(np.std(src_patch))
    if src_std < min_patch_std:
        return {"ok": False, "reason": "low_texture", "patch_std": round(src_std, 2)}

    K1 = np.asarray(cam1["intrinsic_matrix"], dtype=np.float64)
    T1 = np.asarray(cam1["extrinsic_matrix"], dtype=np.float64)
    K2 = np.asarray(cam2["intrinsic_matrix"], dtype=np.float64)
    T2 = np.asarray(cam2["extrinsic_matrix"], dtype=np.float64)

    dr = _compute_depth_range(K1, T1, float(iu), float(iv), cam2, table_z)
    if dr is None:
        return {"ok": False, "reason": "out_of_target_fov"}
    z_near, z_far, epi_len_px = dr

    n_samples = int(np.clip(math.ceil(epi_len_px / max(0.5, step_px)) + 1, 16, 220))
    inv_zs = np.linspace(1.0 / z_far, 1.0 / z_near, n_samples)
    zs = 1.0 / inv_zs  # ascending depth? No, descending from z_far to z_near (uniform in pixel space)

    R1, t1 = usd_c2w_to_cv_w2c(T1)
    R2, t2 = usd_c2w_to_cv_w2c(T2)
    R21 = R2 @ R1.T
    t21 = t2 - R21 @ t1
    K1_inv = np.linalg.inv(K1)

    # Patch grid in source image: P = (M_pix, 3) homogeneous
    offs = np.arange(-r, r + 1, dtype=np.float64)
    gx, gy = np.meshgrid(iu + offs, iv + offs)
    P_src = np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size, dtype=np.float64)], axis=1)  # (P, 3)
    rays_c1 = (K1_inv @ P_src.T).T  # (P, 3) normalized OpenCV cam1 rays
    r_center = K1_inv @ np.array([float(iu), float(iv), 1.0], dtype=np.float64)  # (3,)

    # Prepare zero-mean normalized source vector (flattened RGB)
    src_vec = src_patch.reshape(-1)
    src_vec = src_vec - float(np.mean(src_vec))
    src_norm = float(np.linalg.norm(src_vec))
    if src_norm < 1e-5:
        return {"ok": False, "reason": "low_texture"}
    src_unit = src_vec / src_norm  # (3*P,)

    # Plane normals in cam1 OpenCV coordinates
    normals: list[tuple[str, np.ndarray]] = []
    if "fronto" in plane_modes:
        normals.append(("fronto", np.array([0.0, 0.0, 1.0], dtype=np.float64)))
    if "horizontal" in plane_modes:
        n_h = R1 @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        n_h = n_h / max(float(np.linalg.norm(n_h)), 1e-8)
        normals.append(("horizontal", n_h))

    img2_f = img2.astype(np.float32) if img2.dtype != np.float32 else img2
    P_cnt = rays_c1.shape[0]
    best_scores = np.full(n_samples, -1.0, dtype=np.float32)
    best_mode_idx = np.zeros(n_samples, dtype=np.int32)

    # Precompute R21 @ rays_c1^T -> (3, P)
    R21_rays = R21 @ rays_c1.T  # (3, P)
    K2_R21_rays = K2 @ R21_rays  # (3, P)
    K2_t21 = (K2 @ t21).reshape(3, 1)  # (3, 1)

    for m_idx, (m_name, n_c1) in enumerate(normals):
        ndot_center = float(n_c1 @ r_center)
        if abs(ndot_center) < 0.12:
            continue
        ndot_rays = rays_c1 @ n_c1  # (P,)
        # Ratio = (n^T r_q) / (n^T r_center)
        # For candidate depth z, X_c2(q) ~ R21 r_q + (t21 / z) * ratio_q
        # => K2 X_c2(q) ~ K2_R21_rays[:, q] + K2_t21 * (ratio_q / z)
        ratio = ndot_rays / ndot_center  # (P,)
        if np.any(ratio <= 0.15) or np.any(ratio >= 6.0):
            continue

        inv_z_mat = (1.0 / zs)[:, None] * ratio[None, :]  # (N, P)
        # Homogeneous projected coords in cam2: (N, 3, P)
        u_h = K2_R21_rays[0:1, :] + K2_t21[0, 0] * inv_z_mat
        v_h = K2_R21_rays[1:2, :] + K2_t21[1, 0] * inv_z_mat
        w_h = K2_R21_rays[2:3, :] + K2_t21[2, 0] * inv_z_mat

        valid_w = np.all(w_h > 0.05, axis=1)
        u2_grid = (u_h / np.where(w_h > 1e-6, w_h, 1.0)).astype(np.float32)
        v2_grid = (v_h / np.where(w_h > 1e-6, w_h, 1.0)).astype(np.float32)

        in_img = (
            valid_w
            & np.all((u2_grid >= 1.0) & (u2_grid <= w2 - 2.0), axis=1)
            & np.all((v2_grid >= 1.0) & (v2_grid <= h2 - 2.0), axis=1)
        )
        if not np.any(in_img):
            continue

        # Single cv2.remap call samples ALL (N_valid, P) warped patches at once!
        idx_v = np.nonzero(in_img)[0]
        warped = cv2.remap(
            img2_f,
            u2_grid[idx_v],
            v2_grid[idx_v],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0.0, 0.0, 0.0),
        )  # (N_valid, P, 3)
        vecs = warped.reshape(len(idx_v), -1)
        vecs = vecs - vecs.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(vecs, axis=1)
        good_n = norms > 1e-4
        zncc = np.full(len(idx_v), -1.0, dtype=np.float32)
        if np.any(good_n):
            zncc[good_n] = (vecs[good_n] @ src_unit) / norms[good_n]

        better = zncc > best_scores[idx_v]
        upd = idx_v[better]
        best_scores[upd] = zncc[better]
        best_mode_idx[upd] = m_idx

    best_i = int(np.argmax(best_scores))
    zncc_best = float(best_scores[best_i])
    if zncc_best < min_zncc:
        return {"ok": False, "reason": "low_zncc", "zncc": round(zncc_best, 4)}

    # Uniqueness gate: compare main peak against best *secondary local maximum* outside +/- min_peak_sep_px
    # (avoids rejecting wide, smooth unimodal peaks on curved objects because of their own shoulder)
    sep_idx = max(4, int(math.ceil(max(min_peak_sep_px, 1.5 * r) / max(0.5, step_px))))
    mask_other = np.ones(n_samples, dtype=bool)
    mask_other[max(0, best_i - sep_idx) : min(n_samples, best_i + sep_idx + 1)] = False
    is_local_max = np.zeros(n_samples, dtype=bool)
    if n_samples >= 3:
        is_local_max[1:-1] = (best_scores[1:-1] >= best_scores[:-2]) & (best_scores[1:-1] >= best_scores[2:])
    sec_mask = mask_other & is_local_max
    if np.any(sec_mask):
        zncc_second = float(np.max(best_scores[sec_mask]))
    elif np.any(mask_other):
        zncc_second = float(np.max(best_scores[mask_other]))
    else:
        zncc_second = -1.0
    margin = zncc_best - zncc_second
    if margin < min_margin:
        return {
            "ok": False,
            "reason": "ambiguous_peak",
            "zncc": round(zncc_best, 4),
            "zncc_second": round(zncc_second, 4),
            "margin": round(margin, 4),
        }

    # Sub-pixel quadratic refinement in inv_z space
    best_inv_z = float(inv_zs[best_i])
    if 0 < best_i < n_samples - 1:
        y0, y1, y2 = float(best_scores[best_i - 1]), zncc_best, float(best_scores[best_i + 1])
        denom = y0 - 2.0 * y1 + y2
        if denom < -1e-6:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
            d_inv = float(inv_zs[1] - inv_zs[0])
            best_inv_z = best_inv_z + delta * d_inv

    z_best = 1.0 / best_inv_z
    o1, d1 = _usd_ray_single(K1, T1, float(iu), float(iv))
    p_w = o1 + z_best * d1
    uv2 = project_point(cam2, p_w)
    if uv2 is None:
        return {"ok": False, "reason": "projection_failed"}

    tri = triangulate_n_views(
        [
            {"camera": cam1, "uv": [float(iu), float(iv)]},
            {"camera": cam2, "uv": [float(uv2[0]), float(uv2[1])]},
        ],
        max_reproj_px=max_reproj_px,
        min_angle_deg=min_angle_deg,
    )
    if not tri["gated_ok"] or tri["xyz"] is None:
        return {"ok": False, "reason": "triangulation_gate_failed", "tri": tri}

    return {
        "ok": True,
        "xyz": tri["xyz"],
        "uv1": [float(iu), float(iv)],
        "uv2": [round(float(uv2[0]), 2), round(float(uv2[1]), 2)],
        "z_cam1": round(float(z_best), 4),
        "zncc": round(zncc_best, 4),
        "margin": round(margin, 4),
        "patch_std": round(src_std, 2),
        "ray_angle_deg": tri["ray_angle_deg"],
        "max_reproj_err_px": tri["max_reproj_err_px"],
        "plane_mode": normals[int(best_mode_idx[best_i])][0],
    }


def query_point_multiview(
    src_img: np.ndarray,
    src_cam: dict,
    u: float,
    v: float,
    other_views: Sequence[tuple[str, np.ndarray, dict]],
    table_z: float,
    **kwargs,
) -> dict:
    """Query a 2D pixel from src_cam against 1+ other calibrated views (e.g. left & right wrist).

    If >= 2 target views match, jointly triangulates all matched views; otherwise returns the
    best single-pair match.
    """
    matches = []
    reasons = {}
    for name, img2, cam2 in other_views:
        m = match_point_pair_epipolar(src_img, src_cam, u, v, img2, cam2, table_z, **kwargs)
        if m.get("ok"):
            m["target_cam"] = name
            matches.append((name, cam2, m))
        else:
            reasons[name] = m.get("reason", "failed")

    if not matches:
        return {"ok": False, "source": "failed", "reasons": reasons}

    if len(matches) >= 2:
        # Try joint N-view triangulation
        tri_views = [{"camera": src_cam, "uv": matches[0][2]["uv1"]}] + [
            {"camera": cam2, "uv": m["uv2"]} for _, cam2, m in matches
        ]
        tri = triangulate_n_views(
            tri_views,
            max_reproj_px=kwargs.get("max_reproj_px", 3.5),
            min_angle_deg=kwargs.get("min_angle_deg", 4.0),
        )
        if tri["gated_ok"] and tri["xyz"] is not None:
            return {
                "ok": True,
                "source": "triangulated_3view",
                "xyz": tri["xyz"],
                "views": [name for name, _, _ in matches],
                "zncc": round(float(np.mean([m["zncc"] for _, _, m in matches])), 4),
                "margin": round(float(np.min([m["margin"] for _, _, m in matches])), 4),
                "ray_angle_deg": tri["ray_angle_deg"],
                "max_reproj_err_px": tri["max_reproj_err_px"],
            }

    # Pick highest-confidence pair (zncc + 0.5 * margin)
    best_name, _, best_m = max(matches, key=lambda item: item[2]["zncc"] + 0.5 * item[2]["margin"])
    best_m = dict(best_m)
    best_m["source"] = "triangulated_2view"
    best_m["views"] = [best_name]
    return best_m


def sample_mask_keypoints(
    img: np.ndarray,
    mask: np.ndarray,
    *,
    max_points: int = 24,
    patch_radius: int = 7,
    min_grad: float = 12.0,
) -> list[tuple[int, int, str]]:
    """Select well-distributed textured pixels inside a SAM2 mask (top band + body band)."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 25:
        return []
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    # Slightly erode mask (if big enough) to avoid background-dominated patches on silhouette
    if len(xs) > 200:
        eroded = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
        if int(np.sum(eroded)) >= 40:
            ys_c, xs_c = np.nonzero(eroded)
        else:
            ys_c, xs_c = ys, xs
    else:
        ys_c, xs_c = ys, xs

    # Keep away from image border
    r = patch_radius + 1
    in_b = (xs_c >= r) & (xs_c < w - r) & (ys_c >= r) & (ys_c < h - r)
    xs_c, ys_c = xs_c[in_b], ys_c[in_b]
    if len(xs_c) == 0:
        return []

    y_min, y_max = float(np.min(ys_c)), float(np.max(ys_c))
    y_span = max(1.0, y_max - y_min)
    top_cut = y_min + 0.30 * y_span

    g_vals = grad[ys_c, xs_c]
    # Split into top band (for accurate top_z) and body band (for XY & overall height)
    top_mask = ys_c <= top_cut
    body_mask = ~top_mask

    selected: list[tuple[int, int, str]] = []
    min_dist2 = max(16.0, float(len(xs_c)) / max(1, max_points * 4))

    def _pick(indices: np.ndarray, quota: int, band: str):
        if len(indices) == 0:
            return
        scores = g_vals[indices]
        order = indices[np.argsort(scores)[::-1]]
        picked = 0
        for idx in order:
            if scores[np.where(indices == idx)[0][0]] < min_grad and picked >= 2:
                break
            u, v = int(xs_c[idx]), int(ys_c[idx])
            if all((u - su) ** 2 + (v - sv) ** 2 >= min_dist2 for su, sv, _ in selected):
                selected.append((u, v, band))
                picked += 1
                if picked >= quota:
                    break

    _pick(np.nonzero(top_mask)[0], max_points // 2, "top")
    _pick(np.nonzero(body_mask)[0], max_points - len(selected), "body")
    return selected


def refine_mask_with_multiview(
    mask: np.ndarray,
    img_head: np.ndarray,
    cam_head: dict,
    other_views: Sequence[tuple[str, np.ndarray, dict]],
    table_z: float,
    fallback_obj: dict,
    fallback_depth: np.ndarray | None = None,
    *,
    max_points: int = 20,
    min_inliers: int = 2,
    clamp_spikes: bool = True,
) -> dict:
    """Refine a single-view object 3D measurement using SOLVE Stage-1 epipolar triangulation.

    Samples textured pixels inside the SAM2 mask, triangulates them against other calibrated
    cameras via plane-induced homography ZNCC + 3-gate filtering, and updates top_z / height_m /
    center_xyz when enough inliers pass. Falls back cleanly to fallback_obj otherwise.
    """
    out = dict(fallback_obj)
    out["mv_triangulated"] = False
    out["mv_inliers"] = 0
    out["mv_source"] = "fallback"

    if not other_views:
        return out

    K = np.asarray(cam_head["intrinsic_matrix"], dtype=np.float64)
    T = np.asarray(cam_head["extrinsic_matrix"], dtype=np.float64)
    kps = sample_mask_keypoints(img_head, mask, max_points=max_points)
    if not kps:
        return out

    ref_xy = np.asarray((fallback_obj.get("ground_contact_xyz") or fallback_obj.get("center_xyz"))[:2], dtype=np.float64)

    tri_pts = []
    tri_bands = []
    tri_depth_shifts = []
    n_3view = 0

    for u, v, band in kps:
        res = query_point_multiview(img_head, cam_head, float(u), float(v), other_views, table_z)
        if not res.get("ok"):
            continue
        xyz = np.asarray(res["xyz"], dtype=np.float64)
        # Sanity bounds: must be near tabletop height range and near mask's XY footprint
        if not (table_z - 0.015 <= xyz[2] <= table_z + 0.36):
            continue
        if float(np.hypot(xyz[0] - ref_xy[0], xyz[1] - ref_xy[1])) > 0.16:
            continue
        tri_pts.append(xyz)
        tri_bands.append(band)
        if res.get("source") == "triangulated_3view":
            n_3view += 1
        if fallback_depth is not None:
            # Compare triangulated planar depth in cam_head vs fallback dense depth at (u, v)
            p_cam = T[:3, :3].T @ (xyz - T[:3, 3])
            z_tri_cam = -float(p_cam[2])
            z_fb_cam = float(fallback_depth[int(v), int(u)])
            if z_tri_cam > 0.1 and z_fb_cam > 0.1:
                tri_depth_shifts.append(z_tri_cam - z_fb_cam)

    if len(tri_pts) < min_inliers:
        out["mv_inliers"] = len(tri_pts)
        return out

    pts = np.asarray(tri_pts, dtype=np.float64)
    # Outlier trimming on z via MAD if >= 4 points
    if len(pts) >= 4:
        med_z = float(np.median(pts[:, 2]))
        mad = float(np.median(np.abs(pts[:, 2] - med_z)))
        keep = np.abs(pts[:, 2] - med_z) <= max(0.035, 3.0 * 1.4826 * mad)
        if int(np.sum(keep)) >= min_inliers:
            pts = pts[keep]
            tri_bands = [b for b, k in zip(tri_bands, keep) if k]

    top_pts = np.array([p for p, b in zip(pts, tri_bands) if b == "top"], dtype=np.float64)
    ys, xs = np.nonzero(mask)
    cu, cv = float(np.mean(xs)), float(np.mean(ys))

    # Compute refined top_z:
    # Prefer shifting the dense depth map by the exact median triangulated depth offset if dense depth is available
    # AND/OR directly taking the upper quantile of top-band triangulated points!
    if fallback_depth is not None and len(tri_depth_shifts) >= min_inliers:
        dz_cam = float(np.median(tri_depth_shifts))
        # Shift mask dense depth locally by triangulated anchor offset
        if len(xs) > 1500:
            idx = np.linspace(0, len(xs) - 1, 1500, dtype=int)
            xs_s, ys_s = xs[idx].astype(np.float64), ys[idx].astype(np.float64)
        else:
            xs_s, ys_s = xs.astype(np.float64), ys.astype(np.float64)
        z_shifted = np.maximum(0.05, fallback_depth[ys_s.astype(int), xs_s.astype(int)].astype(np.float64) + dz_cam)
        rx = (xs_s - float(K[0, 2])) / float(K[0, 0])
        ry = (float(K[1, 2]) - ys_s) / float(K[1, 1])
        dirs = np.stack([rx, ry, -np.ones_like(rx)], axis=-1) @ T[:3, :3].T
        pts_dense = T[:3, 3][None, :] + z_shifted[:, None] * dirs
        top_z_dense = float(np.percentile(pts_dense[:, 2], 85))
        if len(top_pts) >= 2:
            top_z_tri = float(np.percentile(top_pts[:, 2], 85))
            top_z = 0.5 * top_z_tri + 0.5 * top_z_dense
        else:
            top_z = top_z_dense
    else:
        src_pts = top_pts if len(top_pts) >= 2 else pts
        top_z = float(np.percentile(src_pts[:, 2], 85))

    height_m = max(0.0, min(0.35, top_z - table_z))
    top_z = table_z + height_m

    # Keep geometric upper-bound safety clamp (prevents rare false-match height spikes)
    height_clamped = False
    gc = fallback_obj.get("ground_contact_xyz")
    if clamp_spikes and gc is not None:
        v_top = float(np.percentile(ys, 2))
        top_idx = ys <= float(np.percentile(ys, 10))
        u_top = float(np.median(xs[top_idx])) if int(np.sum(top_idx)) >= 3 else cu
        o_t, d_t = _usd_ray_single(K, T, u_top, v_top)
        denom_xy = float(d_t[0] * d_t[0] + d_t[1] * d_t[1])
        if denom_xy > 1e-8:
            t_vert = float(((float(gc[0]) - o_t[0]) * d_t[0] + (float(gc[1]) - o_t[1]) * d_t[1]) / denom_xy)
            if t_vert > 0:
                geom_h_upper = float(o_t[2] + t_vert * d_t[2]) - table_z
                if 0.015 <= geom_h_upper <= 0.35 and height_m > geom_h_upper + 0.020:
                    height_m = geom_h_upper
                    top_z = table_z + height_m
                    height_clamped = True

    # Project mask centroid ray onto refined top_z and mid_z for ray-consistent XY
    mid_z = table_z + 0.5 * height_m
    o_c, d_c = _usd_ray_single(K, T, cu, cv)
    if abs(float(d_c[2])) > 1e-6:
        t_top = (max(table_z, top_z) - float(o_c[2])) / float(d_c[2])
        t_mid = (max(table_z, mid_z) - float(o_c[2])) / float(d_c[2])
        top_xyz = (o_c + t_top * d_c).round(4).tolist() if t_top > 0 else out["top_xyz"]
        mid_xyz = (o_c + t_mid * d_c).round(4).tolist() if t_mid > 0 else out["center_xyz"]
    else:
        top_xyz = out["top_xyz"]
        mid_xyz = out["center_xyz"]

    out["top_xyz"] = [round(float(top_xyz[0]), 4), round(float(top_xyz[1]), 4), round(float(top_z), 4)]
    out["center_xyz"] = [round(float(mid_xyz[0]), 4), round(float(mid_xyz[1]), 4), round(float(mid_z), 4)]
    out["height_m"] = round(height_m, 4)
    out["height_clamped"] = height_clamped
    out["mv_triangulated"] = True
    out["mv_inliers"] = len(pts)
    out["mv_source"] = "triangulated_3view" if n_3view > 0 else "triangulated_2view"
    return out

