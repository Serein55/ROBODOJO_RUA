"""Host-side, strictly non-privileged perception microservice over Unix domain socket.

Runs GroundingDINO, SAM 2.1 and the selected DA3 or DAv2 depth backend on the host.
Security & sim-to-real invariants:
  - Consumes ONLY public RGB frames inside --frames-dir and public camera K/T + table_surface_z.
  - Never accesses sim.sock, simulator ground truth, object IDs, or live task scores.
  - Writes annotated overlays only inside --out-dir (mapped to /workspace/_perception in sandbox).
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import math
import os
from pathlib import Path
import signal
import socketserver
import sys
import threading
import time
import traceback
from typing import Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation,
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    Sam2Model,
    Sam2Processor,
)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robodojo_rua.bridge.rpc import Client, encode, read_message
from robodojo_rua.perception.da3_backend import DA3DepthBackend, DEFAULT_DA3_MODEL, da3_available
from robodojo_rua.perception.epipolar_match import query_point_multiview
from robodojo_rua.perception.scene_model import SceneModel
from robodojo_rua.agent.workspace_template.view_geometry import triangulate_n_views

MAX_MESSAGE = 4 * 1024 * 1024

DEFAULT_GD_MODEL = "IDEA-Research/grounding-dino-base"
DEFAULT_SAM_MODEL = "facebook/sam2.1-hiera-small"
DEFAULT_DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf"


def _normalize_yaw_180(deg: float) -> float:
    """Wrap an undirected axis angle into [-90, 90) degrees."""
    return ((deg + 90.0) % 180.0) - 90.0


def _usd_rays(K: np.ndarray, T: np.ndarray, us: np.ndarray, vs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return camera origin (3,) and world ray directions (N, 3) for USD pinhole pixels.

    Convention matches RoboDojo & robot_tools.py:
      cam_ray = [(u - cx)/fx, (cy - v)/fy, -1]
      world_pt(z_cam) = origin + z_cam * (R @ cam_ray)
    where z_cam > 0 is planar depth along camera forward (-Z_cam).
    """
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    rx = (us - cx) / fx
    ry = (cy - vs) / fy
    rz = -np.ones_like(rx)
    cam_rays = np.stack([rx, ry, rz], axis=-1)  # (N, 3)
    R = T[:3, :3]
    dirs = cam_rays @ R.T
    origin = T[:3, 3].astype(float)
    return origin, dirs


def _project_plane_batch(K: np.ndarray, T: np.ndarray, us: np.ndarray, vs: np.ndarray, plane_z: float) -> tuple[np.ndarray, np.ndarray]:
    """Intersect pixel rays with z=plane_z. Returns (world_pts [N,3], z_cam [N])."""
    origin, dirs = _usd_rays(K, T, us, vs)
    dz = dirs[:, 2]
    valid = np.abs(dz) > 1e-6
    z_cam = np.full_like(dz, np.nan)
    z_cam[valid] = (plane_z - origin[2]) / dz[valid]
    z_cam[z_cam <= 0.0] = np.nan
    pts = origin[None, :] + z_cam[:, None] * dirs
    return pts, z_cam


def _backproject_depth(K: np.ndarray, T: np.ndarray, us: np.ndarray, vs: np.ndarray, z_cam: np.ndarray) -> np.ndarray:
    origin, dirs = _usd_rays(K, T, us, vs)
    return origin[None, :] + z_cam[:, None] * dirs


def _container_walls(points, interior_xy, table_z, rim_z):
    """Recover four oriented wall envelopes with separate heights from the existing RGB depth."""
    finite = points[np.isfinite(points).all(axis=1)]
    inside = interior_xy[np.isfinite(interior_xy).all(axis=1)]
    if len(finite) < 40 or len(inside) < 20:
        return []
    lo, hi = np.percentile(inside, [2, 98], axis=0)
    core = inside[np.all((inside >= lo) & (inside <= hi), axis=1)]
    if len(core) < 12:
        return []
    _, _, angle = cv2.minAreaRect(core.astype(np.float32))
    # The x-like tangent defines the edge whose outward normal faces the robot (-Y).
    yaw = (float(angle) + 45) % 90 - 45
    a = math.radians(yaw)
    basis = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    local = finite[:, :2] @ basis
    outer_lo, outer_hi = np.percentile(local, [2, 98], axis=0)
    if min(outer_hi - outer_lo) < .025:
        return []
    inner_lo, inner_hi = np.percentile(inside @ basis, [5, 95], axis=0)
    inner_lo = np.maximum(inner_lo, outer_lo + .005)
    inner_hi = np.minimum(inner_hi, outer_hi - .005)
    if min(inner_hi - inner_lo) < .015:
        return []
    walls = []
    for name, axis, lower in (("near", 1, True), ("far", 1, False), ("left", 0, True), ("right", 0, False)):
        other = 1 - axis
        lo, hi = outer_lo.copy(), outer_hi.copy()
        if lower:
            hi[axis] = inner_lo[axis]
        else:
            lo[axis] = inner_hi[axis]
        # Use the central span for height so a tall neighboring flap does not inflate the front rim.
        mid = .5 * (inner_lo[other] + inner_hi[other])
        valid = ((local[:,axis] >= lo[axis]) & (local[:,axis] <= hi[axis]) &
                 (np.abs(local[:,other]-mid) <= .4 * (inner_hi[other]-inner_lo[other])))
        z = float(np.clip(np.percentile(finite[valid, 2], 95), table_z+.01, table_z+.30)) if valid.sum() >= 12 else rim_z
        xy = basis @ ((lo + hi) * .5)
        walls.append(dict(id="container/"+name, kind="box", center_xyz=[*xy.tolist(), (z+table_z)*.5],
                          size_xyz=[*(hi-lo).tolist(), z-table_z], yaw_deg=yaw))
    return walls


class PerceptionEngine:
    def __init__(
        self,
        frames_dir: Path,
        out_dir: Path,
        out_prefix: str = "/workspace/_perception",
        device: str = "cuda:0",
        gd_model_id: str = DEFAULT_GD_MODEL,
        sam_model_id: str = DEFAULT_SAM_MODEL,
        depth_model_id: str = DEFAULT_DEPTH_MODEL,
        depth_backend: str = "auto",
        da3_model_id: str = DEFAULT_DA3_MODEL,
        scene_sync=None,
    ):
        self.frames_dir = frames_dir.resolve()
        self.out_dir = out_dir.resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.out_prefix = out_prefix.rstrip("/")
        self.device = device if torch.cuda.is_available() else "cpu"
        self.lock = threading.Lock()
        self._depth_cache: OrderedDict[tuple, tuple[np.ndarray, dict]] = OrderedDict()
        self._overlay_counter = 0
        self.scene = SceneModel(scene_sync)
        self.depth_model_id = depth_model_id
        self.da3_model_id = da3_model_id
        self.depth_backend_req = str(depth_backend or "auto").lower()
        if self.depth_backend_req == "da3" or (self.depth_backend_req == "auto" and da3_available(da3_model_id)):
            self.depth_backend_name = "da3"
            self.da3_backend: DA3DepthBackend | None = DA3DepthBackend(device=self.device, model_id=da3_model_id)
        else:
            self.depth_backend_name = "dav2"
            self.da3_backend = None
        self.depth_model = self.depth_proc = None

        def _load_hf(cls, model_id: str):
            try:
                return cls.from_pretrained(model_id, local_files_only=True)
            except Exception:
                return cls.from_pretrained(model_id)

        self._load_hf = _load_hf
        t0 = time.monotonic()
        print(f"[perception] Loading GroundingDINO ({gd_model_id}) on {self.device}...", flush=True)
        self.gd_proc = _load_hf(AutoProcessor, gd_model_id)
        self.gd_model = _load_hf(AutoModelForZeroShotObjectDetection, gd_model_id).to(self.device).eval()

        print(f"[perception] Loading SAM 2.1 ({sam_model_id}) on {self.device}...", flush=True)
        self.sam_proc = _load_hf(Sam2Processor, sam_model_id)
        self.sam_model = _load_hf(Sam2Model, sam_model_id).to(self.device).eval()

        if self.depth_backend_req == "da3":
            self.da3_backend.ensure_loaded()

        vram_mb = torch.cuda.memory_allocated() / 1e6 if self.device.startswith("cuda") else 0.0
        print(
            f"[perception] Ready in {time.monotonic() - t0:.1f}s "
            f"(device={self.device}, depth_backend={self.depth_backend_name}, VRAM={vram_mb:.0f} MB)",
            flush=True,
        )

    def _resolve_frame(self, frame_ref: str) -> Path:
        name = Path(str(frame_ref)).name
        if not name or not name.lower().endswith((".png", ".jpg", ".jpeg")):
            raise ValueError(f"Invalid frame name: {frame_ref!r}")
        path = (self.frames_dir / name).resolve()
        if path.parent != self.frames_dir or not path.is_file():
            raise ValueError(f"Frame not found in public frames dir: {name!r}")
        return path

    def _next_overlay_path(self, requested: str | None, default_stem: str) -> tuple[Path, str]:
        self._overlay_counter += 1
        if requested:
            name = Path(requested).name
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                name += ".jpg"
        else:
            name = f"{default_stem}_{self._overlay_counter:03d}.jpg"
        host_path = (self.out_dir / name).resolve()
        if host_path.parent != self.out_dir:
            raise ValueError("Overlay path escapes output directory")
        return host_path, f"{self.out_prefix}/{name}"

    def _autocast(self):
        if self.device.startswith("cuda"):
            return torch.autocast("cuda", dtype=torch.bfloat16)
        from contextlib import nullcontext
        return nullcontext()

    def _free_cuda(self) -> None:
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()

    def _resolve_aux_views(
        self, aux_views_param: Sequence[dict] | None
    ) -> list[tuple[str, Path, Image.Image, dict]]:
        """Safely resolve auxiliary calibrated camera views within self.frames_dir."""
        resolved: list[tuple[str, Path, Image.Image, dict]] = []
        if not aux_views_param:
            return resolved
        for idx, item in enumerate(aux_views_param):
            if not isinstance(item, dict) or not item.get("frame") or not item.get("camera"):
                continue
            cam = item["camera"]
            if "intrinsic_matrix" not in cam or "extrinsic_matrix" not in cam:
                continue
            try:
                p = self._resolve_frame(item["frame"])
            except ValueError:
                continue
            im = Image.open(p).convert("RGB")
            cam_copy = dict(cam)
            if not cam_copy.get("shape"):
                cam_copy["shape"] = [im.height, im.width, 3]
            name = str(item.get("name") or f"aux{idx}")
            resolved.append((name, p, im, cam_copy))
        return resolved

    def _predict_dav2_raw(self, img: Image.Image) -> np.ndarray:
        if self.depth_model is None:
            print(f"[perception] Loading depth hint ({self.depth_model_id}) on {self.device}...", flush=True)
            proc = self._load_hf(AutoImageProcessor, self.depth_model_id)
            model = self._load_hf(AutoModelForDepthEstimation, self.depth_model_id).to(self.device).eval()
            self.depth_proc, self.depth_model = proc, model
        with torch.no_grad(), self._autocast():
            inputs = self.depth_proc(images=img, return_tensors="pt").to(self.device)
            outputs = self.depth_model(**inputs)
            pred = torch.nn.functional.interpolate(
                outputs.predicted_depth.float().unsqueeze(1),
                size=(img.height, img.width),
                mode="bicubic",
                align_corners=False,
            ).squeeze().float().cpu().numpy()
        self._free_cuda()
        return pred

    def _predict_depth_with_meta(
        self,
        frame_path: Path,
        img: Image.Image,
        primary_cam: dict | None = None,
        aux_views: Sequence[tuple[str, Path, Image.Image, dict]] | None = None,
    ) -> tuple[np.ndarray, dict]:
        stat = frame_path.stat()
        aux_sig = tuple((p.name, p.stat().st_mtime_ns) for _, p, _, _ in (aux_views or ()))
        key = (self.depth_backend_name, frame_path.name, stat.st_mtime_ns, aux_sig)
        if key in self._depth_cache:
            self._depth_cache.move_to_end(key)
            return self._depth_cache[key]

        meta: dict = {"backend": "dav2", "mode": "dav2_1view", "num_views": 1}
        pred: np.ndarray | None = None
        if self.da3_backend is not None:
            try:
                pred, meta = self.da3_backend.predict_depth(
                    img,
                    primary_cam=primary_cam,
                    aux_views=[(im, cm) for _, _, im, cm in (aux_views or ())],
                )
            except Exception as exc:
                if self.depth_backend_req == "da3":
                    raise
                print(f"[perception] DA3 failed ({exc}); falling back to DAv2", flush=True)
                self.da3_backend = None
                self.depth_backend_name = "dav2"

        if pred is None:
            pred = self._predict_dav2_raw(img)
            meta = {"backend": "dav2", "mode": "dav2_1view", "num_views": 1}

        self._depth_cache[key] = (pred, meta)
        while len(self._depth_cache) > 6:
            self._depth_cache.popitem(last=False)
        return pred, meta

    def _predict_raw_depth(
        self,
        frame_path: Path,
        img: Image.Image,
        primary_cam: dict | None = None,
        aux_views: Sequence[tuple[str, Path, Image.Image, dict]] | None = None,
    ) -> np.ndarray:
        pred, _ = self._predict_depth_with_meta(frame_path, img, primary_cam=primary_cam, aux_views=aux_views)
        return pred

    def _calibrate_depth_to_table(
        self,
        raw_depth: np.ndarray,
        K: np.ndarray,
        T: np.ndarray,
        table_z: float,
        fg_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Calibrate monocular metric depth to the known public tabletop plane.

        Uses background tabletop pixels (excluding foreground object masks) to fit
        robust affine calibration z_cal = a * d_pred + b (falling back to median scale).
        """
        h, w = raw_depth.shape
        # Subsample grid for fast, robust tabletop fit
        ys = np.arange(0, h, 4, dtype=float)
        xs = np.arange(0, w, 4, dtype=float)
        gx, gy = np.meshgrid(xs, ys)
        us, vs = gx.ravel(), gy.ravel()
        pts, z_table = _project_plane_batch(K, T, us, vs, table_z)
        d_sub = raw_depth[gy.astype(int).ravel(), gx.astype(int).ravel()]

        # Tabletop physical workspace ROI (generous bounds covering standard ARX X5 tabletop)
        valid = (
            np.isfinite(z_table)
            & (z_table > 0.15)
            & (z_table < 2.2)
            & np.isfinite(d_sub)
            & (d_sub > 0.05)
            & (np.abs(pts[:, 0]) < 0.65)
            & (pts[:, 1] > -0.45)
            & (pts[:, 1] < 0.45)
        )
        if fg_mask is not None:
            fg_sub = fg_mask[gy.astype(int).ravel(), gx.astype(int).ravel()]
            # Dilate exclusion slightly via fg_mask already or direct mask
            valid = valid & (~fg_sub)

        n_bg = int(np.sum(valid))
        if n_bg < 40:
            return raw_depth.copy(), {"method": "uncalibrated", "scale": 1.0, "shift": 0.0, "bg_samples": n_bg}

        x_pred = d_sub[valid]
        y_true = z_table[valid]
        ratios = y_true / np.maximum(x_pred, 1e-4)
        # Keep the upper-middle quantile of ratios? Wait: objects on table are CLOSER than table
        # (smaller x_pred -> LARGER ratio y_true/x_pred). Background table pixels have the SMALLEST
        # ratio (closest to true table depth) except shadows/noise. So take 20th-60th percentile band!
        q20, q65 = np.percentile(ratios, [20, 65])
        inlier = (ratios >= q20) & (ratios <= q65)
        if int(np.sum(inlier)) >= 30:
            xp = x_pred[inlier]
            yt = y_true[inlier]
            # Fit affine only if there is enough depth spread (head camera oblique view);
            # for top-down wrist view with tiny depth spread, use pure scale.
            if float(np.std(xp)) > 0.04:
                A = np.stack([xp, np.ones_like(xp)], axis=1)
                coef, _, _, _ = np.linalg.lstsq(A, yt, rcond=None)
                a, b = float(coef[0]), float(coef[1])
                if 0.01 <= a <= 5.0 and abs(b) < 0.6:
                    cal = np.maximum(0.03, a * raw_depth + b)
                    res_m = float(np.median(np.abs(a * xp + b - yt)))
                    return cal, {
                        "method": "table_affine",
                        "scale": round(a, 4),
                        "shift": round(b, 4),
                        "median_table_residual_m": round(res_m, 4),
                        "bg_samples": int(np.sum(inlier)),
                    }
            scale = float(np.median(yt / np.maximum(xp, 1e-4)))
            scale = float(np.clip(scale, 0.01, 5.0))
            cal = np.maximum(0.03, scale * raw_depth)
            res_m = float(np.median(np.abs(scale * xp - yt)))
            return cal, {
                "method": "table_scale",
                "scale": round(scale, 4),
                "shift": 0.0,
                "median_table_residual_m": round(res_m, 4),
                "bg_samples": int(np.sum(inlier)),
            }

        scale = float(np.clip(np.median(ratios), 0.01, 5.0))
        return np.maximum(0.03, scale * raw_depth), {"method": "table_scale_fallback", "scale": round(scale, 4), "shift": 0.0, "bg_samples": n_bg}

    def _measure_mask_3d(
        self,
        mask: np.ndarray,
        cal_depth: np.ndarray,
        K: np.ndarray,
        T: np.ndarray,
        table_z: float,
        *,
        clamp_spikes: bool = True,
    ) -> dict:
        ys, xs = np.nonzero(mask)
        area = int(len(xs))
        if area == 0:
            return {}
        cu, cv = float(np.mean(xs)), float(np.mean(ys))
        # Erode mask slightly (if large enough) so depth sampling avoids table/background bleed on edges
        if area > 120:
            k = np.ones((3, 3), np.uint8)
            eroded = cv2.erode(mask.astype(np.uint8), k, iterations=1) > 0
            if int(np.sum(eroded)) >= 25:
                ys_d, xs_d = np.nonzero(eroded)
            else:
                ys_d, xs_d = ys, xs
        else:
            ys_d, xs_d = ys, xs

        # Subsample up to 2000 pixels for fast PCA
        if len(xs_d) > 2000:
            idx = np.linspace(0, len(xs_d) - 1, 2000, dtype=int)
            xs_s, ys_s = xs_d[idx].astype(float), ys_d[idx].astype(float)
        else:
            xs_s, ys_s = xs_d.astype(float), ys_d.astype(float)

        z_vals = cal_depth[ys_s.astype(int), xs_s.astype(int)]
        pts = _backproject_depth(K, T, xs_s, ys_s, z_vals)
        # Filter extreme depth outliers
        z_lo, z_hi = np.percentile(pts[:, 2], [10, 90])
        good = (pts[:, 2] >= z_lo - 0.02) & (pts[:, 2] <= z_hi + 0.02)
        pts_g = pts[good] if int(np.sum(good)) >= 10 else pts

        top_z = float(np.percentile(pts_g[:, 2], 85))
        height_m = max(0.0, top_z - table_z)
        # Cap implausible monocular spikes on tabletop objects
        if height_m > 0.35:
            top_z = float(np.median(pts_g[:, 2]))
            height_m = max(0.0, min(0.35, top_z - table_z))

        # Zero-depth-drift tabletop plane ray-backprojection from bottom mask edge (P1-2)
        v_bot_thr = float(np.percentile(ys, 90))
        bot_idx = ys >= v_bot_thr
        bot_xs = xs[bot_idx].astype(float)
        bot_ys = ys[bot_idx].astype(float)
        bot_u = float(np.median(bot_xs)) if len(bot_xs) >= 3 else cu
        bot_v = float(np.percentile(ys, 96))
        bot_pts, _ = _project_plane_batch(K, T, bot_xs, bot_ys, table_z)
        valid_b = bot_pts[np.isfinite(bot_pts[:, 0])]
        if len(valid_b) >= 3:
            base_x, base_y = float(np.median(valid_b[:, 0])), float(np.median(valid_b[:, 1]))
            ground_valid = True
        else:
            ground_pt, _ = _project_plane_batch(K, T, np.array([bot_u]), np.array([bot_v]), table_z)
            ground_valid = bool(np.isfinite(ground_pt[0, 0]))
            base_x = float(ground_pt[0, 0]) if ground_valid else 0.0
            base_y = float(ground_pt[0, 1]) if ground_valid else 0.0

        # Zero-cost geometric upper-bound sanity clamp: kills DAv2 edge-foreground spikes
        # (e.g. +85 mm overshoot on edge dolls) while keeping DAv2's ~10 mm accuracy elsewhere.
        height_clamped = False
        if clamp_spikes and ground_valid:
            v_top = float(np.percentile(ys, 2))
            top_idx = ys <= float(np.percentile(ys, 10))
            u_top = float(np.median(xs[top_idx])) if int(np.sum(top_idx)) >= 3 else cu
            o_t, d_t_arr = _usd_rays(K, T, np.array([u_top]), np.array([v_top]))
            d_t = d_t_arr[0]
            denom_xy = float(d_t[0] * d_t[0] + d_t[1] * d_t[1])
            if denom_xy > 1e-8:
                t_vert = float(((base_x - o_t[0]) * d_t[0] + (base_y - o_t[1]) * d_t[1]) / denom_xy)
                if t_vert > 0:
                    geom_h_upper = float(o_t[2] + t_vert * d_t[2]) - table_z
                    if 0.015 <= geom_h_upper <= 0.35 and height_m > geom_h_upper + 0.020:
                        height_m = geom_h_upper
                        top_z = table_z + height_m
                        height_clamped = True

        # Project centroid pixel onto top_z and mid_z for clean ray-consistent XY
        mid_z = table_z + 0.5 * height_m
        top_pt, _ = _project_plane_batch(K, T, np.array([cu]), np.array([cv]), max(table_z, top_z))
        mid_pt, _ = _project_plane_batch(K, T, np.array([cu]), np.array([cv]), max(table_z, mid_z))
        # Also compute 3D point cloud median XY
        med_xy = np.median(pts_g[:, :2], axis=0)
        ground_xyz = (
            [round(base_x, 4), round(base_y, 4), round(float(table_z), 4)]
            if ground_valid
            else [round(float(mid_pt[0, 0]), 4), round(float(mid_pt[0, 1]), 4), round(float(table_z), 4)]
        )

        # World XY footprint & principal axis via 2D PCA on points projected at mid_z
        if len(xs) > 2500:
            idx2 = np.linspace(0, len(xs) - 1, 2500, dtype=int)
            xs_p, ys_p = xs[idx2].astype(float), ys[idx2].astype(float)
        else:
            xs_p, ys_p = xs.astype(float), ys.astype(float)
        xy_plane, _ = _project_plane_batch(K, T, xs_p, ys_p, max(table_z, mid_z))
        xy_valid = xy_plane[np.isfinite(xy_plane[:, 0]), :2]
        if len(xy_valid) >= 10:
            mean_xy = np.mean(xy_valid, axis=0)
            centered = xy_valid - mean_xy
            cov = np.cov(centered.T)
            evals, evecs = np.linalg.eigh(cov)
            order = np.argsort(evals)[::-1]
            long_vec = evecs[:, order[0]]
            short_vec = evecs[:, order[1]]
            proj_long = centered @ long_vec
            proj_short = centered @ short_vec
            long_len = float(np.percentile(proj_long, 97) - np.percentile(proj_long, 3))
            short_len = float(np.percentile(proj_short, 97) - np.percentile(proj_short, 3))
            long_yaw = _normalize_yaw_180(math.degrees(math.atan2(float(long_vec[1]), float(long_vec[0]))))
            # Jaws open along (cos(yaw), sin(yaw)); to pinch across short axis, add 90 deg.
            grasp_yaw = _normalize_yaw_180(long_yaw + 90.0)
        else:
            long_len = short_len = 0.04
            long_yaw = 0.0
            grasp_yaw = 90.0

        rec_jaw_z = max(table_z + 0.015, min(top_z - 0.006, table_z + max(0.015, 0.55 * height_m)))
        return {
            "centroid_uv": [round(cu, 1), round(cv, 1)],
            "bottom_uv": [round(bot_u, 1), round(bot_v, 1)],
            "area_px": area,
            "top_xyz": [round(float(top_pt[0, 0]), 4), round(float(top_pt[0, 1]), 4), round(float(top_z), 4)],
            "center_xyz": [round(float(mid_pt[0, 0]), 4), round(float(mid_pt[0, 1]), 4), round(float(mid_z), 4)],
            "ground_contact_xyz": ground_xyz,
            "bbox_world": {
                "min_xyz": np.percentile(pts_g, 5, axis=0).round(4).tolist(),
                "max_xyz": [
                    round(float(np.percentile(pts_g[:, 0], 95)), 4),
                    round(float(np.percentile(pts_g[:, 1], 95)), 4),
                    round(float(min(float(np.percentile(pts_g[:, 2], 95)), top_z)), 4) if height_clamped else round(float(np.percentile(pts_g[:, 2], 95)), 4),
                ],
            },
            "depth_median_xy": [round(float(med_xy[0]), 4), round(float(med_xy[1]), 4)],
            "height_m": round(height_m, 4),
            "height_clamped": height_clamped,
            "size_xy_m": [round(short_len, 4), round(long_len, 4)],
            "long_axis_yaw_deg": round(long_yaw, 1),
            "grasp_yaw_deg": round(grasp_yaw, 1),
            "recommended_jaw_z": round(rec_jaw_z, 4),
        }

    def _measure_mask_table_geometry(
        self,
        mask: np.ndarray,
        K: np.ndarray,
        T: np.ndarray,
        table_z: float,
    ) -> dict:
        """Pure calibrated ray geometry (zero DAv2): tabletop base contact + vertical-line top height."""
        ys, xs = np.nonzero(mask)
        area = int(len(xs))
        if area < 12:
            return {"area_px": area}
        cu, cv = float(np.mean(xs)), float(np.mean(ys))

        # 1) Ground-contact base from bottom mask band intersected with z = table_z
        v_bot_thr = float(np.percentile(ys, 90))
        bot_idx = ys >= v_bot_thr
        bot_xs = xs[bot_idx].astype(float)
        bot_ys = ys[bot_idx].astype(float)
        bot_pts, _ = _project_plane_batch(K, T, bot_xs, bot_ys, table_z)
        valid_b = bot_pts[np.isfinite(bot_pts[:, 0])]
        bot_u = float(np.median(bot_xs)) if len(bot_xs) >= 3 else cu
        bot_v = float(np.percentile(ys, 96))
        if len(valid_b) >= 3:
            base_x = float(np.median(valid_b[:, 0]))
            base_y = float(np.median(valid_b[:, 1]))
        else:
            gp, _ = _project_plane_batch(K, T, np.array([bot_u]), np.array([bot_v]), table_z)
            if not np.isfinite(gp[0, 0]):
                return {"centroid_uv": [round(cu, 1), round(cv, 1)], "area_px": area}
            base_x, base_y = float(gp[0, 0]), float(gp[0, 1])

        # 2) Top edge ray -> closest point on vertical line (base_x, base_y, z)
        v_top = float(np.percentile(ys, 2))
        top_idx = ys <= float(np.percentile(ys, 10))
        u_top = float(np.median(xs[top_idx])) if int(np.sum(top_idx)) >= 3 else cu
        o_t, d_t_arr = _usd_rays(K, T, np.array([u_top]), np.array([v_top]))
        d_t = d_t_arr[0]
        denom_xy = float(d_t[0] * d_t[0] + d_t[1] * d_t[1])
        if denom_xy > 1e-8:
            t_vert = float(((base_x - o_t[0]) * d_t[0] + (base_y - o_t[1]) * d_t[1]) / denom_xy)
            top_z = float(o_t[2] + t_vert * d_t[2]) if t_vert > 0 else table_z
        else:
            top_z = table_z
        height_m = max(0.0, min(0.35, top_z - table_z))
        top_z = table_z + height_m
        mid_z = table_z + 0.5 * height_m

        # 3) Footprint & principal axis at mid_z
        if len(xs) > 2500:
            idx2 = np.linspace(0, len(xs) - 1, 2500, dtype=int)
            xs_p, ys_p = xs[idx2].astype(float), ys[idx2].astype(float)
        else:
            xs_p, ys_p = xs.astype(float), ys.astype(float)
        xy_plane, _ = _project_plane_batch(K, T, xs_p, ys_p, max(table_z, mid_z))
        xy_valid = xy_plane[np.isfinite(xy_plane[:, 0]), :2]
        if len(xy_valid) >= 10:
            mean_xy = np.mean(xy_valid, axis=0)
            centered = xy_valid - mean_xy
            cov = np.cov(centered.T)
            evals, evecs = np.linalg.eigh(cov)
            order = np.argsort(evals)[::-1]
            long_vec, short_vec = evecs[:, order[0]], evecs[:, order[1]]
            proj_long, proj_short = centered @ long_vec, centered @ short_vec
            long_len = float(np.percentile(proj_long, 97) - np.percentile(proj_long, 3))
            short_len = float(np.percentile(proj_short, 97) - np.percentile(proj_short, 3))
            long_yaw = _normalize_yaw_180(math.degrees(math.atan2(float(long_vec[1]), float(long_vec[0]))))
            grasp_yaw = _normalize_yaw_180(long_yaw + 90.0)
            min_xy = np.percentile(xy_valid, 5, axis=0)
            max_xy = np.percentile(xy_valid, 95, axis=0)
        else:
            long_len = short_len = 0.04
            long_yaw, grasp_yaw = 0.0, 90.0
            min_xy = np.array([base_x - 0.02, base_y - 0.02])
            max_xy = np.array([base_x + 0.02, base_y + 0.02])

        # Center XY on ground-contact base (avoids perspective shift on upright objects)
        rec_jaw_z = max(table_z + 0.015, min(top_z - 0.006, table_z + max(0.015, 0.55 * height_m)))
        return {
            "centroid_uv": [round(cu, 1), round(cv, 1)],
            "bottom_uv": [round(bot_u, 1), round(bot_v, 1)],
            "area_px": area,
            "top_xyz": [round(base_x, 4), round(base_y, 4), round(top_z, 4)],
            "center_xyz": [round(base_x, 4), round(base_y, 4), round(mid_z, 4)],
            "ground_contact_xyz": [round(base_x, 4), round(base_y, 4), round(float(table_z), 4)],
            "bbox_world": {
                "min_xyz": [round(float(min_xy[0]), 4), round(float(min_xy[1]), 4), round(float(table_z), 4)],
                "max_xyz": [round(float(max_xy[0]), 4), round(float(max_xy[1]), 4), round(float(top_z), 4)],
            },
            "height_m": round(height_m, 4),
            "size_xy_m": [round(short_len, 4), round(long_len, 4)],
            "long_axis_yaw_deg": round(long_yaw, 1),
            "grasp_yaw_deg": round(grasp_yaw, 1),
            "recommended_jaw_z": round(rec_jaw_z, 4),
        }

    def _draw_segment_overlay(
        self,
        img: Image.Image,
        objects: list[dict],
        masks: list[np.ndarray],
        save_name: str | None,
    ) -> str:
        base = np.array(img, dtype=np.uint8)
        palette = [
            (255, 70, 70), (60, 220, 90), (70, 150, 255), (255, 210, 40),
            (220, 80, 255), (40, 230, 230), (255, 140, 40), (180, 255, 80),
        ]
        overlay = base.astype(np.float32)
        for idx, (obj, mask) in enumerate(zip(objects, masks)):
            col = np.array(palette[idx % len(palette)], dtype=np.float32)
            overlay[mask] = 0.58 * overlay[mask] + 0.42 * col
        canvas = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(canvas)
        for idx, obj in enumerate(objects):
            col = palette[idx % len(palette)]
            x0, y0, x1, y1 = obj["bbox_xyxy"]
            draw.rectangle([(x0, y0), (x1, y1)], outline=col, width=2)
            cu, cv = obj["centroid_uv"]
            draw.ellipse([(cu - 4, cv - 4), (cu + 4, cv + 4)], fill=(255, 255, 255), outline=(0, 0, 0))
            tag = f"#{obj['id']} {obj['label']}"
            if "height_m" in obj:
                tag += f" h={obj['height_m']*100:.1f}cm"
            tx, ty = max(2, int(x0)), max(2, int(y0) - 14)
            draw.rectangle([(tx, ty), (tx + len(tag) * 6 + 6, ty + 13)], fill=(0, 0, 0))
            draw.text((tx + 3, ty + 1), tag, fill=col)
        host_path, sandbox_path = self._next_overlay_path(save_name, "seg")
        canvas.save(host_path, format="JPEG", quality=85)
        return sandbox_path

    def handle_segment(self, params: dict) -> dict:
        frame_path = self._resolve_frame(params["frame"])
        queries = params.get("queries")
        if isinstance(queries, str):
            queries = [q.strip() for q in queries.replace(";", ".").split(".") if q.strip()]
        if not queries or not isinstance(queries, list):
            raise ValueError("Expected non-empty 'queries' list or string")
        text_prompt = " . ".join(q.strip().rstrip(".") for q in queries if str(q).strip()) + " ."
        box_thresh = float(params.get("box_threshold", 0.22))
        text_thresh = float(params.get("text_threshold", 0.20))
        cam = params.get("camera")
        K = np.asarray(cam["intrinsic_matrix"], dtype=float) if cam and "intrinsic_matrix" in cam else None
        T = np.asarray(cam["extrinsic_matrix"], dtype=float) if cam and "extrinsic_matrix" in cam else None
        table_z = float(cam.get("table_surface_z", 0.765)) if cam else 0.765

        img = Image.open(frame_path).convert("RGB")
        resolved_aux = self._resolve_aux_views(params.get("aux_views"))
        with self.lock, torch.no_grad(), self._autocast():
            inputs = self.gd_proc(images=img, text=text_prompt, return_tensors="pt").to(self.device)
            outputs = self.gd_model(**inputs)
            res = self.gd_proc.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=box_thresh, text_threshold=text_thresh,
                target_sizes=[(img.height, img.width)],
            )[0]

            boxes_t = res["boxes"].float().cpu().numpy()
            scores_t = res["scores"].float().cpu().numpy()
            labels_t = list(res.get("text_labels", res["labels"]))

            # Filter obviously huge full-frame false positives (>65% image area) and apply class-agnostic NMS
            img_area = float(img.width * img.height)
            keep_candidates = []
            order = np.argsort(scores_t)[::-1]
            for i in order:
                x0, y0, x1, y1 = [float(v) for v in boxes_t[i]]
                area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
                if area < 16.0 or area > 0.65 * img_area:
                    continue
                # IoU NMS against kept boxes with same or overlapping region
                duplicate = False
                for j in keep_candidates:
                    bx0, by0, bx1, by1 = [float(v) for v in boxes_t[j]]
                    ix0, iy0 = max(x0, bx0), max(y0, by0)
                    ix1, iy1 = min(x1, bx1), min(y1, by1)
                    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                    barea = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
                    iou = inter / max(area + barea - inter, 1e-6)
                    if iou > 0.75:
                        duplicate = True
                        break
                if not duplicate:
                    keep_candidates.append(int(i))
                if len(keep_candidates) >= 20:
                    break

            masks: list[np.ndarray] = []
            if keep_candidates:
                box_list = [[boxes_t[i].tolist() for i in keep_candidates]]
                s_in = self.sam_proc(images=img, input_boxes=box_list, return_tensors="pt").to(self.device)
                s_out = self.sam_model(**s_in, multimask_output=False)
                raw_masks = self.sam_proc.post_process_masks(
                    s_out.pred_masks.float().cpu(), s_in["original_sizes"]
                )[0].numpy()
                for m_idx in range(len(keep_candidates)):
                    m = raw_masks[m_idx]
                    if m.ndim == 3:
                        m = m[0]
                    masks.append(m > 0.0)

            if masks and K is not None and T is not None and params.get("depth_hint", True):
                raw_depth, raw_meta = self._predict_depth_with_meta(
                    frame_path, img, primary_cam=cam, aux_views=resolved_aux,
                )
            else:
                raw_depth, raw_meta = None, {}

        fg_union = np.zeros((img.height, img.width), dtype=bool)
        for m in masks:
            fg_union |= m
        if raw_depth is not None:
            cal_depth, depth_info = self._calibrate_depth_to_table(raw_depth, K, T, table_z, fg_union)
            depth_info.update(raw_meta)
            depth_info["role"] = "multiview_depth" if raw_meta.get("num_views", 1) > 1 else "monocular_hint"
        elif K is not None and T is not None:
            cal_depth, depth_info = None, {"method": "table_ray_geometry", "role": "calibrated_ray"}
        else:
            cal_depth, depth_info = None, {"method": "rgb_only"}

        objects = []
        depth_src = raw_meta.get("mode", "monocular_hint")
        for idx, (det_i, m) in enumerate(zip(keep_candidates, masks)):
            x0, y0, x1, y1 = [round(float(v), 1) for v in boxes_t[det_i]]
            obj = {
                "id": idx + 1,
                "label": str(labels_t[det_i]),
                "score": round(float(scores_t[det_i]), 3),
                "bbox_xyxy": [x0, y0, x1, y1],
            }
            if cal_depth is not None:
                obj.update(self._measure_mask_3d(
                    m, cal_depth, K, T, table_z, clamp_spikes=bool(params.get("clamp_spikes", True)),
                ))
                obj["geometry_source"] = f"{depth_src}_clamped" if obj.get("height_clamped") else depth_src
            elif K is not None and T is not None:
                obj.update(self._measure_mask_table_geometry(m, K, T, table_z))
                obj["geometry_source"] = "table_ray_geometry"
            else:
                ys, xs = np.nonzero(m)
                if len(xs) > 0:
                    obj["centroid_uv"] = [round(float(np.mean(xs)), 1), round(float(np.mean(ys)), 1)]
                    obj["area_px"] = int(len(xs))
            objects.append(obj)

        # Sort left-to-right by world X (or pixel U) and renumber 1..N
        paired = list(zip(objects, masks))
        paired.sort(key=lambda item: item[0]["center_xyz"][0] if "center_xyz" in item[0] else item[0]["bbox_xyxy"][0])
        objects = [p[0] for p in paired]
        masks = [p[1] for p in paired]
        for new_id, obj in enumerate(objects, start=1):
            obj["id"] = new_id

        observation_id = params.get("observation_id")
        version = self.scene.associate(objects, observation_id, obstacles=params.get("as_obstacles", False)) if observation_id is not None else self.scene.command("scene", {})["scene_version"]
        overlay_path = self._draw_segment_overlay(img, objects, masks, params.get("save_overlay"))
        return {
            "frame": frame_path.name,
            "scene_version": version,
            "count": len(objects),
            "depth_calibration": depth_info,
            "overlay_path": overlay_path,
            "objects": objects,
        }

    def handle_segment_points(self, params: dict) -> dict:
        frame_path = self._resolve_frame(params["frame"])
        points_uv = params.get("points_uv")
        if not points_uv or not isinstance(points_uv, list):
            raise ValueError("Expected non-empty 'points_uv' list of [u, v]")
        cam = params.get("camera")
        K = np.asarray(cam["intrinsic_matrix"], dtype=float) if cam and "intrinsic_matrix" in cam else None
        T = np.asarray(cam["extrinsic_matrix"], dtype=float) if cam and "extrinsic_matrix" in cam else None
        table_z = float(cam.get("table_surface_z", 0.765)) if cam else 0.765

        img = Image.open(frame_path).convert("RGB")
        resolved_aux = self._resolve_aux_views(params.get("aux_views"))
        masks: list[np.ndarray] = []
        with self.lock, torch.no_grad(), self._autocast():
            for pt in points_uv:
                u, v = float(pt[0]), float(pt[1])
                s_in = self.sam_proc(
                    images=img,
                    input_points=[[[[u, v]]]],
                    input_labels=[[[1]]],
                    return_tensors="pt",
                ).to(self.device)
                s_out = self.sam_model(**s_in, multimask_output=True)
                raw_masks = self.sam_proc.post_process_masks(
                    s_out.pred_masks.float().cpu(), s_in["original_sizes"]
                )[0].numpy()
                iou_scores = s_out.iou_scores.float().cpu().numpy().ravel()
                # Pick highest-IoU mask that is not full-background (<50% image area)
                img_area = img.width * img.height
                best = None
                for k in np.argsort(iou_scores)[::-1]:
                    m = raw_masks[0, int(k)] > 0.0 if raw_masks.ndim == 4 else raw_masks[int(k)] > 0.0
                    if 0 < int(np.sum(m)) < 0.5 * img_area:
                        best = m
                        break
                if best is None:
                    best = (raw_masks[0, 0] > 0.0) if raw_masks.ndim == 4 else (raw_masks[0] > 0.0)
                masks.append(best)
            use_depth = bool(params.get("depth_hint", True))
            if use_depth and K is not None and T is not None:
                raw_depth, raw_meta = self._predict_depth_with_meta(
                    frame_path, img, primary_cam=cam, aux_views=resolved_aux,
                )
            else:
                raw_depth, raw_meta = None, {}

        fg_union = np.zeros((img.height, img.width), dtype=bool)
        for m in masks:
            fg_union |= m
        if raw_depth is not None and K is not None and T is not None:
            cal_depth, depth_info = self._calibrate_depth_to_table(raw_depth, K, T, table_z, fg_union)
            depth_info.update(raw_meta)
        else:
            cal_depth, depth_info = None, {"method": "rgb_only"}

        objects = []
        for idx, (pt, m) in enumerate(zip(points_uv, masks), start=1):
            ys, xs = np.nonzero(m)
            if len(xs) == 0:
                bbox = [float(pt[0]), float(pt[1]), float(pt[0]), float(pt[1])]
                centroid = [round(float(pt[0]), 1), round(float(pt[1]), 1)]
            else:
                bbox = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
                centroid = [round(float(np.mean(xs)), 1), round(float(np.mean(ys)), 1)]
            obj = {
                "id": idx,
                "label": f"pt{idx}",
                "prompt_uv": [round(float(pt[0]), 1), round(float(pt[1]), 1)],
                "bbox_xyxy": [round(v, 1) for v in bbox],
                "centroid_uv": centroid,
                "area_px": int(len(xs)),
            }
            if cal_depth is not None and K is not None and T is not None:
                obj.update(self._measure_mask_3d(m, cal_depth, K, T, table_z))
            objects.append(obj)

        overlay_path = (
            self._draw_segment_overlay(img, objects, masks, params.get("save_overlay"))
            if params.get("save_overlay") is not False
            else None
        )
        return {
            "frame": frame_path.name,
            "count": len(objects),
            "depth_calibration": depth_info,
            "overlay_path": overlay_path,
            "objects": objects,
        }

    def handle_depth_3d(self, params: dict) -> dict:
        frame_path = self._resolve_frame(params["frame"])
        points_uv = params.get("points_uv")
        cam = params.get("camera")
        if not points_uv or not cam or "intrinsic_matrix" not in cam or "extrinsic_matrix" not in cam:
            raise ValueError("depth_3d requires 'points_uv' and camera intrinsic_matrix + extrinsic_matrix")
        K = np.asarray(cam["intrinsic_matrix"], dtype=float)
        T = np.asarray(cam["extrinsic_matrix"], dtype=float)
        table_z = float(cam.get("table_surface_z", 0.765))

        img = Image.open(frame_path).convert("RGB")
        resolved_aux = self._resolve_aux_views(params.get("aux_views"))
        with self.lock:
            raw_depth, raw_meta = self._predict_depth_with_meta(
                frame_path, img, primary_cam=cam, aux_views=resolved_aux,
            )
        cal_depth, depth_info = self._calibrate_depth_to_table(raw_depth, K, T, table_z, None)
        depth_info.update(raw_meta)

        results = []
        for pt in points_uv:
            u, v = float(pt[0]), float(pt[1])
            ui = int(np.clip(round(u), 0, img.width - 1))
            vi = int(np.clip(round(v), 0, img.height - 1))
            patch = cal_depth[max(0, vi - 2):min(img.height, vi + 3), max(0, ui - 2):min(img.width, ui + 3)]
            z_cam = float(np.median(patch))
            xyz = _backproject_depth(K, T, np.array([u]), np.array([v]), np.array([z_cam]))[0]
            results.append({
                "uv": [round(u, 1), round(v, 1)],
                "z_cam_m": round(z_cam, 4),
                "xyz": [round(float(xyz[0]), 4), round(float(xyz[1]), 4), round(float(xyz[2]), 4)],
                "height_above_table_m": round(max(0.0, float(xyz[2]) - table_z), 4),
                "source": raw_meta.get("mode", "depth"),
            })
        return {"frame": frame_path.name, "depth_calibration": depth_info, "points": results}

    def handle_query_points(self, params: dict) -> dict:
        """SOLVE-style sparse 3D pixel query: epipolar homography triangulation + DA3/DAv2 fallback."""
        frame_path = self._resolve_frame(params["frame"])
        points_uv = params.get("points_uv")
        cam = params.get("camera")
        if not points_uv or not cam or "intrinsic_matrix" not in cam or "extrinsic_matrix" not in cam:
            raise ValueError("query_points requires 'points_uv' and camera intrinsic_matrix + extrinsic_matrix")
        K = np.asarray(cam["intrinsic_matrix"], dtype=float)
        T = np.asarray(cam["extrinsic_matrix"], dtype=float)
        table_z = float(cam.get("table_surface_z", 0.765))

        img = Image.open(frame_path).convert("RGB")
        img_np = np.asarray(img, dtype=np.uint8)
        cam_full = dict(cam)
        if not cam_full.get("shape"):
            cam_full["shape"] = [img.height, img.width, 3]

        resolved_aux = self._resolve_aux_views(params.get("aux_views"))
        other_views = [
            (name, np.asarray(im, dtype=np.uint8), cm)
            for name, _, im, cm in resolved_aux
        ]

        epipolar_kwargs = {"patch_radius": 5}
        for k in ("patch_radius", "min_patch_std", "min_zncc", "min_margin", "max_reproj_px", "min_angle_deg"):
            if k in params and params[k] is not None:
                epipolar_kwargs[k] = params[k]

        cal_depth = None
        depth_info: dict = {}
        raw_meta: dict = {}

        def _ensure_fallback_depth():
            nonlocal cal_depth, depth_info, raw_meta
            if cal_depth is not None:
                return
            with self.lock:
                raw_d, raw_meta = self._predict_depth_with_meta(
                    frame_path, img, primary_cam=cam_full, aux_views=resolved_aux,
                )
            cal_depth, depth_info = self._calibrate_depth_to_table(raw_d, K, T, table_z, None)
            depth_info.update(raw_meta)

        # Pre-load cached DA3 3-view depth when available to guard against thin-object background locks
        use_da3_bg_guard = getattr(self, "da3_backend", None) is not None and bool(resolved_aux)

        results = []
        n_tri = 0
        for pt in points_uv:
            u, v = float(pt[0]), float(pt[1])
            tri = (
                query_point_multiview(img_np, cam_full, u, v, other_views, table_z, **epipolar_kwargs)
                if other_views
                else {"ok": False, "reasons": {"aux": "no_aux_views"}}
            )
            bg_locked_mm = None
            if tri.get("ok") and tri.get("xyz") is not None and use_da3_bg_guard:
                _ensure_fallback_depth()
                ui = int(np.clip(round(u), 0, img.width - 1))
                vi = int(np.clip(round(v), 0, img.height - 1))
                d_patch = cal_depth[max(0, vi - 1):min(img.height, vi + 2), max(0, ui - 1):min(img.width, ui + 2)]
                z_da3_cam = float(np.median(d_patch))
                p_cam_tri = T[:3, :3].T @ (np.asarray(tri["xyz"], dtype=float) - T[:3, 3])
                z_tri_cam = -float(p_cam_tri[2])
                # If triangulated point lies >35 mm FARTHER from camera than DA3 3-view depth,
                # epipolar patch likely locked onto background table/wall behind a thin twig/rim.
                if (z_tri_cam - z_da3_cam) > 0.035:
                    bg_locked_mm = round((z_tri_cam - z_da3_cam) * 1000.0, 1)
                    tri = {
                        "ok": False,
                        "reasons": {"bg_lock_vs_da3_mm": bg_locked_mm},
                    }
            if tri.get("ok") and tri.get("xyz") is not None:
                xyz = [round(float(x), 4) for x in tri["xyz"]]
                n_tri += 1
                results.append({
                    "uv": [round(u, 1), round(v, 1)],
                    "xyz": xyz,
                    "height_above_table_m": round(max(0.0, xyz[2] - table_z), 4),
                    "source": tri["source"],
                    "views": tri.get("views", []),
                    "zncc": tri.get("zncc"),
                    "margin": tri.get("margin"),
                    "ray_angle_deg": tri.get("ray_angle_deg"),
                    "max_reproj_err_px": tri.get("max_reproj_err_px"),
                })
            else:
                _ensure_fallback_depth()
                ui = int(np.clip(round(u), 0, img.width - 1))
                vi = int(np.clip(round(v), 0, img.height - 1))
                patch = cal_depth[max(0, vi - 2):min(img.height, vi + 3), max(0, ui - 2):min(img.width, ui + 3)]
                z_cam = float(np.median(patch))
                xyz_arr = _backproject_depth(K, T, np.array([u]), np.array([v]), np.array([z_cam]))[0]
                xyz = [round(float(x), 4) for x in xyz_arr]
                fb_src = f"{raw_meta.get('mode', self.depth_backend_name)}_fallback"
                results.append({
                    "uv": [round(u, 1), round(v, 1)],
                    "xyz": xyz,
                    "z_cam_m": round(z_cam, 4),
                    "height_above_table_m": round(max(0.0, xyz[2] - table_z), 4),
                    "source": fb_src,
                    "epipolar_reject": tri.get("reasons", {}),
                })

        overlay_path = None
        if params.get("save_overlay"):
            canvas = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
            for idx, r in enumerate(results, 1):
                u, v = int(round(r["uv"][0])), int(round(r["uv"][1]))
                is_tri = str(r["source"]).startswith("triangulated")
                col = (0, 255, 100) if is_tri else (0, 200, 255)
                cv2.drawMarker(canvas, (u, v), col, cv2.MARKER_CROSS, 14, 2)
                tag = f"#{idx} {'TRI' if is_tri else 'DEP'} z={r['xyz'][2]*100:.1f}"
                cv2.putText(canvas, tag, (u + 6, max(12, v - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
            host_out, overlay_path = self._next_overlay_path(params.get("save_overlay"), "qpts")
            cv2.imwrite(str(host_out), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

        return {
            "frame": frame_path.name,
            "count": len(results),
            "triangulated_count": n_tri,
            "fallback_count": len(results) - n_tri,
            "depth_calibration": depth_info or None,
            "overlay_path": overlay_path,
            "points": results,
        }

    def handle_triangulate(self, params: dict) -> dict:
        a = params["obs_a"]
        b = params["obs_b"]
        max_reproj_px = float(params.get("max_reproj_px", 8.0))
        res = triangulate_n_views([a, b], max_reproj_px=max_reproj_px, min_angle_deg=5.0)
        if res["xyz"] is None:
            raise ValueError("Camera rays are nearly parallel or point lies behind camera.")
        errs = res["reproj_err_px"]
        ray_dists = res["ray_distance_mm"]
        residual_m = round(sum(ray_dists) / 1000.0, 4)
        return {
            "xyz": [round(float(v), 4) for v in res["xyz"]],
            "residual_m": residual_m,
            "gated_ok": bool(res["gated_ok"]),
            "max_reproj_px_limit": max_reproj_px,
            "reproj_err_a_px": round(float(errs[0]), 2) if errs[0] is not None else 999.0,
            "reproj_err_b_px": round(float(errs[1]), 2) if errs[1] is not None else 999.0,
            "max_reproj_err_px": round(float(res["max_reproj_err_px"]), 2) if res["max_reproj_err_px"] is not None else 999.0,
            "ray_angle_deg": round(float(res["ray_angle_deg"]), 1),
        }

    def handle_visual_diff(self, params: dict) -> dict:
        before_path = self._resolve_frame(params["before_frame"])
        after_path = self._resolve_frame(params["after_frame"])
        im_b = np.array(Image.open(before_path).convert("RGB"), dtype=np.int16)
        im_a = np.array(Image.open(after_path).convert("RGB"), dtype=np.int16)
        if im_b.shape != im_a.shape:
            raise ValueError("Before and after frames have different dimensions")
        h, w, _ = im_a.shape
        roi = params.get("roi_xyxy")
        if roi:
            x0 = max(0, int(round(roi[0])))
            y0 = max(0, int(round(roi[1])))
            x1 = min(w, int(round(roi[2])))
            y1 = min(h, int(round(roi[3])))
        else:
            x0, y0, x1, y1 = 0, 0, w, h

        diff_map = np.mean(np.abs(im_a - im_b), axis=2)  # (H, W)
        sub = diff_map[y0:y1, x0:x1]
        thresh = float(params.get("pixel_threshold", 18.0))
        changed = sub > thresh
        changed_frac = float(np.mean(changed)) if sub.size > 0 else 0.0
        mean_l1 = float(np.mean(sub)) if sub.size > 0 else 0.0
        ys, xs = np.nonzero(changed)
        change_uv = [round(float(x0 + np.mean(xs)), 1), round(float(y0 + np.mean(ys)), 1)] if len(xs) > 0 else None

        # Save compact side-by-side Before | After | Diff Heatmap
        heat = cv2.applyColorMap(np.clip(diff_map * 3.0, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        tw, th = w // 2, h // 2
        b_s = cv2.resize(im_b.astype(np.uint8), (tw, th))
        a_s = cv2.resize(im_a.astype(np.uint8), (tw, th))
        h_s = cv2.resize(heat_rgb, (tw, th))
        strip = np.concatenate([b_s, a_s, h_s], axis=1)
        pil_strip = Image.fromarray(strip)
        draw = ImageDraw.Draw(pil_strip)
        for i, title in enumerate(("BEFORE", "AFTER", f"DIFF ({changed_frac*100:.1f}%)")):
            ox = i * tw + 4
            draw.rectangle([(ox, 2), (ox + len(title) * 7 + 8, 16)], fill=(0, 0, 0))
            draw.text((ox + 4, 3), title, fill=(0, 255, 100))
        if roi:
            for i in range(3):
                ox = i * tw
                draw.rectangle(
                    [(ox + x0 // 2, y0 // 2), (ox + x1 // 2, y1 // 2)],
                    outline=(255, 255, 0),
                    width=2,
                )
        host_path, sandbox_path = self._next_overlay_path(params.get("save_overlay"), "diff")
        pil_strip.save(host_path, format="JPEG", quality=82)
        return {
            "before_frame": before_path.name,
            "after_frame": after_path.name,
            "roi_xyxy": [x0, y0, x1, y1],
            "changed_fraction": round(changed_frac, 4),
            "mean_l1": round(mean_l1, 2),
            "change_centroid_uv": change_uv,
            "significant_change": changed_frac > 0.015,
            "overlay_path": sandbox_path,
        }

    def handle_overlay_candidates(self, params: dict) -> dict:
        """MOKA/PIVOT style numbered visual prompt overlay on a public frame."""
        frame_path = self._resolve_frame(params["frame"])
        candidates = params.get("candidates") or []
        img = Image.open(frame_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        for idx, cand in enumerate(candidates, start=1):
            u, v = float(cand["uv"][0]), float(cand["uv"][1])
            label = str(cand.get("label", idx))
            r = 7
            draw.ellipse([(u - r, v - r), (u + r, v + r)], fill=(255, 230, 0), outline=(0, 0, 0), width=2)
            draw.text((u + 9, v - 6), label, fill=(255, 255, 0))
            if "yaw_deg" in cand:
                ang = math.radians(float(cand["yaw_deg"]))
                dx, dy = 18.0 * math.cos(ang), -18.0 * math.sin(ang)
                draw.line([(u - dx, v - dy), (u + dx, v + dy)], fill=(0, 255, 255), width=2)
        host_path, sandbox_path = self._next_overlay_path(params.get("save_overlay"), "cand")
        img.save(host_path, format="JPEG", quality=85)
        return {"frame": frame_path.name, "overlay_path": sandbox_path, "count": len(candidates)}

    def handle_measure_container(self, params: dict) -> dict:
        """Detect an open container (box/basket) and separate its raised outer walls/flaps from its flat interior floor cavity."""
        frame_path = self._resolve_frame(params["frame"])
        query = str(params.get("query", "cardboard box")).strip() or "cardboard box"
        cam = params.get("camera")
        if not cam or "intrinsic_matrix" not in cam or "extrinsic_matrix" not in cam:
            raise ValueError("measure_container requires camera intrinsic_matrix and extrinsic_matrix")
        K = np.asarray(cam["intrinsic_matrix"], dtype=float)
        T = np.asarray(cam["extrinsic_matrix"], dtype=float)
        table_z = float(cam.get("table_surface_z", 0.765))
        safe_margin = float(params.get("safe_margin_m", 0.028))

        seg = self.handle_segment({
            "frame": frame_path.name,
            "queries": [query],
            "camera": cam,
            "box_threshold": float(params.get("box_threshold", 0.20)),
            "text_threshold": float(params.get("text_threshold", 0.18)),
            "save_overlay": params.get("save_overlay"),
        })
        if not seg["objects"]:
            raise ValueError(f"Container query {query!r} returned no detections")

        # Pick largest/highest-confidence container mask
        img = Image.open(frame_path).convert("RGB")
        best_obj = max(seg["objects"], key=lambda o: o.get("area_px", 0) * (0.5 + o.get("score", 0.5)))
        x0, y0, x1, y1 = best_obj["bbox_xyxy"]

        # Re-run SAM2 on the single container box to get its exact mask + calibrated depth
        resolved_aux = self._resolve_aux_views(params.get("aux_views"))
        with self.lock, torch.no_grad():
            s_in = self.sam_proc(images=img, input_boxes=[[[x0, y0, x1, y1]]], return_tensors="pt").to(self.device)
            s_out = self.sam_model(**s_in, multimask_output=False)
            raw_m = self.sam_proc.post_process_masks(s_out.pred_masks.float().cpu(), s_in["original_sizes"])[0].numpy()
            while raw_m.ndim > 2:
                raw_m = raw_m[0]
            mask = raw_m > 0.0
            raw_depth, raw_meta = self._predict_depth_with_meta(
                frame_path, img, primary_cam=cam, aux_views=resolved_aux,
            )

        cal_depth, depth_info = self._calibrate_depth_to_table(raw_depth, K, T, table_z, mask)
        depth_info.update(raw_meta)
        ys, xs = np.nonzero(mask)
        if len(xs) < 40:
            raise ValueError("Container mask too small to measure interior")

        # Backproject all container pixels to world 3D
        pts_all = _backproject_depth(K, T, xs.astype(float), ys.astype(float), cal_depth[ys, xs])
        zs_all = pts_all[:, 2]
        rim_z = float(np.clip(np.percentile(zs_all, 88), table_z + 0.05, table_z + 0.24))
        outer_x_min, outer_x_max = float(np.percentile(pts_all[:, 0], 2)), float(np.percentile(pts_all[:, 0], 98))
        outer_y_min, outer_y_max = float(np.percentile(pts_all[:, 1], 2)), float(np.percentile(pts_all[:, 1], 98))

        # Interior cavity heuristic (purely RGB + calibrated depth, no GT):
        # 1. Exclude outer flap perimeter by eroding mask slightly & keeping lower-elevation pixels (the floor cavity)
        # 2. Also prefer brighter / uniform floor pixels over dark shadowed outer flaps if present
        z_cut = float(np.percentile(zs_all, 48))
        z_map = np.full((img.height, img.width), np.nan, dtype=float)
        z_map[ys, xs] = zs_all
        # Erode container mask to remove thin flap edges
        rad = max(3, min(10, int(round(math.sqrt(len(xs)) * 0.06))))
        ker = np.ones((2 * rad + 1, 2 * rad + 1), np.uint8)
        eroded = cv2.erode(mask.astype(np.uint8), ker, iterations=1) > 0
        # Also filter out very dark exterior shadow flaps using grayscale luminance inside eroded mask
        gray = cv2.cvtColor(np.array(img, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
        eroded_vals = gray[eroded] if int(np.sum(eroded)) >= 30 else gray[mask]
        lum_cut = float(np.percentile(eroded_vals, 25))
        cand_inner = eroded & np.isfinite(z_map) & (z_map <= max(z_cut, table_z + 0.045)) & (gray >= lum_cut)
        if int(np.sum(cand_inner)) < 30:
            cand_inner = eroded & np.isfinite(z_map) & (z_map <= float(np.percentile(zs_all, 65)))
        if int(np.sum(cand_inner)) < 20:
            cand_inner = eroded if int(np.sum(eroded)) >= 20 else mask

        # Keep largest connected component as the interior cavity
        num_cc, labels_cc, stats_cc, _ = cv2.connectedComponentsWithStats(cand_inner.astype(np.uint8))
        if num_cc > 1:
            best_cc = 1 + int(np.argmax(stats_cc[1:, cv2.CC_STAT_AREA]))
            inner_mask = labels_cc == best_cc
        else:
            inner_mask = cand_inner

        iys, ixs = np.nonzero(inner_mask)
        # Estimate floor height (typically 1-2.5 cm above table for a cardboard box)
        floor_z_est = float(np.clip(np.percentile(z_map[iys, ixs], 35), table_z + 0.008, table_z + 0.045))
        # Project interior cavity pixels onto floor_z_est to obtain true undistorted floor XY bounds
        inner_pts, _ = _project_plane_batch(K, T, ixs.astype(float), iys.astype(float), floor_z_est)
        valid_in = np.isfinite(inner_pts[:, 0])
        inner_xy = inner_pts[valid_in, :2]
        ix_min, ix_max = float(np.percentile(inner_xy[:, 0], 5)), float(np.percentile(inner_xy[:, 0], 95))
        iy_min, iy_max = float(np.percentile(inner_xy[:, 1], 5)), float(np.percentile(inner_xy[:, 1], 95))
        icx, icy = 0.5 * (ix_min + ix_max), 0.5 * (iy_min + iy_max)

        # Safe drop bounds shrunk inward from interior walls so objects & jaws never strike the rim
        sx_min = min(icx, ix_min + safe_margin)
        sx_max = max(icx, ix_max - safe_margin)
        sy_min = min(icy, iy_min + safe_margin)
        sy_max = max(icy, iy_max - safe_margin)

        # Draw diagnostic overlay: RED=outer/flaps, GREEN=interior floor, YELLOW=safe drop box + center
        base = np.array(img, dtype=np.float32)
        base[mask] = 0.72 * base[mask] + 0.28 * np.array([255, 70, 70], dtype=np.float32)
        base[inner_mask] = 0.55 * base[inner_mask] + 0.45 * np.array([50, 230, 90], dtype=np.float32)
        canvas = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(canvas)

        def _proj_uv(wx, wy, wz):
            pc = T[:3, :3].T @ (np.array([wx, wy, wz], dtype=float) - T[:3, 3])
            u = float(K[0, 0] * pc[0] / (-pc[2]) + K[0, 2])
            v = float(K[1, 2] - K[1, 1] * pc[1] / (-pc[2]))
            return (u, v)

        safe_poly = [
            _proj_uv(sx_min, sy_min, floor_z_est),
            _proj_uv(sx_max, sy_min, floor_z_est),
            _proj_uv(sx_max, sy_max, floor_z_est),
            _proj_uv(sx_min, sy_max, floor_z_est),
            _proj_uv(sx_min, sy_min, floor_z_est),
        ]
        draw.line(safe_poly, fill=(255, 230, 0), width=2)
        cu, cv_pt = _proj_uv(icx, icy, floor_z_est)
        draw.line([(cu - 8, cv_pt), (cu + 8, cv_pt)], fill=(255, 255, 0), width=2)
        draw.line([(cu, cv_pt - 8), (cu, cv_pt + 8)], fill=(255, 255, 0), width=2)
        tag = f"INTERIOR ({icx:.3f},{icy:.3f}) floor={floor_z_est:.3f} rim={rim_z:.3f}"
        draw.rectangle([(4, 4), (4 + len(tag) * 6 + 8, 18)], fill=(0, 0, 0))
        draw.text((8, 5), tag, fill=(255, 255, 0))
        host_path, sandbox_path = self._next_overlay_path(params.get("save_overlay"), "container")
        canvas.save(host_path, format="JPEG", quality=85)

        return {
            "frame": frame_path.name,
            "query": query,
            "depth_calibration": depth_info,
            "overlay_path": sandbox_path,
            "entry_walls": _container_walls(pts_all, inner_xy, table_z, rim_z),
            "outer_xy_bounds": [round(outer_x_min, 4), round(outer_y_min, 4), round(outer_x_max, 4), round(outer_y_max, 4)],
            "interior_xy_bounds": [round(ix_min, 4), round(iy_min, 4), round(ix_max, 4), round(iy_max, 4)],
            "safe_drop_bounds": [round(sx_min, 4), round(sy_min, 4), round(sx_max, 4), round(sy_max, 4)],
            "interior_center_xyz": [round(icx, 4), round(icy, 4), round(floor_z_est, 4)],
            "interior_size_xy_m": [round(ix_max - ix_min, 4), round(iy_max - iy_min, 4)],
            "floor_z": round(floor_z_est, 4),
            "rim_z": round(rim_z, 4),
        }

    def handle_measure_rims(self, params: dict) -> dict:
        """Detect circular/rimmed objects (bowls, cups, buckets) and fit true 3D rim circles + radial pinch poses.

        Uses oblique-camera rim geometry on the SAM2 mask + table-calibrated DAv2 rim height:
        projecting the mask onto z=rim_z gives exact X-diameter (2*R) and back rim y_max=cy+R,
        eliminating perspective bias from the lower outer wall visible toward the camera.
        """
        frame_path = self._resolve_frame(params["frame"])
        query = str(params.get("query", "bowl")).strip() or "bowl"
        cam = params.get("camera")
        if not cam or "intrinsic_matrix" not in cam or "extrinsic_matrix" not in cam:
            raise ValueError("measure_rims requires camera intrinsic_matrix and extrinsic_matrix")
        K = np.asarray(cam["intrinsic_matrix"], dtype=float)
        T = np.asarray(cam["extrinsic_matrix"], dtype=float)
        table_z = float(cam.get("table_surface_z", 0.765))

        img = Image.open(frame_path).convert("RGB")
        text_prompt = query.strip().rstrip(".") + " ."
        box_thresh = float(params.get("box_threshold", 0.25))
        text_thresh = float(params.get("text_threshold", 0.22))

        with self.lock, torch.no_grad():
            inputs = self.gd_proc(images=img, text=text_prompt, return_tensors="pt").to(self.device)
            outputs = self.gd_model(**inputs)
            res = self.gd_proc.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=box_thresh, text_threshold=text_thresh,
                target_sizes=[(img.height, img.width)],
            )[0]
            boxes_t = res["boxes"].float().cpu().numpy()
            scores_t = res["scores"].float().cpu().numpy()
            labels_t = list(res.get("text_labels", res["labels"]))

            img_area = float(img.width * img.height)
            keep = []
            for i in np.argsort(scores_t)[::-1]:
                x0, y0, x1, y1 = [float(v) for v in boxes_t[i]]
                area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
                if area < 64.0 or area > 0.45 * img_area:
                    continue
                dup = False
                for j in keep:
                    bx0, by0, bx1, by1 = [float(v) for v in boxes_t[j]]
                    inter = max(0.0, min(x1, bx1) - max(x0, bx0)) * max(0.0, min(y1, by1) - max(y0, by0))
                    barea = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
                    if inter / max(area + barea - inter, 1e-6) > 0.65:
                        dup = True
                        break
                if not dup:
                    keep.append(int(i))
                if len(keep) >= 12:
                    break

            masks: list[np.ndarray] = []
            if keep:
                box_list = [[boxes_t[i].tolist() for i in keep]]
                s_in = self.sam_proc(images=img, input_boxes=box_list, return_tensors="pt").to(self.device)
                s_out = self.sam_model(**s_in, multimask_output=False)
                raw_masks = self.sam_proc.post_process_masks(
                    s_out.pred_masks.float().cpu(), s_in["original_sizes"]
                )[0].numpy()
                for m_idx in range(len(keep)):
                    m = raw_masks[m_idx]
                    while m.ndim > 2:
                        m = m[0]
                    masks.append(m > 0.0)
            raw_depth = self._predict_raw_depth(frame_path, img)

        fg_union = np.zeros((img.height, img.width), dtype=bool)
        for m in masks:
            fg_union |= m
        cal_depth, depth_info = self._calibrate_depth_to_table(raw_depth, K, T, table_z, fg_union)

        def _proj_uv(wx, wy, wz):
            pc = T[:3, :3].T @ (np.array([wx, wy, wz], dtype=float) - T[:3, 3])
            return (float(K[0, 0] * pc[0] / (-pc[2]) + K[0, 2]), float(K[1, 2] - K[1, 1] * pc[1] / (-pc[2])))

        rims = []
        for idx, (det_i, m) in enumerate(zip(keep, masks)):
            ys, xs = np.nonzero(m)
            if len(xs) < 40:
                continue
            pts_3d = _backproject_depth(K, T, xs.astype(float), ys.astype(float), cal_depth[ys, xs])
            # Rim height sits in upper quartile of mask 3D elevation (avoiding outer/background edge noise)
            rim_z = float(np.clip(np.percentile(pts_3d[:, 2], 82), table_z + 0.025, table_z + 0.20))
            rim_pts, _ = _project_plane_batch(K, T, xs.astype(float), ys.astype(float), rim_z)
            ok_p = np.isfinite(rim_pts[:, 0])
            rxy = rim_pts[ok_p, :2]
            if len(rxy) < 20:
                continue
            x_lo, x_hi = float(np.percentile(rxy[:, 0], 2)), float(np.percentile(rxy[:, 0], 98))
            y_lo, y_hi = float(np.percentile(rxy[:, 1], 2)), float(np.percentile(rxy[:, 1], 98))
            rad_x = 0.5 * (x_hi - x_lo)
            cx = 0.5 * (x_lo + x_hi)
            # Back rim (y_hi) lies at rim_z; front edge (y_lo) can include outer wall below rim_z.
            # Blend y_hi - rad_x (bias-free when camera views from -Y) with midpoint if nearly circular.
            cy_back = y_hi - rad_x
            cy_mid = 0.5 * (y_lo + y_hi)
            cy = cy_back if abs(cy_back - cy_mid) < 0.04 else cy_mid
            radius = float(np.clip(rad_x, 0.025, 0.16))

            # Build radial pinch candidates: at angle phi, jaws open along (cos(phi), sin(phi)) => yaw_deg = phi!
            candidates = {}
            for cname, phi in (("front", -90.0), ("right", 0.0), ("left", 180.0), ("front_left", -135.0), ("front_right", -45.0)):
                rad_a = math.radians(phi)
                rx = cx + radius * math.cos(rad_a)
                ry = cy + radius * math.sin(rad_a)
                candidates[cname] = {
                    "phi_deg": phi,
                    "yaw_deg": round(_normalize_yaw_180(phi), 1),
                    "rim_xyz": [round(rx, 4), round(ry, 4), round(rim_z, 4)],
                    "rim_offset_xy": [round(rx - cx, 4), round(ry - cy, 4)],
                }

            rims.append({
                "id": idx + 1,
                "label": str(labels_t[det_i]),
                "score": round(float(scores_t[det_i]), 3),
                "center_xyz": [round(cx, 4), round(cy, 4), round(rim_z, 4)],
                "radius_m": round(radius, 4),
                "height_m": round(max(0.0, rim_z - table_z), 4),
                "rim_z": round(rim_z, 4),
                "grasp_candidates": candidates,
                "_mask": m,
            })

        rims.sort(key=lambda r: r["center_xyz"][0])
        base = np.array(img, dtype=np.float32)
        palette = [(255, 80, 80), (60, 220, 90), (70, 150, 255), (255, 210, 40)]
        for new_id, r in enumerate(rims, start=1):
            r["id"] = new_id
            col = np.array(palette[(new_id - 1) % len(palette)], dtype=np.float32)
            base[r["_mask"]] = 0.65 * base[r["_mask"]] + 0.35 * col
        canvas = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(canvas)
        for r in rims:
            r.pop("_mask", None)
            col = palette[(r["id"] - 1) % len(palette)]
            cx, cy, rz = r["center_xyz"]
            rad = r["radius_m"]
            ring = [
                _proj_uv(cx + rad * math.cos(a), cy + rad * math.sin(a), rz)
                for a in np.linspace(0.0, 2.0 * math.pi, 37)
            ]
            draw.line(ring, fill=(255, 255, 0), width=2)
            cu, cv_pt = _proj_uv(cx, cy, rz)
            draw.ellipse([(cu - 4, cv_pt - 4), (cu + 4, cv_pt + 4)], fill=(255, 255, 0), outline=(0, 0, 0))
            for cname, tag_short in (("front", "F"), ("left", "L"), ("right", "R")):
                gx, gy, gz = r["grasp_candidates"][cname]["rim_xyz"]
                gu, gv = _proj_uv(gx, gy, gz)
                draw.ellipse([(gu - 3, gv - 3), (gu + 3, gv + 3)], fill=(0, 255, 255), outline=(0, 0, 0))
                draw.text((gu + 4, gv - 6), tag_short, fill=(0, 255, 255))
            tag = f"#{r['id']} R={rad*100:.1f}cm z={rz:.3f}"
            draw.rectangle([(int(cu) - 40, int(cv_pt) - 22), (int(cu) + len(tag) * 6 - 34, int(cv_pt) - 8)], fill=(0, 0, 0))
            draw.text((int(cu) - 38, int(cv_pt) - 21), tag, fill=col)

        host_path, sandbox_path = self._next_overlay_path(params.get("save_overlay"), "rims")
        canvas.save(host_path, format="JPEG", quality=85)
        return {
            "frame": frame_path.name,
            "query": query,
            "count": len(rims),
            "depth_calibration": depth_info,
            "overlay_path": sandbox_path,
            "rims": rims,
        }

    def handle_measure_physical_size(self, params: dict) -> dict:
        """P1-2 perspective-invariant physical 3D size measurement (zero monocular depth bias).

        Intersects bottom mask edge rays with z=table_surface_z for exact base_xyz & physical_diameter_mm,
        then intersects the top mask edge ray with the vertical line through base_xyz[:2] to compute
        true physical_height_mm (free of near-large / far-small perspective distortion).
        """
        frame_path = self._resolve_frame(params["frame"])
        query = params.get("query") or params.get("queries") or "object"
        queries = [query] if isinstance(query, str) else list(query)
        box_thr = float(params.get("box_threshold", 0.22))
        cam = params.get("camera")
        if not cam or "intrinsic_matrix" not in cam or "extrinsic_matrix" not in cam:
            raise ValueError("measure_physical_size requires public camera intrinsics/extrinsics")
        K = np.asarray(cam["intrinsic_matrix"], dtype=float)
        T = np.asarray(cam["extrinsic_matrix"], dtype=float)
        table_z = float(cam.get("table_surface_z", 0.765))

        img = Image.open(frame_path).convert("RGB")
        w, h = img.size
        resolved_aux = self._resolve_aux_views(params.get("aux_views"))
        text_prompt = " ".join(q.strip().rstrip(".") + "." for q in queries if q.strip())
        with self.lock, torch.inference_mode():
            with self._autocast():
                gd_inputs = self.gd_proc(images=img, text=text_prompt, return_tensors="pt").to(self.device)
                gd_out = self.gd_model(**gd_inputs)
            res = self.gd_proc.post_process_grounded_object_detection(
                gd_out, gd_inputs.input_ids, threshold=box_thr, text_threshold=0.20, target_sizes=[(h, w)],
            )[0]
            boxes = res["boxes"].float().cpu().numpy()
            scores = res["scores"].float().cpu().numpy()
            labels = res.get("text_labels") or res.get("labels") or []
            if len(boxes) == 0:
                return {"frame": frame_path.name, "count": 0, "objects": []}

            order = np.argsort(-scores)
            keep: list[int] = []
            for idx in order:
                b = boxes[idx]
                dup = False
                for k in keep:
                    kb = boxes[k]
                    ix1, iy1 = max(b[0], kb[0]), max(b[1], kb[1])
                    ix2, iy2 = min(b[2], kb[2]), min(b[3], kb[3])
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    union = (b[2] - b[0]) * (b[3] - b[1]) + (kb[2] - kb[0]) * (kb[3] - kb[1]) - inter
                    if union > 0 and inter / union > 0.65:
                        dup = True
                        break
                if not dup:
                    keep.append(int(idx))
            boxes = boxes[keep]
            scores = scores[keep]
            labels = [str(labels[k]) if k < len(labels) else queries[0] for k in keep]

            sam_in = self.sam_proc(images=img, input_boxes=[boxes.tolist()], return_tensors="pt").to(self.device)
            with self._autocast():
                sam_out = self.sam_model(**sam_in, multimask_output=False)
            post_masks = self.sam_proc.post_process_masks(
                sam_out.pred_masks.float().cpu(), sam_in["original_sizes"]
            )[0]
            raw_depth, raw_meta = self._predict_depth_with_meta(
                frame_path, img, primary_cam=cam, aux_views=resolved_aux,
            )
            self._free_cuda()

        masks_list: list[np.ndarray] = []
        fg_union = np.zeros((h, w), dtype=bool)
        for idx in range(len(boxes)):
            raw_m = post_masks[idx]
            while raw_m.ndim > 2:
                raw_m = raw_m[0]
            m = (raw_m.numpy() > 0.0) if hasattr(raw_m, "numpy") else (np.asarray(raw_m) > 0.0)
            masks_list.append(m)
            fg_union |= m
        cal_depth, depth_info = self._calibrate_depth_to_table(raw_depth, K, T, table_z, fg_union)
        depth_info.update(raw_meta)

        origin = T[:3, 3]
        R = T[:3, :3]
        img_area = float(w * h)
        items: list[dict] = []
        filtered_out: list[dict] = []
        for idx, (box, score, label, mask) in enumerate(zip(boxes, scores, labels, masks_list)):
            x1_f, y1_f, x2_f, y2_f = [float(v) for v in box]
            box_area = max(0.0, x2_f - x1_f) * max(0.0, y2_f - y1_f)
            touches_bottom = y2_f >= (h - 5.0)
            edge_clipped = bool(x1_f <= 3.0 or y1_f <= 3.0 or x2_f >= (w - 4.0) or touches_bottom)
            # Filter out obvious foreground robot-arm/base false positives entering from the bottom border
            if box_area > 0.40 * img_area or (
                touches_bottom and ((float(score) < 0.35) or ((y2_f - y1_f) > 0.35 * h))
            ):
                filtered_out.append({
                    "label": label,
                    "score": round(float(score), 3),
                    "bbox_xyxy": [round(float(v), 1) for v in box],
                    "reason": "bottom_edge_artifact" if touches_bottom else "oversized_box",
                })
                continue
            ys, xs = np.nonzero(mask)
            if len(xs) < 20:
                continue

            meas = self._measure_mask_3d(mask, cal_depth, K, T, table_z, clamp_spikes=True)
            if not meas or "center_xyz" not in meas:
                continue
            gc = meas.get("ground_contact_xyz") or meas["center_xyz"]
            base_x, base_y = float(gc[0]), float(gc[1])
            cx_w, cy_w = float(meas["center_xyz"][0]), float(meas["center_xyz"][1])
            phys_height_m = float(meas["height_m"])

            # Horizontal diameter at object center distance using left/right edges at mid-lower band
            mid_sel = (ys >= np.percentile(ys, 45)) & (ys <= np.percentile(ys, 85))
            if int(np.sum(mid_sel)) >= 8:
                u_left = float(np.percentile(xs[mid_sel], 3))
                u_right = float(np.percentile(xs[mid_sel], 97))
                p_cam_obj = R.T @ (np.array([cx_w, cy_w, table_z + 0.35 * phys_height_m]) - origin)
                z_fwd = max(0.1, -float(p_cam_obj[2]))
                phys_diam_m = abs(u_right - u_left) * z_fwd / float(K[0, 0])
            else:
                phys_diam_m = float(meas.get("size_xy_m", [0.04, 0.04])[0])

            items.append({
                "id": len(items) + 1,
                "label": label,
                "score": round(float(score), 3),
                "bbox_xyxy": [round(float(v), 1) for v in box],
                "edge_clipped": edge_clipped,
                "base_xyz": [round(base_x, 4), round(base_y, 4), round(table_z, 4)],
                "center_xyz": meas["center_xyz"],
                "top_xyz": meas["top_xyz"],
                "physical_height_mm": round(phys_height_m * 1000.0, 1),
                "height_clamped": meas["height_clamped"],
                "physical_diameter_mm": round(phys_diam_m * 1000.0, 1),
                "height_m": round(phys_height_m, 4),
                "diameter_m": round(phys_diam_m, 4),
                "geometry_source": raw_meta.get("mode", self.depth_backend_name),
            })

        # Sort largest-to-smallest by physical height then diameter (convenient for nesting dolls / bowls)
        items.sort(key=lambda o: (o["physical_height_mm"], o["physical_diameter_mm"]), reverse=True)
        for rank, obj in enumerate(items, 1):
            obj["size_rank_desc"] = rank

        host_out, sandbox_path = self._next_overlay_path(params.get("save_overlay"), "phys_size")
        canvas = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        for obj in items:
            x1, y1, x2, y2 = [int(round(v)) for v in obj["bbox_xyxy"]]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 230, 120), 2)
            txt = f"#{obj['size_rank_desc']} H={obj['physical_height_mm']:.0f}mm D={obj['physical_diameter_mm']:.0f}mm"
            cv2.rectangle(canvas, (x1, max(0, y1 - 16)), (min(w - 1, x1 + len(txt) * 7 + 6), y1), (0, 0, 0), -1)
            cv2.putText(canvas, txt, (x1 + 2, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 255, 160), 1, cv2.LINE_AA)
        cv2.imwrite(str(host_out), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

        return {
            "frame": frame_path.name,
            "query": queries,
            "count": len(items),
            "filtered_count": len(filtered_out),
            "depth_calibration": depth_info,
            "overlay_path": sandbox_path,
            "objects": items,
        }

    def dispatch(self, message: dict) -> dict:
        op = message.get("operation")
        params = message.get("params") or {}
        if op == "ping":
            depth_label = self.da3_model_id if self.depth_backend_name == "da3" else self.depth_model_id
            return {
                "ready": True,
                "device": self.device,
                "depth_backend": self.depth_backend_name,
                "models": ["grounding-dino-base", "sam2.1-hiera-small", depth_label],
            }
        if op in ("scene", "upsert_box", "upsert_rod", "upsert_points", "exclude", "remove_manual"):
            return self.scene.command(op, params)
        if op == "triangulate_n_views":
            return triangulate_n_views(**params)
        if op == "segment":
            return self.handle_segment(params)
        if op == "segment_points":
            return self.handle_segment_points(params)
        if op == "depth_3d":
            return self.handle_depth_3d(params)
        if op == "query_points":
            return self.handle_query_points(params)
        if op == "triangulate":
            return self.handle_triangulate(params)
        if op == "visual_diff":
            return self.handle_visual_diff(params)
        if op == "overlay_candidates":
            return self.handle_overlay_candidates(params)
        if op == "measure_container":
            return self.handle_measure_container(params)
        if op == "measure_rims":
            return self.handle_measure_rims(params)
        if op == "measure_physical_size":
            return self.handle_measure_physical_size(params)
        raise ValueError(f"Unknown perception operation: {op!r}")


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(120)
        while True:
            try:
                first = self.rfile.read(1)
            except (ConnectionError, TimeoutError):
                return
            if not first:
                return
            framed = first != b"{"
            try:
                message = read_message(self.rfile, first) if framed else json.loads(first + self.rfile.readline(MAX_MESSAGE))
                result = self.server.engine.dispatch(message)
                depth = result.get("depth_calibration") or {}
                if depth.get("mode"):
                    measured = [o["height_clamped"] for o in result.get("objects", []) if "height_clamped" in o]
                    print(f"[perception] {message.get('operation')} {result.get('frame')} "
                          f"mode={depth['mode']} views={depth.get('num_views')} "
                          f"calibration={depth.get('method')} clamped={sum(measured)}/{len(measured)}", flush=True)
                reply = {"ok": True, "state" if framed else "result": result}
                wire = encode(reply) if framed else json.dumps(reply, allow_nan=False).encode() + b"\n"
            except EOFError:
                return
            except Exception as exc:
                traceback.print_exc()
                reply = {"ok": False, "error": str(exc)}
                wire = encode(reply) if framed else json.dumps(reply).encode() + b"\n"
            try:
                self.wfile.write(wire)
            except (ConnectionError, TimeoutError):
                return
            if not framed:
                return


class PerceptionServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("socket", type=Path)
    parser.add_argument("--frames-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--scene-socket", type=Path)
    parser.add_argument("--out-prefix", default="/workspace/_perception")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gd-model", default=DEFAULT_GD_MODEL)
    parser.add_argument("--sam-model", default=DEFAULT_SAM_MODEL)
    parser.add_argument("--depth-model", default=DEFAULT_DEPTH_MODEL)
    parser.add_argument("--depth-backend", choices=("auto", "da3", "dav2"), default="auto")
    parser.add_argument("--da3-model", default=DEFAULT_DA3_MODEL)
    args = parser.parse_args()

    scene_client = Client(args.scene_socket) if args.scene_socket else None

    def sync_scene(**payload):
        return scene_client.call("sync_scene", **payload)

    engine = PerceptionEngine(
        args.frames_dir,
        args.out_dir,
        out_prefix=args.out_prefix,
        device=args.device,
        gd_model_id=args.gd_model,
        sam_model_id=args.sam_model,
        depth_model_id=args.depth_model,
        depth_backend=args.depth_backend,
        da3_model_id=args.da3_model,
        scene_sync=sync_scene if scene_client else None,
    )
    args.socket.unlink(missing_ok=True)
    server = PerceptionServer(str(args.socket), Handler)
    server.engine = engine
    args.socket.chmod(0o600)

    def stop(*_):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    print(f"[perception] Listening on {args.socket}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        args.socket.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
