"""Depth Anything 3 (DA3) pose-conditioned multi-view depth backend.

Uses the cached `depth-anything/DA3NESTED-GIANT-LARGE-1.1` weights with lightweight
in-process shims for unused export/trajectory dependencies so the RoboDojo conda
environment remains untouched.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time
import types
from typing import Sequence

import cv2
from huggingface_hub import try_to_load_from_cache
import numpy as np
from PIL import Image
import torch

from robodojo_rua.perception.epipolar_match import usd_c2w_to_cv_w2c

DEFAULT_DA3_MODEL = "depth-anything/DA3NESTED-GIANT-LARGE-1.1"
ROOT = Path(__file__).resolve().parents[2]


def _find_da3_src() -> Path | None:
    candidates = [
        os.environ.get("RUA_DA3_SRC", ""),
        str(ROOT / ".runtime" / "da3_src"),
        "/tmp/Depth-Anything-3/src",
    ]
    for raw in candidates:
        if not raw:
            continue
        p = Path(raw)
        if (p / "depth_anything_3" / "api.py").is_file():
            return p
    return None


def _install_da3_shims(src_dir: Path) -> None:
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    if "depth_anything_3.utils.export" not in sys.modules:
        exp_mod = types.ModuleType("depth_anything_3.utils.export")
        exp_mod.export = lambda *a, **k: None
        sys.modules["depth_anything_3.utils.export"] = exp_mod

    if "addict" not in sys.modules:
        class _AddictDict(dict):
            def __getattr__(self, k):
                try:
                    return self[k]
                except KeyError:
                    raise AttributeError(k)

            def __setattr__(self, k, v):
                self[k] = v

            def __delattr__(self, k):
                try:
                    del self[k]
                except KeyError:
                    raise AttributeError(k)

        addict_mod = types.ModuleType("addict")
        addict_mod.Dict = _AddictDict
        sys.modules["addict"] = addict_mod

    if "evo.core.trajectory" not in sys.modules:
        class _PosePath3D:
            """Pure-NumPy Umeyama Sim(3) camera-center alignment matching evo's PosePath3D.align."""

            def __init__(self, poses_se3):
                self.poses_se3 = [np.asarray(p, dtype=np.float64) for p in poses_se3]

            def align(self, other, correct_scale=True):
                X = np.stack([p[:3, 3] for p in self.poses_se3], axis=0)
                Y = np.stack([p[:3, 3] for p in other.poses_se3], axis=0)
                mu_x, mu_y = X.mean(0), Y.mean(0)
                Xc, Yc = X - mu_x, Y - mu_y
                var_x = float(np.mean(np.sum(Xc * Xc, axis=1)))
                cov = (Yc.T @ Xc) / max(1, len(X))
                U, D, Vt = np.linalg.svd(cov)
                S = np.eye(3)
                if np.linalg.det(U) * np.linalg.det(Vt) < 0:
                    S[2, 2] = -1.0
                R = U @ S @ Vt
                scale = float(np.trace(np.diag(D) @ S) / max(var_x, 1e-12)) if correct_scale else 1.0
                t = mu_y - scale * (R @ mu_x)
                aligned = []
                for p in self.poses_se3:
                    q = np.eye(4, dtype=np.float64)
                    q[:3, :3] = R @ p[:3, :3]
                    q[:3, 3] = scale * (R @ p[:3, 3]) + t
                    aligned.append(q)
                self.poses_se3 = aligned
                return R, t, scale

        for mod_name in ("evo", "evo.core", "evo.core.trajectory"):
            sys.modules[mod_name] = types.ModuleType(mod_name)
        sys.modules["evo.core.trajectory"].PosePath3D = _PosePath3D


def _usd_to_cv_4x4(T_usd) -> np.ndarray:
    R, t = usd_c2w_to_cv_w2c(np.asarray(T_usd, dtype=np.float64))
    out = np.eye(4, dtype=np.float32)
    out[:3, :3] = R.astype(np.float32)
    out[:3, 3] = t.astype(np.float32)
    return out


def _da3_snapshot(model_id: str) -> Path | None:
    """Resolve the same local config and weights for detection and loading."""
    def complete(directory: Path) -> bool:
        return all((directory / name).is_file() for name in ("config.json", "model.safetensors"))

    explicit = Path(model_id)
    if explicit.is_dir() or explicit.is_absolute():
        return explicit if complete(explicit) else None
    local = ROOT / ".runtime" / "da3_models" / model_id
    if complete(local):
        return local
    cached = try_to_load_from_cache(model_id, "config.json")
    if isinstance(cached, str) and complete(Path(cached).parent):
        return Path(cached).parent
    return None


def da3_available(model_id: str = DEFAULT_DA3_MODEL) -> bool:
    return _find_da3_src() is not None and _da3_snapshot(model_id) is not None


class DA3DepthBackend:
    """Lazy-loaded Depth Anything 3 wrapper supporting 1-view and posed N-view depth."""

    def __init__(self, device: str = "cuda:0", model_id: str = DEFAULT_DA3_MODEL):
        self.device = device
        self.model_id = model_id
        self.model = None

    def ensure_loaded(self) -> None:
        if self.model is not None:
            return
        src_dir = _find_da3_src()
        if src_dir is None:
            raise RuntimeError("Depth Anything 3 source not found (.runtime/da3_src or RUA_DA3_SRC)")
        _install_da3_shims(src_dir)
        from depth_anything_3.api import DepthAnything3

        t0 = time.monotonic()
        print(f"[perception] Loading Depth Anything 3 ({self.model_id}) on {self.device}...", flush=True)
        snapshot = _da3_snapshot(self.model_id)
        if snapshot is None:
            raise FileNotFoundError(
                f"Missing DA3 config.json or model.safetensors for {self.model_id}. "
                f"Install the snapshot in {ROOT / '.runtime' / 'da3_models' / self.model_id} "
                "or in the Hugging Face Hub cache."
            )
        model = DepthAnything3.from_pretrained(str(snapshot), local_files_only=True)
        self.model = model.to(self.device).eval()
        vram_mb = torch.cuda.memory_allocated() / 1e6 if self.device.startswith("cuda") else 0.0
        print(
            f"[perception] DA3 ready in {time.monotonic() - t0:.1f}s (device={self.device}, VRAM={vram_mb:.0f} MB)",
            flush=True,
        )

    def predict_depth(
        self,
        primary_img: Image.Image,
        primary_cam: dict | None = None,
        aux_views: Sequence[tuple[Image.Image, dict]] | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Predict depth map aligned to primary_img (H, W).

        When primary_cam and >= 1 aux_views are supplied with calibrated intrinsics/extrinsics,
        runs pose-conditioned multi-view DA3 inference (align_to_input_ext_scale=True).
        """
        self.ensure_loaded()
        w_orig, h_orig = primary_img.width, primary_img.height

        valid_aux = [
            (im, cm)
            for im, cm in (aux_views or ())
            if cm and "intrinsic_matrix" in cm and "extrinsic_matrix" in cm
        ]
        use_multiview = bool(
            primary_cam
            and "intrinsic_matrix" in primary_cam
            and "extrinsic_matrix" in primary_cam
            and len(valid_aux) >= 1
        )

        with torch.no_grad():
            if use_multiview:
                imgs = [primary_img] + [im for im, _ in valid_aux]
                cams = [primary_cam] + [cm for _, cm in valid_aux]
                exts = np.stack([_usd_to_cv_4x4(c["extrinsic_matrix"]) for c in cams], axis=0)
                ixts = np.stack([np.asarray(c["intrinsic_matrix"], dtype=np.float32) for c in cams], axis=0)
                pred = self.model.inference(
                    imgs,
                    extrinsics=exts,
                    intrinsics=ixts,
                    align_to_input_ext_scale=True,
                )
                n_views = len(imgs)
                mode = f"da3_{n_views}view_posed"
            else:
                pred = self.model.inference([primary_img])
                n_views = 1
                mode = "da3_1view"

        raw_d = pred.depth[0].astype(np.float32)
        if raw_d.shape != (h_orig, w_orig):
            raw_d = cv2.resize(raw_d, (w_orig, h_orig), interpolation=cv2.INTER_CUBIC)
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()
        return raw_d, {
            "backend": "da3",
            "mode": mode,
            "num_views": n_views,
            "is_metric": bool(getattr(pred, "is_metric", False)),
        }
