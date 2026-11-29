"""Zero-dependency client for the host-side non-privileged perception gateway (/perception.sock)."""

from __future__ import annotations

import json
from pathlib import Path
import socket
from typing import Any, Sequence

MAX_MESSAGE = 4 * 1024 * 1024
RUN_DIR = Path(__file__).resolve().parent
_ENV = json.loads((RUN_DIR / ".robot_env.json").read_text()) if (RUN_DIR / ".robot_env.json").is_file() else {}
PERCEPTION_SOCK = _ENV.get("perception_socket")


def available() -> bool:
    return bool(PERCEPTION_SOCK) and Path(PERCEPTION_SOCK).is_socket()


def _call(operation: str, params: dict[str, Any] | None = None, *, timeout: float = 120.0) -> dict[str, Any]:
    if not available():
        raise RuntimeError("Perception gateway is not enabled in this session")
    payload = json.dumps({"operation": operation, "params": params or {}}, allow_nan=False).encode() + b"\n"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(timeout)
        conn.connect(str(PERCEPTION_SOCK))
        conn.sendall(payload)
        chunks = bytearray()
        while True:
            chunk = conn.recv(65536)
            if not chunk:
                break
            chunks.extend(chunk)
            if b"\n" in chunk or len(chunks) >= MAX_MESSAGE:
                break
    reply = json.loads(chunks.decode())
    if not reply.get("ok"):
        raise RuntimeError(reply.get("error", "Perception request failed"))
    return reply["result"]


def ping() -> dict[str, Any]:
    return _call("ping", timeout=15.0)


def segment(
    frame: str,
    queries: str | Sequence[str],
    *,
    camera: dict[str, Any] | None = None,
    box_threshold: float = 0.22,
    text_threshold: float = 0.20,
    save_overlay: str | None = None,
) -> dict[str, Any]:
    return _call(
        "segment",
        {
            "frame": frame,
            "queries": list(queries) if not isinstance(queries, str) else queries,
            "camera": camera,
            "box_threshold": float(box_threshold),
            "text_threshold": float(text_threshold),
            "save_overlay": save_overlay,
        },
    )


def segment_points(
    frame: str,
    points_uv: Sequence[Sequence[float]],
    *,
    camera: dict[str, Any] | None = None,
    save_overlay: str | None = None,
) -> dict[str, Any]:
    return _call(
        "segment_points",
        {
            "frame": frame,
            "points_uv": [[float(p[0]), float(p[1])] for p in points_uv],
            "camera": camera,
            "save_overlay": save_overlay,
        },
    )


def depth_3d(
    frame: str,
    points_uv: Sequence[Sequence[float]],
    *,
    camera: dict[str, Any],
) -> dict[str, Any]:
    return _call(
        "depth_3d",
        {
            "frame": frame,
            "points_uv": [[float(p[0]), float(p[1])] for p in points_uv],
            "camera": camera,
        },
    )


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
    box_threshold: float = 0.22,
    save_overlay: str | None = None,
) -> dict[str, Any]:
    return _call(
        "measure_physical_size",
        {
            "frame": frame,
            "query": list(query) if not isinstance(query, str) else query,
            "camera": camera,
            "box_threshold": float(box_threshold),
            "save_overlay": save_overlay,
        },
    )
