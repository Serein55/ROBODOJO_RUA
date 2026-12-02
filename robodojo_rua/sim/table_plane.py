"""One-shot, calibrated plane sweep on synchronized public RGB frames."""
import cv2
import numpy as np


def estimate_table(vision, camera):
    fallback = {"table_surface_z": .765, "table_plane_source": "nominal",
                "table_plane_support": 0, "table_plane_mad_mm": None}
    # Sample the reachable table area in world XY. A patch has the same metric
    # orientation in all images. Occluded and textureless patches abstain.
    x, y = np.meshgrid(np.linspace(-.40, .40, 17), np.linspace(-.24, .23, 11))
    centers = np.column_stack((x.ravel(), y.ravel()))
    u, v = np.meshgrid(np.linspace(-.014, .014, 9), np.linspace(-.014, .014, 9))
    xy = centers[:, None] + np.column_stack((u.ravel(), v.ravel()))
    heights = np.arange(.695, .837, .002)

    def camera_map(name, cam):
        gray = cv2.cvtColor(vision[name]["color"], cv2.COLOR_RGB2GRAY)
        k = np.asarray(cam["intrinsic_matrix"], dtype=float)
        t = np.asarray(cam["extrinsic_matrix"], dtype=float)
        r = np.diag([1., -1., -1.]) @ t[:3, :3].T
        p = k @ np.column_stack((r, -r @ t[:3, 3]))
        base = xy @ p[:, :2].T + p[:, 3]
        return gray, base.astype(np.float32), p[:, 2].astype(np.float32)

    def patches(cam, z):
        img, base, dz = cam
        proj = base + z * dz
        depth = proj[:, :, 2]
        uv = (proj[:, :, :2] / np.where(depth[:, :, None] > .02, depth[:, :, None], 1)).astype(np.float32)
        pixels = cv2.remap(img, uv, None, cv2.INTER_LINEAR).astype(np.float32)
        pixels -= pixels.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(pixels, axis=1, keepdims=True)
        h, w = img.shape
        valid = ((depth > .02) & (uv[:,:,0] >= 1) & (uv[:,:,0] < w-2) &
                 (uv[:,:,1] >= 1) & (uv[:,:,1] < h-2)).all(axis=1) & (norm[:,0] > 16)
        return pixels / np.maximum(norm, 1), valid

    try:
        wrists = [camera_map(f"cam_{side}_wrist", c) for side, c in camera.get("wrist_cameras", {}).items()
                  if f"cam_{side}_wrist" in vision]
        if not wrists:
            return fallback
        head = camera_map("cam_head", camera)
    except (ValueError, KeyError, cv2.error):
        return fallback
    scores = np.full((len(heights), len(centers)), -1.)
    for i, z in enumerate(heights):
        h, mask = patches(head, float(z))
        for wrist in wrists:
            w, visible = patches(wrist, float(z))
            correlation = np.einsum("ij,ij->i", h, w)
            scores[i] = np.maximum(scores[i], np.where(mask & visible, correlation, -1.))
    best = np.argmax(scores, axis=0)
    cols = np.arange(len(centers))
    peak = scores[best, cols]
    distant = abs(best - np.arange(len(heights))[:, None]) >= 5
    unique = peak - np.where(distant, scores, -1).max(axis=0)
    usable = (peak >= .70) & (unique >= .09) & (best > 0) & (best < len(heights)-1)
    support = (abs(best - np.arange(len(heights))[:, None]) <= 2) & usable
    inliers = support[np.argmax(support.sum(axis=1))]
    if inliers.sum() < 8 or min(np.ptp(centers[inliers], axis=0)) < .10:
        return fallback
    zs = heights[best[inliers]]
    z = float(np.median(zs))
    return {"table_surface_z": round(z, 5), "table_plane_source": "calibrated_rgb",
            "table_plane_support": len(zs), "table_plane_mad_mm": round(float(np.median(abs(zs - z))) * 1000, 2)}
